import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer


class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        # Apply pooling only if the input length is sufficient
        if x.size(2) >= self.pool.kernel_size:
            x = self.pool(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x


class CNNTransformer(nn.Module):
    def __init__(self, input_dim, cnn_hidden_dims, transformer_d_model, nhead, num_encoder_layers, output_dim=1):
        super(CNNTransformer, self).__init__()

        # CNN section
        self.cnn_blocks = nn.ModuleList()
        in_channels = input_dim
        for hidden_dim in cnn_hidden_dims:
            self.cnn_blocks.append(CNNBlock(in_channels, hidden_dim))
            in_channels = hidden_dim

        # Transformer section
        self.transformer_d_model = transformer_d_model
        self.linear_projection = nn.Linear(in_channels, transformer_d_model)
        self.pos_encoder = PositionalEncoding(transformer_d_model)
        encoder_layers = TransformerEncoderLayer(d_model=transformer_d_model, nhead=nhead)
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=num_encoder_layers)

        # Output layer
        self.fc = nn.Linear(transformer_d_model, output_dim)

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]

        # Adjust shape to fit CNN: [batch_size, input_dim, seq_len]
        x = x.permute(0, 2, 1)

        # Pass through CNN blocks
        for block in self.cnn_blocks:
            x = block(x)

        # Ensure sequence length is at least 1
        if x.size(2) == 0:
            x = x.unsqueeze(2)  # Add a dimension of length 1

        # Adjust shape to fit Transformer: [seq_len, batch_size, hidden_dim]
        x = x.permute(2, 0, 1)

        # Linear projection to Transformer d_model dimension
        x = self.linear_projection(x)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Ensure sequence length is at least 1 (check again)
        if x.size(0) == 0:
            x = x.unsqueeze(0)

        # Pass through Transformer encoder
        x = self.transformer_encoder(x)

        # Take the output from the last time step
        x = x[-1, :, :]

        # Output prediction
        x = self.fc(x)
        return x.squeeze(1) if x.dim() == 2 else x.squeeze()


class CNNTransformerPredictor(nn.Module):
    def __init__(self, num_counties, annual_feat_dim, monthly_feat_dim, daily_feat_dim, hidden_dim,
                 cnn_hidden_dims, transformer_d_model, transformer_nhead, transformer_num_layers,
                 static_feat_dim=1, dropout=0.3):
        super(CNNTransformerPredictor, self).__init__()

        # Configuration parameters
        self.annual_feat_dim = annual_feat_dim
        self.monthly_feat_dim = monthly_feat_dim
        self.daily_feat_dim = daily_feat_dim
        self.hidden_dim = hidden_dim
        self.num_counties = num_counties
        self.dropout = dropout

        # Feature fusion layers
        self.annual_fc = nn.Linear(annual_feat_dim, hidden_dim)
        self.monthly_fc = nn.Linear(monthly_feat_dim, hidden_dim)
        self.daily_fc = nn.Linear(daily_feat_dim, hidden_dim)
        self.static_fc = nn.Linear(static_feat_dim, hidden_dim)

        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)

        # CNN-Transformer model
        self.cnn_transformer = CNNTransformer(
            input_dim=hidden_dim * 3,  # Fusion of annual, monthly, and daily features
            cnn_hidden_dims=cnn_hidden_dims,
            transformer_d_model=transformer_d_model,
            nhead=transformer_nhead,
            num_encoder_layers=transformer_num_layers,
            output_dim=hidden_dim * 4  # Set output dimension to hidden_dim*4
        )

        # Final prediction layer (82 output units, corresponding to 82 counties)
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim * 4 + hidden_dim, hidden_dim * 2),  # Combining static features
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 82)  # Output 82 county predictions
        )

    def forward(self, hist_annual, hist_monthly, current_daily, county_ids, static_feat):
        # Process annual features - preserving time dimension
        annual_feat = self.annual_fc(hist_annual)  # [batch_size, hist_len, hidden_dim]
        annual_feat = annual_feat.mean(dim=1)  # [batch_size, hidden_dim]

        # Process monthly features - preserving time dimension
        # Reshape monthly features from [batch_size, hist_len, num_months, monthly_feat_dim] to [batch_size, hist_len*num_months, monthly_feat_dim]
        batch_size, hist_len, num_months, _ = hist_monthly.shape
        monthly_reshaped = hist_monthly.reshape(batch_size, hist_len * num_months, -1)
        monthly_feat = self.monthly_fc(monthly_reshaped)  # [batch_size, hist_len*num_months, hidden_dim]
        monthly_feat = monthly_feat.mean(dim=1)  # [batch_size, hidden_dim]

        # Process daily features - preserving time dimension
        daily_feat = self.daily_fc(current_daily)  # [batch_size, num_days, hidden_dim]
        daily_feat = daily_feat.mean(dim=1)  # [batch_size, hidden_dim]

        # Process static features
        static_feat = self.static_fc(static_feat)  # [batch_size, hidden_dim]

        # Fuse time features
        time_feats = torch.cat([annual_feat, monthly_feat, daily_feat], dim=1)  # [batch_size, 3*hidden_dim]

        # Expand dimensions to fit sequence processing
        time_feats = time_feats.unsqueeze(1)  # [batch_size, 1, 3*hidden_dim]

        # Pass through CNN-Transformer
        seq_output = self.cnn_transformer(time_feats)  # [batch_size, hidden_dim*4]

        # Fuse static features and sequence output
        combined = torch.cat([seq_output, static_feat], dim=1)  # [batch_size, hidden_dim*4 + hidden_dim]

        # Final prediction
        predictions = self.output_layer(combined)  # [batch_size, 82]

        # Select the corresponding county predictions based on county_ids - using 2D indexing
        # Ensure county_ids is 1D
        county_ids = county_ids.squeeze()
        # Use advanced indexing to get the predictions for each sample's corresponding county
        prediction = predictions[torch.arange(batch_size), county_ids]

        return prediction


if __name__ == "__main__":
    # Test the model
    model = CNNTransformerPredictor(
        annual_feat_dim=8,
        monthly_feat_dim=5,
        daily_feat_dim=5,
        hidden_dim=128
    )

    # Simulate input
    batch_size = 16
    hist_len = 3
    num_months = 12

    hist_annual = torch.randn(batch_size, hist_len, 8)
    hist_monthly = torch.randn(batch_size, hist_len, num_months, 5)
    current_daily = torch.randn(batch_size, 365, 5)
    county_ids = torch.randint(0, 82, (batch_size,))
    static_feat = torch.randn(batch_size, 1)

    # Forward pass
    output = model(hist_annual, hist_monthly, current_daily, county_ids, static_feat)
    print(f"Output shape: {output.shape}")
    print(f"Model parameter count: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
