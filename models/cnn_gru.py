import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=2, stride=1, padding=0):
        super(CNNBlock, self).__init__()
        # Automatically add padding if kernel_size is greater than input length
        if kernel_size > 1:
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        else:
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0)
        self.relu = nn.ReLU()
        # Only use pooling layer if input length is sufficient
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        # Get the input sequence length
        seq_len = x.size(2)

        # If sequence length is smaller than kernel size, use 1x1 convolution
        if hasattr(self.conv, 'kernel_size') and self.conv.kernel_size[0] > seq_len:
            # Create a temporary 1x1 convolution layer
            temp_conv = nn.Conv1d(x.size(1), self.conv.out_channels, kernel_size=1).to(x.device)
            x = temp_conv(x)
        else:
            x = self.conv(x)

        x = self.relu(x)

        # Only apply pooling if input length is sufficient
        if x.size(2) >= self.pool.kernel_size:
            x = self.pool(x)

        return x


class CNN_GRU(nn.Module):
    def __init__(self, input_dim, cnn_out_channels, cnn_kernel_size, gru_hidden_dim, output_dim=1):
        super(CNN_GRU, self).__init__()

        # CNN section
        self.cnn_block = CNNBlock(input_dim, cnn_out_channels, kernel_size=cnn_kernel_size)

        # GRU section
        self.gru = nn.GRU(
            input_size=cnn_out_channels,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.2  # Dropout mechanism as mentioned in the literature
        )

        # Output layer
        self.fc = nn.Linear(gru_hidden_dim, output_dim)

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]

        # Adjust shape to fit CNN: [batch_size, input_dim, seq_len]
        x = x.permute(0, 2, 1)

        # Pass through CNN block
        x = self.cnn_block(x)

        # Adjust shape to fit GRU: [batch_size, seq_len, hidden_dim]
        x = x.permute(0, 2, 1)

        # Pass through GRU
        _, hidden = self.gru(x)

        # Take the last layer's hidden state
        x = hidden[-1, :, :]

        # Output prediction
        x = self.fc(x)
        return x.squeeze(1) if x.dim() == 2 else x.squeeze()


class CNN_GRU_Predictor(nn.Module):
    def __init__(self, num_counties, annual_feat_dim, monthly_feat_dim, daily_feat_dim, hidden_dim,
                 cnn_out_channels, cnn_kernel_size, gru_hidden_dim,
                 static_feat_dim=1, dropout=0.2):
        super(CNN_GRU_Predictor, self).__init__()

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

        # CNN-GRU model
        self.cnn_gru = CNN_GRU(
            input_dim=hidden_dim * 3,  # Fusion of annual, monthly, and daily features
            cnn_out_channels=cnn_out_channels,
            cnn_kernel_size=cnn_kernel_size,
            gru_hidden_dim=gru_hidden_dim,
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

        # Pass through CNN-GRU
        seq_output = self.cnn_gru(time_feats)  # [batch_size, hidden_dim*4]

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
    model = CNN_GRU_Predictor(
        num_counties=82,
        annual_feat_dim=8,
        monthly_feat_dim=5,
        daily_feat_dim=5,
        hidden_dim=128,
        cnn_out_channels=32,
        cnn_kernel_size=2,
        gru_hidden_dim=32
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
