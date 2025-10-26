import torch
import torch.nn as nn
import torch.nn.functional as F


class SEA(nn.Module):
    """Squeeze-and-Excitation Attention module"""

    def __init__(self, in_channels, reduction_ratio=16):
        super(SEA, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [batch_size, channels, seq_len]
        batch_size, channels, _ = x.size()
        # Squeeze operation
        squeezed = self.squeeze(x).view(batch_size, channels)
        # Excitation operation
        excited = self.excitation(squeezed).view(batch_size, channels, 1)
        # Scale the input
        return x * excited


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
        # Only perform pooling if input length is sufficient
        if x.size(2) >= self.pool.kernel_size:
            x = self.pool(x)
        return x


class AM_CNN_LSTM(nn.Module):
    def __init__(self, input_dim, am_hidden_dim, cnn_out_channels, cnn_kernel_size, lstm_hidden_dim, lstm_num_layers,
                 output_dim=1):
        super(AM_CNN_LSTM, self).__init__()

        # Attention mechanism part
        self.am = SEA(input_dim)

        # CNN part
        self.cnn_blocks = nn.ModuleList()
        in_channels = input_dim
        for out_channels in cnn_out_channels:
            self.cnn_blocks.append(CNNBlock(in_channels, out_channels, kernel_size=cnn_kernel_size))
            in_channels = out_channels

        # LSTM part
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=0.3
        )

        # Output layer
        self.fc = nn.Linear(lstm_hidden_dim, output_dim)

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]

        # Adjust shape to fit AM: [batch_size, input_dim, seq_len]
        x = x.permute(0, 2, 1)

        # Pass through attention mechanism
        x = self.am(x)

        # Pass through CNN blocks
        for block in self.cnn_blocks:
            x = block(x)

        # Adjust shape to fit LSTM: [batch_size, seq_len, hidden_dim]
        x = x.permute(0, 2, 1)

        # Pass through LSTM
        _, (hidden, _) = self.lstm(x)

        # Take the last hidden state
        x = hidden[-1, :, :]

        # Output prediction
        x = self.fc(x)
        return x.squeeze(1) if x.dim() == 2 else x.squeeze()


class AM_CNN_LSTM_Predictor(nn.Module):
    def __init__(self, num_counties, annual_feat_dim, monthly_feat_dim, daily_feat_dim, hidden_dim,
                 am_hidden_dim, cnn_out_channels, cnn_kernel_size, lstm_hidden_dim, lstm_num_layers,
                 static_feat_dim=1, dropout=0.3):
        super(AM_CNN_LSTM_Predictor, self).__init__()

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

        # AM-CNN-LSTM model
        self.am_cnn_lstm = AM_CNN_LSTM(
            input_dim=hidden_dim * 3,  # Annual, monthly, and daily features fusion
            am_hidden_dim=am_hidden_dim,
            cnn_out_channels=cnn_out_channels,
            cnn_kernel_size=cnn_kernel_size,
            lstm_hidden_dim=lstm_hidden_dim,
            lstm_num_layers=lstm_num_layers,
            output_dim=hidden_dim * 4  # Set output dimension to hidden_dim * 4
        )

        # Final prediction layer (82 output units, corresponding to 82 counties)
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim * 4 + hidden_dim, hidden_dim * 2),  # Combining static features
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 82)  # Output 82 county predictions
        )

    def forward(self, hist_annual, hist_monthly, current_daily, county_ids, static_feat):
        # Process annual features - keep time dimension
        annual_feat = self.annual_fc(hist_annual)  # [batch_size, hist_len, hidden_dim]
        annual_feat = annual_feat.mean(dim=1)  # [batch_size, hidden_dim]

        # Process monthly features - keep time dimension
        # First reshape monthly features from [batch_size, hist_len, num_months, monthly_feat_dim] to [batch_size, hist_len*num_months, monthly_feat_dim]
        batch_size, hist_len, num_months, _ = hist_monthly.shape
        monthly_reshaped = hist_monthly.reshape(batch_size, hist_len * num_months, -1)
        monthly_feat = self.monthly_fc(monthly_reshaped)  # [batch_size, hist_len*num_months, hidden_dim]
        monthly_feat = monthly_feat.mean(dim=1)  # [batch_size, hidden_dim]

        # Process daily features - keep time dimension
        daily_feat = self.daily_fc(current_daily)  # [batch_size, num_days, hidden_dim]
        daily_feat = daily_feat.mean(dim=1)  # [batch_size, hidden_dim]

        # Process static features
        static_feat = self.static_fc(static_feat)  # [batch_size, hidden_dim]

        # Fusion of time features
        time_feats = torch.cat([annual_feat, monthly_feat, daily_feat], dim=1)  # [batch_size, 3*hidden_dim]

        # Expand dimensions to fit sequence processing
        time_feats = time_feats.unsqueeze(1)  # [batch_size, 1, 3*hidden_dim]

        # Pass through AM-CNN-LSTM
        seq_output = self.am_cnn_lstm(time_feats)  # [batch_size, hidden_dim*4]

        # Fusion of static features and sequence output
        combined = torch.cat([seq_output, static_feat], dim=1)  # [batch_size, hidden_dim*4 + hidden_dim]

        # Final prediction
        predictions = self.output_layer(combined)  # [batch_size, 82]

        # Select corresponding county predictions based on county_ids - using 2D indexing
        # Ensure county_ids is one-dimensional
        county_ids = county_ids.squeeze()
        # Use advanced indexing to get the prediction for each sample's corresponding county
        prediction = predictions[torch.arange(batch_size), county_ids]

        return prediction


if __name__ == "__main__":
    # Test model
    model = AM_CNN_LSTM_Predictor(
        annual_feat_dim=8,
        monthly_feat_dim=5,
        daily_feat_dim=5,
        hidden_dim=128,
        am_hidden_dim=128,
        cnn_out_channels=[64, 128],
        cnn_kernel_size=3,
        lstm_hidden_dim=256,
        lstm_num_layers=2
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
