import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplifiedTemporalEncoder(nn.Module):
    """A simplified but effective temporal feature encoder"""

    def __init__(self,
                 annual_feat_dim,
                 monthly_feat_dim,
                 daily_feat_dim,
                 hidden_dim,
                 dropout_rate=0.2):
        super().__init__()

        # 1. Annual feature processing - using a simple GRU
        self.annual_encoder = nn.GRU(
            input_size=annual_feat_dim,
            hidden_size=hidden_dim // 4,
            batch_first=True,
            bidirectional=True
        )
        # Adding a projection layer to match dimensions
        self.annual_proj = nn.Linear(hidden_dim // 2, hidden_dim // 4)

        # 2. Monthly feature processing - using a Transformer encoder
        self.monthly_proj = nn.Linear(monthly_feat_dim, hidden_dim // 4)
        monthly_encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim // 4,
            nhead=4,
            dim_feedforward=hidden_dim // 2,
            dropout=dropout_rate,
            batch_first=True
        )
        self.monthly_encoder = nn.TransformerEncoder(monthly_encoder_layer, num_layers=2)

        # 3. Daily feature processing - simplified CNN
        self.daily_cnn = nn.Sequential(
            nn.Conv1d(daily_feat_dim, hidden_dim // 4, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        # 4. Feature fusion - using attention mechanism instead of gating
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim // 4,
            num_heads=4,
            dropout=dropout_rate,
            batch_first=True
        )

        # 5. Output layer
        self.output_proj = nn.Linear(hidden_dim // 4, hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hist_annual, hist_monthly, current_daily, county_ids):
        batch_size = hist_annual.size(0)

        # 1. Process annual data
        annual_out, _ = self.annual_encoder(hist_annual)
        annual_feat = annual_out[:, -1, :]  # Take the last time step
        # Project to a uniform dimension
        annual_feat = self.annual_proj(annual_feat)

        # 2. Process monthly data
        # Reshape monthly data to [batch_size * hist_len, num_months, monthly_feat_dim]
        monthly_reshaped = hist_monthly.view(-1, hist_monthly.size(2), hist_monthly.size(3))
        monthly_projected = self.monthly_proj(monthly_reshaped)
        monthly_encoded = self.monthly_encoder(monthly_projected)
        # Take the feature from the last month of each year
        monthly_feat = monthly_encoded[:, -1, :]
        # Reshape back to [batch_size, hist_len, hidden_dim//4]
        monthly_feat = monthly_feat.view(batch_size, hist_monthly.size(1), -1)
        # Take the average across the historical years
        monthly_feat = monthly_feat.mean(dim=1)

        # 3. Process daily data
        daily_input = current_daily.permute(0, 2, 1)
        daily_feat = self.daily_cnn(daily_input)

        # 4. Fuse the three features using attention mechanism
        # Combine the three features into a sequence [batch, 3, hidden_dim//4]
        features = torch.stack([annual_feat, monthly_feat, daily_feat], dim=1)
        # Use self-attention
        attn_output, _ = self.attention(features, features, features)
        # Take the mean as the final feature
        fused_feat = attn_output.mean(dim=1)

        # 5. Output processing
        output = self.output_proj(fused_feat)
        output = self.dropout(output)
        output = self.layer_norm(output)

        return output
