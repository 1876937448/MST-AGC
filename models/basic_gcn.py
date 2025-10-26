import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from models.temporal_encoder import CountyAwareTemporalEncoder


class BasicGCNSpatioTemporalPredictor(nn.Module):
    def __init__(self, num_counties, annual_feat_dim, monthly_feat_dim, daily_feat_dim, hidden_dim, num_gnn_layers,
                 static_feat_matrix, geo_adj):
        super().__init__()

        # Store static features and adjacency matrix
        self.static_feat_matrix = static_feat_matrix
        self.geo_adj = geo_adj
        self.num_counties = num_counties
        self.hidden_dim = hidden_dim

        # Temporal encoder - using simplified version
        self.temporal_encoder = CountyAwareTemporalEncoder(
            annual_feat_dim=annual_feat_dim,
            monthly_feat_dim=monthly_feat_dim,
            daily_feat_dim=daily_feat_dim,
            hidden_dim=hidden_dim,
            num_counties=num_counties
        )

        # Feature fusion layer - combining temporal and static features
        self.feature_fusion = nn.Linear(hidden_dim + static_feat_matrix.size(1), hidden_dim)

        # Basic GCN layers
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
        for _ in range(num_gnn_layers - 1):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))

        # Simple prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Activation functions and regularization
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hist_annual, hist_monthly, current_daily, county_ids, static=None):
        # 1. Time feature encoding
        time_feat = self.temporal_encoder(hist_annual, hist_monthly, current_daily, county_ids)

        # 2. Get static features for each sample in the batch
        county_idxs = county_ids.squeeze().long()
        batch_static_feat = self.static_feat_matrix[county_idxs]

        # 3. Fusion of temporal and static features
        fused_feat = torch.cat([time_feat, batch_static_feat], dim=-1)
        fused_feat = self.feature_fusion(fused_feat)
        fused_feat = self.relu(fused_feat)
        fused_feat = self.layer_norm(fused_feat)

        # 4. Construct full graph node features (using only temporal features)
        device = time_feat.device
        all_node_feats = torch.zeros(self.num_counties, self.hidden_dim, device=device)
        all_node_feats[county_idxs] = fused_feat

        # 5. GCN processing
        edge_index, edge_weight = self._convert_adj_to_edge_index(self.geo_adj.to(device))

        for layer in self.gcn_layers:
            all_node_feats = layer(all_node_feats, edge_index, edge_weight)
            all_node_feats = self.relu(all_node_feats)
            all_node_feats = self.dropout(all_node_feats)

        # 6. Get the graph features for the current batch
        batch_gnn_out = all_node_feats[county_idxs]

        # 7. Prediction
        predictions = self.predictor(batch_gnn_out).squeeze()

        return predictions

    def _convert_adj_to_edge_index(self, adj_matrix, threshold=0.0):
        """Convert adjacency matrix to PyTorch Geometric's edge index and edge weights"""
        from torch_geometric.utils import add_self_loops

        # Apply thresholding
        adj_thresholded = (adj_matrix > threshold).float() * adj_matrix

        # Find non-zero element indices
        source, target = torch.nonzero(adj_thresholded, as_tuple=True)
        edge_index = torch.stack([source, target], dim=0)

        # Get edge weights
        edge_weight = adj_thresholded[source, target]

        # Add self-loops
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes=adj_matrix.shape[0])

        return edge_index, edge_weight


# Test code
if __name__ == "__main__":
    # Simulate parameters
    num_counties = 82
    annual_feat_dim = 8
    monthly_feat_dim = 5
    daily_feat_dim = 3
    hidden_dim = 128
    num_gnn_layers = 2

    # Static features and geographic adjacency matrix
    static_feat_matrix = torch.randn(num_counties, 1)  # Assume only 1 static feature
    geo_adj = torch.eye(num_counties)  # Identity matrix as a simple adjacency matrix

    # Create model
    model = BasicGCNSpatioTemporalPredictor(
        num_counties=num_counties,
        annual_feat_dim=annual_feat_dim,
        monthly_feat_dim=monthly_feat_dim,
        daily_feat_dim=daily_feat_dim,
        hidden_dim=hidden_dim,
        num_gnn_layers=num_gnn_layers,
        static_feat_matrix=static_feat_matrix,
        geo_adj=geo_adj
    )

    # Simulate input data
    batch_size = 16
    hist_len = 3  # 3 years of historical data
    num_months = 12

    hist_annual = torch.randn(batch_size, hist_len, annual_feat_dim)
    hist_monthly = torch.randn(batch_size, hist_len, num_months, monthly_feat_dim)
    current_daily = torch.randn(batch_size, 365, daily_feat_dim)
    county_ids = torch.randint(0, num_counties, (batch_size,))

    # Forward pass
    output = model(hist_annual, hist_monthly, current_daily, county_ids)

    print(f"Input shapes: {hist_annual.shape}, {hist_monthly.shape}, {current_daily.shape}")
    print(f"Output shape: {output.shape}")
    print("Test passed! Basic GCN model works as expected.")
