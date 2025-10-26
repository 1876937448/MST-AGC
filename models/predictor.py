import torch
import torch.nn as nn
import torch.nn.functional as F
from models.temporal_encoder import CountyAwareTemporalEncoder
from models.simplified_temporal_encoder import SimplifiedTemporalEncoder
from models.lightweight_temporal_encoder import LightweightTemporalEncoder
from models.multi_scale_temporal_attention import MultiScaleTemporalAttention

from models.graph_learner import AdaptiveGraphLearner
from models.gnn import FeatureAwareGNN
# Removed DGL library import and replaced with PyTorch Geometric
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, add_self_loops, dense_to_sparse


class SpatioTemporalPredictor(nn.Module):
    def __init__(self, input_dim, gnn_dim, hidden_dim, num_counties):
        super().__init__()

        # Feature fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(input_dim + gnn_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # County-specific prediction heads - using index as key
        self.county_adapters = nn.ModuleDict()
        for idx in range(num_counties):
            self.county_adapters[str(idx)] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )

    def forward(self, temporal_feat, county_ids, gnn_feat, id_to_idx):
        """
        :param temporal_feat: Feature vector for the current year [batch_size, input_dim]
        :param gnn_feat: Spatial features [batch_size, gnn_dim]
        :param county_ids: County indices for the current batch [batch_size]
        :param id_to_idx: Mapping dictionary, index to index identity mapping
        """

        # Concatenate temporal and spatial features
        fused = torch.cat([temporal_feat, gnn_feat], dim=-1)  # [batch_size, input_dim + gnn_dim]

        # Pass through feature fusion layer to get context representation
        context = self.fusion_layer(fused)

        # Use county indices directly
        county_idxs = county_ids.squeeze().long()

        # Check if indices are within valid range
        if (county_idxs < 0).any() or (county_idxs >= len(self.county_adapters)).any():
            invalid_indices = county_idxs[(county_idxs < 0) | (county_idxs >= len(self.county_adapters))]
            print(f"Warning: The following county indices are out of range: {invalid_indices.tolist()}")
            # Clamp indices to valid range
            county_idxs = torch.clamp(county_idxs, 0, len(self.county_adapters) - 1)

        # County-specific prediction
        predictions = []
        for i, idx in enumerate(county_idxs):
            adapter = self.county_adapters[str(idx.item())]
            pred = adapter(context[i].unsqueeze(0))  # [1,1]
            predictions.append(pred)

        predictions = torch.cat(predictions, dim=0).squeeze(1)  # [batch_size]
        return predictions


class MultiScaleYieldPredictor(nn.Module):
    def __init__(self, num_counties, annual_feat_dim, monthly_feat_dim,
                 daily_feat_dim, hidden_dim, num_gnn_layers,
                 static_feat_matrix, geo_adj, id_to_idx, temporal_encoder='default',
                 graph_learner=True, fixed_graph=False, ema_update=True, county_adapter=True, gnn_type='gcn'):
        super().__init__()

        # Ensure geo_adj is a Tensor
        if geo_adj is not None and not isinstance(geo_adj, torch.Tensor):
            geo_adj = torch.tensor(geo_adj, dtype=torch.float32)

        self.geo_adj = geo_adj
        self.register_buffer('geo_adj_buffer', geo_adj) if geo_adj is not None else None
        self.fixed_graph = fixed_graph

        # Store the county ID to index mapping
        self.county_id_to_idx = id_to_idx
        self.static_feat_matrix = static_feat_matrix
        self.ema_update = ema_update

        # Decide whether to use the graph learner based on configuration
        self.use_graph_learner = graph_learner
        if self.use_graph_learner:
            self.graph_learner = AdaptiveGraphLearner(
                num_counties=num_counties,
                hidden_dim=hidden_dim,
                geo_adj=geo_adj,
                topk=15,  # Top-K value, retain 15 most similar neighbors per county
                similarity_threshold=0.3  # Dynamic feature similarity threshold
            )
        else:
            self.graph_learner = None
            print("Graph Learner is disabled")

        # Create GNN only if graph learner is used or graph is not fixed
        if self.use_graph_learner or not fixed_graph:
            self.feature_gnn = FeatureAwareGNN(
                hidden_dim=hidden_dim,
                num_layers=num_gnn_layers,
            )
        else:
            self.feature_gnn = None
            print("GNN is disabled, using fixed graph")

        # Store the node features of the entire graph
        self.register_buffer('global_node_feats', torch.zeros(num_counties, hidden_dim))

        # Initialize static features (terrain roughness) as node attributes
        # Project static features to hidden_dim dimension
        with torch.no_grad():
            if static_feat_matrix is not None and static_feat_matrix.shape[0] == num_counties:
                # Create projection matrix - use appropriate linear projection instead of identity matrix
                device = self.global_node_feats.device
                # For 1D static features, we need a projection matrix of shape (hidden_dim, static_feat_dim)
                proj_matrix = nn.Parameter(torch.randn(hidden_dim, static_feat_matrix.shape[1], device=device),
                                           requires_grad=False)
                # Project static features
                static_feat_proj = F.linear(static_feat_matrix, proj_matrix)
                # Embed static features into global node features
                self.global_node_feats.add_(static_feat_proj)

        self.ema_alpha = nn.Parameter(torch.tensor(0.1))

        # Choose temporal encoder based on configuration or disable
        self.use_temporal_encoder = temporal_encoder is not None and temporal_encoder != 'none'
        if self.use_temporal_encoder:
            if temporal_encoder == 'simplified':
                print("Using Simplified Temporal Encoder")
                self.temporal_encoder = SimplifiedTemporalEncoder(
                    annual_feat_dim=annual_feat_dim,
                    monthly_feat_dim=monthly_feat_dim,
                    daily_feat_dim=daily_feat_dim,
                    hidden_dim=hidden_dim
                )
            elif temporal_encoder == 'lightweight':
                print("Using Lightweight Temporal Encoder")
                self.temporal_encoder = LightweightTemporalEncoder(
                    annual_feat_dim=annual_feat_dim,
                    monthly_feat_dim=monthly_feat_dim,
                    daily_feat_dim=daily_feat_dim,
                    hidden_dim=hidden_dim
                )
            elif temporal_encoder == 'multi_scale':
                print("Using Multi-Scale Temporal Attention Encoder")
                self.temporal_encoder = MultiScaleTemporalAttention(
                    annual_feat_dim=annual_feat_dim,
                    monthly_feat_dim=monthly_feat_dim,
                    daily_feat_dim=daily_feat_dim,
                    hidden_dim=hidden_dim
                )
            else:
                print("Using Default Temporal Encoder")
                self.temporal_encoder = CountyAwareTemporalEncoder(
                    annual_feat_dim=annual_feat_dim,
                    monthly_feat_dim=monthly_feat_dim,
                    daily_feat_dim=daily_feat_dim,
                    hidden_dim=hidden_dim,
                    num_counties=num_counties
                )
        else:
            self.temporal_encoder = None
            print("Temporal Encoder is disabled")
            # Add feature projection layer to project original feature dimensions to hidden_dim
            self.feat_projection = nn.Sequential(
                nn.Linear(annual_feat_dim + monthly_feat_dim + daily_feat_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            )

        # Predictor
        input_dim = hidden_dim if self.use_temporal_encoder else hidden_dim  # Use projected dimensions if temporal encoder is disabled
        gnn_dim = hidden_dim if (self.use_graph_learner or not fixed_graph) else 0
        self.predictor = SpatioTemporalPredictor(
            input_dim=input_dim,  # Temporal feature dimension or projected feature dimension
            gnn_dim=gnn_dim,  # Graph feature dimension
            hidden_dim=hidden_dim,  # Fusion feature dimension
            num_counties=num_counties
        )

    def forward(self, hist_annual, hist_monthly, current_daily, county_ids):
        # === Added Debugging Code Start ===
        # Get model device
        model_device = next(self.parameters()).device

        # Check input device
        inputs = {
            'hist_annual': hist_annual,
            'hist_monthly': hist_monthly,
            'current_daily': current_daily,
            'county_id': county_ids
        }

        for name, tensor in inputs.items():
            if isinstance(tensor, torch.Tensor) and tensor.device != model_device:
                print(f"⚠️ Device mismatch: {name} is on {tensor.device}, model is on {model_device}")
        # === Added Debugging Code End ===

        # Use county indices directly
        county_idxs = county_ids.squeeze().long()

        # Check if indices are within valid range
        if (county_idxs < 0).any() or (county_idxs >= len(self.county_id_to_idx)).any():
            invalid_indices = county_idxs[(county_idxs < 0) | (county_idxs >= len(self.county_id_to_idx))]
            print(f"Warning: The following county indices are out of range: {invalid_indices.tolist()}")
            # Clamp indices to valid range
            county_idxs = torch.clamp(county_idxs, 0, len(self.county_id_to_idx) - 1)

        # 1. Temporal feature encoding
        if self.use_temporal_encoder:
            time_feat = self.temporal_encoder(
                hist_annual,
                hist_monthly,
                current_daily,
                county_ids
            )  # [batch, hidden_dim]
        else:
            # If temporal encoder is disabled, concatenate raw features and project to hidden_dim
            batch_size = hist_annual.size(0)
            # Simplified handling: take the most recent year's annual features
            annual_feat = hist_annual[:, -1, :]  # [batch, annual_feat_dim]
            # Take the average of the most recent month's monthly features
            monthly_feat = hist_monthly[:, -1, :, :].mean(dim=1)  # [batch, monthly_feat_dim]
            # Take the average of the current day's daily features
            daily_feat = current_daily.mean(dim=1)  # [batch, daily_feat_dim]
            # Concatenate all features
            raw_feat = torch.cat([annual_feat, monthly_feat, daily_feat], dim=-1)  # [batch, all_feat_dim]
            # Project to hidden_dim
            time_feat = self.feat_projection(raw_feat)  # [batch, hidden_dim]

        # 2. EMA update of global node features (only when enabled)
        if self.ema_update:
            with torch.no_grad():
                current_feats = self.global_node_feats[county_idxs]
                # Ensure time_feat and current_feats have matching dimensions
                updated_feats = (self.ema_alpha * current_feats +
                                 (1 - self.ema_alpha) * time_feat.detach())
                self.global_node_feats[county_idxs] = updated_feats.detach()

        # Ensure all features are on the same device
        device = time_feat.device
        global_feats = self.global_node_feats.to(device)

        # 3. Graph processing
        if self.use_graph_learner or not self.fixed_graph:
            # Adaptive graph learning (using full graph)
            if self.use_graph_learner:
                adj = self.graph_learner(
                    global_feats  # Use dynamic features to calculate similarity
                )
            else:
                # Use fixed graph
                adj = self.geo_adj.to(device) if self.geo_adj is not None else torch.eye(global_feats.size(0),
                                                                                         device=device)

            # 4. Build PyG graph
            g = self.build_graph(adj, threshold=0.3)
            # Set graph device
            g.edge_index = g.edge_index.to(device)
            g.edge_attr = g.edge_attr.to(device)

            # 5. Full graph GNN processing - static features have been embedded into global node features during initialization
            edge_index = g.edge_index
            edge_weight = g.edge_attr
            gnn_out = self.feature_gnn(edge_index, edge_weight, global_feats)  # [num_counties, hidden_dim]

            # 7. Get graph features for the current batch
            batch_gnn_out = gnn_out[county_idxs]  # [batch, hidden_dim]
        else:
            # Disable graph processing, use zero vector as graph features
            batch_size = time_feat.size(0)
            batch_gnn_out = torch.zeros(batch_size, 0, device=device)  # Empty features

        # 7. Prediction
        # Create reverse mapping: index to original county ID
        idx_to_id = {idx: id for id, idx in self.county_id_to_idx.items()}
        original_county_ids = torch.tensor([idx_to_id.get(idx.item(), 0) for idx in county_idxs],
                                           device=time_feat.device)

        predictions = self.predictor(temporal_feat=time_feat,gnn_feat=batch_gnn_out,county_ids=county_idxs,
            id_to_idx={idx: idx for idx in range(len(self.county_id_to_idx))}  # Identity mapping from index to index
        )

        return predictions

    def build_graph(self, adj, threshold=0.3):
        """
        Convert adjacency matrix to PyTorch Geometric graph

        :param adj: Adjacency matrix [num_counties, num_counties]
        :param threshold: Edge weight threshold, edges below this value will be removed
        :return: PyG graph object
        """
        # Apply threshold filtering
        adj_thresholded = (adj > threshold).float() * adj

        # Create edge index and edge weights
        edge_index, edge_weights = dense_to_sparse(adj_thresholded)

        # Add self-loops
        edge_index, edge_weights = add_self_loops(edge_index, edge_weights, num_nodes=adj.shape[0])

        # Create PyG graph
        g = Data(edge_index=edge_index, edge_attr=edge_weights)

        return g
