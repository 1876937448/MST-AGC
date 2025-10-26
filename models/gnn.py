import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, add_self_loops


class FeatureAwareGNN(nn.Module):
    def __init__(self, hidden_dim, num_layers,
                 dropout_prob=0.3, num_heads=4, use_residual=True,
                 gnn_type='gcn', input_dim=None):
        """
        :param hidden_dim: Hidden layer dimension
        :param num_layers: Number of GNN layers
        :param dropout_prob: Dropout probability
        :param num_heads: Number of heads in GAT
        :param use_residual: Whether to use residual connections
        :param gnn_type: Type of GNN, options are 'gcn' or 'gat'
        :param input_dim: Input feature dimension, if None uses hidden_dim
        """
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_prob)
        self.use_gat = gnn_type.lower() == 'gat'
        self.num_heads = num_heads
        self.use_residual = use_residual
        self.hidden_dim = hidden_dim
        self.gnn_type = gnn_type.lower()
        # If no input dimension is specified, use hidden_dim as input
        self.input_dim = input_dim if input_dim is not None else hidden_dim

        # Input projection layer (to handle different input feature dimensions)
        if self.input_dim != hidden_dim:
            self.input_proj = nn.Linear(self.input_dim, hidden_dim)
        else:
            self.input_proj = nn.Identity()

        # Input layer
        if self.use_gat:
            self.layers.append(GATConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // self.num_heads,
                heads=self.num_heads,
                concat=True
            ))
        else:
            self.layers.append(GCNConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim
            ))

        # Intermediate layers
        for _ in range(1, num_layers - 1):
            if self.use_gat:
                self.layers.append(GATConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // self.num_heads,
                    heads=self.num_heads,
                    concat=True
                ))
            else:
                self.layers.append(GCNConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim
                ))

        # Output layer
        if self.use_gat:
            self.layers.append(GATConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // self.num_heads,
                heads=self.num_heads,
                concat=True
            ))
        else:
            self.layers.append(GCNConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim
            ))

        # Improved gated residual connection
        self.res_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GLU(dim=-1)  # Gated Linear Unit
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # Output projection layer
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

        # ReLU activation function
        self.relu = nn.ReLU()

    def forward(self, edge_index, edge_weight, node_feat):
        """
        :param edge_index: Edge index [2, num_edges]
        :param edge_weight: Edge weights [num_edges]
        :param node_feat: Node features [num_nodes, input_dim] (including static features)
        :return: Updated node features [num_nodes, hidden_dim]
        """
        # Record the original device
        original_device = node_feat.device
        # Apply the input projection layer
        node_feat = self.input_proj(node_feat)

        residual = node_feat

        for i, layer in enumerate(self.layers):
            # Apply graph convolution layer
            if self.use_gat:
                node_feat = layer(node_feat, edge_index)
            else:
                node_feat = layer(node_feat, edge_index, edge_weight)

            # Apply ReLU activation (except for the last layer)
            if i < len(self.layers) - 1:
                node_feat = self.relu(node_feat)

            # Apply dropout
            node_feat = self.dropout(node_feat)
            # Apply dropout again after the activation function
            if i < len(self.layers) - 1:
                node_feat = self.dropout(node_feat)

            # Apply gated residual connection (except for the last layer)
            if self.use_residual and i < len(self.layers) - 1:
                # Ensure the residual matches the shape of the current features
                if residual.shape != node_feat.shape:
                    if residual.shape[0] != node_feat.shape[0]:
                        # Handle case where node count does not match
                        residual = residual[:node_feat.shape[0]]
                    if residual.shape[1] != node_feat.shape[1]:
                        # Handle case where feature dimensions do not match
                        residual = F.pad(residual, (0, node_feat.shape[1] - residual.shape[1]))

                combined = torch.cat([node_feat, residual], dim=-1)
                gate = self.res_gate(combined)
                node_feat = gate * node_feat + (1 - gate) * residual
                residual = node_feat  # Update residual

        # Final layer normalization
        node_feat = self.layer_norm(node_feat)

        # Output projection
        node_feat = self.output_proj(node_feat)

        return node_feat


def convert_adj_to_edge_index(adj_matrix, threshold=0.0):
    """
    Convert adjacency matrix to PyTorch Geometric's edge index and edge weight.

    :param adj_matrix: Adjacency matrix [num_nodes, num_nodes]
    :param threshold: Edge weight threshold, edges below this value will be removed
    :return: edge_index [2, num_edges], edge_weight [num_edges]
    """
    # Apply threshold filtering
    adj_thresholded = (adj_matrix > threshold).float() * adj_matrix

    # Find the indices of non-zero elements
    source, target = torch.nonzero(adj_thresholded, as_tuple=True)
    edge_index = torch.stack([source, target], dim=0)

    # Get the edge weights
    edge_weight = adj_thresholded[source, target]

    # Add self loops
    edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes=adj_matrix.shape[0])

    return edge_index, edge_weight
