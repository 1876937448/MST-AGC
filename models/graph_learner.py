import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveGraphLearner(nn.Module):
    def __init__(self, num_counties, hidden_dim, geo_adj, topk=10, similarity_threshold=0.3):
        """
        Adaptive Graph Learner Module - Adjusted Version

        :param num_counties: Number of counties
        :param hidden_dim: Hidden layer dimension
        :param geo_adj: Geographic adjacency matrix [num_counties, num_counties]
        :param topk: Maximum number of neighbors to retain for each node (Top-K value)
        :param similarity_threshold: Dynamic feature similarity threshold
        """
        super().__init__()
        self.num_counties = num_counties
        self.topk = topk  # Top-K value, controls the number of neighbors retained for each node
        self.similarity_threshold = similarity_threshold  # Similarity threshold

        # Ensure geo_adj is correctly registered as a buffer
        if geo_adj is not None:
            if not isinstance(geo_adj, torch.Tensor):
                geo_adj = torch.tensor(geo_adj, dtype=torch.float32)
            # Register as a buffer, but do not specify the device, so the model can handle device migration automatically
            self.register_buffer('geo_adj', geo_adj)
        else:
            self.geo_adj = None

        # Dynamic feature encoder - Only encode dynamic features
        self.dynamic_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)  # Output dimension is hidden_dim
        )

    def forward(self, global_node_feats):
        """
        Forward pass

        :param global_node_feats: Dynamic features [num_counties, hidden_dim]
        :return: Normalized adjacency matrix [num_counties, num_counties]
        """
        # 1. Encode only the dynamic features
        dynamic_emb = self.dynamic_encoder(global_node_feats)  # [num_counties, hidden_dim]

        # 2. Compute cosine similarity of dynamic features (using a single method)
        dynamic_sim = F.cosine_similarity(
            dynamic_emb.unsqueeze(1), dynamic_emb.unsqueeze(0), dim=-1
        )

        # Apply sigmoid activation to map similarity to the range [0, 1]
        total_sim = torch.sigmoid(dynamic_sim)

        # 3. Apply similarity threshold filtering
        total_sim = (total_sim > self.similarity_threshold).float() * total_sim

        # 4. Apply geographical constraints (enhanced version)
        if self.geo_adj is not None:
            # Ensure geo_adj is on the correct device
            if self.geo_adj.device != total_sim.device:
                geo_adj = self.geo_adj.to(total_sim.device)
            else:
                geo_adj = self.geo_adj

            # Create a geographical mask
            geo_mask = (geo_adj > 0).float()

            # Enhanced geographical constraint: Allow a small number of non-geographical connections
            constrained_sim = geo_mask * total_sim + (1 - geo_mask) * (0.1 * total_sim)
        else:
            constrained_sim = total_sim

        # 5. Top-K sparsification
        # Retain the most relevant k neighbors for each node
        topk_values, topk_indices = torch.topk(constrained_sim, self.topk, dim=1)

        # Create a sparse similarity matrix
        sparse_sim = torch.zeros_like(constrained_sim)
        sparse_sim.scatter_(1, topk_indices, topk_values)

        # 6. Ensure symmetry
        sparse_sim = (sparse_sim + sparse_sim.t()) / 2.0

        # 7. Symmetric normalization
        # Add self-loops
        adj = sparse_sim + torch.eye(self.num_counties, device=sparse_sim.device)

        # Compute degree matrix
        row_sum = adj.sum(1)
        d_inv_sqrt = torch.sqrt(row_sum)

        # Prevent division by zero error
        d_inv_sqrt = torch.clamp(d_inv_sqrt, min=1e-6)

        # Create diagonal matrix
        d_mat_inv_sqrt = torch.diag(1. / d_inv_sqrt)

        # Symmetric normalization
        norm_adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt

        return norm_adj
