"""
GNN-MoE Layer: replaces a single linear projection (e.g., QKV) in a ViT block.

Output = X @ W0 + Σ_i G(X)_i ⊙ Expert_i(X)

Where:
  - W0: frozen pretrained weights (original QKV projection)
  - G(X)_i: routing weight for expert i from GNN router
  - Expert_i: Kronecker adapter expert
  - ⊙: element-wise multiplication (broadcast over features)
"""

import torch
import torch.nn as nn
from .gnn_router import GNNRouter
from .kronecker_expert import ExpertSet


class GNNMoELayer(nn.Module):
    """
    A single GNN-MoE layer that wraps a frozen linear projection.

    Replaces: y = x @ W0
    With:     y = x @ W0 + Σ_i g_i * Expert_i(x)

    Args:
        frozen_linear: the original nn.Linear from ViT (frozen, not modified)
        embed_dim: feature dimension D
        num_experts: number of experts Ne
        expert_ranks: rank list for Kronecker experts
        phm_dim: PHM factorization dimension
        gnn_type: GCN, GAT, or SAGE
        gnn_hidden_dim: hidden dim for GNN router
        gnn_num_layers: number of GNN layers
        gnn_dropout: dropout rate in GNN
        noise_std: noise for gating exploration
        temperature: softmax temperature
    """

    def __init__(
        self,
        frozen_linear: nn.Linear,
        embed_dim: int = 768,
        num_experts: int = 4,
        expert_ranks: list = None,
        phm_dim: int = 128,
        gnn_type: str = "GCN",
        gnn_hidden_dim: int = 256,
        gnn_num_layers: int = 2,
        gnn_dropout: float = 0.1,
        noise_std: float = 1.0,
        temperature: float = 1.0,
    ):
        super().__init__()
        if expert_ranks is None:
            expert_ranks = [1, 2, 4, 8]

        self.embed_dim = embed_dim
        self.num_experts = num_experts

        # Store reference to frozen linear (do NOT add to parameters)
        self.frozen_linear = frozen_linear
        for param in self.frozen_linear.parameters():
            param.requires_grad = False

        # Trainable components
        self.router = GNNRouter(
            embed_dim=embed_dim,
            hidden_dim=gnn_hidden_dim,
            num_experts=num_experts,
            gnn_type=gnn_type,
            num_layers=gnn_num_layers,
            dropout=gnn_dropout,
            noise_std=noise_std,
            temperature=temperature,
        )

        # Expert set: output dim matches frozen_linear output
        out_features = frozen_linear.out_features
        self.experts = ExpertSet(
            embed_dim=embed_dim,
            num_experts=num_experts,
            expert_ranks=expert_ranks,
            phm_dim=phm_dim,
        )

        # If frozen_linear projects to a different dim (e.g., QKV = 3*D),
        # experts also need to match. Handle via projection.
        self.needs_projection = (out_features != embed_dim)
        if self.needs_projection:
            self.expert_proj = nn.Linear(embed_dim, out_features, bias=False)
            nn.init.zeros_(self.expert_proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        has_cls_token: bool = True,
    ) -> tuple:
        """
        Args:
            x: [B, N_total, D] input features
            edge_index: [2, E] patch graph edges
            has_cls_token: whether position 0 is CLS

        Returns:
            output: [B, N_total, out_features]
            routing_logits: [B, N_total, Ne] for auxiliary loss
        """
        # 1. Frozen path: original projection
        frozen_out = self.frozen_linear(x)  # [B, N_total, out_features]

        # 2. Router: get per-patch routing weights
        routing_weights, routing_logits = self.router(
            x, edge_index, has_cls_token
        )
        # routing_weights: [B, N_total, Ne]

        # 3. Expert outputs: run all experts on input
        expert_outputs = self.experts.forward_all(x)  # list of [B, N_total, D]

        # 4. Weighted combination: Σ_i g_i * Expert_i(x)
        # Stack expert outputs: [B, N_total, Ne, D]
        stacked = torch.stack(expert_outputs, dim=2)

        # Expand routing weights for broadcasting: [B, N_total, Ne, 1]
        weights = routing_weights.unsqueeze(-1)

        # Weighted sum: [B, N_total, D]
        delta = (weights * stacked).sum(dim=2)

        # 5. Project if needed (e.g., D → 3*D for QKV)
        if self.needs_projection:
            delta = self.expert_proj(delta)

        # 6. Combine: frozen + adapter
        output = frozen_out + delta

        return output, routing_logits