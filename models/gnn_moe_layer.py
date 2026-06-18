"""
GNN-MoE Layer: replaces a single linear projection (e.g., QKV) in a ViT block.

Output = X @ W0 + Σ_i G(X)_i ⊙ Expert_i(X) + b_adapter

Where:
  - W0: frozen pretrained weights (original QKV projection)
  - G(X)_i: routing weight for expert i from GNN router
  - Expert_i: Kronecker adapter expert with output dim matching W0
  - ⊙: element-wise multiplication (broadcast over features)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .gnn_router import GNNRouter
from .kronecker_expert import ExpertSet


class FrozenLinear(nn.Module):
    """
    Frozen linear projection stored as buffers.

    This keeps the original QKV weights available for the frozen pathway
    without registering duplicated frozen QKV clones as model parameters.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor = None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight.detach().clone())
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class GNNMoELayer(nn.Module):
    """
    A single GNN-MoE layer that wraps a frozen linear projection.

    Replaces: y = x @ W0
    With:     y = x @ W0 + Σ_i g_i * Expert_i(x) + b_adapter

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
        gnn_hidden_dim: int = 128,
        gnn_num_layers: int = 1,
        gnn_dropout: float = 0.1,
        noise_std: float = 1.0,
        temperature: float = 1.0,
    ):
        super().__init__()
        if expert_ranks is None:
            expert_ranks = [1, 2, 4, 8]

        self.embed_dim = embed_dim
        self.num_experts = num_experts
        self.out_features = frozen_linear.out_features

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

        # Expert set: output dim matches frozen_linear output directly.
        # For combined QKV this makes each expert produce D -> 3D deltas,
        # avoiding any extra full-rank trainable projection.
        self.experts = ExpertSet(
            embed_dim=embed_dim,
            out_features=self.out_features,
            num_experts=num_experts,
            expert_ranks=expert_ranks,
            phm_dim=phm_dim,
        )

        # Eq. 2 trainable adapter bias, initialized to preserve frozen CLIP.
        self.adapter_bias = nn.Parameter(torch.zeros(self.out_features))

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
        # For QKV replacement each expert returns [B, N_total, 3D].
        expert_outputs = self.experts.forward_all(x)

        # 4. Weighted combination: Σ_i g_i * Expert_i(x)
        # Stack expert outputs: [B, N_total, Ne, out_features]
        stacked = torch.stack(expert_outputs, dim=2)

        # Expand routing weights for broadcasting: [B, N_total, Ne, 1]
        weights = routing_weights.unsqueeze(-1)

        # Weighted sum: [B, N_total, out_features]
        delta = (weights * stacked).sum(dim=2)

        # 5. Combine: frozen + adapter + trainable adapter bias (Eq. 2)
        output = frozen_out + delta + self.adapter_bias

        return output, routing_logits
