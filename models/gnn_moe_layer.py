"""
GNN-MoE Layer: replaces a single linear projection (e.g., QKV) in a ViT block.

Eq. 2:  X_out = X_in W0 + Σ_i G(X_in)_{:,i} ⊙ (X_in H_i) + b_adapter

Where:
  - W0 (+ original bias b0): frozen pretrained weights (original QKV projection)
  - G(X)_i: routing weight for expert i from the GNN router (Eq. 8-9)
  - H_i: Kronecker (PHM) adapter update matrix of expert i (Eq. 3)
  - b_adapter: trainable bias, zero-initialized
  - ⊙: element-wise multiplication (broadcast over features)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .gnn_router import GNNRouter
from .kronecker_expert import KroneckerExpertSet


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

    Replaces: y = x @ W0 + b0
    With:     y = x @ W0 + b0 + Σ_i G(x)_i ⊙ (x @ H_i) + b_adapter

    Args:
        frozen_linear: the original nn.Linear from ViT (frozen, not modified)
        embed_dim: feature dimension D
        num_experts: number of experts Ne
        expert_ranks: rank list for the experts' low-rank factors (r_i)
        phm_dim: PHM dimension d_phm
        expert_dropout: dropout on the assembled update matrices H_i (Eq. 3)
        phm_rule_scope: "expert" (per-expert P_L/P_R) or "shared" (per layer)
        gnn_type: GCN, GAT, or SAGE
        gnn_hidden_dim: hidden dim for GNN router
        gnn_num_layers: number of GNN layers
        gnn_dropout: dropout rate in GNN
        gate_noise: gating noise scale; ε ~ N(0, (gate_noise/Ne)²) per Eq. 8
        temperature: softmax temperature τ
    """

    def __init__(
        self,
        frozen_linear: nn.Linear,
        embed_dim: int = 768,
        num_experts: int = 4,
        expert_ranks: list = None,
        phm_dim: int = 128,
        expert_dropout: float = 0.1,
        phm_rule_scope: str = "expert",
        gnn_type: str = "GCN",
        gnn_hidden_dim: int = 128,
        gnn_num_layers: int = 1,
        gnn_dropout: float = 0.1,
        gate_noise: float = 1.0,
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
            gate_noise=gate_noise,
            temperature=temperature,
        )

        # Expert set (Eq. 3): shared PHM rule matrices + per-expert low-rank
        # factors. Output dim matches frozen_linear output directly; for the
        # fused QKV this makes each expert produce D -> 3D deltas without any
        # extra full-rank trainable projection.
        self.experts = KroneckerExpertSet(
            embed_dim=embed_dim,
            out_features=self.out_features,
            num_experts=num_experts,
            expert_ranks=expert_ranks,
            phm_dim=phm_dim,
            expert_dropout=expert_dropout,
            phm_rule_scope=phm_rule_scope,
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
            routing_weights: [B, N_total, Ne] routing matrix G(X) for the
                auxiliary load-balancing loss (Eq. 11 uses P = G(X))
        """
        # 1. Frozen path: original projection
        frozen_out = self.frozen_linear(x)  # [B, N_total, out_features]

        # 2. Router: per-token routing weights G(X) (Eq. 8-9)
        routing_weights, _ = self.router(x, edge_index, has_cls_token)
        # routing_weights: [B, N_total, Ne]

        # 3. Expert outputs (Eq. 4), all experts on all tokens (dense MoE):
        # [B, N_total, Ne, out_features]
        expert_outputs = self.experts(x)

        # 4. Weighted combination: Σ_i G(X)_i ⊙ Expert_i(x)
        weights = routing_weights.unsqueeze(-1)          # [B, N_total, Ne, 1]
        delta = (weights * expert_outputs).sum(dim=2)    # [B, N_total, out_features]

        # 5. Combine: frozen + adapter + trainable adapter bias (Eq. 2)
        output = frozen_out + delta + self.adapter_bias

        return output, routing_weights
