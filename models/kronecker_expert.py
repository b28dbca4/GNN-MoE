"""
Kronecker adapter experts via PHM (Parameterized Hypercomplex Multiplication),
implementing Eq. 3 of the paper (arXiv:2511.04008):

    H_i = Dropout( Σ_{k=1}^{d_phm} (H_shared)_k ⊗ (H_expert_factors,i)_k )

with:
  - (H_shared)_k ∈ R^{d_phm×d_phm}: the k-th slice of a shared tensor built
    from PHM "rule" matrices P_L, P_R ∈ R^{d_phm×d_phm×1}:
        (H_shared)_k = P_L[k] · P_R[k]^T   (rank-1 per slice)
    P_L / P_R are shared across all Ne experts of a GNN-MoE layer; experts
    differ only through their low-rank factors below.
  - (H_expert_factors,i)_k ∈ R^{(D_in/d_phm)×(D_out/d_phm)}: the k-th slice of
    the expert-specific low-rank factors L_i R_i, where r_i is the expert rank:
        L_i ∈ R^{d_phm × (D_in/d_phm) × r_i},  R_i ∈ R^{d_phm × r_i × (D_out/d_phm)}
  - The summation runs over the d_phm PHM slices k (NOT over r_i; r_i is the
    rank of the low-rank decomposition, per the paper).

Expert output (Eq. 4):  Expert_i(X) = X · H_i.

Initialization: R_i is zero-initialized so H_i = 0 at the start of training —
together with the zero-initialized adapter bias this makes the GNN-MoE module
an exact identity on top of the frozen CLIP projection at initialization.
"""

import torch
import torch.nn as nn
import math


class KroneckerExpertSet(nn.Module):
    """
    The full set of Ne Kronecker (PHM) adapter experts of one GNN-MoE layer.

    Implemented as a single module because the PHM rule matrices P_L / P_R
    ("H_shared" in Eq. 3) are shared across the experts; only the low-rank
    factors (L_i, R_i) are per-expert.

    Parameter count per layer:
        shared rules:   2 · d_phm²
        expert factors: Σ_i r_i · d_phm · (D_in/d_phm + D_out/d_phm)

    Args:
        embed_dim: input dimension D_in (768 for ViT-B)
        out_features: output dimension D_out (3·768 for a fused QKV projection).
            Defaults to embed_dim.
        num_experts: Ne (default 4)
        expert_ranks: low-rank factor rank r_i per expert (default [1, 2, 4, 8])
        phm_dim: PHM dimension d_phm (default 128)
        expert_dropout: dropout rate applied to H_i (the Dropout in Eq. 3)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        out_features: int = None,
        num_experts: int = 4,
        expert_ranks: list = None,
        phm_dim: int = 128,
        expert_dropout: float = 0.1,
    ):
        super().__init__()
        if expert_ranks is None:
            expert_ranks = [1, 2, 4, 8]
        assert len(expert_ranks) == num_experts, \
            f"Need {num_experts} ranks, got {len(expert_ranks)}"
        if out_features is None:
            out_features = embed_dim
        assert embed_dim % phm_dim == 0, \
            f"embed_dim ({embed_dim}) must be divisible by phm_dim ({phm_dim})"
        assert out_features % phm_dim == 0, \
            f"out_features ({out_features}) must be divisible by phm_dim ({phm_dim})"

        self.in_features = embed_dim
        self.out_features = out_features
        self.num_experts = num_experts
        self.expert_ranks = list(expert_ranks)
        self.phm_dim = phm_dim
        self.n_in = embed_dim // phm_dim      # D_in / d_phm  (768/128 = 6)
        self.n_out = out_features // phm_dim  # D_out / d_phm (2304/128 = 18)

        # Shared PHM rule matrices (paper: P_L, P_R ∈ R^{d_phm×d_phm×1};
        # the trailing singleton dim is squeezed). Row k holds the rank-1
        # factors of the k-th shared slice (H_shared)_k = outer(P_L[k], P_R[k]).
        self.phm_rule_left = nn.Parameter(torch.empty(phm_dim, phm_dim))
        self.phm_rule_right = nn.Parameter(torch.empty(phm_dim, phm_dim))

        # Per-expert low-rank factors: (H_expert_factors,i)_k = L_i[k] @ R_i[k]
        self.expert_L = nn.ParameterList([
            nn.Parameter(torch.empty(phm_dim, self.n_in, r))
            for r in expert_ranks
        ])
        self.expert_R = nn.ParameterList([
            nn.Parameter(torch.empty(phm_dim, r, self.n_out))
            for r in expert_ranks
        ])

        # Dropout of Eq. 3 (applied to the assembled update matrices H_i)
        self.dropout = nn.Dropout(expert_dropout)

        self._init_parameters()

    def _init_parameters(self):
        """LoRA-style init: R_i = 0 so every H_i is exactly 0 at start."""
        nn.init.kaiming_uniform_(self.phm_rule_left, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.phm_rule_right, a=math.sqrt(5))
        for k in range(self.num_experts):
            nn.init.kaiming_uniform_(self.expert_L[k], a=math.sqrt(5))
            nn.init.zeros_(self.expert_R[k])

    def build_update_matrices(self) -> torch.Tensor:
        """
        Assemble all expert update matrices H_i per Eq. 3.

        Returns:
            H: [Ne, D_in, D_out] with
               H[i] = Dropout(Σ_k (H_shared)_k ⊗ (L_i[k] @ R_i[k]))
        """
        # Expert factor slices E[i, k] = L_i[k] @ R_i[k]  -> [Ne, d_phm, n_in, n_out]
        expert_factors = torch.stack(
            [torch.bmm(L, R) for L, R in zip(self.expert_L, self.expert_R)],
            dim=0,
        )

        # Shared slices S[k, a, b] = P_L[k, a] · P_R[k, b]  -> [d_phm, d_phm, d_phm]
        shared = self.phm_rule_left.unsqueeze(2) * self.phm_rule_right.unsqueeze(1)

        # Kronecker product with the shared slice as the LEFT operand (Eq. 3):
        #   (S_k ⊗ E_k)[(a·n_in + i), (b·n_out + j)] = S_k[a, b] · E_k[i, j]
        # summed over the d_phm slices k.
        H = torch.einsum("kab,ekij->eaibj", shared, expert_factors)
        H = H.reshape(self.num_experts, self.in_features, self.out_features)
        return self.dropout(H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run all experts on the same input (Eq. 4, dense MoE).

        Args:
            x: [B, N, D_in] input features

        Returns:
            outputs: [B, N, Ne, D_out] per-expert outputs X · H_i
        """
        B, N, D = x.shape
        H = self.build_update_matrices()  # [Ne, D_in, D_out]

        # Single GEMM: [B·N, D_in] @ [D_in, Ne·D_out]
        out = x.reshape(B * N, D) @ H.permute(1, 0, 2).reshape(D, -1)
        return out.view(B, N, self.num_experts, self.out_features)

    @property
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# Backwards-compatible alias (the expert set is now a single module because
# the PHM rule matrices are shared across experts).
ExpertSet = KroneckerExpertSet
