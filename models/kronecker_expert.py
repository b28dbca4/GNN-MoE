"""
Kronecker-factorized adapter expert using PHM (Parameterized Hypercomplex Multiplication).

Each expert produces a weight matrix ΔW via Kronecker products of smaller learned matrices.
This is parameter-efficient: instead of learning a full D×D matrix,
we learn PHM factors of size (dphm × rank) and (D/dphm × D/dphm).

Reference: PHM layers from "Parameterization of Hypercomplex Multiplications" (Le et al., 2021)
Applied in GNN-MoE with different ranks per expert for diversity.

Expert_i(X) = X @ H_i
where H_i = sum_k (A_i^k ⊗ S_i^k)  (Kronecker product, summed over PHM components)
"""

import torch
import torch.nn as nn
import math


class KroneckerExpert(nn.Module):
    """
    A single Kronecker-factorized adapter expert.

    The weight matrix H ∈ R^(D×D) is parameterized as:
        H = Σ_{k=1}^{r} (A_k ⊗ S_k)

    where:
        A_k ∈ R^(n×n) is a "mixing" matrix (n = D / dphm)
        S_k ∈ R^(dphm × dphm) is a "shared" factor
        r = rank of this expert

    Total params per expert = r * (n^2 + dphm^2)
    Much less than D^2 for a full linear layer.

    Args:
        in_features: input dimension D (e.g., 768 for ViT-B)
        out_features: output dimension D (same as in_features for adapter)
        rank: number of Kronecker summation terms (higher = more capacity)
        phm_dim: the "block size" for PHM factorization (e.g., 128)
    """

    def __init__(
        self,
        in_features: int = 768,
        out_features: int = 768,
        rank: int = 1,
        phm_dim: int = 128,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.phm_dim = phm_dim

        # n = number of blocks along each dimension
        assert in_features % phm_dim == 0, \
            f"in_features ({in_features}) must be divisible by phm_dim ({phm_dim})"
        assert out_features % phm_dim == 0, \
            f"out_features ({out_features}) must be divisible by phm_dim ({phm_dim})"

        self.n_in = in_features // phm_dim    # e.g., 768/128 = 6
        self.n_out = out_features // phm_dim  # e.g., 768/128 = 6

        # Learnable Kronecker factors
        # A_k: block selection/mixing matrix
        # S_k: shared transformation within each block
        self.A = nn.ParameterList([
            nn.Parameter(torch.empty(self.n_out, self.n_in))
            for _ in range(rank)
        ])
        self.S = nn.ParameterList([
            nn.Parameter(torch.empty(phm_dim, phm_dim))
            for _ in range(rank)
        ])

        self._init_parameters()

    def _init_parameters(self):
        """Initialize with small values for stable training start."""
        for k in range(self.rank):
            # Kaiming-like init scaled down for adapter
            nn.init.kaiming_uniform_(self.A[k], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.S[k], a=math.sqrt(5))
            # Scale down so initial ΔW is small
            self.A[k].data *= 0.01
            self.S[k].data *= 0.01

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply Kronecker adapter: output = x @ H
        where H = Σ_k (A_k ⊗ S_k)

        Args:
            x: [B, N, D] input features (batch, num_patches, embed_dim)

        Returns:
            output: [B, N, D] adapted features
        """
        B, N, D = x.shape

        # Reshape x into blocks: [B, N, n_in, phm_dim]
        x_blocks = x.view(B, N, self.n_in, self.phm_dim)

        output = torch.zeros(B, N, self.n_out, self.phm_dim,
                             device=x.device, dtype=x.dtype)

        for k in range(self.rank):
            # Step 1: Apply S_k to each block: [B, N, n_in, phm_dim] @ [phm_dim, phm_dim]
            # → [B, N, n_in, phm_dim]
            xs = torch.matmul(x_blocks, self.S[k])

            # Step 2: Apply A_k to mix blocks: [n_out, n_in] @ [B, N, n_in, phm_dim]
            # Transpose for matmul: [B, N, phm_dim, n_in] @ [n_in, n_out] → [B, N, phm_dim, n_out]
            # Then transpose back
            xs_t = xs.permute(0, 1, 3, 2)  # [B, N, phm_dim, n_in]
            out_t = torch.matmul(xs_t, self.A[k].t())  # [B, N, phm_dim, n_out]
            output += out_t.permute(0, 1, 3, 2)  # [B, N, n_out, phm_dim]

        # Reshape back to [B, N, D]
        output = output.reshape(B, N, self.out_features)
        return output

    @property
    def num_parameters(self) -> int:
        """Count trainable parameters in this expert."""
        return sum(p.numel() for p in self.parameters())


class ExpertSet(nn.Module):
    """
    Collection of Ne Kronecker experts with different ranks.

    Args:
        embed_dim: feature dimension D
        num_experts: Ne (default 4)
        expert_ranks: list of ranks, one per expert (default [1,2,4,8])
        phm_dim: PHM block dimension (default 128)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_experts: int = 4,
        expert_ranks: list = None,
        phm_dim: int = 128,
    ):
        super().__init__()
        if expert_ranks is None:
            expert_ranks = [1, 2, 4, 8]
        assert len(expert_ranks) == num_experts, \
            f"Need {num_experts} ranks, got {len(expert_ranks)}"

        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            KroneckerExpert(
                in_features=embed_dim,
                out_features=embed_dim,
                rank=r,
                phm_dim=phm_dim,
            )
            for r in expert_ranks
        ])

    def forward(self, x: torch.Tensor, expert_idx: int) -> torch.Tensor:
        """Run a single expert on input x."""
        return self.experts[expert_idx](x)

    def forward_all(self, x: torch.Tensor) -> list:
        """Run all experts on the same input, return list of outputs."""
        return [expert(x) for expert in self.experts]

    @property
    def total_parameters(self) -> int:
        return sum(e.num_parameters for e in self.experts)