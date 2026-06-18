"""
GNN Router for GNN-MoE.

The router operates on inter-patch graphs to produce routing weights
G(X) ∈ R^(B×N×Ne) that assign each patch to experts.

Key design from paper:
  - CLS token routing is derived from average patch routing weights
  - Patch tokens are routed via GNN on the patch graph
  - Noisy gating: Scores + ε_noise, then softmax with temperature τ
  - Final routing: G(X) = CONCAT(W_cls, W_patches)

Supports three GNN architectures: GCN, GAT, GraphSAGE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# PyTorch Geometric imports
from torch_geometric.nn import GCNConv, GATConv, SAGEConv


class GNNRouterBackbone(nn.Module):
    """
    GNN backbone that processes patch features on the inter-patch graph.

    Input: patch features [B*N, D] + edge_index [2, E]
    Output: routing logits [B*N, Ne]
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 128,
        num_experts: int = 4,
        gnn_type: str = "GCN",
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gnn_type = gnn_type
        self.num_layers = num_layers
        self.dropout = dropout

        # Build GNN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            in_channels = in_dim if i == 0 else hidden_dim
            out_channels = hidden_dim

            if gnn_type == "GCN":
                self.convs.append(GCNConv(in_channels, out_channels))
            elif gnn_type == "GAT":
                # GAT with 4 heads, concatenated
                heads = 4
                self.convs.append(GATConv(
                    in_channels,
                    out_channels // heads,
                    heads=heads,
                    dropout=dropout,
                    concat=True,
                ))
            elif gnn_type == "SAGE":
                self.convs.append(SAGEConv(in_channels, out_channels))
            else:
                raise ValueError(f"Unknown gnn_type: {gnn_type}")

            # Paper applies LayerNorm between GNN layers if L > 1.
            if i < num_layers - 1:
                self.norms.append(nn.LayerNorm(out_channels))

        # Final projection to Ne routing scores
        self.score_proj = nn.Linear(hidden_dim, num_experts)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [total_nodes, D] node features (B*N patches flattened)
            edge_index: [2, E] graph edges

        Returns:
            scores: [total_nodes, Ne] routing scores (before softmax)
        """
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            if i < self.num_layers - 1:
                x = self.norms[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        scores = self.score_proj(x)
        return scores


class GNNRouter(nn.Module):
    """
    Full GNN router with paper-faithful CLS routing and noisy gating.

    From the paper:
      - Patch tokens: W_patches = Softmax((GNN_scores + ε_noise) / τ)
      - CLS token: W_cls = mean(W_patches)
      - G(X) = CONCAT(W_cls, W_patches)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 128,
        num_experts: int = 4,
        gnn_type: str = "GCN",
        num_layers: int = 1,
        dropout: float = 0.1,
        noise_std: float = 1.0,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.noise_std = noise_std
        self.temperature = temperature

        # Cache for batched edge_index keyed by (B, N, device, edge_id).
        # The patch graph is identical for every sample, so we only need to
        # replicate-and-offset it once per (batch_size, device).
        self._edge_cache = {}

        # Patch token router (GNN-based)
        self.gnn_router = GNNRouterBackbone(
            in_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            gnn_type=gnn_type,
            num_layers=num_layers,
            dropout=dropout,
        )

    def _get_batched_edge_index(
        self, edge_index: torch.Tensor, B: int, N: int
    ) -> torch.Tensor:
        """
        Replicate the single-graph `edge_index` [2, E] into a block-diagonal
        batched edge_index [2, B*E] where sample b is offset by b*N nodes.

        Cached per (B, N, device): the patch graph is fixed for the model's
        lifetime, so the replicated index is constant for a given batch size.
        """
        key = (B, N, str(edge_index.device))
        cached = self._edge_cache.get(key)
        if cached is not None:
            return cached

        E = edge_index.shape[1]
        # offsets: [B*E] = [0,..,0, N,..,N, 2N,..]  (each graph's node offset)
        offsets = (torch.arange(B, device=edge_index.device) * N).repeat_interleave(E)
        # tile edges B times along the edge axis, then add per-edge node offset
        batched = edge_index.repeat(1, B) + offsets.unsqueeze(0)
        self._edge_cache[key] = batched
        return batched

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        has_cls_token: bool = True,
    ) -> tuple:
        """
        Compute routing weights for all tokens.

        Args:
            x: [B, N_total, D] input features (may include CLS token)
            edge_index: [2, E] edges for patch graph (not including CLS)
            has_cls_token: whether x[:, 0] is a CLS token

        Returns:
            routing_weights: [B, N_total, Ne] softmax routing weights
            routing_logits: [B, N_total, Ne] raw logits (for aux loss)
        """
        B = x.shape[0]

        if has_cls_token:
            x_patches = x[:, 1:, :]     # [B, N, D]
        else:
            x_patches = x              # [B, N, D]

        N = x_patches.shape[1]

        # --- Route patch tokens via GNN ---
        # Flatten batch for PyG: [B*N, D]
        x_flat = x_patches.reshape(B * N, -1)

        # Expand edge_index for batched graphs: each sample gets its own copy of
        # the graph, offset by N. Vectorized + cached (identical to the previous
        # per-sample Python loop, but built once per (B, N, device)).
        batched_edge_index = self._get_batched_edge_index(edge_index, B, N)

        # GNN forward
        patch_logits_flat = self.gnn_router(x_flat, batched_edge_index)  # [B*N, Ne]
        patch_logits = patch_logits_flat.view(B, N, self.num_experts)

        # Noisy gating (only during training)
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(patch_logits) * self.noise_std
            patch_logits_noisy = patch_logits + noise
        else:
            patch_logits_noisy = patch_logits

        # Softmax with temperature
        patch_weights = F.softmax(patch_logits_noisy / self.temperature, dim=-1)

        # --- Concatenate CLS + patches ---
        if has_cls_token:
            # Paper Eq. 9: class-token weights are derived from patch weights.
            cls_weights = patch_weights.mean(dim=1, keepdim=True)
            cls_logits = patch_logits.mean(dim=1, keepdim=True)
            routing_weights = torch.cat([cls_weights, patch_weights], dim=1)
            routing_logits = torch.cat([cls_logits, patch_logits], dim=1)
        else:
            routing_weights = patch_weights
            routing_logits = patch_logits

        return routing_weights, routing_logits
