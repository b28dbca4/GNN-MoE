"""
Full GNN-MoE Model for Domain Generalization.

Architecture:
  1. Frozen CLIP ViT-B/16 backbone
  2. GNN-MoE modules injected at alternating encoder blocks (replacing QKV)
  3. Trainable classification head

Forward flow:
  - Image → patch embedding (frozen)
  - For each encoder block:
      - If block has GNN-MoE: use modified attention with GNN-MoE QKV
      - Else: use original frozen block
  - CLS token → classification head → logits
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from .backbone import CLIPViTBackbone
from .graph_builder import GraphBuilder
from .gnn_moe_layer import FrozenLinear, GNNMoELayer


class GNNMoEModel(nn.Module):
    """
    Complete GNN-MoE model for domain generalization.

    Only GNN-MoE layers and classification head are trainable.
    Everything else (ViT backbone) is frozen.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        mc = config.model

        # 1. Frozen backbone
        self.backbone = CLIPViTBackbone(
            model_name=mc.backbone,
            pretrained=mc.pretrained,
        )

        # 2. Graph builder (pre-computed, shared across all layers)
        self.graph_builder = GraphBuilder(
            graph_type=mc.graph_type,
            grid_size=mc.patch_grid_size,
            radius=mc.radius_threshold,
        )

        # 3. Inject GNN-MoE layers at specified blocks
        self.moe_layers = nn.ModuleDict()
        self._inject_moe_layers(mc)

        # 4. Classification head (trainable)
        self.classifier = nn.Sequential(
            nn.LayerNorm(mc.embed_dim),
            nn.Linear(mc.embed_dim, config.num_classes),
        )

        # Gradient checkpointing on the per-block ViT path (off by default).
        self.use_grad_checkpoint = False

        # Print parameter summary
        self._print_param_summary()

    def gradient_checkpointing_enable(self, enable: bool = True):
        """
        Toggle activation checkpointing for the encoder-block loop.

        Recomputes each block's forward during backward to cut activation memory
        (helps on 16GB T4). Frozen blocks still benefit because their activations
        feed the downstream trainable GNN-MoE layers.
        """
        self.use_grad_checkpoint = enable

    def _inject_moe_layers(self, mc):
        """
        Create GNN-MoE layers for the specified encoder blocks.

        The paper says: "GNN-MoE modules replace QKV projections
        in alternating frozen encoder blocks."
        """
        for block_idx in mc.moe_block_indices:
            block = self.backbone.get_block(block_idx)

            # Get the QKV projection from the attention layer
            # In CLIP ViT, this is typically block.attn.in_proj_weight / in_proj_bias
            # or block.attn.qkv depending on implementation
            attn = block.attn

            # Create a frozen linear that replicates the original QKV projection.
            # CLIP uses in_proj (combined QKV): D -> 3D. Store it as buffers so
            # duplicated QKV clones are not counted as model parameters.
            if hasattr(attn, 'in_proj_weight'):
                frozen_qkv = FrozenLinear(attn.in_proj_weight, attn.in_proj_bias)
            else:
                # Fallback: try qkv attribute
                frozen_qkv = attn.qkv
                for p in frozen_qkv.parameters():
                    p.requires_grad = False

            # Create GNN-MoE layer wrapping the frozen QKV
            moe_layer = GNNMoELayer(
                frozen_linear=frozen_qkv,
                embed_dim=mc.embed_dim,
                num_experts=mc.num_experts,
                expert_ranks=mc.expert_ranks,
                phm_dim=mc.phm_dim,
                expert_dropout=mc.expert_dropout,
                phm_rule_scope=mc.phm_rule_scope,
                gnn_type=mc.gnn_type,
                gnn_hidden_dim=mc.gnn_hidden_dim,
                gnn_num_layers=mc.gnn_num_layers,
                gnn_dropout=mc.gnn_dropout,
                gate_noise=mc.gate_noise,
                temperature=mc.temperature,
            )

            self.moe_layers[str(block_idx)] = moe_layer

    def _print_param_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        print(f"\n[GNN-MoE Model] Parameter Summary:")
        print(f"  Total:     {total:>12,}")
        print(f"  Trainable: {trainable:>12,} ({100*trainable/total:.2f}%)")
        print(f"  Frozen:    {frozen:>12,} ({100*frozen/total:.2f}%)")
        print(f"  MoE layers at blocks: {list(self.moe_layers.keys())}")

    def forward(self, images: torch.Tensor) -> dict:
        """
        Full forward pass.

        Args:
            images: [B, 3, 224, 224] input images

        Returns:
            dict with:
                - logits: [B, num_classes] classification logits
                - all_routing_weights: list of [B, N, Ne] routing matrices
                  G(X) per MoE layer, for the aux loss (Eq. 11: P = G(X))
        """
        device = images.device

        # 1. Patch embedding (frozen)
        x = self.backbone.patch_embed(images)  # [B, 197, 768]

        # 2. Get graph structure
        edge_index = self.graph_builder.get_edge_index(device)

        # 3. Forward through encoder blocks
        all_routing_weights = []
        do_ckpt = self.use_grad_checkpoint and self.training

        for block_idx in range(self.backbone.num_blocks):
            block_key = str(block_idx)

            if block_key in self.moe_layers:
                # This block has a GNN-MoE layer
                # We need to modify the attention computation
                if do_ckpt:
                    x, routing_weights = checkpoint.checkpoint(
                        self._forward_moe_block, x, block_idx, edge_index,
                        use_reentrant=False,
                    )
                else:
                    x, routing_weights = self._forward_moe_block(
                        x, block_idx, edge_index
                    )
                all_routing_weights.append(routing_weights)
            else:
                # Standard frozen block. Only checkpoint once x is on the grad
                # path (i.e., after the first trainable MoE block) — earlier
                # frozen blocks have no gradient to recompute.
                if do_ckpt and x.requires_grad:
                    x = checkpoint.checkpoint(
                        self.backbone.forward_block, x, block_idx,
                        use_reentrant=False,
                    )
                else:
                    x = self.backbone.forward_block(x, block_idx)

        # 4. Final layer norm
        x = self.backbone.forward_final(x)

        # 5. CLS token → classifier
        cls_token = x[:, 0]  # [B, D]
        logits = self.classifier(cls_token)  # [B, num_classes]

        return {
            "logits": logits,
            "all_routing_weights": all_routing_weights,
        }

    def _forward_moe_block(
        self,
        x: torch.Tensor,
        block_idx: int,
        edge_index: torch.Tensor,
    ) -> tuple:
        """
        Forward through a transformer block with GNN-MoE replacing QKV.

        This is the trickiest part: we need to intercept the attention
        computation and replace the QKV projection with our GNN-MoE layer.

        Args:
            x: [B, N, D] input to this block
            block_idx: which block
            edge_index: [2, E] patch graph edges

        Returns:
            output: [B, N, D]
            routing_weights: [B, N, Ne] routing matrix G(X)
        """
        block = self.backbone.get_block(block_idx)
        moe_layer = self.moe_layers[str(block_idx)]

        # --- Self-attention with GNN-MoE QKV ---
        # Pre-norm (from the block)
        x_normed = block.ln_1(x)

        # GNN-MoE replaces QKV projection
        qkv, routing_weights = moe_layer(
            x_normed, edge_index, has_cls_token=True
        )
        # qkv: [B, N, 3*D]

        # Now compute attention using the modified QKV
        B, N, _ = qkv.shape
        D = self.config.model.embed_dim
        num_heads = self.config.model.num_heads
        head_dim = D // num_heads

        # Split into Q, K, V: each [B, N, D]
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention: [B, num_heads, N, head_dim]
        q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, N, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, num_heads, head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)

        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)

        # Output projection (frozen, from original block)
        if hasattr(block.attn, 'out_proj'):
            out = block.attn.out_proj(out)

        # LayerScale (Identity for CLIP ViT-B, but kept for backbones that
        # define ls_1/ls_2 so the residual branch matches the frozen block).
        if hasattr(block, 'ls_1'):
            out = block.ls_1(out)

        # Residual connection
        x = x + out

        # --- FFN (frozen) ---
        mlp_out = block.mlp(block.ln_2(x))
        if hasattr(block, 'ls_2'):
            mlp_out = block.ls_2(mlp_out)
        x = x + mlp_out

        return x, routing_weights

    def get_trainable_params(self):
        """Return only trainable parameters (for optimizer)."""
        return [p for p in self.parameters() if p.requires_grad]

    def get_trainable_param_groups(self):
        """
        Return parameter groups for differential learning rates.

        Router + experts use `train.lr`; the classifier head uses
        `train.lr_classifier` when set (otherwise it falls back to `train.lr`,
        preserving the original single-LR behavior).
        """
        moe_params = []
        classifier_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'classifier' in name:
                classifier_params.append(param)
            else:
                moe_params.append(param)

        lr = self.config.train.lr
        lr_classifier = getattr(self.config.train, "lr_classifier", None)
        if lr_classifier is None:
            lr_classifier = lr

        return [
            {"params": moe_params, "lr": lr},
            {"params": classifier_params, "lr": lr_classifier},
        ]
