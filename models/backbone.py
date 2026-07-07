"""
Frozen CLIP ViT-B/16 backbone.

Uses open_clip to load ViT-B/16 pretrained on LAION-2B.
The backbone is fully frozen; we only extract intermediate features
to inject GNN-MoE modules.
"""

import torch
import torch.nn as nn

try:
    import open_clip
except ImportError:
    raise ImportError(
        "open_clip is required. Install with: pip install open_clip_torch"
    )


class CLIPViTBackbone(nn.Module):
    """
    Wrapper around CLIP ViT-B/16 from open_clip.

    Exposes:
      - patch_embed: patch embedding layer
      - blocks: list of transformer encoder blocks
      - ln_post: final layer norm
      - cls_token, pos_embed: positional embeddings

    All parameters are frozen. GNN-MoE layers will be injected externally.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "laion2b_s34b_b88k",
    ):
        super().__init__()

        # Load CLIP model (visual encoder only)
        clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )

        # Extract visual transformer
        vit = clip_model.visual

        # Store components we need
        self.conv1 = vit.conv1              # patch embedding conv
        self.class_embedding = vit.class_embedding  # CLS token
        self.positional_embedding = vit.positional_embedding  # pos embed
        self.ln_pre = vit.ln_pre            # pre-transformer layer norm

        # Transformer blocks
        self.transformer = vit.transformer  # contains .resblocks
        self.ln_post = vit.ln_post          # post-transformer layer norm

        # PatchDropout (Identity unless the model config enables it)
        self.patch_dropout = getattr(vit, "patch_dropout", nn.Identity())

        # Token layout expected by the encoder blocks.
        # open_clip <= 2.24 builds nn.MultiheadAttention with the default
        # batch_first=False, so resblocks expect LND ([seq, batch, dim]) and
        # callers must permute. Newer open_clip (>= 2.26 / 3.x) constructs the
        # attention with batch_first=True and feeds NLD directly. Hard-coding
        # either layout silently computes attention over the WRONG axis on the
        # other version, so detect it from the installed model.
        attn0 = vit.transformer.resblocks[0].attn
        self._blocks_batch_first = bool(
            getattr(attn0, "batch_first",
                    getattr(vit.transformer, "batch_first", False))
        )

        # Freeze everything
        for param in self.parameters():
            param.requires_grad = False

        self.embed_dim = vit.conv1.out_channels  # 768 for ViT-B
        self.num_blocks = len(vit.transformer.resblocks)

        print(f"[Backbone] Loaded {model_name} ({pretrained})")
        print(f"  embed_dim={self.embed_dim}, blocks={self.num_blocks}, "
              f"block layout={'NLD (batch_first)' if self._blocks_batch_first else 'LND'}")
        print(f"  Total params: {sum(p.numel() for p in self.parameters()):,} (all frozen)")

    def patch_embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert images to patch embeddings + CLS token + positional embedding.

        Args:
            x: [B, 3, 224, 224] input images

        Returns:
            tokens: [B, 197, 768] = [B, 1+196, D] (CLS + 196 patches)
        """
        # Patch embedding via conv: [B, 3, 224, 224] → [B, D, 14, 14]
        x = self.conv1(x)
        # Reshape: [B, D, 14, 14] → [B, D, 196] → [B, 196, D]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

        # Prepend CLS token: [B, 1, D]
        cls_tokens = self.class_embedding.unsqueeze(0).unsqueeze(0).expand(
            x.shape[0], -1, -1
        )
        # Note: class_embedding might be [D], need to handle shape
        if cls_tokens.dim() == 2:
            cls_tokens = cls_tokens.unsqueeze(0).expand(x.shape[0], -1, -1)

        x = torch.cat([cls_tokens, x], dim=1)  # [B, 197, D]

        # Add positional embedding
        x = x + self.positional_embedding.unsqueeze(0)

        # PatchDropout (Identity for CLIP ViT-B/16) + pre-LayerNorm,
        # mirroring open_clip's VisionTransformer.forward
        x = self.patch_dropout(x)
        x = self.ln_pre(x)

        return x

    def get_block(self, idx: int):
        """Get a specific transformer block by index."""
        return self.transformer.resblocks[idx]

    def forward_block(self, x: torch.Tensor, block_idx: int) -> torch.Tensor:
        """
        Run a single transformer block.

        The permute is applied only when the installed open_clip version
        builds blocks in LND ([seq, batch, dim]) layout — see the
        `_blocks_batch_first` detection in __init__.

        Args:
            x: [B, N, D] input
            block_idx: which block to run

        Returns:
            output: [B, N, D]
        """
        block = self.transformer.resblocks[block_idx]
        if self._blocks_batch_first:
            return block(x)
        # Older open_clip expects [N, B, D]
        x = x.permute(1, 0, 2)
        x = block(x)
        x = x.permute(1, 0, 2)
        return x

    def forward_final(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply final layer norm.

        Args:
            x: [B, N, D]

        Returns:
            output: [B, N, D] (or just CLS: [B, D])
        """
        x = self.ln_post(x)
        return x