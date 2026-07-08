"""
Default configuration for GNN-MoE.
All hyperparameters from arXiv:2511.04008.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    # Backbone
    backbone: str = "ViT-B-16"                # CLIP ViT-B/16
    pretrained: str = "laion2b_s34b_b88k"     # LAION-2B pretrained weights
    embed_dim: int = 768                       # ViT-B hidden dimension
    num_patches: int = 196                     # 14x14 patch grid
    patch_grid_size: int = 14                  # sqrt(num_patches)
    num_encoder_blocks: int = 12               # ViT-B has 12 blocks
    num_heads: int = 12                        # ViT-B attention heads
    image_size: int = 224                      # input resolution

    # GNN-MoE placement
    # "alternating" = place GNN-MoE at blocks 1,3,5,7,9,11 (0-indexed)
    moe_block_indices: List[int] = field(
        default_factory=lambda: [1, 3, 5, 7, 9, 11]
    )
    # Which projections to replace: "qkv" means replace the QKV linear
    moe_target: str = "qkv"

    # Experts (Eq. 3)
    num_experts: int = 4                       # Ne = 4
    expert_ranks: List[int] = field(
        default_factory=lambda: [1, 2, 4, 8]  # r_i: rank of each expert's low-rank factors
    )
    phm_dim: int = 128                         # dphm, PHM dimension
    expert_dropout: float = 0.1                # Dropout on H_i in Eq. 3
    # PHM rule matrices (P_L, P_R) instantiation:
    #   "expert" = one pair per expert  -> ~1.82M trainable, matches the
    #              paper's published budget (Table 1: 1.8M)
    #   "shared" = one pair per layer   -> ~1.23M, literal reading of the
    #              H_shared notation (no expert index)
    phm_rule_scope: str = "expert"

    # GNN Router
    gnn_type: str = "GCN"                      # GCN | GAT | SAGE
    gnn_hidden_dim: int = 128                  # OfficeHome ablation setup
    gnn_num_layers: int = 1                    # OfficeHome ablation setup
    gnn_dropout: float = 0.1                   # dropout in GNN

    # Graph construction
    graph_type: str = "full"                   # spatial | radius | full
    radius_threshold: float = 2.9              # r_th for radius ablations

    # Noisy gating (Eq. 8): ε_noise ~ N(0, (gate_noise / Ne)²)
    gate_noise: float = 1.0                    # gate_noise scale (std = gate_noise/Ne)
    temperature: float = 1.0                   # τ for softmax temperature


@dataclass
class TrainConfig:
    # Optimizer
    optimizer: str = "adamw"
    lr: float = 1e-4                           # base LR (router + experts)
    lr_classifier: Optional[float] = None      # None -> falls back to lr (no behavior change)
    weight_decay: float = 1e-5
    betas: tuple = (0.9, 0.999)
    fused_optimizer: bool = True               # use fused AdamW on CUDA (torch>=2)

    # Schedule
    epochs: int = 8
    batch_size: int = 32                        # GLOBAL batch size (paper: 32);
                                                # divided across GPUs under DDP
    num_workers: int = 4                        # per-GPU process workers
    persistent_workers: bool = True
    prefetch_factor: int = 2

    # Mixed precision / memory (T4 = Turing -> FP16)
    amp: bool = True                            # torch.amp autocast + GradScaler
    grad_checkpoint: bool = False              # gradient checkpointing on the ViT path
    grad_clip: float = 1.0

    # Distributed
    distributed: bool = True                    # auto-disabled when <2 GPUs or --no_distributed
    num_gpus: Optional[int] = None             # None -> torch.cuda.device_count()
    master_port: int = 29500

    # Loss
    lambda_aux: float = 0.01                   # auxiliary loss weight

    # Reproducibility
    seeds: List[int] = field(
        default_factory=lambda: [0, 1, 2]      # 3 random seeds
    )
    deterministic: bool = False                # True kills perf; only for debugging

    # Resume
    resume: Optional[str] = None               # path to checkpoint to resume from

    # Logging
    log_interval: int = 50
    eval_interval: int = 1                     # evaluate every N epochs
    save_checkpoints: bool = True
    output_dir: str = "./outputs"


@dataclass
class DataConfig:
    data_dir: str = "./data"
    dataset: str = "OfficeHome"                # PACS|VLCS|OfficeHome|TerraIncognita|DomainNet
    test_domain: int = 0                       # leave-one-domain-out index
    val_fraction: float = 0.2                  # fraction of train for validation
    augmentation: bool = True                  # standard data augmentation


# Dataset metadata
DATASET_INFO = {
    "PACS": {
        "num_classes": 7,
        "domains": ["photo", "art_painting", "cartoon", "sketch"],
        "num_domains": 4,
    },
    "VLCS": {
        "num_classes": 5,
        "domains": ["VOC2007", "LabelMe", "Caltech101", "SUN09"],
        "num_domains": 4,
    },
    "OfficeHome": {
        "num_classes": 65,
        "domains": ["Art", "Clipart", "Product", "Real_World"],
        "num_domains": 4,
    },
    "TerraIncognita": {
        "num_classes": 10,
        "domains": ["L100", "L38", "L43", "L46"],
        "num_domains": 4,
    },
    "DomainNet": {
        "num_classes": 345,
        "domains": ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"],
        "num_domains": 6,
    },
    # Extra benchmarks (local data/ layout: <domain>/<class>/*.jpg)
    "CUB-DG": {
        "num_classes": 200,
        "domains": ["Art", "Cartoon", "Paint", "Photo"],
        "num_domains": 4,
    },
    "Digits_DG": {
        "num_classes": 10,
        "domains": ["mnist", "mnist_m", "svhn", "syn"],
        "num_domains": 4,
    },
}


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self):
        info = DATASET_INFO[self.data.dataset]
        self.num_classes = info["num_classes"]
        self.num_domains = info["num_domains"]
        self.domain_names = info["domains"]
