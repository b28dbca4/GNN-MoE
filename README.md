# GNN-MoE: From-Scratch Implementation

Re-implementation of "GNN-MoE: Context-Aware Patch Routing using GNNs for Parameter-Efficient Domain Generalization" (arXiv:2511.04008)

## Architecture Overview

- **Backbone**: CLIP ViT-B/16 (LAION-2B pretrained), fully frozen
- **GNN-MoE modules**: Replace QKV projections in alternating encoder blocks
- **Experts**: 4 Kronecker (PHM) adapters with ranks r=[1,2,4,8], dphm=128
- **Router**: GNN (GCN/GAT/SAGE) on inter-patch graph with noisy gating
- **Only trainable**: GNN routers + Kronecker experts + classification head

## Setup

```bash
pip install -r requirements.txt
```

On **Kaggle (2× T4)** run the one-shot setup instead — it checks the GPUs,
installs `torch_geometric` against the preinstalled torch/CUDA, and extracts PACS:

```bash
bash setup_kaggle.sh
```

## Quick Start

```bash
# Download datasets (or use setup_kaggle.sh for PACS)
python scripts/download_data.py --data_dir ./data

# --- Dual T4 (Kaggle) ---
# A) Automatic: one process per GPU (no torchrun needed)
python train.py --dataset PACS --test_domain 0 --gnn_type GCN

# B) Via torchrun
torchrun --nproc_per_node=2 train.py --dataset PACS --test_domain 0 --gnn_type GCN

# --- Single GPU / CPU fallback ---
python train.py --dataset OfficeHome --test_domain 0 --gnn_type GCN --no_distributed

# Memory-tight (16GB T4): mixed precision is ON by default; add checkpointing
# NOTE: --batch_size is the GLOBAL batch (paper: 32), split across GPUs under DDP
python train.py --dataset DomainNet --test_domain 0 --grad_checkpoint

# Preflight sanity checks (no downloads needed; validates Eq. 3/8/11 wiring,
# parameter accounting, and the open_clip block layout on this machine)
python scripts/sanity_check.py

# After training: generate all report figures (loss/accuracy curves, expert
# utilization, per-domain results, parameter budget, ... as PNG+PDF)
python scripts/make_figures.py --output_dir outputs --figures_dir figures
# extra checkpoint-based figures (routing maps, confusion matrix, t-SNE, ...)
python scripts/make_figures.py --model-figures \
    --checkpoint outputs/OfficeHome_domain0_GCN_full_seed0/best_model.pt

# Resume from a checkpoint
python train.py --dataset PACS --test_domain 0 --resume outputs/PACS_domain0_GCN_radius_seed0/best_model.pt

# Run full benchmark (all domains, 3 seeds) — each run auto-uses both T4s
python scripts/run_benchmark.py --dataset OfficeHome --gnn_type GCN

# Ablation: GNN type comparison
python scripts/run_ablation.py --ablation gnn_type --dataset OfficeHome
```

### Multi-GPU & performance flags

| Flag | Default | Effect |
|------|---------|--------|
| (auto) | on | DDP across all visible GPUs via `mp.spawn` (or `torchrun`) |
| `--no_distributed` | off | force single-GPU / CPU |
| `--no_amp` | off | disable FP16 mixed precision (AMP is on by default) |
| `--grad_checkpoint` | off | gradient checkpointing on the ViT path (lower VRAM) |
| `--no_fused` | off | disable fused AdamW |
| `--lr_classifier` | `=lr` | separate LR for the classifier head |
| `--num_workers` | 4 | DataLoader workers per GPU process |
| `--resume PATH` | – | restore model/optimizer/scaler/epoch |
| `--deterministic` | off | deterministic cuDNN (slow; debugging only) |

## Project Structure

```
gnn-moe/
├── models/
│   ├── backbone.py          # Frozen CLIP ViT-B/16 wrapper
│   ├── graph_builder.py     # Spatial/Radius/FullyConnected graph construction
│   ├── gnn_router.py        # GCN/GAT/SAGE router with noisy gating
│   ├── kronecker_expert.py  # PHM-based Kronecker adapter
│   ├── gnn_moe_layer.py     # Single GNN-MoE layer (router + experts)
│   └── gnn_moe_model.py     # Full model: backbone + GNN-MoE + classifier
├── data/
│   └── datasets.py          # DG dataset loading (PACS, VLCS, OH, TI, DN)
├── configs/
│   └── default.py           # All hyperparameters
├── utils/
│   ├── losses.py            # Task loss + auxiliary load-balancing loss
│   └── metrics.py           # Accuracy tracking per domain
├── scripts/
│   ├── download_data.py     # Dataset download script
│   ├── run_benchmark.py     # Full benchmark runner
│   ├── run_ablation.py      # Ablation study runner
│   ├── sanity_check.py      # Preflight checks (Eq. 3/8/11, params, layout)
│   └── make_figures.py      # Report figures from outputs/ (+ checkpoint extras)
├── train.py                 # Main training loop
└── evaluate.py              # Evaluation script
```

## Key Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| Epochs | 8 |
| Batch size | 32 (global; split across GPUs under DDP) |
| Num experts (Ne) | 4 |
| Expert ranks | [1, 2, 4, 8] |
| PHM dimension (dphm) | 128 |
| λ_aux | 0.01 |
| GNN-MoE placement | Alternating encoder blocks (QKV) |
| Seeds | 3 |

## Benchmarks

| Dataset | Categories | Domains |
|---------|-----------|---------|
| PACS | 7 | Photo, Art, Cartoon, Sketch |
| VLCS | 5 | VOC2007, LabelMe, Caltech, Sun |
| OfficeHome | 65 | Art, Clipart, Product, Real |
| TerraIncognita | 10 | L100, L38, L43, L46 |
| DomainNet | 345 | Clipart, Infograph, Painting, Quickdraw, Real, Sketch |

## Paper Results (GCN, avg accuracy)

- PACS: 97.85%
- VLCS: 83.6%
- OfficeHome: 90.7%
- TerraIncognita: 53.8%
- DomainNet: ~62.7%
- **Average: 77.7%**