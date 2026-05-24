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
pip install torch torchvision timm open_clip_torch
pip install torch_geometric torch_scatter torch_sparse
pip install wilds  # optional, for some datasets
```

## Quick Start

```bash
# Download datasets
python scripts/download_data.py --data_dir ./data

# Train on OfficeHome (leave domain 0 out)
python train.py --dataset OfficeHome --test_domain 0 --gnn_type GCN

# Run full benchmark (all domains, 3 seeds)
python scripts/run_benchmark.py --dataset OfficeHome --gnn_type GCN

# Ablation: GNN type comparison
python scripts/run_ablation.py --ablation gnn_type --dataset OfficeHome
```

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
│   └── run_ablation.py      # Ablation study runner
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
| Batch size | 32 |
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