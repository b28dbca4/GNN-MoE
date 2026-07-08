# GNN-MoE: From-Scratch Implementation

Re-implementation of "GNN-MoE: Context-Aware Patch Routing using GNNs for Parameter-Efficient Domain Generalization" (arXiv:2511.04008)

## Architecture Overview

- **Backbone**: CLIP ViT-B/16 (LAION-2B pretrained), fully frozen
- **GNN-MoE modules**: Replace QKV projections in alternating encoder blocks
- **Experts**: 4 Kronecker (PHM) adapters, Eq. 3: shared-slice rule matrices ⊗ low-rank factors, ranks r=[1,2,4,8], dphm=128
- **Router**: GNN (GCN/GAT/SAGE) on inter-patch graph, MLP head, noisy gating (Eq. 8)
- **Only trainable**: GNN routers + Kronecker experts + classification head — **1.82M params** (OfficeHome), matching the paper's 1.8M budget (see [docs/PARAM_ACCOUNTING.md](docs/PARAM_ACCOUNTING.md))

## Setup

```bash
pip install -r requirements.txt
```

On **Kaggle (2× T4)** run the one-shot setup instead — it checks the GPUs and
installs pinned deps against the preinstalled torch/CUDA:

```bash
bash setup_kaggle.sh
```

**Always run the preflight check once per machine/session** (no downloads
needed; validates Eq. 3/8/11 wiring, exact parameter accounting, and the
open_clip block layout of the installed version):

```bash
python scripts/sanity_check.py
```

## 1. Data — all 5 datasets

Expected layout: `data/<DatasetDir>/<domain>/<class>/*.jpg`.

```bash
# Automatic (DomainBed downloader → HuggingFace → direct URL fallback):
python scripts/download_data.py --data_dir ./data --dataset PACS
python scripts/download_data.py --data_dir ./data --dataset VLCS
python scripts/download_data.py --data_dir ./data --dataset OfficeHome
python scripts/download_data.py --data_dir ./data --dataset TerraIncognita
python scripts/download_data.py --data_dir ./data --dataset DomainNet   # large!
```

On Kaggle you can instead `gdown` your own mirror zips into `data/` and unzip
(the loader accepts common folder aliases, e.g. `office_home`/`OfficeHome`,
`Real World`/`Real_World`). For **DomainNet** (~0.6M images) prefer attaching
it as a Kaggle Dataset and pass `--data_dir /kaggle/input/<your-dataset>`.

**Extra benchmarks (local data only — no downloader):** `CUB-DG` (200 bird
classes; Art / Cartoon / Paint / Photo) and `Digits_DG` (10 digit classes;
mnist / mnist_m / svhn / syn) are supported as long as the folders exist under
`data/` in the same `<domain>/<class>/*.jpg` layout. Digits images (28×28)
are upscaled to 224×224 by the standard transform pipeline. All tooling —
`train.py`, `run_benchmark.py`, `run_ablation.py`, `make_figures.py` — accepts
them like any other dataset:

```bash
python scripts/run_benchmark.py --dataset CUB-DG    --gnn_type GCN --graph_type full
python scripts/run_benchmark.py --dataset Digits_DG --gnn_type GCN --graph_type full
```

## 2. Main benchmark — 5 datasets (Table 1)

`run_benchmark.py` trains every leave-one-domain-out split × 3 seeds
(PACS/VLCS/OfficeHome/TerraIncognita = 12 runs each; DomainNet = 18 runs),
then writes `summary_<dataset>_<gnn>_<graph>.json`. Each run auto-uses both
T4s (global batch 32 = paper setting, split 16/GPU).

```bash
python scripts/run_benchmark.py --dataset PACS           --gnn_type GCN --graph_type full
python scripts/run_benchmark.py --dataset VLCS           --gnn_type GCN --graph_type full
python scripts/run_benchmark.py --dataset OfficeHome     --gnn_type GCN --graph_type full
python scripts/run_benchmark.py --dataset TerraIncognita --gnn_type GCN --graph_type full
python scripts/run_benchmark.py --dataset DomainNet      --gnn_type GCN --graph_type full
```

**Resume across Kaggle sessions**: finished runs (with `history.json`) are
skipped automatically. At the end of a session `zip -r outputs.zip outputs`,
download/attach it, restore `outputs/` in the next session, and re-run the
same command — it continues where it stopped.

**DomainNet within the 12h session limit**: run one held-out domain per
session instead of the full benchmark:

```bash
for SEED in 0 1 2; do
  python train.py --dataset DomainNet --test_domain 0 --gnn_type GCN \
      --graph_type full --seed $SEED --grad_checkpoint
done
# next sessions: --test_domain 1 … 5 (restore outputs/ first);
# run_benchmark.py then just collects the summary once all runs exist.
```

## 3. Ablation studies — the paper's 4 ablations (+1 bonus)

All ablations default to OfficeHome, held-out domain 0, seeds 0/1/2. Every
setting writes into its own subfolder of `outputs/ablations/`, finished runs
are skipped (session-resume works the same way), and results are saved to
`outputs/ablations/ablation_<name>_<dataset>.json` for the figure script.

```bash
# 1) Table 2 — GNN architecture (GCN / GAT / SAGE, full graph)      → 9 runs
python scripts/run_ablation.py --ablation gnn_type   --dataset OfficeHome

# 2) Table 3 — graph construction (SAGE & GCN × radius/full/spatial) → 18 runs
python scripts/run_ablation.py --ablation graph_type --dataset OfficeHome

# 3) Table 4 — radius threshold r_th ∈ {1.5, 2.8, 2.9, 3.2, 4.5}     → 15 runs
python scripts/run_ablation.py --ablation radius     --dataset OfficeHome

# 4) Table 5 — capacity & regularization (hidden 64/128/256,
#    layers 1/2, dropout 0.1/0.2/0.3/0.5; SAGE + radius graph)        → 27 runs
python scripts/run_ablation.py --ablation capacity   --dataset OfficeHome

# Bonus — PHM rule scope: per-expert (1.82M, paper budget) vs shared (1.23M)
python scripts/run_ablation.py --ablation rule_scope --dataset OfficeHome

# Everything at once, or a no-op preview of every command it would run:
python scripts/run_ablation.py --ablation all --dataset OfficeHome
python scripts/run_ablation.py --ablation all --dry_run
```

Notes: the paper's ablations are reported on full OfficeHome; the default
`--test_domain 0` keeps the budget manageable — pass other domains (or loop
over 0..3) for the full protocol. GATV2 (paper Table 2, last row) is not
implemented.

## 4. Figures for the report — `scripts/make_figures.py`

**Part A — from training logs** (no GPU/data needed, run anywhere after
restoring `outputs/`): loss curves per held-out domain, task-vs-aux loss
(Eq. 11 trajectory), accuracy curves with the best-val selection point,
expert utilization + balance score, generalization gap, per-domain results
vs the paper reference, domain×seed heatmap, val-vs-test model-selection
scatter, convergence curves, a render-ready results table, the
trainable-parameter budget breakdown, overall comparison vs the paper, and
one panel-figure per ablation study.

```bash
python scripts/make_figures.py --output_dir outputs --figures_dir figures
# → figures/<Dataset>/*.png+pdf, figures/ablations/, figures/12_param_budget, ...
```

**Part B — from a trained checkpoint** (needs the dataset + backbone weights,
i.e. run on Kaggle): per-layer expert utilization, patch→expert routing maps
overlaid on test images, routing entropy, confusion matrix (≤30 classes),
best/worst per-class accuracy, reliability diagram + ECE, t-SNE of CLS
features:

```bash
python scripts/make_figures.py --model-figures \
    --checkpoint outputs/OfficeHome_domain0_GCN_full_seed0/best_model.pt \
    --data_dir ./data
```

Options: `--formats png pdf` (default both), `--eval_samples 2048`,
`--route_samples 4`.

## Kaggle session template (copy into a notebook)

```bash
# Cell 1 — code + deps
!git clone https://github.com/<you>/GNN-MoE.git
%cd GNN-MoE
!bash setup_kaggle.sh
!python scripts/sanity_check.py

# Cell 2 — data (example: your own mirror; or scripts/download_data.py)
%cd data
!gdown --fuzzy '<your-drive-zip-link>'
!unzip -q VLCS.zip && rm VLCS.zip
%cd ..

# Cell 3 — (resuming?) restore previous outputs.zip first, then:
!python scripts/run_benchmark.py --dataset VLCS --gnn_type GCN
# or an ablation:
!python scripts/run_ablation.py --ablation gnn_type --dataset OfficeHome

# Cell 4 — figures + export everything
!python scripts/make_figures.py --output_dir outputs --figures_dir figures
!zip -r outputs.zip outputs figures
```

### Multi-GPU & performance flags

| Flag | Default | Effect |
|------|---------|--------|
| (auto) | on | DDP across all visible GPUs via `mp.spawn` (or `torchrun`) |
| `--batch_size` | 32 | **global** batch (paper: 32), split across GPUs |
| `--no_distributed` | off | force single-GPU / CPU |
| `--no_amp` | off | disable FP16 mixed precision (AMP is on by default) |
| `--grad_checkpoint` | off | gradient checkpointing on the ViT path (lower VRAM) |
| `--no_fused` | off | disable fused AdamW |
| `--lr_classifier` | `=lr` | separate LR for the classifier head |
| `--num_workers` | 4 | DataLoader workers per GPU process |
| `--resume PATH` | – | restore model/optimizer/scaler/epoch |
| `--deterministic` | off | deterministic cuDNN (slow; debugging only) |

### Model flags (ablations)

| Flag | Default | Effect |
|------|---------|--------|
| `--gnn_type` | GCN | router architecture: GCN / GAT / SAGE |
| `--graph_type` | full | patch graph: spatial / radius / full |
| `--radius` | 2.9 | r_th for the radius graph |
| `--gnn_hidden_dim` | 128 | router hidden channels (Table 5) |
| `--gnn_num_layers` | 1 | router depth (Table 5) |
| `--gnn_dropout` | 0.1 | router dropout (Table 5) |
| `--expert_dropout` | 0.1 | Dropout on H_i (Eq. 3) |
| `--phm_rule_scope` | expert | PHM rules per **expert** (1.82M, paper) or **shared** (1.23M) |
| `--num_experts` | 4 | Ne |
| `--phm_dim` | 128 | d_phm |

## Project Structure

```
gnn-moe/
├── models/
│   ├── backbone.py          # Frozen CLIP ViT-B/16 wrapper (layout auto-detect)
│   ├── graph_builder.py     # Spatial/Radius/FullyConnected graph construction
│   ├── gnn_router.py        # GCN/GAT/SAGE router, MLP head, noisy gating
│   ├── kronecker_expert.py  # PHM Kronecker experts (Eq. 3)
│   ├── gnn_moe_layer.py     # Single GNN-MoE layer (router + experts, Eq. 2)
│   └── gnn_moe_model.py     # Full model: backbone + GNN-MoE + classifier
├── data/
│   └── datasets.py          # DG dataset loading (PACS, VLCS, OH, TI, DN)
├── configs/
│   └── default.py           # All hyperparameters
├── utils/
│   ├── losses.py            # Task loss + load-balancing loss (Eq. 10-11)
│   ├── metrics.py           # Accuracy / expert-utilization tracking
│   └── param_report.py      # Exact analytic parameter accounting + guards
├── docs/
│   └── PARAM_ACCOUNTING.md  # 1.8M budget reconstruction (for the report)
├── scripts/
│   ├── download_data.py     # Dataset download (all 5 benchmarks)
│   ├── run_benchmark.py     # Full benchmark runner (resume-safe)
│   ├── run_ablation.py      # 4 paper ablations + rule-scope (resume-safe)
│   ├── sanity_check.py      # Preflight checks (Eq. 3/8/11, params, layout)
│   └── make_figures.py      # All report figures (logs + checkpoint extras)
├── train.py                 # Main training loop (DDP on 2× T4)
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
| Expert ranks r_i | [1, 2, 4, 8] |
| PHM dimension (dphm) | 128 |
| PHM rule scope | per-expert (paper 1.8M budget) |
| Gate noise (Eq. 8) | std = gate_noise/Ne = 0.25 |
| λ_aux | 0.01 |
| GNN router | 128 hidden, 1 layer, dropout 0.1, MLP head |
| GNN-MoE placement | QKV in alternating blocks [1,3,5,7,9,11] |
| Seeds | 0, 1, 2 |

## Benchmarks

| Dataset | Categories | Domains | Benchmark runs |
|---------|-----------|---------|----------------|
| PACS | 7 | Photo, Art, Cartoon, Sketch | 12 |
| VLCS | 5 | VOC2007, LabelMe, Caltech, Sun | 12 |
| OfficeHome | 65 | Art, Clipart, Product, Real | 12 |
| TerraIncognita | 10 | L100, L38, L43, L46 | 12 |
| DomainNet | 345 | Clipart, Infograph, Painting, Quickdraw, Real, Sketch | 18 |
| CUB-DG (extra) | 200 | Art, Cartoon, Paint, Photo | 12 |
| Digits_DG (extra) | 10 | mnist, mnist_m, svhn, syn | 12 |

## Paper Results (GCN, avg accuracy — reference for the comparison figure)

- PACS: 97.85% · VLCS: 83.6% · OfficeHome: 90.7% · TerraIncognita: 53.8% · DomainNet: 62.3%
- **Average: 77.7%** — total 87.6M / trainable 1.8M params (this repo: 87.62M / 1.82M)
