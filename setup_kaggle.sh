#!/usr/bin/env bash
# ============================================================
# GNN-MoE — Kaggle 2x T4 setup
#
# Run once at the start of a Kaggle notebook session:
#     !bash setup_kaggle.sh
#
# Then launch training (see the bottom of this file).
# ============================================================
set -e

echo "==> 1. Verify GPUs"
nvidia-smi || echo "nvidia-smi not available (CPU session?)"
python -c "import torch; print('GPUs visible:', torch.cuda.device_count())"

echo "==> 2. Install dependencies (pinned — keep in sync with requirements.txt)"
# torch / torchvision are preinstalled on Kaggle — do NOT reinstall (would break CUDA).
# open_clip is pinned for reproducibility; the backbone additionally
# auto-detects the block layout (LND vs batch_first), so a newer open_clip
# still runs correctly, but pinning keeps runs comparable.
pip install -q open_clip_torch==2.24.0 timm==0.9.16 tqdm==4.66.4 gdown==5.2.0

# torch_geometric: pure-Python core is enough for GCN/GAT/SAGE on recent PyG.
pip install -q torch_geometric==2.5.3
# Optional compiled extras (faster scatter/sparse), matched to the installed torch+CUDA.
# Non-fatal: PyG 2.4+ falls back to torch native ops if these are unavailable.
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA_TAG=$(python -c "import torch; print('cu'+torch.version.cuda.replace('.','')) if torch.version.cuda else print('cpu')")
echo "    torch=${TORCH_VERSION} cuda_tag=${CUDA_TAG}"
pip install -q torch_scatter torch_sparse \
    -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_TAG}.html" \
    || echo "    (optional torch_scatter/torch_sparse skipped — native fallback will be used)"

echo "==> 3. Extract PACS dataset (if present as a zip)"
# PACS.zip contains  PACS/<domain>/<class>/*.jpg  -> extract into ./data
if [ -f "data/PACS/PACS.zip" ] && [ ! -d "data/PACS/art_painting" ]; then
    unzip -q -o data/PACS/PACS.zip -d data/
    echo "    PACS extracted to data/PACS/<domain>/<class>/"
else
    echo "    PACS already extracted or PACS.zip not found — skipping."
fi

echo ""
echo "==> Setup complete. Launch options:"
echo ""
echo "  # A) Auto dual-GPU (spawns one process per T4):"
echo "  python train.py --dataset PACS --test_domain 0 --gnn_type GCN"
echo ""
echo "  # B) Dual-GPU via torchrun:"
echo "  torchrun --nproc_per_node=2 train.py --dataset PACS --test_domain 0 --gnn_type GCN"
echo ""
echo "  # C) Single-GPU fallback:"
echo "  python train.py --dataset PACS --test_domain 0 --gnn_type GCN --no_distributed"
echo ""
echo "  # NOTE: --batch_size is the GLOBAL batch (paper: 32); it is split"
echo "  # across the two T4s automatically (16 per GPU)."
echo "  # Memory-tight? add: --grad_checkpoint"
