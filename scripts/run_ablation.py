"""
Ablation study runner for GNN-MoE.

Reproduces the ablation tables from the paper:
  - Table 2: GNN architecture comparison (GCN vs GAT vs SAGE)
  - Table 3: Graph construction comparison (spatial vs radius vs full)
  - Table 4: Radius threshold sensitivity

Usage:
    python scripts/run_ablation.py --ablation gnn_type --dataset OfficeHome
    python scripts/run_ablation.py --ablation graph_type --dataset PACS
    python scripts/run_ablation.py --ablation radius --dataset OfficeHome
    python scripts/run_ablation.py --ablation all --dataset OfficeHome
"""

import os
import sys
import argparse
import subprocess
import json
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default import DATASET_INFO


def parse_args():
    parser = argparse.ArgumentParser(description="Run GNN-MoE ablation studies")
    parser.add_argument("--ablation", type=str, required=True,
                        choices=["gnn_type", "graph_type", "radius", "all"])
    parser.add_argument("--dataset", type=str, default="OfficeHome",
                        choices=list(DATASET_INFO.keys()))
    parser.add_argument("--test_domain", type=int, default=0,
                        help="Which domain to test on (for quick ablation)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/ablations")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def run_experiment(args_dict):
    """Run a single training experiment."""
    cmd = [sys.executable, "train.py"]
    for k, v in args_dict.items():
        cmd.extend([f"--{k}", str(v)])

    print(f"  Running: {' '.join(cmd[-8:])}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  FAILED: {result.stderr[-200:]}")
        return None

    return True


def collect_single_result(output_dir, exp_name):
    """Collect test accuracy from a single experiment."""
    history_path = os.path.join(output_dir, exp_name, "history.json")
    if not os.path.exists(history_path):
        return None
    with open(history_path) as f:
        history = json.load(f)
    best = max(history, key=lambda h: h["val"]["accuracy"])
    return best["test"]["accuracy"]


# ============================================================
# Ablation 1: GNN Type (GCN vs GAT vs SAGE)
# ============================================================

def ablation_gnn_type(args):
    """Compare GCN, GAT, and GraphSAGE routers."""
    print("\n" + "=" * 60)
    print("ABLATION: GNN Architecture Type")
    print("=" * 60)

    gnn_types = ["GCN", "GAT", "SAGE"]
    results = {}

    for gnn in gnn_types:
        accs = []
        for seed in args.seeds:
            exp_name = f"{args.dataset}_domain{args.test_domain}_{gnn}_radius_seed{seed}"
            run_experiment({
                "dataset": args.dataset,
                "test_domain": args.test_domain,
                "gnn_type": gnn,
                "graph_type": "radius",
                "seed": seed,
                "data_dir": args.data_dir,
                "output_dir": args.output_dir,
                "device": args.device,
            })
            acc = collect_single_result(args.output_dir, exp_name)
            if acc is not None:
                accs.append(acc)

        results[gnn] = accs

    # Print results
    print(f"\n{'GNN Type':<12} {'Mean Acc':>10} {'Std':>8}")
    print("-" * 32)
    for gnn in gnn_types:
        accs = results[gnn]
        if accs:
            print(f"{gnn:<12} {np.mean(accs)*100:>9.2f}% {np.std(accs)*100:>7.2f}")

    return results


# ============================================================
# Ablation 2: Graph Construction Type
# ============================================================

def ablation_graph_type(args):
    """Compare spatial, radius, and fully-connected graphs."""
    print("\n" + "=" * 60)
    print("ABLATION: Graph Construction Type")
    print("=" * 60)

    graph_types = ["spatial", "radius", "full"]
    results = {}

    for gt in graph_types:
        accs = []
        for seed in args.seeds:
            exp_name = f"{args.dataset}_domain{args.test_domain}_GCN_{gt}_seed{seed}"
            run_experiment({
                "dataset": args.dataset,
                "test_domain": args.test_domain,
                "gnn_type": "GCN",
                "graph_type": gt,
                "seed": seed,
                "data_dir": args.data_dir,
                "output_dir": args.output_dir,
                "device": args.device,
            })
            acc = collect_single_result(args.output_dir, exp_name)
            if acc is not None:
                accs.append(acc)

        results[gt] = accs

    # Print results
    print(f"\n{'Graph Type':<15} {'Mean Acc':>10} {'Std':>8}")
    print("-" * 35)
    for gt in graph_types:
        accs = results[gt]
        if accs:
            print(f"{gt:<15} {np.mean(accs)*100:>9.2f}% {np.std(accs)*100:>7.2f}")

    return results


# ============================================================
# Ablation 3: Radius Threshold
# ============================================================

def ablation_radius(args):
    """Test different radius thresholds for radius graph."""
    print("\n" + "=" * 60)
    print("ABLATION: Radius Threshold")
    print("=" * 60)

    radii = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    results = {}

    for r in radii:
        accs = []
        for seed in args.seeds:
            exp_name = f"{args.dataset}_domain{args.test_domain}_GCN_radius_seed{seed}"
            run_experiment({
                "dataset": args.dataset,
                "test_domain": args.test_domain,
                "gnn_type": "GCN",
                "graph_type": "radius",
                "radius": r,
                "seed": seed,
                "data_dir": args.data_dir,
                "output_dir": os.path.join(args.output_dir, f"radius_{r}"),
                "device": args.device,
            })
            acc = collect_single_result(
                os.path.join(args.output_dir, f"radius_{r}"), exp_name
            )
            if acc is not None:
                accs.append(acc)

        results[r] = accs

    # Print results
    print(f"\n{'Radius':>8} {'Mean Acc':>10} {'Std':>8}")
    print("-" * 28)
    for r in radii:
        accs = results[r]
        if accs:
            print(f"{r:>8.1f} {np.mean(accs)*100:>9.2f}% {np.std(accs)*100:>7.2f}")

    return results


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}

    if args.ablation in ["gnn_type", "all"]:
        all_results["gnn_type"] = ablation_gnn_type(args)

    if args.ablation in ["graph_type", "all"]:
        all_results["graph_type"] = ablation_graph_type(args)

    if args.ablation in ["radius", "all"]:
        all_results["radius"] = ablation_radius(args)

    # Save all ablation results
    save_path = os.path.join(args.output_dir, f"ablation_{args.ablation}_{args.dataset}.json")
    serializable = {}
    for k, v in all_results.items():
        serializable[k] = {str(kk): vv for kk, vv in v.items()}
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nAll ablation results saved to {save_path}")


if __name__ == "__main__":
    main()