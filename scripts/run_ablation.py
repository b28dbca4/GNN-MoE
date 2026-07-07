"""
Ablation study runner for GNN-MoE.

Reproduces the four ablation studies of the paper (Sec. 4.3, OfficeHome):
  1. gnn_type    — Table 2: GNN architecture (GCN / GAT / SAGE; GATV2 is not
                   implemented in this codebase)
  2. graph_type  — Table 3: graph construction (spatial / radius / full),
                   run for both SAGE and GCN as in the paper
  3. radius      — Table 4: radius threshold sensitivity (SAGE, radius graph)
  4. capacity    — Table 5: model capacity & regularization (SAGE, radius
                   graph): hidden channels 64/128/256, GNN layers 1/2,
                   dropout 0.1/0.2/0.3/0.5
Bonus (not in the paper):
  5. rule_scope  — PHM rule matrices per-expert (paper budget, 1.82M) vs
                   shared per layer (1.23M); see docs/PARAM_ACCOUNTING.md

Every setting writes into its own subdirectory of --output_dir so runs never
collide; finished runs (history.json present) are skipped, so an ablation can
be resumed across Kaggle sessions.

Usage:
    python scripts/run_ablation.py --ablation gnn_type   --dataset OfficeHome
    python scripts/run_ablation.py --ablation graph_type --dataset OfficeHome
    python scripts/run_ablation.py --ablation radius     --dataset OfficeHome
    python scripts/run_ablation.py --ablation capacity   --dataset OfficeHome
    python scripts/run_ablation.py --ablation rule_scope --dataset OfficeHome
    python scripts/run_ablation.py --ablation all        --dataset OfficeHome
    # preview the exact train.py commands without running anything:
    python scripts/run_ablation.py --ablation all --dry_run
"""

import os
import sys
import argparse
import subprocess
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.default import DATASET_INFO


def parse_args():
    parser = argparse.ArgumentParser(description="Run GNN-MoE ablation studies")
    parser.add_argument("--ablation", type=str, required=True,
                        choices=["gnn_type", "graph_type", "radius",
                                 "capacity", "rule_scope", "all"])
    parser.add_argument("--dataset", type=str, default="OfficeHome",
                        choices=list(DATASET_INFO.keys()))
    parser.add_argument("--test_domain", type=int, default=0,
                        help="Held-out domain used for the ablation (paper "
                             "reports full OfficeHome; one domain is the "
                             "budget-friendly default)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/ablations")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry_run", action="store_true",
                        help="print the train.py commands without running")
    return parser.parse_args()


def run_setting(args, subdir: str, train_args: dict) -> list:
    """
    Run one ablation setting for all seeds inside its own output subdir.
    Skips seeds whose history.json already exists. Returns test accuracies
    (at the best-val epoch) collected across seeds.
    """
    out_dir = os.path.join(args.output_dir, subdir)
    accs = []
    for seed in args.seeds:
        exp_name = (f"{args.dataset}_domain{args.test_domain}_"
                    f"{train_args.get('gnn_type', 'GCN')}_"
                    f"{train_args.get('graph_type', 'full')}_seed{seed}")
        history_path = os.path.join(out_dir, exp_name, "history.json")

        if not os.path.exists(history_path):
            cmd = [sys.executable, "train.py",
                   "--dataset", args.dataset,
                   "--test_domain", str(args.test_domain),
                   "--seed", str(seed),
                   "--data_dir", args.data_dir,
                   "--output_dir", out_dir,
                   "--device", args.device]
            for k, v in train_args.items():
                cmd.extend([f"--{k}", str(v)])
            if args.dry_run:
                print("  DRY RUN:", " ".join(cmd))
                continue
            print(f"  [{subdir}] seed {seed}: {' '.join(cmd[2:])}", flush=True)
            result = subprocess.run(cmd)          # stream output live
            if result.returncode != 0:
                print(f"  FAILED: {subdir} seed {seed}")
                continue
        else:
            print(f"  [{subdir}] seed {seed}: already done — skipping")

        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)
            best = max(history, key=lambda h: h["val"]["accuracy"])
            accs.append(best["test"]["accuracy"])
    return accs


def print_table(title: str, results: dict):
    print(f"\n{'Setting':<24} {'Mean Acc':>10} {'Std':>8} {'Seeds':>6}")
    print("-" * 52)
    for name, accs in results.items():
        if accs:
            print(f"{name:<24} {np.mean(accs) * 100:>9.2f}% "
                  f"{np.std(accs) * 100:>7.2f}  {len(accs):>5}")
        else:
            print(f"{name:<24} {'N/A':>10}")


# ============================================================
# Ablation 1 — Table 2: GNN architecture
# ============================================================
def ablation_gnn_type(args):
    print("\n" + "=" * 60)
    print("ABLATION 1 (Table 2): GNN architecture — full graph")
    print("=" * 60)
    results = {}
    for gnn in ["GCN", "GAT", "SAGE"]:
        results[gnn] = run_setting(
            args, f"gnn_type_{gnn}",
            {"gnn_type": gnn, "graph_type": "full"})
    print_table("gnn_type", results)
    return {"gnn_type": results}


# ============================================================
# Ablation 2 — Table 3: graph construction (SAGE and GCN)
# ============================================================
def ablation_graph_type(args):
    print("\n" + "=" * 60)
    print("ABLATION 2 (Table 3): graph construction — SAGE & GCN")
    print("=" * 60)
    results = {}
    for gnn in ["SAGE", "GCN"]:
        for gt in ["radius", "full", "spatial"]:
            train_args = {"gnn_type": gnn, "graph_type": gt}
            if gt == "radius":
                train_args["radius"] = 2.9
            results[f"{gnn}-{gt}"] = run_setting(
                args, f"graph_type_{gnn}_{gt}", train_args)
    print_table("graph_type", results)
    return {"graph_type": results}


# ============================================================
# Ablation 3 — Table 4: radius threshold (SAGE, radius graph)
# ============================================================
def ablation_radius(args):
    print("\n" + "=" * 60)
    print("ABLATION 3 (Table 4): radius threshold — SAGE, radius graph")
    print("=" * 60)
    results = {}
    for r in [1.5, 2.8, 2.9, 3.2, 4.5]:
        results[str(r)] = run_setting(
            args, f"radius_{r}",
            {"gnn_type": "SAGE", "graph_type": "radius", "radius": r})
    print_table("radius", results)
    return {"radius": results}


# ============================================================
# Ablation 4 — Table 5: capacity & regularization (SAGE, radius graph)
# ============================================================
def ablation_capacity(args):
    print("\n" + "=" * 60)
    print("ABLATION 4 (Table 5): capacity & regularization — SAGE, radius graph")
    print("=" * 60)
    out = {}

    # 4a. hidden channels (R=2.9, 1 layer, dropout 0.1 — paper baseline)
    results = {}
    for h in [64, 128, 256]:
        results[str(h)] = run_setting(
            args, f"capacity_hidden_{h}",
            {"gnn_type": "SAGE", "graph_type": "radius", "radius": 2.9,
             "gnn_hidden_dim": h})
    print_table("hidden channels", results)
    out["capacity_hidden"] = results

    # 4b. number of GNN layers (paper uses R=3.5 for this sweep)
    results = {}
    for L in [1, 2]:
        results[str(L)] = run_setting(
            args, f"capacity_layers_{L}",
            {"gnn_type": "SAGE", "graph_type": "radius", "radius": 3.5,
             "gnn_num_layers": L})
    print_table("GNN layers", results)
    out["capacity_layers"] = results

    # 4c. dropout rate (R=3.5, 128 hidden, 1 layer)
    results = {}
    for p in [0.1, 0.2, 0.3, 0.5]:
        results[str(p)] = run_setting(
            args, f"capacity_dropout_{p}",
            {"gnn_type": "SAGE", "graph_type": "radius", "radius": 3.5,
             "gnn_dropout": p})
    print_table("dropout", results)
    out["capacity_dropout"] = results
    return out


# ============================================================
# Bonus — PHM rule scope (see docs/PARAM_ACCOUNTING.md)
# ============================================================
def ablation_rule_scope(args):
    print("\n" + "=" * 60)
    print("BONUS ABLATION: PHM rule scope — per-expert (1.82M) vs shared (1.23M)")
    print("=" * 60)
    results = {}
    for scope in ["expert", "shared"]:
        results[scope] = run_setting(
            args, f"rule_scope_{scope}",
            {"gnn_type": "GCN", "graph_type": "full",
             "phm_rule_scope": scope})
    print_table("rule_scope", results)
    return {"rule_scope": results}


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    if args.ablation in ["gnn_type", "all"]:
        all_results.update(ablation_gnn_type(args))
    if args.ablation in ["graph_type", "all"]:
        all_results.update(ablation_graph_type(args))
    if args.ablation in ["radius", "all"]:
        all_results.update(ablation_radius(args))
    if args.ablation in ["capacity", "all"]:
        all_results.update(ablation_capacity(args))
    if args.ablation in ["rule_scope", "all"]:
        all_results.update(ablation_rule_scope(args))

    if args.dry_run:
        print("\n(dry run — nothing executed, no results saved)")
        return

    # Save all ablation results (read by scripts/make_figures.py)
    save_path = os.path.join(
        args.output_dir, f"ablation_{args.ablation}_{args.dataset}.json")
    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll ablation results saved to {save_path}")


if __name__ == "__main__":
    main()
