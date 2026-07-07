"""
Run full DG benchmark: all leave-one-domain-out splits × multiple seeds.

This reproduces the main results table from the paper.

Usage:
    python scripts/run_benchmark.py --dataset OfficeHome --gnn_type GCN
    python scripts/run_benchmark.py --dataset PACS --gnn_type GAT --seeds 0 1 2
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
    parser = argparse.ArgumentParser(description="Run full DG benchmark")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=list(DATASET_INFO.keys()))
    parser.add_argument("--gnn_type", type=str, default="GCN",
                        choices=["GCN", "GAT", "SAGE"])
    parser.add_argument("--graph_type", type=str, default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def run_single_experiment(dataset, test_domain, gnn_type, graph_type,
                          seed, data_dir, output_dir, device):
    """Run a single training experiment as a subprocess."""
    cmd = [
        sys.executable, "train.py",
        "--dataset", dataset,
        "--test_domain", str(test_domain),
        "--gnn_type", gnn_type,
        "--graph_type", graph_type,
        "--seed", str(seed),
        "--data_dir", data_dir,
        "--output_dir", output_dir,
        "--device", device,
    ]

    print(f"\n{'='*60}")
    print(f"Running: {dataset} | domain={test_domain} | {gnn_type} | seed={seed}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def collect_results(dataset, gnn_type, graph_type, seeds, output_dir):
    """Collect results from all experiments."""
    info = DATASET_INFO[dataset]
    domains = info["domains"]

    results = defaultdict(list)  # domain_idx -> list of test accuracies

    for domain_idx in range(len(domains)):
        for seed in seeds:
            exp_name = f"{dataset}_domain{domain_idx}_{gnn_type}_{graph_type}_seed{seed}"
            history_path = os.path.join(output_dir, exp_name, "history.json")

            if os.path.exists(history_path):
                with open(history_path) as f:
                    history = json.load(f)
                # Best test accuracy (at epoch with best val)
                best_val_epoch = max(history, key=lambda h: h["val"]["accuracy"])
                test_acc = best_val_epoch["test"]["accuracy"]
                results[domain_idx].append(test_acc)
            else:
                print(f"Warning: Missing results for {exp_name}")

    return results


def print_results_table(dataset, results, domains):
    """Print results table in paper format."""
    print(f"\n{'='*70}")
    print(f"Results: {dataset}")
    print(f"{'='*70}")
    print(f"{'Domain':<20} {'Mean Acc':>10} {'Std':>8} {'Runs':>6}")
    print("-" * 48)

    all_means = []
    for d_idx, d_name in enumerate(domains):
        accs = results.get(d_idx, [])
        if accs:
            mean = np.mean(accs)
            std = np.std(accs)
            all_means.append(mean)
            print(f"{d_name:<20} {mean*100:>9.2f}% {std*100:>7.2f}  {len(accs):>5}")
        else:
            print(f"{d_name:<20} {'N/A':>10}")

    if all_means:
        print("-" * 48)
        overall = np.mean(all_means)
        print(f"{'Average':<20} {overall*100:>9.2f}%")

    print(f"{'='*70}")


def main():
    args = parse_args()
    info = DATASET_INFO[args.dataset]
    domains = info["domains"]
    num_domains = len(domains)

    print(f"GNN-MoE Full Benchmark")
    print(f"Dataset: {args.dataset} ({num_domains} domains)")
    print(f"GNN: {args.gnn_type}, Graph: {args.graph_type}")
    print(f"Seeds: {args.seeds}")
    print(f"Total experiments: {num_domains * len(args.seeds)}")

    # Run all experiments (finished runs are skipped, so the benchmark can be
    # resumed across Kaggle sessions by restoring the outputs/ directory)
    for test_domain in range(num_domains):
        for seed in args.seeds:
            exp_name = (f"{args.dataset}_domain{test_domain}_"
                        f"{args.gnn_type}_{args.graph_type}_seed{seed}")
            if os.path.exists(os.path.join(args.output_dir, exp_name,
                                           "history.json")):
                print(f"Skipping {exp_name} (history.json already exists)")
                continue
            success = run_single_experiment(
                args.dataset, test_domain, args.gnn_type, args.graph_type,
                seed, args.data_dir, args.output_dir, args.device,
            )
            if not success:
                print(f"FAILED: domain={test_domain}, seed={seed}")

    # Collect and print results
    results = collect_results(
        args.dataset, args.gnn_type, args.graph_type,
        args.seeds, args.output_dir,
    )
    print_results_table(args.dataset, results, domains)

    # Save summary
    summary_path = os.path.join(
        args.output_dir,
        f"summary_{args.dataset}_{args.gnn_type}_{args.graph_type}.json"
    )
    summary = {}
    for d_idx, d_name in enumerate(domains):
        accs = results.get(d_idx, [])
        summary[d_name] = {
            "mean": float(np.mean(accs)) if accs else None,
            "std": float(np.std(accs)) if accs else None,
            "runs": accs,
        }
    summary["overall_mean"] = float(np.mean([
        np.mean(results[d]) for d in results if results[d]
    ])) if results else None

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
