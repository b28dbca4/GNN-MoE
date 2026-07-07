"""
Evaluation script for GNN-MoE.

Load a trained checkpoint and evaluate on a test domain.
Also provides detailed analysis: per-class accuracy, expert utilization, etc.

Usage:
    python evaluate.py --checkpoint outputs/OfficeHome_domain0_GCN_radius_seed0/best_model.pt
    python evaluate.py --checkpoint outputs/PACS_domain2_GAT_radius_seed0/best_model.pt --detailed
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.default import Config, ModelConfig, TrainConfig, DataConfig
from models.gnn_moe_model import GNNMoEModel
from data.datasets import DGDataset
from utils.losses import GNNMoELoss
from utils.metrics import AccuracyMeter, ExpertUtilizationTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate GNN-MoE")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to best_model.pt checkpoint")
    parser.add_argument("--detailed", action="store_true",
                        help="Print detailed per-class analysis")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def evaluate_detailed(model, test_loader, device, num_classes):
    """
    Detailed evaluation with per-class accuracy and expert utilization.
    """
    model.eval()

    # Per-class tracking
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    # Expert utilization
    expert_tracker = ExpertUtilizationTracker(model.config.model.num_experts)

    # Overall
    acc_meter = AccuracyMeter()

    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        logits = outputs["logits"]
        preds = logits.argmax(dim=-1)

        acc_meter.update(logits, labels)

        # Per-class
        for pred, label in zip(preds.cpu().numpy(), labels.cpu().numpy()):
            class_total[label] += 1
            if pred == label:
                class_correct[label] += 1

        # Expert utilization
        if len(outputs["all_routing_weights"]) > 0:
            expert_tracker.update(outputs["all_routing_weights"][0])

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    # Results
    results = {
        "overall_accuracy": acc_meter.accuracy,
        "total_samples": acc_meter.total,
        "per_class_accuracy": {},
        "expert_utilization": expert_tracker.utilization.tolist(),
        "expert_balance": expert_tracker.balance_score,
    }

    for cls_idx in sorted(class_total.keys()):
        cls_acc = class_correct[cls_idx] / class_total[cls_idx] if class_total[cls_idx] > 0 else 0.0
        results["per_class_accuracy"][cls_idx] = {
            "accuracy": cls_acc,
            "correct": class_correct[cls_idx],
            "total": class_total[cls_idx],
        }

    return results


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt["config"]

    print(f"Original config: {json.dumps(saved_args, indent=2)}")

    # Rebuild config
    config = Config(
        model=ModelConfig(
            gnn_type=saved_args.get("gnn_type", "GCN"),
            graph_type=saved_args.get("graph_type", "full"),
            radius_threshold=saved_args.get("radius", 2.9),
            num_experts=saved_args.get("num_experts", 4),
            phm_dim=saved_args.get("phm_dim", 128),
        ),
        train=TrainConfig(),
        data=DataConfig(
            data_dir=saved_args.get("data_dir", "./data"),
            dataset=saved_args.get("dataset", "OfficeHome"),
            test_domain=saved_args.get("test_domain", 0),
        ),
    )

    # Dataset (test split only)
    dg_dataset = DGDataset(
        dataset_name=config.data.dataset,
        data_dir=config.data.data_dir,
        test_domain=config.data.test_domain,
        seed=saved_args.get("seed", 0),
    )
    _, _, test_loader = dg_dataset.get_dataloaders(
        batch_size=config.train.batch_size,
    )

    # Model
    model = GNNMoEModel(config).to(device)
    # Load only trainable weights
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Model loaded (epoch {ckpt['epoch']})")

    # Evaluate
    if args.detailed:
        results = evaluate_detailed(model, test_loader, device, config.num_classes)

        print("\n" + "=" * 60)
        print("DETAILED EVALUATION RESULTS")
        print("=" * 60)
        print(f"Overall Accuracy: {results['overall_accuracy']*100:.2f}%")
        print(f"Total Samples: {results['total_samples']}")
        print(f"\nExpert Utilization: {results['expert_utilization']}")
        print(f"Expert Balance Score: {results['expert_balance']:.4f}")

        print(f"\nPer-Class Accuracy:")
        print(f"{'Class':>8} {'Accuracy':>10} {'Correct':>8} {'Total':>8}")
        print("-" * 38)
        for cls_idx, info in sorted(results["per_class_accuracy"].items()):
            print(f"{cls_idx:>8} {info['accuracy']*100:>9.2f}% {info['correct']:>8} {info['total']:>8}")

        # Save results
        result_path = args.checkpoint.replace("best_model.pt", "eval_results.json")
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {result_path}")

    else:
        # Quick evaluation
        from utils.losses import GNNMoELoss
        criterion = GNNMoELoss(
            num_experts=config.model.num_experts,
            lambda_aux=config.train.lambda_aux,
        )

        acc_meter = AccuracyMeter()
        model.eval()
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            acc_meter.update(outputs["logits"], labels)

        print(f"\nTest Accuracy: {acc_meter.accuracy*100:.2f}% ({acc_meter.total} samples)")


if __name__ == "__main__":
    main()
