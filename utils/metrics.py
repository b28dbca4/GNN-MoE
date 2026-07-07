"""
Metrics utilities for GNN-MoE evaluation.

Tracks per-domain accuracy, average accuracy, and expert utilization stats.
"""

import torch
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional


class AccuracyMeter:
    """Tracks running accuracy."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        pred_classes = preds.argmax(dim=-1)
        self.correct += (pred_classes == targets).sum().item()
        self.total += targets.size(0)

    @property
    def accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return self.correct / self.total

    def __repr__(self):
        return f"AccuracyMeter(acc={self.accuracy:.4f}, n={self.total})"


class AverageMeter:
    """Tracks running average of a scalar value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.sum / self.count


class ExpertUtilizationTracker:
    """
    Tracks soft expert load across patches.

    Useful for monitoring load balancing during training.
    """

    def __init__(self, num_experts: int = 4):
        self.num_experts = num_experts
        self.reset()

    def reset(self):
        self.expert_counts = np.zeros(self.num_experts)
        self.total_assignments = 0

    def update(self, routing_weights: torch.Tensor):
        """
        Args:
            routing_weights: [B, N, Ne] routing probabilities G(X)
                (rows sum to 1; the CLS row is dropped from the statistics)
        """
        with torch.no_grad():
            routing_probs = routing_weights
            if routing_probs.shape[1] > 1:
                routing_probs = routing_probs[:, 1:, :]
            loads = routing_probs.sum(dim=(0, 1)).float().cpu().numpy()
            self.expert_counts += loads
            self.total_assignments += routing_probs.shape[0] * routing_probs.shape[1]

    @property
    def utilization(self) -> np.ndarray:
        if self.total_assignments == 0:
            return np.zeros(self.num_experts)
        return self.expert_counts / self.total_assignments

    @property
    def balance_score(self) -> float:
        """1.0 = perfectly balanced, lower = more imbalanced."""
        util = self.utilization
        if util.sum() == 0:
            return 0.0
        ideal = 1.0 / self.num_experts
        return 1.0 - np.abs(util - ideal).sum() / 2.0

    def summary(self) -> str:
        util = self.utilization
        parts = [f"E{i}:{util[i]:.3f}" for i in range(self.num_experts)]
        return f"Expert util: [{', '.join(parts)}] balance={self.balance_score:.3f}"


class DGResultsTracker:
    """
    Tracks results across multiple domains and seeds
    for the leave-one-domain-out protocol.
    """

    def __init__(self, domain_names: List[str]):
        self.domain_names = domain_names
        self.results = defaultdict(list)  # domain -> list of accuracies (per seed)

    def add_result(self, test_domain: int, accuracy: float, seed: int):
        self.results[test_domain].append({
            "accuracy": accuracy,
            "seed": seed,
        })

    def get_domain_avg(self, test_domain: int) -> float:
        accs = [r["accuracy"] for r in self.results[test_domain]]
        return np.mean(accs) if accs else 0.0

    def get_domain_std(self, test_domain: int) -> float:
        accs = [r["accuracy"] for r in self.results[test_domain]]
        return np.std(accs) if len(accs) > 1 else 0.0

    def get_overall_avg(self) -> float:
        all_avgs = [self.get_domain_avg(d) for d in range(len(self.domain_names))]
        return np.mean(all_avgs)

    def summary_table(self) -> str:
        lines = []
        lines.append(f"{'Domain':<20} {'Accuracy':>10} {'Std':>8} {'Seeds':>6}")
        lines.append("-" * 48)

        for d_idx, d_name in enumerate(self.domain_names):
            avg = self.get_domain_avg(d_idx)
            std = self.get_domain_std(d_idx)
            n = len(self.results[d_idx])
            lines.append(f"{d_name:<20} {avg*100:>9.2f}% {std*100:>7.2f}  {n:>5}")

        lines.append("-" * 48)
        overall = self.get_overall_avg()
        lines.append(f"{'Average':<20} {overall*100:>9.2f}%")

        return "\n".join(lines)
