"""
Parameter counting and efficiency report for GNN-MoE (prompt Step 4d).

Reports total / trainable / frozen parameters, the % trained vs. the frozen
backbone, and a per-component breakdown (experts, GNN router, classifier).
"""

from collections import OrderedDict


def _component_of(name: str) -> str:
    """Bucket a parameter name into a coarse component for the breakdown."""
    if name.startswith("backbone") or ".frozen_linear" in name:
        return "backbone (frozen)"
    if ".experts" in name:
        return "experts (Kronecker)"
    if ".router" in name:
        return "router (GNN + CLS)"
    if ".expert_proj" in name:
        return "expert_proj"
    if name.startswith("classifier"):
        return "classifier"
    return "other"


def compute_param_report(model) -> dict:
    """
    Build a parameter report dict for `model`.

    Pass the underlying module (model.module) when the model is DDP-wrapped.
    """
    total = 0
    trainable = 0
    per_component = OrderedDict()  # name -> [trainable, total]

    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        comp = _component_of(name)
        if comp not in per_component:
            per_component[comp] = [0, 0]
        per_component[comp][1] += n
        if p.requires_grad:
            trainable += n
            per_component[comp][0] += n

    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100.0 * trainable / total if total else 0.0,
        "frozen_pct": 100.0 * frozen / total if total else 0.0,
        "per_component": per_component,
    }


def report_parameters(model, header: str = "GNN-MoE Parameter Report") -> str:
    """
    Return a formatted multi-line parameter report string.

    Example:
        print(report_parameters(model.module if is_ddp else model))
    """
    r = compute_param_report(model)
    lines = []
    lines.append("=" * 60)
    lines.append(header)
    lines.append("=" * 60)
    lines.append(f"  Total:     {r['total']:>14,}")
    lines.append(f"  Trainable: {r['trainable']:>14,} ({r['trainable_pct']:.3f}%)")
    lines.append(f"  Frozen:    {r['frozen']:>14,} ({r['frozen_pct']:.3f}%)")
    lines.append("-" * 60)
    lines.append(f"  {'Component':<24} {'Trainable':>14} {'Total':>14}")
    lines.append("-" * 60)
    for comp, (tr, tot) in r["per_component"].items():
        lines.append(f"  {comp:<24} {tr:>14,} {tot:>14,}")
    lines.append("=" * 60)
    return "\n".join(lines)
