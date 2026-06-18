"""
Parameter counting and paper-faithfulness checks for GNN-MoE.

Reports total / trainable / frozen parameters and a per-component breakdown.
Also provides hard checks for trainable projections that would violate the
paper-faithful adapter path.
"""

from collections import OrderedDict


COMPONENTS = [
    "backbone",
    "duplicated frozen QKV",
    "router GNN",
    "cls_router",
    "experts",
    "adapter_bias",
    "classifier",
    "suspicious projection",
    "other",
]


def _component_of(name: str, param=None) -> str:
    """Bucket a parameter name into a coarse component for the breakdown."""
    if ".expert_proj" in name:
        return "suspicious projection"
    if ".experts" in name:
        return "experts"
    if ".adapter_bias" in name:
        return "adapter_bias"
    if ".router.cls_router" in name:
        return "cls_router"
    if ".router" in name:
        return "router GNN"
    if name.startswith("classifier"):
        return "classifier"
    if ".frozen_linear" in name:
        return "duplicated frozen QKV"
    if name.startswith("backbone"):
        return "backbone"
    if param is not None and param.ndim == 2 and tuple(param.shape) == (2304, 768):
        return "suspicious projection"
    return "other"


def compute_param_report(model) -> dict:
    """
    Build a parameter report dict for `model`.

    Pass the underlying module (model.module) when the model is DDP-wrapped.
    """
    total = 0
    trainable = 0
    per_component = OrderedDict((c, [0, 0]) for c in COMPONENTS)

    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        comp = _component_of(name, p)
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


def format_trainable_parameters(model) -> str:
    """Return a detailed named trainable parameter list."""
    lines = []
    lines.append("=" * 60)
    lines.append("Named Trainable Parameters")
    lines.append("=" * 60)
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        total += n
        shape = tuple(p.shape)
        lines.append(f"  {name:<68} {str(shape):>18} {n:>12,}")
    lines.append("-" * 60)
    lines.append(f"  {'TOTAL':<68} {'':>18} {total:>12,}")
    lines.append("=" * 60)
    return "\n".join(lines)


def validate_paper_faithful_parameters(
    model,
    *,
    embed_dim: int = 768,
    qkv_multiplier: int = 3,
    expected_trainable_range=(2_000_000, 2_200_000),
) -> None:
    """
    Hard-fail on parameter patterns that break the paper-faithful setup.
    """
    errors = []
    has_adapter_bias = False
    has_trainable_adapter_bias = False
    trainable = 0
    suspicious_shape = (qkv_multiplier * embed_dim, embed_dim)

    for name, p in model.named_parameters():
        if p.requires_grad:
            trainable += p.numel()

        if "adapter_bias" in name:
            has_adapter_bias = True
            if p.requires_grad:
                has_trainable_adapter_bias = True

        if not p.requires_grad:
            continue

        if "expert_proj" in name:
            errors.append(f"trainable expert_proj parameter: {name}")
        if name.startswith("backbone"):
            errors.append(f"trainable backbone parameter: {name}")
        if "cls_router" in name:
            errors.append(f"trainable cls_router parameter: {name}")
        if ".frozen_linear" in name:
            errors.append(f"trainable frozen QKV parameter: {name}")
        if (
            name.startswith("moe_layers")
            and ".experts." not in name
            and p.ndim == 2
            and tuple(p.shape) == suspicious_shape
        ):
            errors.append(
                f"trainable full-rank {embed_dim}->{qkv_multiplier * embed_dim} "
                f"projection in MoE path: {name}"
            )

    if not has_adapter_bias:
        errors.append("missing adapter_bias in MoE-QKV layers")
    elif not has_trainable_adapter_bias:
        errors.append("adapter_bias exists but is not trainable")

    lo, hi = expected_trainable_range
    if not (lo <= trainable <= hi):
        errors.append(
            f"trainable parameter count {trainable:,} outside expected "
            f"paper-faithful range [{lo:,}, {hi:,}]"
        )

    if errors:
        formatted = "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(f"Paper-faithful parameter checks failed:\n{formatted}")
