"""
Parameter counting and paper-faithfulness checks for GNN-MoE.

Reports total / trainable / frozen parameters and a per-component breakdown.
Provides an exact analytic count of the expected trainable parameters
(mirroring the module definitions) plus hard checks for trainable projections
that would violate the paper-faithful adapter path.

Reference budget (arXiv:2511.04008, Table 1): 1.8M trainable parameters.
With per-expert PHM rule matrices (phm_rule_scope="expert", the default) the
GCN configuration trains 1,821,017 parameters on OfficeHome — matching the
paper's published 1.8M. The "shared" scope (one P_L/P_R pair per layer)
trains 1,231,193; the 589,824 difference is exactly 6 layers x 3 extra
(P_L, P_R) copies x 2·128².
"""

from collections import OrderedDict
from typing import Optional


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


def _gnn_conv_parameters(gnn_type: str, in_dim: int, hidden_dim: int) -> int:
    """
    Analytic parameter count of one PyG conv layer as instantiated by
    GNNRouterBackbone (PyG >= 2.4).
    """
    if gnn_type == "GCN":
        # GCNConv: lin (no bias) + separate bias
        return in_dim * hidden_dim + hidden_dim
    if gnn_type == "SAGE":
        # SAGEConv: lin_l (with bias) + lin_r (no bias)
        return 2 * in_dim * hidden_dim + hidden_dim
    if gnn_type == "GAT":
        # GATConv(in, hidden/heads, heads): lin (no bias) + att_src + att_dst
        # + output bias; att_* and bias each hold `hidden_dim` values.
        return in_dim * hidden_dim + 3 * hidden_dim
    raise ValueError(f"Unknown gnn_type: {gnn_type}")


def expected_trainable_parameters(model_config, num_classes: int) -> int:
    """
    Exact analytic count of the trainable parameters implied by the config,
    mirroring the module definitions:

      per GNN-MoE layer:
        experts (Eq. 3): 2·d_phm² PHM rules x (Ne if scope=="expert" else 1)
                         + Σ_i r_i·d_phm·(D_in/d_phm + D_out/d_phm)
        router:          GNN conv stack (+ LayerNorm between layers)
                         + MLP_router (hidden->hidden->Ne)
        adapter bias:    D_out
      classifier:        LayerNorm(D) + Linear(D, num_classes)
    """
    mc = model_config
    d = mc.embed_dim
    d_out = 3 * d if mc.moe_target == "qkv" else d
    n_in = d // mc.phm_dim
    n_out = d_out // mc.phm_dim
    h = mc.gnn_hidden_dim
    ne = mc.num_experts

    # Experts (KroneckerExpertSet)
    rule_groups = ne if getattr(mc, "phm_rule_scope", "expert") == "expert" else 1
    experts = 2 * mc.phm_dim * mc.phm_dim * rule_groups
    experts += sum(r * mc.phm_dim * (n_in + n_out) for r in mc.expert_ranks)

    # Router GNN stack
    gnn = 0
    for i in range(mc.gnn_num_layers):
        in_dim = d if i == 0 else h
        gnn += _gnn_conv_parameters(mc.gnn_type, in_dim, h)
        if i < mc.gnn_num_layers - 1:
            gnn += 2 * h  # LayerNorm between layers

    # MLP_router (Eq. 7): Linear(h,h) + Linear(h,Ne)
    mlp = (h * h + h) + (h * ne + ne)

    per_layer = experts + gnn + mlp + d_out
    total = per_layer * len(mc.moe_block_indices)

    # Classifier head: LayerNorm(D) + Linear(D, C)
    total += 2 * d + d * num_classes + num_classes
    return total


def validate_paper_faithful_parameters(
    model,
    *,
    embed_dim: int = 768,
    qkv_multiplier: int = 3,
    expected_trainable: Optional[int] = None,
    tolerance: float = 0.01,
) -> None:
    """
    Hard-fail on parameter patterns that break the paper-faithful setup.

    Args:
        expected_trainable: exact analytic count from
            expected_trainable_parameters(); checked within `tolerance`
            (relative) to absorb minor PyG version differences.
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

    if expected_trainable is not None:
        lo = int(expected_trainable * (1 - tolerance))
        hi = int(expected_trainable * (1 + tolerance))
        if not (lo <= trainable <= hi):
            errors.append(
                f"trainable parameter count {trainable:,} deviates from the "
                f"analytic expectation {expected_trainable:,} "
                f"(allowed range [{lo:,}, {hi:,}])"
            )

    if errors:
        formatted = "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(f"Paper-faithful parameter checks failed:\n{formatted}")
