"""
Preflight sanity checks for GNN-MoE.

Verifies, without downloading pretrained weights or datasets:
  1. Kronecker expert == naive Eq. 3 reference (shared PHM rules ⊗ low-rank
     expert factors), and exact-zero output at initialization.
  2. GNN router: shapes, probability rows, Eq. 8 noise scale, Eq. 9 CLS rule.
  3. Load-balancing loss == paper Eq. 11 (uniform -> 1, collapse -> Ne,
     CLS-row invariance).
  4. Graph builder: self-loops, symmetry, edge counts.
  5. Analytic parameter count == real module parameter count (GCN/SAGE/GAT).
  6. Full model (random-init backbone, no download): trainable count,
     paper-faithful validation, MoE block == frozen block at init (validates
     the manual attention path AND the open_clip layout auto-detection on the
     installed version), full forward == frozen CLIP forward at init,
     and gradients reaching every trainable parameter.

Run on Kaggle before training:
    python scripts/sanity_check.py            # all checks (CPU, ~1 min)
    python scripts/sanity_check.py --skip-full  # component checks only
"""

import os
import sys
import math
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import torch.nn as nn

FAILURES = []


def check(name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


# ------------------------------------------------------------------
# 1. Kronecker expert (Eq. 3)
# ------------------------------------------------------------------
def test_kronecker_expert():
    print("\n== KroneckerExpertSet (Eq. 3) ==")
    from models.kronecker_expert import KroneckerExpertSet

    for scope in ["expert", "shared"]:
        torch.manual_seed(0)
        d_in, d_out, phm, ranks = 8, 16, 4, [1, 2]
        experts = KroneckerExpertSet(
            embed_dim=d_in, out_features=d_out, num_experts=2,
            expert_ranks=ranks, phm_dim=phm, expert_dropout=0.0,
            phm_rule_scope=scope,
        )

        # Zero at init: R_i = 0 -> H_i = 0 -> outputs exactly zero
        x = torch.randn(2, 5, d_in)
        out0 = experts(x)
        check(f"[{scope}] zero output at initialization",
              bool((out0 == 0).all()),
              f"max |out| = {out0.abs().max().item():.2e}")

        # Randomize R and compare against a naive Eq. 3 reference
        for R in experts.expert_R:
            nn.init.normal_(R, std=0.5)
        experts.eval()

        H = experts.build_update_matrices()  # [Ne, d_in, d_out]
        max_err = 0.0
        for i in range(2):
            g = i if scope == "expert" else 0
            H_ref = torch.zeros(d_in, d_out)
            for k in range(phm):
                rule_k = torch.outer(experts.phm_rule_left[g, k],
                                     experts.phm_rule_right[g, k])          # [phm, phm]
                factor_k = experts.expert_L[i][k] @ experts.expert_R[i][k]  # [n_in, n_out]
                H_ref += torch.kron(rule_k, factor_k)
            max_err = max(max_err, (H[i] - H_ref).abs().max().item())
        check(f"[{scope}] H_i == Σ_k (H_shared)_k ⊗ (L_i R_i)_k",
              max_err < 1e-5, f"max err = {max_err:.2e}")

        # Forward == x @ H_i
        out = experts(x)
        ref = torch.stack([x @ H[i] for i in range(2)], dim=2)
        err = (out - ref).abs().max().item()
        check(f"[{scope}] forward == X · H_i (Eq. 4)", err < 1e-5,
              f"max err = {err:.2e}")

    # Dropout of Eq. 3 active in train mode
    experts.train()
    experts.dropout.p = 0.5
    torch.manual_seed(1)
    H_a = experts.build_update_matrices()
    torch.manual_seed(2)
    H_b = experts.build_update_matrices()
    check("Eq. 3 Dropout active in training mode",
          not torch.allclose(H_a, H_b))


# ------------------------------------------------------------------
# 2. GNN router (Eq. 6-9)
# ------------------------------------------------------------------
def test_router():
    print("\n== GNNRouter (Eq. 6-9) ==")
    from models.gnn_router import GNNRouter
    from models.graph_builder import GraphBuilder

    torch.manual_seed(0)
    B, N, D, Ne = 2, 16, 32, 4
    gb = GraphBuilder(graph_type="full", grid_size=4)
    edge_index = gb.get_edge_index(torch.device("cpu"))

    router = GNNRouter(embed_dim=D, hidden_dim=16, num_experts=Ne,
                       gnn_type="GCN", num_layers=1, dropout=0.1,
                       gate_noise=1.0, temperature=1.0)
    check("Eq. 8 noise std == gate_noise / Ne",
          abs(router.noise_std - 1.0 / Ne) < 1e-9,
          f"std = {router.noise_std}")

    router.eval()
    x = torch.randn(B, N + 1, D)  # CLS + 16 patches
    weights, logits = router(x, edge_index, has_cls_token=True)

    check("routing weights shape [B, N+1, Ne]",
          weights.shape == (B, N + 1, Ne))
    row_sums = weights.sum(dim=-1)
    check("rows are probability distributions",
          bool(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)))
    cls_err = (weights[:, 0] - weights[:, 1:].mean(dim=1)).abs().max().item()
    check("Eq. 9: W_cls == mean(W_patches)", cls_err < 1e-6,
          f"max err = {cls_err:.2e}")

    # Deterministic at eval (no noise), stochastic in training
    w2, _ = router(x, edge_index, has_cls_token=True)
    check("deterministic at eval", bool(torch.equal(weights, w2)))
    router.train()
    torch.manual_seed(1)
    wt1, _ = router(x, edge_index, has_cls_token=True)
    torch.manual_seed(2)
    wt2, _ = router(x, edge_index, has_cls_token=True)
    check("noisy gating active in training", not torch.equal(wt1, wt2))

    # MLP_router (Eq. 7) really is an MLP
    n_linear = sum(isinstance(m, nn.Linear)
                   for m in router.gnn_router.score_proj.modules())
    check("MLP_router has a hidden layer (Eq. 7)", n_linear >= 2)


# ------------------------------------------------------------------
# 3. Load-balancing loss (Eq. 10-11)
# ------------------------------------------------------------------
def test_losses():
    print("\n== Losses (Eq. 10-11) ==")
    from utils.losses import LoadBalancingLoss, GNNMoELoss

    Ne, B, N = 4, 3, 17
    aux = LoadBalancingLoss(num_experts=Ne)

    uniform = torch.full((B, N, Ne), 1.0 / Ne)
    check("uniform routing -> L_aux == 1",
          abs(aux(uniform).item() - 1.0) < 1e-6)

    collapsed = torch.zeros(B, N, Ne)
    collapsed[..., 0] = 1.0
    check("collapsed routing -> L_aux == Ne",
          abs(aux(collapsed).item() - Ne) < 1e-6)

    # Paper formula on the FULL routing matrix (incl. CLS row) must equal the
    # implementation (which drops the CLS row) when W_cls = mean(W_patches).
    torch.manual_seed(0)
    patch = torch.softmax(torch.randn(B, N - 1, Ne), dim=-1)
    cls_row = patch.mean(dim=1, keepdim=True)
    G = torch.cat([cls_row, patch], dim=1)                  # [B, N, Ne]
    N_T = B * N
    paper = (Ne / N_T**2) * (G.reshape(-1, Ne).sum(dim=0) ** 2).sum()
    impl = aux(G)
    check("implementation == Eq. 11 on G(X)",
          abs(paper.item() - impl.item()) < 1e-5,
          f"paper={paper.item():.6f} impl={impl.item():.6f}")

    # Combined loss wiring
    crit = GNNMoELoss(num_experts=Ne, lambda_aux=0.01)
    logits = torch.randn(B, 7)
    targets = torch.randint(0, 7, (B,))
    out = crit(logits, targets, [G, G])
    expected_total = out["task_loss"] + 0.01 * out["aux_loss"]
    check("L_total == L_task + λ_aux·L_aux",
          abs(out["total_loss"].item() - expected_total.item()) < 1e-6)


# ------------------------------------------------------------------
# 4. Graph builder
# ------------------------------------------------------------------
def test_graph_builder():
    print("\n== GraphBuilder ==")
    from models.graph_builder import (
        build_spatial_edges, build_radius_edges, build_full_edges,
    )

    g = 14
    n = g * g
    for name, ei in [
        ("spatial", build_spatial_edges(g)),
        ("radius(2.9)", build_radius_edges(g, 2.9)),
        ("full", build_full_edges(g)),
    ]:
        src, dst = ei[0], ei[1]
        loops = (src == dst).sum().item()
        check(f"{name}: self-loops on all {n} nodes", loops == n,
              f"{loops} loops, {ei.shape[1]} edges")
        # symmetry: (u,v) in E <=> (v,u) in E
        fwd = set(map(tuple, ei.t().tolist()))
        rev = set((b, a) for a, b in fwd)
        check(f"{name}: symmetric", fwd == rev)

    check("full graph edge count == N²",
          build_full_edges(g).shape[1] == n * n)


# ------------------------------------------------------------------
# 5. Analytic parameter count vs real modules
# ------------------------------------------------------------------
def test_param_count():
    print("\n== Analytic parameter count ==")
    from models.gnn_moe_layer import GNNMoELayer
    from utils.param_report import expected_trainable_parameters
    from configs.default import ModelConfig

    for gnn_type in ["GCN", "SAGE", "GAT"]:
        for scope in ["expert", "shared"]:
            mc = ModelConfig(gnn_type=gnn_type, phm_rule_scope=scope)
            frozen = nn.Linear(mc.embed_dim, 3 * mc.embed_dim)
            layer = GNNMoELayer(
                frozen_linear=frozen,
                embed_dim=mc.embed_dim,
                num_experts=mc.num_experts,
                expert_ranks=mc.expert_ranks,
                phm_dim=mc.phm_dim,
                expert_dropout=mc.expert_dropout,
                phm_rule_scope=mc.phm_rule_scope,
                gnn_type=mc.gnn_type,
                gnn_hidden_dim=mc.gnn_hidden_dim,
                gnn_num_layers=mc.gnn_num_layers,
                gnn_dropout=mc.gnn_dropout,
                gate_noise=mc.gate_noise,
                temperature=mc.temperature,
            )
            actual = sum(p.numel() for p in layer.parameters() if p.requires_grad)

            # expected_trainable_parameters covers L layers + classifier;
            # extract the per-layer share.
            num_classes = 65
            full = expected_trainable_parameters(mc, num_classes)
            clf = 2 * mc.embed_dim + mc.embed_dim * num_classes + num_classes
            per_layer = (full - clf) // len(mc.moe_block_indices)
            check(f"{gnn_type}/{scope}: per-layer analytic == actual",
                  per_layer == actual,
                  f"analytic={per_layer:,} actual={actual:,}")

    # Ablation-4 (Table 5) router variants: hidden channels and depth change
    # the router size — verify the analytic count still matches the modules.
    for label, kw in [("hidden=64", {"gnn_hidden_dim": 64}),
                      ("hidden=256", {"gnn_hidden_dim": 256}),
                      ("layers=2", {"gnn_num_layers": 2})]:
        mc = ModelConfig(gnn_type="SAGE", graph_type="radius", **kw)
        frozen = nn.Linear(mc.embed_dim, 3 * mc.embed_dim)
        layer = GNNMoELayer(
            frozen_linear=frozen, embed_dim=mc.embed_dim,
            num_experts=mc.num_experts, expert_ranks=mc.expert_ranks,
            phm_dim=mc.phm_dim, expert_dropout=mc.expert_dropout,
            phm_rule_scope=mc.phm_rule_scope, gnn_type=mc.gnn_type,
            gnn_hidden_dim=mc.gnn_hidden_dim,
            gnn_num_layers=mc.gnn_num_layers, gnn_dropout=mc.gnn_dropout,
            gate_noise=mc.gate_noise, temperature=mc.temperature)
        actual = sum(p.numel() for p in layer.parameters() if p.requires_grad)
        full = expected_trainable_parameters(mc, 65)
        clf = 2 * mc.embed_dim + mc.embed_dim * 65 + 65
        per_layer = (full - clf) // len(mc.moe_block_indices)
        check(f"SAGE capacity {label}: per-layer analytic == actual",
              per_layer == actual, f"analytic={per_layer:,} actual={actual:,}")

    total_expert = expected_trainable_parameters(ModelConfig(), 65)
    total_shared = expected_trainable_parameters(
        ModelConfig(phm_rule_scope="shared"), 65)
    print(f"  expected trainable (GCN, OfficeHome): "
          f"scope=expert {total_expert:,} | scope=shared {total_shared:,}")
    check("default scope matches the paper's 1.8M (within 1.5%)",
          abs(total_expert - 1_800_000) / 1_800_000 < 0.015,
          f"{total_expert:,} vs 1,800,000")
    check("rule-scope gap == 6 x (Ne-1) x 2·d_phm²",
          total_expert - total_shared == 6 * 3 * 2 * 128 * 128,
          f"gap = {total_expert - total_shared:,}")


# ------------------------------------------------------------------
# 6. Full model with a random-init backbone (no download)
# ------------------------------------------------------------------
def test_full_model():
    print("\n== Full model (random-init backbone) ==")
    from configs.default import Config, ModelConfig
    from models.gnn_moe_model import GNNMoEModel
    from utils.param_report import (
        compute_param_report,
        expected_trainable_parameters,
        validate_paper_faithful_parameters,
    )
    from utils.losses import GNNMoELoss

    torch.manual_seed(0)
    config = Config()
    config.model.pretrained = ""  # random init: no download needed
    model = GNNMoEModel(config)
    model.eval()

    # --- Parameter accounting ---
    expected = expected_trainable_parameters(config.model, config.num_classes)
    actual = compute_param_report(model)["trainable"]
    check("trainable count == analytic expectation", actual == expected,
          f"actual={actual:,} expected={expected:,}")

    ok = True
    try:
        validate_paper_faithful_parameters(
            model, embed_dim=config.model.embed_dim,
            expected_trainable=expected,
        )
    except RuntimeError as e:
        ok = False
        print(f"    validator error: {e}")
    check("paper-faithful validator passes", ok)

    layout = "NLD/batch_first" if model.backbone._blocks_batch_first else "LND"
    print(f"  detected open_clip block layout: {layout}")

    # --- MoE block == frozen block at initialization ---
    # H_i = 0 and b_adapter = 0, so the MoE-QKV block must reproduce the
    # frozen block exactly. This validates the manual attention path and the
    # layout auto-detection against the INSTALLED open_clip version.
    x = torch.randn(2, 197, config.model.embed_dim)
    moe_idx = int(sorted(model.moe_layers.keys())[0])
    edge_index = model.graph_builder.get_edge_index(torch.device("cpu"))
    with torch.no_grad():
        ref = model.backbone.forward_block(x, moe_idx)
        out, rw = model._forward_moe_block(x, moe_idx, edge_index)
    err = (out - ref).abs().max().item()
    check("MoE block == frozen block at init", err < 5e-4,
          f"max |Δ| = {err:.2e}")
    row_sums = rw.sum(dim=-1)
    check("routing rows sum to 1",
          bool(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)))

    # --- Full forward == frozen CLIP forward at initialization ---
    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        outputs = model(images)
        h = model.backbone.patch_embed(images)
        for i in range(model.backbone.num_blocks):
            h = model.backbone.forward_block(h, i)
        h = model.backbone.forward_final(h)
        ref_logits = model.classifier(h[:, 0])
    err = (outputs["logits"] - ref_logits).abs().max().item()
    check("full forward == frozen CLIP at init", err < 5e-4,
          f"max |Δ| = {err:.2e}")
    check("returns one routing matrix per MoE layer",
          len(outputs["all_routing_weights"]) == len(model.moe_layers))

    # --- Gradients reach every trainable parameter (DDP-safe) ---
    model.train()
    criterion = GNNMoELoss(num_experts=config.model.num_experts,
                           lambda_aux=config.train.lambda_aux)
    out = model(images)
    labels = torch.randint(0, config.num_classes, (2,))
    loss = criterion(out["logits"], labels, out["all_routing_weights"])
    loss["total_loss"].backward()
    missing = [n for n, p in model.named_parameters()
               if p.requires_grad and p.grad is None]
    check("all trainable params receive gradients", len(missing) == 0,
          f"missing: {missing[:4]}" if missing else "")
    frozen_touched = [n for n, p in model.named_parameters()
                      if not p.requires_grad and p.grad is not None]
    check("no gradients on frozen params", len(frozen_touched) == 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-full", action="store_true",
                        help="skip the full-model check (needs open_clip)")
    args = parser.parse_args()

    torch.set_grad_enabled(True)
    test_kronecker_expert()
    test_router()
    test_losses()
    test_graph_builder()
    test_param_count()
    if not args.skip_full:
        test_full_model()

    print("\n" + "=" * 50)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s):")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("All sanity checks passed.")


if __name__ == "__main__":
    main()
