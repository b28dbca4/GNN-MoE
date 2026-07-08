"""
Generate all report figures for GNN-MoE from training outputs.

Part A (always available — needs only outputs/**/history.json):
  per dataset+config:
    01 loss curves (train/val/test) per held-out domain
    02 task-loss / aux-loss panels (load-balancing trajectory, target = 1.0)
    03 accuracy curves per domain with the best-val selection point
    04 expert utilization over epochs (4 experts, uniform ref = 1/Ne)
    05 routing balance score per domain
    06 generalization gap (val acc - test acc)
    07 per-domain test accuracy bars (mean ± std over seeds, seed dots,
       overall mean, paper reference)
    08 domain x seed test-accuracy heatmap
    09 val-vs-test accuracy scatter (model-selection quality)
    10 test-accuracy convergence, all domains on one panel
    11 report-ready results table (rendered)
  global:
    12 trainable-parameter budget breakdown (analytic, both PHM rule scopes)
    13 overall comparison vs paper across datasets
    20 ablation studies (from ablation_*.json written by run_ablation.py):
       Table 2 GNN type, Table 3 graph type, Table 4 radius,
       Table 5 capacity/regularization, PHM rule scope

Part B (optional, --model-figures — needs a checkpoint, the dataset and
open_clip weights; run on Kaggle after training):
    14 per-layer expert utilization on the test set
    15 routing maps: patch->expert assignment overlaid on sample images
    16 routing entropy per layer
    17 confusion matrix (when #classes <= 30)
    18 per-class accuracy (best / worst 15)
    19 reliability diagram + ECE

Usage:
    python scripts/make_figures.py                       # Part A on ./outputs
    python scripts/make_figures.py --output_dir outputs --figures_dir figures
    python scripts/make_figures.py --model-figures \
        --checkpoint outputs/OfficeHome/OfficeHome_domain0_GCN_full_seed0/best_model.pt
"""

import os
import re
import sys
import json
import glob
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from configs.default import DATASET_INFO

# ------------------------------------------------------------------
# Style: validated palette (dataviz reference, light mode)
# ------------------------------------------------------------------
CAT = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
       "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]   # fixed slot order
ROLE = {"train": "#1baf7a", "val": "#4a3aa7", "test": "#2a78d6"}  # CVD-validated triple
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
SEQ_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)

PAPER_REFERENCE = {  # ERM_GNN-MoE, Table 1 (dataset-level mean accuracy, %)
    "PACS": 97.85, "VLCS": 83.6, "OfficeHome": 90.7,
    "TerraIncognita": 53.8, "DomainNet": 62.3,
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "semibold",
    "axes.labelsize": 9, "axes.labelcolor": INK2,
    "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.8, "text.color": INK,
})


def style_axis(ax, ygrid=True):
    ax.grid(axis="y" if ygrid else "both", which="major")
    ax.set_axisbelow(True)


def save(fig, figures_dir, name, formats):
    os.makedirs(figures_dir, exist_ok=True)
    for fmt in formats:
        path = os.path.join(figures_dir, f"{name}.{fmt}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name} ({', '.join(formats)})")


# ------------------------------------------------------------------
# Data loading / aggregation
# ------------------------------------------------------------------
# dataset names may contain '-' or '_' (e.g. CUB-DG, Digits_DG), so match
# non-greedily up to the '_domain<idx>_' marker
RUN_RE = re.compile(
    r"(?P<dataset>.+?)_domain(?P<domain>\d+)_"
    r"(?P<gnn>[A-Za-z0-9]+)_(?P<graph>[A-Za-z]+)_seed(?P<seed>\d+)$"
)

UTIL_RE = re.compile(r"E(\d+):([0-9.]+)")
BAL_RE = re.compile(r"balance=([0-9.]+)")


def load_runs(output_dir):
    """
    Discover histories: returns
        groups[(dataset, gnn, graph)][domain_idx][seed] = list-of-epoch dicts
    """
    groups = defaultdict(lambda: defaultdict(dict))
    for path in sorted(glob.glob(os.path.join(output_dir, "**", "history.json"),
                                 recursive=True)):
        # ablation runs live under .../ablations/<setting>/ and mix different
        # hyperparameters under identical run names — they get their own
        # figures (fig_ablations) instead of polluting the benchmark curves.
        if "ablations" in os.path.normpath(path).split(os.sep):
            continue
        run_name = os.path.basename(os.path.dirname(path))
        m = RUN_RE.match(run_name)
        if not m:
            continue
        with open(path) as f:
            history = json.load(f)
        if not history:
            continue
        key = (m["dataset"], m["gnn"], m["graph"])
        groups[key][int(m["domain"])][int(m["seed"])] = history
    return groups


def domain_names(dataset):
    return DATASET_INFO.get(dataset, {}).get(
        "domains", [f"domain{i}" for i in range(8)])


def curve(histories, split, key):
    """Mean/min/max across seeds of history[split][key]; returns (ep, mean, lo, hi)."""
    seqs = [[h[split][key] for h in hist] for hist in histories]
    n = min(len(s) for s in seqs)
    arr = np.array([s[:n] for s in seqs], dtype=float)
    ep = np.arange(1, n + 1)
    return ep, arr.mean(0), arr.min(0), arr.max(0)


def expert_util_curves(histories):
    """Per-seed parse of the expert_util string -> (ep, util[mean over seeds, E], balance mean)."""
    utils, bals = [], []
    for hist in histories:
        u_seq, b_seq = [], []
        for h in hist:
            s = h["train"].get("expert_util", "")
            pairs = UTIL_RE.findall(s)
            if not pairs:
                return None
            u_seq.append([float(v) for _, v in sorted(pairs, key=lambda p: int(p[0]))])
            mb = BAL_RE.search(s)
            b_seq.append(float(mb.group(1)) if mb else np.nan)
        utils.append(u_seq)
        bals.append(b_seq)
    n = min(len(u) for u in utils)
    util = np.array([u[:n] for u in utils], dtype=float).mean(0)   # [n, Ne]
    bal = np.array([b[:n] for b in bals], dtype=float).mean(0)     # [n]
    return np.arange(1, n + 1), util, bal


def best_val_pick(history):
    """(epoch, val_acc, test_acc) at the best-validation epoch (model selection)."""
    best = max(history, key=lambda h: h["val"]["accuracy"])
    return best["epoch"], best["val"]["accuracy"], best["test"]["accuracy"]


def panel_grid(n):
    ncols = 2 if n <= 4 else 3
    nrows = int(np.ceil(n / ncols))
    return nrows, ncols


def place_end_labels(ax, entries, gap_frac=0.05):
    """
    De-overlapped right-edge series labels.
    entries: list of (x, y, text, color) at each line's last point.
    """
    if not entries:
        return
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * gap_frac
    order = sorted(entries, key=lambda t: t[1])
    ys = [e[1] for e in order]
    for i in range(1, len(ys)):          # push up to enforce min gap
        ys[i] = max(ys[i], ys[i - 1] + gap)
    overflow = ys[-1] - (y1 - 0.2 * gap)  # keep inside the axes
    if overflow > 0:
        ys = [y - overflow for y in ys]
    for (x, _, text, color), y in zip(order, ys):
        ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points",
                    fontsize=8, color=color, va="center", fontweight="semibold")


def extend_xlim(ax, ep, frac=0.20):
    """Fixed right margin for end labels (no compounding under sharex)."""
    ax.set_xlim(ep[0] - 0.25, ep[-1] + max(1.0, frac * (ep[-1] - ep[0])))


# ------------------------------------------------------------------
# Part A figures
# ------------------------------------------------------------------
def fig_loss_curves(ds, dnames, domains, figures_dir, formats, tag):
    nrows, ncols = panel_grid(len(domains))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows),
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(domains):]:
        ax.axis("off")
    for ax, (d, seeds) in zip(axes, sorted(domains.items())):
        hists = list(seeds.values())
        labels = []
        for split in ["train", "val", "test"]:
            ep, m, lo, hi = curve(hists, split, "loss")
            ax.plot(ep, m, color=ROLE[split], label=split)
            ax.fill_between(ep, lo, hi, color=ROLE[split], alpha=0.15, lw=0)
            labels.append((ep[-1], m[-1], split, ROLE[split]))
        ax.set_title(f"held-out: {dnames[d]}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("total loss")
        style_axis(ax)
        extend_xlim(ax, ep)
        place_end_labels(ax, labels)
    axes[0].legend(loc="upper right", ncols=3)
    fig.suptitle(f"{ds} — training / validation / test loss "
                 f"(mean over seeds, min–max band)", fontweight="semibold")
    fig.tight_layout()
    save(fig, figures_dir, f"01_loss_curves_{tag}", formats)


def fig_task_aux(ds, dnames, domains, figures_dir, formats, tag):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for i, (d, seeds) in enumerate(sorted(domains.items())):
        hists = list(seeds.values())
        c = CAT[i % len(CAT)]
        ep, m, lo, hi = curve(hists, "train", "task_loss")
        ax1.plot(ep, m, color=c, label=dnames[d])
        ax1.fill_between(ep, lo, hi, color=c, alpha=0.12, lw=0)
        ep, m, lo, hi = curve(hists, "train", "aux_loss")
        ax2.plot(ep, m, color=c, label=dnames[d])
        ax2.fill_between(ep, lo, hi, color=c, alpha=0.12, lw=0)
    ax1.set_title("task loss  $\\mathcal{L}_{task}$ (cross-entropy)")
    ax2.set_title("load-balancing loss  $\\mathcal{L}_{aux}$ (Eq. 11)")
    ax2.axhline(1.0, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax2.annotate("perfectly balanced = 1.0", (0.02, 1.0),
                 xycoords=("axes fraction", "data"), xytext=(0, 5),
                 textcoords="offset points", fontsize=8, color=MUTED)
    for ax in (ax1, ax2):
        ax.set_xlabel("epoch")
        style_axis(ax)
        ax.legend(title="held-out domain", ncols=2)
    fig.suptitle(f"{ds} — loss components during training", fontweight="semibold")
    fig.tight_layout()
    save(fig, figures_dir, f"02_task_aux_loss_{tag}", formats)


def fig_accuracy_curves(ds, dnames, domains, figures_dir, formats, tag):
    nrows, ncols = panel_grid(len(domains))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows),
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(domains):]:
        ax.axis("off")
    for pi, (ax, (d, seeds)) in enumerate(zip(axes, sorted(domains.items()))):
        hists = list(seeds.values())
        labels = []
        for split in ["train", "val", "test"]:
            ep, m, lo, hi = curve(hists, split, "accuracy")
            ax.plot(ep, 100 * m, color=ROLE[split], label=split)
            ax.fill_between(ep, 100 * lo, 100 * hi, color=ROLE[split],
                            alpha=0.15, lw=0)
            labels.append((ep[-1], 100 * m[-1], split, ROLE[split]))
        # best-val selection point (mean over seeds)
        picks = [best_val_pick(h) for h in hists]
        sel_ep = int(round(np.mean([p[0] for p in picks])))
        sel_test = 100 * np.mean([p[2] for p in picks])
        ax.scatter([sel_ep], [sel_test], s=64, facecolor="white",
                   edgecolor=ROLE["test"], linewidth=1.8, zorder=5)
        if pi == 0:
            ax.annotate("selected (best val)", (sel_ep, sel_test),
                        xytext=(-8, -14), textcoords="offset points",
                        ha="right", fontsize=7.5, color=INK2)
        ax.set_title(f"held-out: {dnames[d]}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy (%)")
        style_axis(ax)
        extend_xlim(ax, ep)
        place_end_labels(ax, labels)
    axes[0].legend(loc="lower right", ncols=3)
    fig.suptitle(f"{ds} — accuracy (mean over seeds, min–max band)",
                 fontweight="semibold")
    fig.tight_layout()
    save(fig, figures_dir, f"03_accuracy_curves_{tag}", formats)


def fig_expert_util(ds, dnames, domains, figures_dir, formats, tag):
    nrows, ncols = panel_grid(len(domains))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(domains):]:
        ax.axis("off")
    drew = False
    for ax, (d, seeds) in zip(axes, sorted(domains.items())):
        parsed = expert_util_curves(list(seeds.values()))
        if parsed is None:
            ax.axis("off")
            continue
        drew = True
        ep, util, _ = parsed
        ne = util.shape[1]
        labels = []
        for e in range(ne):
            ax.plot(ep, util[:, e], color=CAT[e], label=f"expert {e + 1}")
            labels.append((ep[-1], util[-1, e], f"E{e + 1}", CAT[e]))
        ax.axhline(1.0 / ne, color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.set_title(f"held-out: {dnames[d]}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("routing share")
        style_axis(ax)
        extend_xlim(ax, ep, frac=0.12)
        place_end_labels(ax, labels)
    if not drew:
        plt.close(fig)
        return
    axes[0].legend(ncols=2)
    axes[0].annotate("uniform = 1/Ne", (0.02, 0.25),
                     xycoords=("axes fraction", "data"), xytext=(0, 4),
                     textcoords="offset points", fontsize=7.5, color=MUTED)
    fig.suptitle(f"{ds} — expert utilization on training batches "
                 f"(first MoE layer, mean over seeds)", fontweight="semibold")
    fig.tight_layout()
    save(fig, figures_dir, f"04_expert_utilization_{tag}", formats)


def fig_balance(ds, dnames, domains, figures_dir, formats, tag):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    drew = False
    for i, (d, seeds) in enumerate(sorted(domains.items())):
        parsed = expert_util_curves(list(seeds.values()))
        if parsed is None:
            continue
        drew = True
        ep, _, bal = parsed
        ax.plot(ep, bal, color=CAT[i % len(CAT)], label=dnames[d])
    if not drew:
        plt.close(fig)
        return
    ax.axhline(1.0, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.set_xlabel("epoch")
    ax.set_ylabel("balance score")
    ax.set_title(f"{ds} — expert load balance (1.0 = perfectly uniform)")
    style_axis(ax)
    ax.legend(title="held-out domain", ncols=2)
    fig.tight_layout()
    save(fig, figures_dir, f"05_balance_score_{tag}", formats)


def fig_generalization_gap(ds, dnames, domains, figures_dir, formats, tag):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for i, (d, seeds) in enumerate(sorted(domains.items())):
        hists = list(seeds.values())
        ep, mv, *_ = curve(hists, "val", "accuracy")
        _, mt, *_ = curve(hists, "test", "accuracy")
        ax.plot(ep, 100 * (mv - mt), color=CAT[i % len(CAT)], label=dnames[d])
    ax.axhline(0.0, color=BASELINE, lw=0.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val − test accuracy (pp)")
    ax.set_title(f"{ds} — generalization gap (source val vs unseen domain)")
    style_axis(ax)
    ax.legend(title="held-out domain", ncols=2)
    fig.tight_layout()
    save(fig, figures_dir, f"06_generalization_gap_{tag}", formats)


def collect_final(domains):
    """final[d] = list over seeds of (sel_epoch, val, test) at best-val."""
    return {d: [best_val_pick(h) for h in seeds.values()]
            for d, seeds in sorted(domains.items())}


def fig_domain_results(ds, dnames, domains, figures_dir, formats, tag):
    final = collect_final(domains)
    ds_idx = sorted(final.keys())
    means = np.array([100 * np.mean([p[2] for p in final[d]]) for d in ds_idx])
    stds = np.array([100 * np.std([p[2] for p in final[d]]) for d in ds_idx])
    overall = means.mean()

    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(ds_idx), 3.8))
    xs = np.arange(len(ds_idx))
    # point estimates (dot plot: honest with a zoomed value axis)
    ax.errorbar(xs, means, yerr=stds, fmt="o", ms=9, color=CAT[0],
                ecolor=CAT[0], elinewidth=1.6, capsize=4, zorder=4,
                label="mean ± std (seeds)")
    for x, m, s in zip(xs, means, stds):
        ax.annotate(f"{m:.1f}", (x, m + s), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=9,
                    fontweight="semibold", color=INK)
    for x, d in zip(xs, ds_idx):
        vals = [100 * p[2] for p in final[d]]
        ax.scatter([x + 0.17] * len(vals), vals, s=16, zorder=3, marker="o",
                   facecolor="white", edgecolor=INK2, linewidth=1.0,
                   label="individual seed" if x == 0 else None)
    # reference lines: ours (left label) vs paper (right label)
    ax.axhline(overall, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.annotate(f"avg (ours) {overall:.1f}", (-0.42, overall), xytext=(0, -11),
                textcoords="offset points", fontsize=8, color=INK2,
                fontweight="semibold")
    if ds in PAPER_REFERENCE:
        pv = PAPER_REFERENCE[ds]
        ax.axhline(pv, color=MUTED, lw=1.1, ls=(0, (2, 2)), zorder=2)
        ax.annotate(f"paper avg {pv:.1f}", (len(ds_idx) - 0.58, pv),
                    xytext=(0, 5), textcoords="offset points", ha="left",
                    fontsize=8, color=MUTED)
    ax.set_xticks(xs, [dnames[d] for d in ds_idx])
    ax.set_xlim(-0.55, len(ds_idx) - 0.3)
    ax.set_ylabel("test accuracy (%)")
    lo = min(float((means - stds).min()), PAPER_REFERENCE.get(ds, 1e9), overall)
    hi = max(float((means + stds).max()), PAPER_REFERENCE.get(ds, -1e9), overall)
    pad = max(1.5, 0.12 * (hi - lo))
    ax.set_ylim(lo - pad, min(100.5, hi + pad))
    ax.set_title(f"{ds} — leave-one-domain-out test accuracy at best-val epoch")
    style_axis(ax)
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    save(fig, figures_dir, f"07_domain_results_{tag}", formats)


def fig_seed_heatmap(ds, dnames, domains, figures_dir, formats, tag):
    final = collect_final(domains)
    ds_idx = sorted(final.keys())
    seeds = sorted({s for d in domains for s in domains[d]})
    M = np.full((len(ds_idx), len(seeds)), np.nan)
    for i, d in enumerate(ds_idx):
        for j, s in enumerate(seeds):
            if s in domains[d]:
                M[i, j] = 100 * best_val_pick(domains[d][s])[2]
    fig, ax = plt.subplots(figsize=(1.8 + 0.9 * len(seeds), 1.2 + 0.55 * len(ds_idx)))
    vmin, vmax = np.nanmin(M) - 0.5, np.nanmax(M) + 0.5
    im = ax.imshow(M, cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                frac = (M[i, j] - vmin) / max(vmax - vmin, 1e-9)
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=8.5,
                        color="white" if frac > 0.55 else INK)
    ax.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds])
    ax.set_yticks(range(len(ds_idx)), [dnames[d] for d in ds_idx])
    ax.set_title(f"{ds} — test accuracy (%) at best-val epoch")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, color=MUTED, labelcolor=MUTED)
    fig.tight_layout()
    save(fig, figures_dir, f"08_seed_heatmap_{tag}", formats)


def fig_val_vs_test(ds, dnames, domains, figures_dir, formats, tag):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    all_v, all_t = [], []
    for i, (d, seeds) in enumerate(sorted(domains.items())):
        c = CAT[i % len(CAT)]
        vv, tt = [], []
        for hist in seeds.values():
            vv += [100 * h["val"]["accuracy"] for h in hist]
            tt += [100 * h["test"]["accuracy"] for h in hist]
            e, v, t = best_val_pick(hist)
            ax.scatter([100 * v], [100 * t], s=70, facecolor="white",
                       edgecolor=c, linewidth=1.6, zorder=5)
        ax.scatter(vv, tt, s=16, color=c, alpha=0.55, label=dnames[d], zorder=3)
        all_v += vv
        all_t += tt
    lo = min(all_v + all_t) - 2
    hi = max(all_v + all_t) + 2
    ax.plot([lo, hi], [lo, hi], color=BASELINE, lw=1.0, zorder=1)
    ax.annotate("y = x", (hi, hi), xytext=(-16, -14),
                textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("validation accuracy (%)  —  source domains")
    ax.set_ylabel("test accuracy (%)  —  unseen domain")
    ax.set_title(f"{ds} — model selection: every epoch (dots),\n"
                 f"best-val pick (rings)")
    style_axis(ax)
    ax.legend(title="held-out domain", loc="best", ncols=1)
    fig.tight_layout()
    save(fig, figures_dir, f"09_val_vs_test_{tag}", formats)


def fig_convergence(ds, dnames, domains, figures_dir, formats, tag):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = []
    for i, (d, seeds) in enumerate(sorted(domains.items())):
        hists = list(seeds.values())
        ep, m, lo, hi = curve(hists, "test", "accuracy")
        c = CAT[i % len(CAT)]
        ax.plot(ep, 100 * m, color=c, label=dnames[d])
        ax.fill_between(ep, 100 * lo, 100 * hi, color=c, alpha=0.12, lw=0)
        labels.append((ep[-1], 100 * m[-1], dnames[d], c))
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"{ds} — test accuracy on the unseen domain during training")
    style_axis(ax)
    extend_xlim(ax, ep, frac=0.30)
    place_end_labels(ax, labels)
    ax.legend(title="held-out domain", loc="lower right", ncols=1)
    fig.tight_layout()
    save(fig, figures_dir, f"10_convergence_test_{tag}", formats)


def fig_results_table(ds, dnames, domains, figures_dir, formats, tag, meta):
    final = collect_final(domains)
    ds_idx = sorted(final.keys())
    rows = []
    for d in ds_idx:
        te = [100 * p[2] for p in final[d]]
        va = [100 * p[1] for p in final[d]]
        rows.append([dnames[d], f"{np.mean(va):.2f}",
                     f"{np.mean(te):.2f} ± {np.std(te):.2f}", f"{len(te)}"])
    overall = np.mean([np.mean([100 * p[2] for p in final[d]]) for d in ds_idx])
    rows.append(["Average", "", f"{overall:.2f}", ""])

    fig, ax = plt.subplots(figsize=(6.4, 0.42 * (len(rows) + 2) + 0.7))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Held-out domain", "Val acc (%)", "Test acc (%)", "Seeds"],
        loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(fontweight="semibold", color=INK)
            cell.set_facecolor("#f0efec")
        if r == len(rows):
            cell.set_text_props(fontweight="semibold")
    ax.set_title(f"{ds} — {meta[0]} router, {meta[1]} graph "
                 f"(leave-one-domain-out, test acc at best-val epoch)",
                 fontweight="semibold", fontsize=10, pad=14)
    save(fig, figures_dir, f"11_results_table_{tag}", formats)


def fig_param_budget(figures_dir, formats):
    """Analytic trainable-parameter breakdown for both PHM rule scopes."""
    from configs.default import ModelConfig
    d, h, ne, phm = 768, 128, 4, 128
    ranks = [1, 2, 4, 8]
    layers = 6
    comp = {}
    for scope in ["expert", "shared"]:
        rules = 2 * phm * phm * (ne if scope == "expert" else 1) * layers
        factors = sum(r * phm * (6 + 18) for r in ranks) * layers
        gcn = (d * h + h) * layers
        mlp = (h * h + h + h * ne + ne) * layers
        bias = 3 * d * layers
        clf = 2 * d + d * 65 + 65
        comp[scope] = [("PHM rule matrices (P_L, P_R)", rules),
                       ("expert low-rank factors (L_i, R_i)", factors),
                       ("GNN router (GCN)", gcn),
                       ("MLP router head", mlp),
                       ("adapter biases", bias),
                       ("classifier (65 classes)", clf)]

    fig, ax = plt.subplots(figsize=(8.8, 3.3))
    rows = [("expert", 1, 'phm_rule_scope="expert"  (default)'),
            ("shared", 0, 'phm_rule_scope="shared"')]
    for scope, y, _ in rows:
        left = 0
        total = sum(v for _, v in comp[scope])
        for i, (name, v) in enumerate(comp[scope]):
            ax.barh(y, v / 1e6, left=left / 1e6, height=0.5, color=CAT[i],
                    edgecolor="white", linewidth=1.2,
                    label=name if y == 1 else None)
            left += v
        ax.annotate(f"{total / 1e6:.2f}M", (left / 1e6, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9.5,
                    fontweight="semibold", color=INK)
    ax.axvline(1.8, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=0)
    ax.annotate("paper budget 1.8M", (1.8, ax.get_ylim()[1]), xytext=(5, -11),
                textcoords="offset points", fontsize=8, color=INK2,
                fontweight="semibold", va="top")
    ax.set_yticks([r[1] for r in rows], [r[2] for r in rows])
    ax.set_xlabel("trainable parameters (millions) — OfficeHome head")
    ax.set_xlim(0, 2.35)
    ax.set_title("Trainable-parameter budget by component (analytic)")
    style_axis(ax, ygrid=False)
    ax.grid(axis="x")
    fig.legend(loc="lower center", ncols=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, figures_dir, "12_param_budget", formats)


ABLATION_TITLES = {
    "gnn_type": "GNN architecture (Table 2)",
    "graph_type": "Graph construction (Table 3)",
    "radius": "Radius threshold $r_{th}$ (Table 4)",
    "capacity_hidden": "GNN hidden channels (Table 5)",
    "capacity_layers": "GNN layers (Table 5)",
    "capacity_dropout": "GNN dropout (Table 5)",
    "rule_scope": "PHM rule scope (param budget)",
}


def fig_ablations(output_dir, figures_dir, formats):
    """One figure per ablation_*.json written by scripts/run_ablation.py."""
    paths = sorted(glob.glob(os.path.join(output_dir, "**", "ablation_*.json"),
                             recursive=True))
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        studies = [(k, v) for k, v in data.items()
                   if v and any(accs for accs in v.values())]
        if not studies:
            continue
        n = len(studies)
        fig, axes = plt.subplots(1, n, figsize=(0.9 + 3.1 * n, 3.3))
        axes = np.atleast_1d(axes)
        for ax, (study, res) in zip(axes, studies):
            names = [k for k, accs in res.items() if accs]
            means = [100 * np.mean(res[k]) for k in names]
            stds = [100 * np.std(res[k]) for k in names]
            xs = np.arange(len(names))
            ax.errorbar(xs, means, yerr=stds, fmt="o", ms=8, color=CAT[0],
                        ecolor=CAT[0], elinewidth=1.5, capsize=4, zorder=4)
            for x, m, s in zip(xs, means, stds):
                ax.annotate(f"{m:.2f}", (x, m + s), xytext=(0, 6),
                            textcoords="offset points", ha="center",
                            fontsize=8, fontweight="semibold", color=INK)
            ax.set_xticks(xs, names, fontsize=8,
                          rotation=30 if max(len(s) for s in names) > 6 else 0)
            ax.set_title(ABLATION_TITLES.get(study, study), fontsize=9)
            ax.set_xlim(-0.5, len(names) - 0.5)
            lo, hi = min(np.subtract(means, stds)), max(np.add(means, stds))
            pad = max(0.4, 0.25 * (hi - lo))
            ax.set_ylim(lo - pad, hi + 2.2 * pad)
            style_axis(ax)
        axes[0].set_ylabel("test accuracy (%)")
        base = os.path.splitext(os.path.basename(path))[0]
        fig.suptitle(f"Ablations — {base.replace('ablation_', '').replace('_', ' ')} "
                     f"(mean ± std over seeds)", fontweight="semibold")
        fig.tight_layout()
        save(fig, figures_dir, f"20_{base}", formats)


def fig_overall_vs_paper(results_by_dataset, figures_dir, formats):
    """Grouped bars: our overall mean vs paper reference, per dataset."""
    ds_list = [d for d in results_by_dataset if d in PAPER_REFERENCE]
    if not ds_list:
        return
    ours = [results_by_dataset[d] for d in ds_list]
    paper = [PAPER_REFERENCE[d] for d in ds_list]
    xs = np.arange(len(ds_list))
    w = 0.36
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(ds_list), 3.6))
    ax.bar(xs - w / 2, ours, width=w - 0.03, color=CAT[0], label="this implementation")
    ax.bar(xs + w / 2, paper, width=w - 0.03, color=CAT[1], label="paper (Table 1)")
    for x, v in zip(xs - w / 2, ours):
        ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 4), ha="center",
                    textcoords="offset points", fontsize=8.5, fontweight="semibold")
    for x, v in zip(xs + w / 2, paper):
        ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 4), ha="center",
                    textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xticks(xs, ds_list)
    ax.set_ylabel("mean test accuracy (%)")
    ax.set_ylim(0, 104)
    ax.set_title("Overall leave-one-domain-out accuracy vs the paper")
    style_axis(ax)
    ax.legend(ncols=2)
    fig.tight_layout()
    save(fig, figures_dir, "13_overall_vs_paper", formats)


# ------------------------------------------------------------------
# Part B: model-based figures (needs checkpoint + dataset + weights)
# ------------------------------------------------------------------
def make_model_figures(args, formats):
    import torch
    from configs.default import Config, ModelConfig, TrainConfig, DataConfig
    from models.gnn_moe_model import GNNMoEModel
    from data.datasets import DGDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n== Part B: model figures ({device}) ==")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sa = ckpt["config"]
    config = Config(
        model=ModelConfig(
            gnn_type=sa.get("gnn_type", "GCN"),
            graph_type=sa.get("graph_type", "full"),
            radius_threshold=sa.get("radius", 2.9),
            num_experts=sa.get("num_experts", 4),
            phm_dim=sa.get("phm_dim", 128),
        ),
        train=TrainConfig(),
        data=DataConfig(
            data_dir=args.data_dir or sa.get("data_dir", "./data"),
            dataset=sa.get("dataset", "OfficeHome"),
            test_domain=sa.get("test_domain", 0),
        ),
    )
    ds = config.data.dataset
    dnames = domain_names(ds)
    held_out = dnames[config.data.test_domain]
    figures_dir = os.path.join(args.figures_dir, ds, "model")
    tag = f"{ds}_dom{config.data.test_domain}"

    dg = DGDataset(dataset_name=ds, data_dir=config.data.data_dir,
                   test_domain=config.data.test_domain,
                   seed=sa.get("seed", 0))
    _, _, test_loader = dg.get_dataloaders(batch_size=args.eval_batch_size,
                                           num_workers=2)
    model = GNNMoEModel(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    ne = config.model.num_experts
    n_layers = len(model.moe_layers)
    layer_ids = sorted(int(k) for k in model.moe_layers.keys())

    # ---- accumulate statistics over the test set ----
    max_batches = max(1, args.eval_samples // args.eval_batch_size)
    util = np.zeros((n_layers, ne))
    ent = [[] for _ in range(n_layers)]
    all_conf, all_correct, all_preds, all_labels = [], [], [], []
    feats = []
    sample_imgs, sample_routes = None, None

    with torch.no_grad():
        for b, (images, labels) in enumerate(test_loader):
            if b >= max_batches:
                break
            images = images.to(device)
            labels_d = labels.to(device)
            out = model(images)
            probs = torch.softmax(out["logits"], dim=-1)
            conf, preds = probs.max(dim=-1)
            all_conf += conf.cpu().tolist()
            all_correct += (preds == labels_d).cpu().tolist()
            all_preds += preds.cpu().tolist()
            all_labels += labels.tolist()
            for li, rw in enumerate(out["all_routing_weights"]):
                patch = rw[:, 1:, :]
                util[li] += patch.mean(dim=(0, 1)).cpu().numpy()
                e = -(patch.clamp_min(1e-9) * patch.clamp_min(1e-9).log()
                      ).sum(-1).flatten().cpu().numpy()
                ent[li].append(e)
            if len(feats) * args.eval_batch_size < 2000:
                h = model.backbone.patch_embed(images)
                for i in range(model.backbone.num_blocks):
                    h = model.backbone.forward_block(h, i)
                feats.append(model.backbone.forward_final(h)[:, 0].cpu().numpy())
            if sample_imgs is None:
                k = min(args.route_samples, images.shape[0])
                sample_imgs = images[:k].cpu()
                sample_routes = [rw[:k, 1:, :].cpu().numpy()
                                 for rw in out["all_routing_weights"]]
    util /= max(1, b if b < max_batches else max_batches)

    # 14 — per-layer expert utilization
    fig, ax = plt.subplots(figsize=(1.6 + 1.0 * n_layers, 3.2))
    xs = np.arange(n_layers)
    w = 0.8 / ne
    for e in range(ne):
        ax.bar(xs + (e - (ne - 1) / 2) * w, util[:, e], width=w - 0.02,
               color=CAT[e], label=f"expert {e + 1}")
    ax.axhline(1 / ne, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.set_xticks(xs, [f"block {i}" for i in layer_ids])
    ax.set_ylabel("mean routing share")
    ax.set_title(f"{ds} / held-out {held_out} — expert utilization per MoE layer")
    style_axis(ax)
    ax.legend(ncols=4, fontsize=7.5)
    fig.tight_layout()
    save(fig, figures_dir, f"14_layer_utilization_{tag}", formats)

    # 15 — routing maps on sample images
    if sample_imgs is not None:
        g = int(np.sqrt(sample_routes[0].shape[1]))
        mean = np.array([0.48145466, 0.4578275, 0.40821073])
        std = np.array([0.26862954, 0.26130258, 0.27577711])
        k = sample_imgs.shape[0]
        fig, axes = plt.subplots(k, n_layers + 1,
                                 figsize=(1.6 * (n_layers + 1), 1.7 * k))
        axes = np.atleast_2d(axes)
        from matplotlib.colors import ListedColormap
        exp_cmap = ListedColormap(CAT[:ne])
        for r in range(k):
            img = sample_imgs[r].permute(1, 2, 0).numpy() * std + mean
            axes[r, 0].imshow(np.clip(img, 0, 1))
            axes[r, 0].set_ylabel(f"sample {r + 1}", fontsize=8)
            for c in range(n_layers):
                amax = sample_routes[c][r].argmax(-1).reshape(g, g)
                axes[r, c + 1].imshow(np.clip(img, 0, 1))
                axes[r, c + 1].imshow(amax, cmap=exp_cmap, vmin=0,
                                      vmax=ne - 1, alpha=0.55,
                                      extent=(0, img.shape[1], img.shape[0], 0),
                                      interpolation="nearest")
                if r == 0:
                    axes[r, c + 1].set_title(f"block {layer_ids[c]}", fontsize=8)
        for ax_ in axes.ravel():
            ax_.set_xticks([])
            ax_.set_yticks([])
            for s in ax_.spines.values():
                s.set_visible(False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=CAT[e]) for e in range(ne)]
        fig.legend(handles, [f"expert {e + 1}" for e in range(ne)],
                   ncols=ne, loc="lower center", frameon=False, fontsize=8)
        fig.suptitle(f"{ds} / held-out {held_out} — patch→expert assignment "
                     f"(argmax of G(X))", fontweight="semibold")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        save(fig, figures_dir, f"15_routing_maps_{tag}", formats)

    # 16 — routing entropy per layer
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    data = [np.concatenate(e) for e in ent]
    vp = ax.violinplot(data, positions=np.arange(n_layers), widths=0.7,
                       showmedians=True)
    for body in vp["bodies"]:
        body.set_facecolor(CAT[0])
        body.set_alpha(0.35)
    for part in ["cmedians", "cmaxes", "cmins", "cbars"]:
        vp[part].set_color(INK2)
        vp[part].set_linewidth(1.0)
    ax.axhline(np.log(ne), color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.annotate("uniform ln(Ne)", (n_layers - 1, np.log(ne)), xytext=(0, 4),
                ha="right", textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xticks(np.arange(n_layers), [f"block {i}" for i in layer_ids])
    ax.set_ylabel("routing entropy (nats)")
    ax.set_title(f"{ds} / held-out {held_out} — patch routing entropy per layer")
    style_axis(ax)
    fig.tight_layout()
    save(fig, figures_dir, f"16_routing_entropy_{tag}", formats)

    # 17 — confusion matrix (small class counts only)
    n_cls = config.num_classes
    if n_cls <= 30:
        cm = np.zeros((n_cls, n_cls))
        for t, p in zip(all_labels, all_preds):
            cm[t, p] += 1
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(0.55 * n_cls + 2, 0.5 * n_cls + 1.6))
        im = ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        classes = sorted(dg.class_to_idx, key=dg.class_to_idx.get)
        ax.set_xticks(range(n_cls), classes, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(n_cls), classes, fontsize=7)
        for i in range(n_cls):
            for j in range(n_cls):
                if cm[i, j] >= 0.005:
                    ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center",
                            va="center", fontsize=6.5,
                            color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{ds} / held-out {held_out} — confusion matrix (row %)")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.tight_layout()
        save(fig, figures_dir, f"17_confusion_matrix_{tag}", formats)

    # 18 — per-class accuracy extremes
    per_cls = defaultdict(list)
    for t, p in zip(all_labels, all_preds):
        per_cls[t].append(int(t == p))
    classes = sorted(dg.class_to_idx, key=dg.class_to_idx.get)
    accs = sorted(((100 * np.mean(v), classes[k]) for k, v in per_cls.items()
                   if len(v) >= 5), key=lambda x: x[0])
    show = accs[:15] + ([] if len(accs) <= 30 else accs[-15:])
    if show:
        fig, ax = plt.subplots(figsize=(6.2, 0.28 * len(show) + 1.2))
        ys = np.arange(len(show))
        vals = [a for a, _ in show]
        ax.barh(ys, vals, height=0.62, color=CAT[0])
        ax.set_yticks(ys, [n for _, n in show], fontsize=7.5)
        for y, v in zip(ys, vals):
            ax.annotate(f"{v:.0f}", (v, y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7.5)
        ax.set_xlabel("test accuracy (%)")
        ax.set_xlim(0, 108)
        ttl = "worst 15 / best 15 classes" if len(accs) > 30 else "per-class accuracy"
        ax.set_title(f"{ds} / held-out {held_out} — {ttl}")
        style_axis(ax, ygrid=False)
        ax.grid(axis="x")
        fig.tight_layout()
        save(fig, figures_dir, f"18_per_class_accuracy_{tag}", formats)

    # 19 — reliability diagram
    conf = np.array(all_conf)
    corr = np.array(all_correct, dtype=float)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
    acc_b = np.array([corr[idx == i].mean() if (idx == i).any() else np.nan
                      for i in range(10)])
    cnt_b = np.array([(idx == i).sum() for i in range(10)])
    ece = np.nansum(np.abs(acc_b - (bins[:-1] + 0.05)) * cnt_b / cnt_b.sum())
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    centers = bins[:-1] + 0.05
    ax.bar(centers, np.nan_to_num(acc_b), width=0.092, color=CAT[0],
           edgecolor="white", linewidth=1.0, label="empirical accuracy")
    ax.plot([0, 1], [0, 1], color=BASELINE, lw=1.0)
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(f"{ds} / held-out {held_out} — reliability "
                 f"(ECE = {100 * ece:.2f}%)")
    style_axis(ax)
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, figures_dir, f"19_reliability_{tag}", formats)

    # 20 — t-SNE / PCA of CLS features
    if feats:
        X = np.concatenate(feats)[:2000]
        y = np.array(all_labels)[:X.shape[0]]
        keep_classes = [c for c, _ in
                        sorted(((c, (y == c).sum()) for c in np.unique(y)),
                               key=lambda t: -t[1])[:8]]
        mask = np.isin(y, keep_classes)
        X, y = X[mask], y[mask]
        try:
            from sklearn.manifold import TSNE
            Z = TSNE(n_components=2, init="pca",
                     perplexity=min(30, max(5, len(X) // 20)),
                     random_state=0).fit_transform(X)
            method = "t-SNE"
        except Exception:
            Xc = X - X.mean(0)
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            Z = Xc @ Vt[:2].T
            method = "PCA"
        classes = sorted(dg.class_to_idx, key=dg.class_to_idx.get)
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        for i, c in enumerate(keep_classes):
            m = y == c
            ax.scatter(Z[m, 0], Z[m, 1], s=12, color=CAT[i % len(CAT)],
                       alpha=0.75, label=classes[c])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{ds} / held-out {held_out} — {method} of CLS features "
                     f"(8 most frequent classes)")
        ax.legend(ncols=2, fontsize=7.5, markerscale=1.6)
        fig.tight_layout()
        save(fig, figures_dir, f"20_feature_{method.lower().replace('-', '')}_{tag}",
             formats)

    print(f"  model figures written to {figures_dir}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Generate GNN-MoE report figures")
    p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--figures_dir", default="./figures")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    # Part B
    p.add_argument("--model-figures", action="store_true",
                   help="also generate checkpoint-based figures")
    p.add_argument("--checkpoint", default=None,
                   help="best_model.pt for --model-figures")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--eval_samples", type=int, default=2048,
                   help="max test samples for routing/calibration stats")
    p.add_argument("--route_samples", type=int, default=4,
                   help="images shown in the routing-map figure")
    args = p.parse_args()

    groups = load_runs(args.output_dir)
    if not groups:
        print(f"No history.json found under {args.output_dir}")
    overall_by_dataset = {}

    for (ds, gnn, graph), domains in sorted(groups.items()):
        tag = f"{ds}_{gnn}_{graph}"
        fdir = os.path.join(args.figures_dir, ds)
        n_runs = sum(len(s) for s in domains.values())
        print(f"\n== {ds} ({gnn}, {graph} graph): {len(domains)} domains, "
              f"{n_runs} runs ==")
        dnames = domain_names(ds)
        fig_loss_curves(ds, dnames, domains, fdir, args.formats, tag)
        fig_task_aux(ds, dnames, domains, fdir, args.formats, tag)
        fig_accuracy_curves(ds, dnames, domains, fdir, args.formats, tag)
        fig_expert_util(ds, dnames, domains, fdir, args.formats, tag)
        fig_balance(ds, dnames, domains, fdir, args.formats, tag)
        fig_generalization_gap(ds, dnames, domains, fdir, args.formats, tag)
        fig_domain_results(ds, dnames, domains, fdir, args.formats, tag)
        fig_seed_heatmap(ds, dnames, domains, fdir, args.formats, tag)
        fig_val_vs_test(ds, dnames, domains, fdir, args.formats, tag)
        fig_convergence(ds, dnames, domains, fdir, args.formats, tag)
        fig_results_table(ds, dnames, domains, fdir, args.formats, tag,
                          (gnn, graph))
        final = collect_final(domains)
        overall_by_dataset[ds] = float(np.mean(
            [100 * np.mean([pk[2] for pk in v]) for v in final.values()]))

    print("\n== Global figures ==")
    fig_param_budget(args.figures_dir, args.formats)
    if overall_by_dataset:
        fig_overall_vs_paper(overall_by_dataset, args.figures_dir, args.formats)
    fig_ablations(args.output_dir, os.path.join(args.figures_dir, "ablations"),
                  args.formats)

    if args.model_figures:
        if not args.checkpoint:
            print("--model-figures requires --checkpoint")
            sys.exit(1)
        make_model_figures(args, args.formats)

    print("\nDone. Figures in:", os.path.abspath(args.figures_dir))


if __name__ == "__main__":
    main()
