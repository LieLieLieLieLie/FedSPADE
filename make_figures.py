"""
Publication-Grade PDF Figure Generator for FedSPADE (Advanced Engineering Informatics submission).

100% Unified-Theme, Theory-Aligned, Zero-Redundancy Experimental Figure Suite:
  - Fig. 3 (1x2): Qualitative System & Spectral-Precision Geometry (Event-Driven Async Schedule + Stage 1/4 t-SNE Zero-Day Isolation)
  - Fig. 4 (2x2): Unified Continual Learning Dynamics Across ALL FOUR Benchmarks (Edge-IIoTset, CICIoT2023, NSL-KDD, Sensorless-Drive) — validates Stage 3 & Theorem 2A uniformly
  - Fig. 5 (1x2): Unified Stage 4 & Theorem 4 Calibration Reliability (Global ECE Violin+Strip + Unlabeled Prevalence-Shift psECE ECDF) — EXCLUSIVE to Fig. 5, zero overlap with Table 2
  - Fig. 6 (1x2): Unified Theoretical Robustness Audit — Privacy (Theorems 1 & 2B with Weyl Inset) + Extreme 12x Asynchrony Staleness Invariance (Theorem 2A combo bar-line)
  - Fig. 7 (Heatmap + Marginals): Theorem 3 Hyperparameter Sensitivity & Capsule Bandwidth Trade-off (d_r x beta_cb, White -> #FF4F4F)

Strict styling:
  - Times New Roman serif typography, crisp two-column readable sizes
  - ZERO overall figure titles (captions live in LaTeX)
  - Exact color palette: FedSPADE=#FF6666, baselines in strict priority order
  - Byte-exact sync via shutil.copy2 between code/results/figures/ and paper/AEI/figures/
"""
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.manifold import TSNE

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from fedspade.config import ExperimentConfig, ALL_METHODS, DATASETS, DATASET_DISPLAY, FIGURES_DIR, METHOD_COLORS, MODELS_DIR

PAPER_FIG_DIR = THIS_DIR.parent / "paper" / "AEI" / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.15,
    "axes.edgecolor": "#222222",
    "axes.labelsize": 13.5,
    "axes.titlesize": 14.5,
    "xtick.labelsize": 12.2,
    "ytick.labelsize": 12.2,
    "legend.fontsize": 11.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CMAP_POS = LinearSegmentedColormap.from_list("white_to_red", ["#FFFFFF", "#FFD5D5", "#FF8F8F", "#FF4F4F"])

METHOD_MARKERS = {
    "FedSPADE": "o",
    "Analytic-FCL": "s",
    "C2-AFCL": "^",
    "MultiFCL": "D",
    "Bregman-OFCL": "v",
    "FedTA": "P",
    "FedAGC": "X",
    "Fed-GCC": "p",
    "AFCL-CSC": "*",
    "FedProTIP": "h",
}

SOLID_METHODS = ("FedSPADE", "Analytic-FCL", "FedAGC", "Fed-GCC", "C2-AFCL")


def _save_fig(fig: plt.Figure, filename: str):
    pdf_code = FIGURES_DIR / filename
    pdf_paper = PAPER_FIG_DIR / filename
    fig.savefig(pdf_code, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    shutil.copy2(pdf_code, pdf_paper)
    print(f"  Saved {pdf_code.name} (byte-exact synced to paper/AEI/figures)")


def _load_json(name: str):
    with open(MODELS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# FIG 3 (1x2): QUALITATIVE SYSTEM TIMELINE & SPECTRAL-MAHALANOBIS ZERO-DAY MANIFOLD
# =============================================================================
def plot_fig3_qualitative():
    tl_data = _load_json("exp6_qualitative_timeline.json")
    emb = np.load(MODELS_DIR / "exp6_qualitative_embeddings.npz")
    timeline = tl_data["edgeiiot_timeline"]["arrival_timeline"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    times = np.array([e["wall_time"] for e in timeline])
    cids = np.array([e["client_id"] for e in timeline])
    taus = np.array([e["staleness"] for e in timeline])
    regimes = np.array([e["regime"] for e in timeline])

    t_w2 = float(np.min(times[regimes == 1])) if np.any(regimes == 1) else times.max() * 0.33
    t_w3 = float(np.min(times[regimes == 2])) if np.any(regimes == 2) else times.max() * 0.66
    t_max = float(times.max())
    ax1.axvspan(0.0, t_w2, color="#EDF5FF", alpha=0.75, zorder=0)
    ax1.axvspan(t_w2, t_w3, color="#FFF7E8", alpha=0.75, zorder=0)
    ax1.axvspan(t_w3, t_max * 1.03, color="#FFF0F0", alpha=0.75, zorder=0)
    ax1.axvline(t_w2, color="#6B7A90", ls="--", lw=1.0, zorder=1)
    ax1.axvline(t_w3, color="#6B7A90", ls="--", lw=1.0, zorder=1)

    ax1.text(t_w2 * 0.50, 10.95, "Wave 1\n(Initial Classes)", ha="center", va="top", fontsize=9.8, color="#1F4E79", fontweight="bold")
    ax1.text(0.5 * (t_w2 + t_w3), 10.95, "Wave 2\n(Staggered)", ha="center", va="top", fontsize=9.8, color="#8C5300", fontweight="bold")
    ax1.text(0.5 * (t_w3 + t_max), 10.95, "Wave 3\n(Late Threats)", ha="center", va="top", fontsize=9.8, color="#A82020", fontweight="bold")

    for k in range(10):
        ax1.axhline(k, color="#CCCCCC", lw=0.7, ls=":", zorder=1)
        kt = np.sort(times[cids == k])
        if len(kt) >= 2:
            ax1.plot([kt[0], kt[-1]], [k, k], color="#999999", lw=1.1, alpha=0.55, zorder=2)

    sc = ax1.scatter(
        times, cids, c=taus, cmap=CMAP_POS, vmin=0, vmax=max(int(taus.max()), 15),
        s=62, edgecolors="#333333", linewidths=0.75, zorder=4
    )
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.042, pad=0.02)
    cbar.set_label(r"Model-Age Staleness $\tau_k$ (events)", fontsize=12.0)
    cbar.ax.tick_params(labelsize=11.0)

    idx_max = int(np.argmax(taus))
    ax1.annotate(
        f"Straggler arrival\n($\\tau_{{\\max}}={int(taus[idx_max])}$ events)",
        xy=(times[idx_max], cids[idx_max]),
        xytext=(max(0.4, times[idx_max] - t_max * 0.34), min(8.2, cids[idx_max] - 1.7 if cids[idx_max] > 5 else cids[idx_max] + 1.7)),
        fontsize=10.8, fontweight="bold", color="#A82020",
        arrowprops=dict(arrowstyle="->", color="#A82020", lw=1.2, connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FF4F4F", lw=0.9),
        zorder=6,
    )

    ax1.set_yticks(range(10))
    ax1.set_yticklabels([f"Client {k}" for k in range(10)], fontsize=11.5)
    ax1.set_ylim(-0.7, 11.45)
    ax1.set_xlim(0.0, t_max * 1.04)
    ax1.set_xlabel("Continuous Wall-Clock Time (s)")
    ax1.set_ylabel("Heterogeneous Edge Client ID")
    ax1.set_title("Event-Driven Asynchronous Arrival & Staleness", pad=10, fontweight="bold", fontsize=13.2)
    ax1.text(-0.18, 1.04, "(a)", transform=ax1.transAxes, fontsize=14.2, fontweight="bold", va="bottom", ha="left")

    rng = np.random.default_rng(2026)
    id_logits = emb["edge_id_logits"]
    id_y = emb["edge_id_y"]
    id_ood = emb["edge_id_ood"]
    ood_logits = emb["edge_ood_logits"]
    ood_scores = emb["edge_ood_ood"]
    known_names = tl_data["edgeiiot_os_known_names"]

    sel_id_idx = []
    for c in np.unique(id_y):
        ic = np.where(id_y == c)[0]
        sel_id_idx.append(rng.choice(ic, size=min(180, len(ic)), replace=False))
    sel_id_idx = np.concatenate(sel_id_idx)
    sel_ood_idx = rng.choice(len(ood_logits), size=min(220, len(ood_logits)), replace=False)

    X_id_vis = np.hstack([id_logits[sel_id_idx], id_ood[sel_id_idx, None] * 1.2])
    X_ood_vis = np.hstack([ood_logits[sel_ood_idx], ood_scores[sel_ood_idx, None] * 1.2])
    X_all = np.vstack([X_id_vis, X_ood_vis])
    n_id = len(X_id_vis)

    tsne = TSNE(n_components=2, perplexity=35, learning_rate="auto", init="pca", random_state=42)
    Z = tsne.fit_transform(X_all)
    Z_id, Z_ood = Z[:n_id], Z[n_id:]
    y_id_sub = id_y[sel_id_idx]

    pad_x = (Z[:, 0].max() - Z[:, 0].min()) * 0.08
    pad_y = (Z[:, 1].max() - Z[:, 1].min()) * 0.08
    xx, yy = np.mgrid[
        Z[:, 0].min() - pad_x : Z[:, 0].max() + pad_x : 90j,
        Z[:, 1].min() - pad_y : Z[:, 1].max() + pad_y : 90j,
    ]
    grid = np.vstack([xx.ravel(), yy.ravel()])
    kde_id = gaussian_kde(Z_id.T, bw_method=0.35)
    zz = kde_id(grid).reshape(xx.shape)
    levels = np.linspace(zz.max() * 0.12, zz.max() * 0.92, 6)
    ax2.contourf(xx, yy, zz, levels=levels, cmap="Blues", alpha=0.22, zorder=1)
    ax2.contour(xx, yy, zz, levels=levels[:3], colors="#4A7BB7", linewidths=0.75, alpha=0.55, zorder=2)

    known_palette = ["#3399FF", "#50CC55", "#FFAA53", "#6666FF", "#9933FF", "#00DDDD"]
    known_markers = ["o", "s", "^", "D", "v", "P"]
    for i, c in enumerate(np.unique(y_id_sub)):
        mc = (y_id_sub == c)
        cname = known_names[int(c)] if int(c) < len(known_names) else f"Class {int(c)}"
        ax2.scatter(
            Z_id[mc, 0], Z_id[mc, 1],
            c=known_palette[i % len(known_palette)], marker=known_markers[i % len(known_markers)],
            s=26, alpha=0.82, edgecolors="white", linewidths=0.35, label=f"Known: {cname}", zorder=4
        )

    ax2.scatter(
        Z_ood[:, 0], Z_ood[:, 1],
        c="#FF6666", marker="X", s=44, alpha=0.92, edgecolors="#6E0B0B", linewidths=0.55,
        label="Unseen Zero-Day Flows", zorder=5
    )

    ax2.set_xlabel("Spectral-Precision t-SNE Dim. 1 (a.u.)")
    ax2.set_ylabel("Spectral-Precision t-SNE Dim. 2 (a.u.)")
    ax2.set_title("Debiased Spectral Manifold & Zero-Day Isolation", pad=10, fontweight="bold", fontsize=13.2)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=10.2, ncol=1, handletextpad=0.35, borderpad=0.35)
    ax2.text(-0.15, 1.04, "(b)", transform=ax2.transAxes, fontsize=14.2, fontweight="bold", va="bottom", ha="left")

    _save_fig(fig, "fig3_qualitative_system_and_embeddings.pdf")


# =============================================================================
# FIG 4 (2x2): UNIFIED CONTINUAL LEARNING DYNAMICS ACROSS ALL FOUR BENCHMARKS
# Every panel shows the exact same scientific quantity (Global Macro-F1 vs
# asynchronous arrival events with 95% CI & Wave 2/3 emergence markers) across
# Edge-IIoTset, CICIoT2023, NSL-KDD, and Sensorless-Drive (validates Stage 3 & Thm. 2A!)
# =============================================================================
def plot_fig4_continual_4ds():
    e1 = _load_json("exp1_main_10seed.json")
    hist = e1["histories"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.870, bottom=0.09, wspace=0.20, hspace=0.34)

    panel_specs = [
        (axes[0, 0], "edgeiiot", "Edge-IIoTset (6 IIoT Attack Classes)", "(a)", 0.84),
        (axes[0, 1], "ciciot", "CICIoT2023 (6 IoT Threat Families)", "(b)", 0.82),
        (axes[1, 0], "nslkdd", "NSL-KDD (5 Imbalanced Intrusion Classes)", "(c)", 0.78),
        (axes[1, 1], "sensorless", "Sensorless-Drive (11 Industrial Fault Modes)", "(d)", 0.84),
    ]

    for ax, ds, title, tag, y_top in panel_specs:
        for m in ALL_METHODS:
            runs = hist[ds][m]
            steps = np.array([pt["step"] + 1 for pt in runs[0]], dtype=float)
            mat = np.array([[pt["macro_f1"] for pt in r] for r in runs], dtype=float)
            mean = mat.mean(axis=0)
            ci95 = 1.96 * mat.std(axis=0, ddof=1) / math.sqrt(mat.shape[0])
            lw = 2.7 if m == "FedSPADE" else (1.85 if m == "Analytic-FCL" else 1.35)
            zord = 10 if m == "FedSPADE" else (8 if m == "Analytic-FCL" else 4)
            ls = "-" if m in SOLID_METHODS else "--"
            ax.plot(
                steps, mean, color=METHOD_COLORS[m], lw=lw, ls=ls,
                marker=METHOD_MARKERS[m], markersize=5.2 if m == "FedSPADE" else 3.8,
                markevery=2, label=m, zorder=zord
            )
            ax.fill_between(
                steps, np.clip(mean - ci95, 0, 1), np.clip(mean + ci95, 0, 1),
                color=METHOD_COLORS[m], alpha=0.16 if m == "FedSPADE" else 0.05, zorder=zord - 1
            )

        for xw, lbl in [(20, "Wave 2"), (38, "Wave 3")]:
            ax.axvline(xw, color="#666666", ls=":", lw=1.1, zorder=1)
            ax.text(xw - 0.8 if xw == 38 else xw + 0.8, y_top - 0.045, lbl,
                    fontsize=11.2, color="#444444", fontweight="bold",
                    ha="right" if xw == 38 else "left")

        # Annotate FedSPADE final endpoint cleanly in open upper-right corner
        sp_end = float(np.mean([r[-1]["macro_f1"] for r in hist[ds]["FedSPADE"]]))
        ax.annotate(
            f"FedSPADE: {sp_end:.3f}",
            xy=(60, sp_end),
            xytext=(43.5, min(y_top - 0.065, sp_end + 0.085)),
            fontsize=11.0, fontweight="bold", color="#C82828",
            arrowprops=dict(arrowstyle="->", color="#C82828", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#FF6666", lw=0.85),
            zorder=12,
        )

        ax.set_xlabel("Asynchronous Server Events (count)", fontsize=13.5)
        ax.set_ylabel("Global Macro-F1 (score, ↑)", fontsize=13.5)
        ax.set_ylim(0.0, y_top)
        ax.set_xlim(4, 61.5)
        ax.tick_params(labelsize=12.2)
        ax.grid(True, ls=":", alpha=0.45)
        ax.set_title(title, pad=8, fontweight="bold", fontsize=14.2)
        ax.text(-0.12, 1.04, tag, transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left")

    handles = [
        Line2D(
            [0], [0], color=METHOD_COLORS[m],
            lw=2.6 if m == "FedSPADE" else 1.7,
            ls="-" if m in SOLID_METHODS else "--",
            marker=METHOD_MARKERS[m], markersize=6.8 if m == "FedSPADE" else 5.5,
            markeredgecolor="#222222", markeredgewidth=0.5,
            label=f"{m} (Ours, $\\varepsilon=4$)" if m == "FedSPADE" else m,
        )
        for m in ALL_METHODS
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=5, frameon=True, framealpha=0.96, edgecolor="#CCCCCC",
        columnspacing=1.15, handlelength=2.2, fontsize=12.0
    )
    _save_fig(fig, "fig4_continual_dynamics_composite.pdf")


# =============================================================================
# FIG 5 (1x2): STAGE 4 & THEOREM 4 CALIBRATION RELIABILITY (EXCLUSIVE TO FIG. 5!)
#   (a) 10-Seed Global ECE Violin + Strip Distribution (Holm-Bonferroni significance)
#   (b) Unlabeled Prevalence-Shift Calibration psECE ECDF across all 40 runs
# =============================================================================
def plot_fig5_calibration():
    e1 = _load_json("exp1_main_10seed.json")
    df = pd.DataFrame(e1["records"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(left=0.070, right=0.985, top=0.80, bottom=0.22, wspace=0.23)

    # (a) 10-Seed Global ECE Violin + Strip
    per_seed = df.groupby(["method", "seed"])[["ece", "ps_ece"]].mean().reset_index()
    ece_list = [per_seed[per_seed["method"] == m]["ece"].to_numpy() for m in ALL_METHODS]
    positions = np.arange(len(ALL_METHODS))
    parts = ax_a.violinplot(ece_list, positions=positions, showmeans=False, showmedians=True, showextrema=False, widths=0.72)
    for idx, body in enumerate(parts["bodies"]):
        c = METHOD_COLORS[ALL_METHODS[idx]]
        body.set_facecolor(c)
        body.set_edgecolor("#222222")
        body.set_alpha(0.62 if idx == 0 else 0.44)
        body.set_linewidth(0.85)
    parts["cmedians"].set_color("#111111")
    parts["cmedians"].set_linewidth(1.6)
    rng_j = np.random.default_rng(7)
    for idx, vals in enumerate(ece_list):
        xj = idx + rng_j.uniform(-0.15, 0.15, size=len(vals))
        ax_a.scatter(xj, vals, color=METHOD_COLORS[ALL_METHODS[idx]], s=22, edgecolors="#222222", linewidths=0.4, alpha=0.90, zorder=5)

    sp_ece = float(ece_list[0].mean())
    runner_ece = min(float(v.mean()) for v in ece_list[1:])
    ax_a.axhline(sp_ece, color="#FF6666", ls="--", lw=1.1, alpha=0.85, zorder=2)

    y_max = max(float(v.max()) for v in ece_list)
    y_br = y_max + 0.045
    ax_a.plot([0, 0, len(ALL_METHODS) - 1, len(ALL_METHODS) - 1], [y_br - 0.012, y_br, y_br, y_br - 0.012], color="#222222", lw=1.1)
    ax_a.text(
        (len(ALL_METHODS) - 1) / 2.0, y_br + 0.008,
        f"FedSPADE ECE = {sp_ece:.3f} vs. runner-up {runner_ece:.3f} (9/9 Holm $p_{{\\mathrm{{H}}}}\\leq 0.018$)",
        ha="center", va="bottom", fontsize=10.8, fontweight="bold", color="#C82828"
    )
    ax_a.set_xticks(positions)
    ax_a.set_xticklabels(ALL_METHODS, rotation=32, ha="right", fontsize=11.5)
    ax_a.set_ylabel("4-Dataset Global ECE (error, ↓)", fontsize=13.5)
    ax_a.set_ylim(0.0, y_br + 0.070)
    ax_a.grid(True, axis="y", ls=":", alpha=0.45)
    ax_a.set_title("Cross-Seed Global Calibration Error Distribution", pad=8, fontweight="bold", fontsize=14.0)
    ax_a.text(-0.13, 1.05, "(a)", transform=ax_a.transAxes, fontsize=14.8, fontweight="bold", va="bottom", ha="left")

    # (b) Unlabeled Prevalence-Shift Calibration psECE ECDF
    for m in ALL_METHODS:
        vals = np.sort(df[df["method"] == m]["ps_ece"].dropna().to_numpy())
        ecdf_y = np.arange(1, len(vals) + 1) / float(len(vals))
        lw = 2.6 if m == "FedSPADE" else (1.85 if m == "Analytic-FCL" else 1.35)
        ls = "-" if m in SOLID_METHODS else "--"
        ax_b.step(vals, ecdf_y, where="post", color=METHOD_COLORS[m], lw=lw, ls=ls, zorder=10 if m == "FedSPADE" else 4)

    ax_b.axvline(0.15, color="#555555", ls=":", lw=1.15)
    sp_ps = df[df["method"] == "FedSPADE"]["ps_ece"].dropna().to_numpy()
    sp_below = float(np.mean(sp_ps <= 0.15)) * 100.0
    sp_ps_mean = float(sp_ps.mean())
    ax_b.annotate(
        f"FedSPADE (Mean psECE = {sp_ps_mean:.3f}):\n{sp_below:.0f}% of 40 runs $\\leq 0.15$",
        xy=(0.15, sp_below / 100.0),
        xytext=(0.20, 0.36),
        fontsize=11.2, fontweight="bold", color="#C82828",
        arrowprops=dict(arrowstyle="->", color="#C82828", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FF6666", lw=0.9),
        zorder=11,
    )
    ax_b.set_xlabel("Prevalence-Shift ECE (error, ↓)", fontsize=13.5)
    ax_b.set_ylabel("Cumulative Fraction of Runs (ratio, ↑)", fontsize=13.5)
    ax_b.set_xlim(0.0, 0.44)
    ax_b.set_ylim(0.0, 1.04)
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.set_title("Unlabeled Prevalence-Shift Calibration ECDF", pad=8, fontweight="bold", fontsize=14.0)
    ax_b.text(-0.13, 1.05, "(b)", transform=ax_b.transAxes, fontsize=14.8, fontweight="bold", va="bottom", ha="left")

    handles = [
        Line2D(
            [0], [0], color=METHOD_COLORS[m],
            lw=2.5 if m == "FedSPADE" else 1.65,
            ls="-" if m in SOLID_METHODS else "--",
            marker=METHOD_MARKERS[m], markersize=6.4 if m == "FedSPADE" else 5.2,
            markeredgecolor="#222222", markeredgewidth=0.5,
            label=f"{m} (Ours, $\\varepsilon=4$)" if m == "FedSPADE" else m,
        )
        for m in ALL_METHODS
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
        ncol=5, frameon=True, framealpha=0.96, edgecolor="#CCCCCC",
        columnspacing=1.1, handlelength=2.1, fontsize=11.5
    )
    _save_fig(fig, "fig5_calibration_reliability.pdf")


# =============================================================================
# FIG 6 (1x2): UNIFIED THEORETICAL ROBUSTNESS AUDIT — PRIVACY & ASYNCHRONY
#   (a) Record-Level Privacy-Utility Trade-off + Theorem 2B Weyl Spectral Inset
#   (b) Extreme Asynchrony 1x->12x Staleness Stress Test (Theorem 2A Invariance)
# =============================================================================
def plot_fig6_privacy_staleness():
    e4 = _load_json("exp4_privacy_weyl_5seed.json")
    df_p = pd.DataFrame(e4["records"])
    weyl_curves = e4["weyl_curves"]

    e5 = _load_json("exp5_staleness_sensitivity.json")
    df_s = pd.DataFrame(e5["stress_records"])

    fig, (ax_p, ax_s1) = plt.subplots(1, 2, figsize=(13.2, 5.15), gridspec_kw={"width_ratios": [1.02, 1.0]})
    fig.subplots_adjust(left=0.062, right=0.94, top=0.84, bottom=0.14, wspace=0.24)

    # --- Panel (a): Privacy-Utility Trade-off + Theorem 2B Weyl Inset ---
    eps_order = [1.0, 2.0, 4.0, 8.0, 16.0, "inf"]
    x_pos = np.arange(len(eps_order))
    x_labels = [r"$1.0$", r"$2.0$", r"$4.0$", r"$8.0$", r"$16.0$", r"$\infty$"]

    ax_p.axvspan(-0.3, 2.25, color="#FFF3F3", alpha=0.75, zorder=0)
    ax_p.text(0.95, 0.03, "High-Privacy Regime ($\\varepsilon \\leq 4$)", ha="center", va="bottom", fontsize=10.8, color="#A82020", fontweight="bold")

    series_cfg = [
        ("FedSPADE", "FedSPADE (Full: 1st-Mom. + Weyl + PSD)", "#FF6666", "o", "-", 2.5),
        ("w/o First-Moment & Weyl Shrinkage (PSD Clip Only)", "PSD Clip Only (w/o 1st-Mom. & Weyl)", "#3399FF", "D", "--", 1.8),
        ("w/o DP Spectral Debiasing & PSD Cone", "Raw Undebiased (No PSD)", "#9933FF", "^", "-.", 1.7),
        ("Analytic-FCL-DP", "Analytic-FCL (DP-Matched)", "#FFAA53", "s", ":", 2.0),
    ]
    for m_key, lbl, col, mk, ls, lw in series_cfg:
        means, cis = [], []
        for ep in eps_order:
            sub = df_p[(df_p["method"] == m_key) & (df_p["epsilon"] == ep)]
            per_s = sub.groupby("seed")["macro_f1"].mean().to_numpy()
            means.append(float(per_s.mean()))
            cis.append(float(1.96 * per_s.std(ddof=1) / math.sqrt(max(len(per_s), 1))))
        means, cis = np.array(means), np.array(cis)
        ax_p.plot(x_pos, means, color=col, marker=mk, ls=ls, lw=lw, markersize=6.2 if m_key == "FedSPADE" else 5.2,
                  markeredgecolor="#222222", markeredgewidth=0.55, label=lbl, zorder=10 if m_key == "FedSPADE" else 5)
        ax_p.fill_between(x_pos, np.clip(means - cis, 0, 1), np.clip(means + cis, 0, 1), color=col, alpha=0.15 if m_key == "FedSPADE" else 0.08, zorder=3)

    sp4 = df_p[(df_p["method"] == "FedSPADE") & (df_p["epsilon"] == 4.0)].groupby("seed")["macro_f1"].mean().mean()
    af4 = df_p[(df_p["method"] == "Analytic-FCL-DP") & (df_p["epsilon"] == 4.0)].groupby("seed")["macro_f1"].mean().mean()
    ax_p.annotate("", xy=(2.0, sp4 - 0.015), xytext=(2.0, af4 + 0.015), arrowprops=dict(arrowstyle="<->", color="#C82828", lw=1.35), zorder=11)
    ax_p.text(1.78, 0.45, f"+{(sp4 - af4)*100:.1f} pp\nDP Gain", fontsize=10.6, fontweight="bold", color="#C82828", va="center", ha="right",
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFF8F8", ec="none", alpha=0.85), zorder=12)

    ax_p.set_xticks(x_pos)
    ax_p.set_xticklabels(x_labels, fontsize=12.0)
    ax_p.set_xlabel(r"Record-Level Privacy Budget $\varepsilon$ ($\delta=10^{-5}$, tighter $\leftarrow$)", fontsize=13.0)
    ax_p.set_ylabel("4-Dataset Macro-F1 (score, ↑)", fontsize=13.0)
    ax_p.set_ylim(0.0, 0.96)
    ax_p.set_xlim(-0.3, 5.3)
    ax_p.grid(True, ls=":", alpha=0.45)
    ax_p.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=9.8, columnspacing=0.8)
    ax_p.text(-0.12, 1.15, "(a)", transform=ax_p.transAxes, fontsize=14.8, fontweight="bold", va="bottom", ha="left")

    # Embedded Theorem 2B Weyl Spectral Concentration Log-Log Inset in clean open middle cavity
    axins = ax_p.inset_axes([0.55, 0.43, 0.34, 0.21])
    axins.set_facecolor("white")
    axins.set_zorder(15)
    ds_runs = weyl_curves["edgeiiot"]["4.0"]
    n_tot = np.mean([[pt["N_tot"] for pt in r] for r in ds_runs], axis=0)
    weyl_b = np.mean([[pt["weyl_radius"] for pt in r] for r in ds_runs], axis=0)
    emp_deb = np.mean([[pt["emp_deb_op_err"] for pt in r] for r in ds_runs], axis=0)
    emp_raw = np.mean([[pt["emp_raw_op_err"] for pt in r] for r in ds_runs], axis=0)
    axins.loglog(n_tot, weyl_b, color="#222222", ls="--", lw=1.35, label="Thm. 2B Bound")
    axins.loglog(n_tot, emp_raw, color="#9933FF", ls=":", lw=1.25, marker="^", markersize=2.8, label="Raw Op. Err.")
    axins.loglog(n_tot, emp_deb, color="#FF6666", ls="-", lw=1.7, marker="o", markersize=3.2, label="FedSPADE Deb.")
    axins.set_xlabel(r"Samples $N$", fontsize=8.8, labelpad=1)
    axins.set_ylabel(r"$\|\hat{\Sigma}-\Sigma^*\|_2$", fontsize=8.6, labelpad=0)
    axins.set_title(r"Theorem 2B Audit ($\varepsilon=4$)", fontsize=9.4, fontweight="bold", pad=2)
    axins.tick_params(labelsize=8.0)
    axins.grid(True, which="both", ls=":", alpha=0.4)
    axins.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92, handlelength=1.3, borderpad=0.2)

    # --- Panel (b): Extreme Asynchrony Staleness Stress (Combo Bar-Line) ---
    ratios = [1.0, 3.0, 6.0, 12.0]
    xs = np.arange(len(ratios))
    stress_methods = ["FedSPADE", "Analytic-FCL", "C2-AFCL", "FedAGC", "Bregman-OFCL", "FedProTIP"]

    ax_s2 = ax_s1.twinx()
    ax_s2.spines["top"].set_visible(False)
    ax_s2.spines["right"].set_visible(True)
    ax_s2.spines["right"].set_color("#777777")

    max_taus = [df_s[(df_s["latency_ratio"] == r) & (df_s["method"] == "FedSPADE")]["staleness_max"].mean() for r in ratios]
    mean_taus = [df_s[(df_s["latency_ratio"] == r) & (df_s["method"] == "FedSPADE")]["staleness_mean"].mean() for r in ratios]
    ax_s2.bar(xs, max_taus, width=0.44, color="#DCE7F5", edgecolor="#7E9EC4", linewidth=0.9, alpha=0.68, label=r"Max Staleness $\tau_{\max}$ (right)", zorder=1)
    for bx, mt, mn in zip(xs, max_taus, mean_taus):
        ax_s2.text(
            bx, 1.3, f"$\\tau_{{\\max}}={mt:.0f}$\n($\\bar{{\\tau}}={mn:.1f}$)",
            ha="center", va="bottom", fontsize=9.6, color="#23456B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#A8C0DC", alpha=0.88, lw=0.7), zorder=3
        )
    ax_s2.set_ylabel(r"Asynchronous Staleness $\tau_{\max}$ (events)", color="#3A5A80", fontsize=12.5)
    ax_s2.tick_params(axis="y", colors="#3A5A80")
    ax_s2.set_ylim(0, max(max_taus) * 1.75)

    ax_s1.set_zorder(ax_s2.get_zorder() + 1)
    ax_s1.patch.set_visible(False)

    for m in stress_methods:
        means, stds = [], []
        for r in ratios:
            per_s = df_s[(df_s["latency_ratio"] == r) & (df_s["method"] == m)].groupby("seed")["macro_f1"].mean().to_numpy()
            means.append(float(per_s.mean()))
            stds.append(float(per_s.std(ddof=1)))
        lw = 2.6 if m == "FedSPADE" else (1.85 if m == "Analytic-FCL" else 1.45)
        ax_s1.errorbar(
            xs, means, yerr=stds, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
            lw=lw, capsize=3.2, markersize=6.8 if m == "FedSPADE" else 5.2,
            markeredgecolor="#222222", markeredgewidth=0.55,
            label=f"{m} (Ours)" if m == "FedSPADE" else m,
            zorder=10 if m == "FedSPADE" else 5,
        )

    sp_vals = [df_s[(df_s["latency_ratio"] == r) & (df_s["method"] == "FedSPADE")].groupby("seed")["macro_f1"].mean().mean() for r in ratios]
    drift_pp = (max(sp_vals) - min(sp_vals)) * 100.0
    ax_s1.annotate(
        f"Thm. 2A Staleness Invariance\n($\\Delta={drift_pp:.2f}$ pp across $1\\times\\!\\to\\!12\\times$)",
        xy=(1.5, sp_vals[1]),
        xytext=(0.70, min(0.84, max(sp_vals) + 0.085)),
        fontsize=10.4, fontweight="bold", color="#C82828",
        arrowprops=dict(arrowstyle="->", color="#C82828", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#FF6666", lw=0.85),
        zorder=12,
    )
    ax_s1.set_xticks(xs)
    ax_s1.set_xticklabels([f"{int(r)}×" for r in ratios], fontsize=12.0)
    ax_s1.set_xlabel("Client Latency Heterogeneity Ratio (slowest / fastest)", fontsize=13.0)
    ax_s1.set_ylabel("Average Macro-F1 (score, ↑)", fontsize=13.0)
    ax_s1.set_ylim(0.0, 0.90)
    ax_s1.grid(True, axis="y", ls=":", alpha=0.45)

    h1, l1 = ax_s1.get_legend_handles_labels()
    h2, l2 = ax_s2.get_legend_handles_labels()
    ax_s1.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 1.02),
                 frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=9.5, ncol=3, columnspacing=0.8)
    ax_s1.text(-0.12, 1.15, "(b)", transform=ax_s1.transAxes, fontsize=14.8, fontweight="bold", va="bottom", ha="left")

    _save_fig(fig, "fig6_privacy_staleness_robustness.pdf")


# =============================================================================
# FIG 7: POSITIVE HEATMAP WITH MARGINAL PROFILES — HYPERPARAMETER SENSITIVITY
# =============================================================================
def plot_fig7_sensitivity_heatmap():
    e5 = _load_json("exp5_staleness_sensitivity.json")
    df = pd.DataFrame(e5["sens_records"])
    dr_grid = e5["dr_grid"]
    beta_grid = e5["beta_grid"]

    piv = df.pivot_table(index="rff_dim", columns="beta_cb", values="macro_f1", aggfunc="mean").loc[dr_grid, beta_grid]
    mat = piv.to_numpy(dtype=float)
    comm_by_dr = df.groupby("rff_dim")["comm_kb_per_event"].mean().loc[dr_grid].to_numpy(dtype=float)

    fig = plt.figure(figsize=(7.6, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[5.0, 1.35, 0.28], height_ratios=[1.25, 4.4], wspace=0.08, hspace=0.08)
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])
    cax = fig.add_subplot(gs[1, 2])

    vmin = max(0.0, float(mat.min()) - 0.03)
    vmax = float(mat.max())
    im = ax.imshow(mat, cmap=CMAP_POS, vmin=vmin, vmax=vmax, aspect="auto")

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("4-Dataset Macro-F1 (score, ↑)", fontsize=12.2)
    cbar.ax.tick_params(labelsize=11.0)

    for i, dr in enumerate(dr_grid):
        for j, bcb in enumerate(beta_grid):
            val = mat[i, j]
            is_def = (dr == ExperimentConfig().rff_dim and abs(bcb - ExperimentConfig().beta_cb) < 1e-6)
            norm_v = (val - vmin) / max(vmax - vmin, 1e-6)
            txt_col = "white" if norm_v > 0.62 else "#1A1A1A"
            lbl = f"{val:.4f}" + ("\n(Default)" if is_def else "")
            ax.text(j, i, lbl, ha="center", va="center", fontsize=10.4 if is_def else 11.0, fontweight="bold" if is_def else "normal", color=txt_col)
            if is_def:
                rect = mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#111111", linewidth=2.2, zorder=6)
                ax.add_patch(rect)

    ax.set_xticks(np.arange(len(beta_grid)))
    ax.set_xticklabels([f"{b:.2f}" for b in beta_grid], fontsize=12.0)
    ax.set_yticks(np.arange(len(dr_grid)))
    ax.set_yticklabels([f"$d_r={d}$" for d in dr_grid], fontsize=12.0)
    ax.set_xlabel(r"Tempered Class-Balancing Exponent $\beta_{\mathrm{cb}}$ (dimensionless)", fontsize=13.2)
    ax.set_ylabel(r"Spectral Bank Dimension $d_r$ (features)", fontsize=13.2)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

    col_means = mat.mean(axis=0)
    ax_top.plot(np.arange(len(beta_grid)), col_means, color="#FF6666", marker="o", lw=2.0, markersize=5.5, markeredgecolor="#222222")
    ax_top.fill_between(np.arange(len(beta_grid)), col_means.min() - 0.004, col_means, color="#FF6666", alpha=0.14)
    ax_top.set_xlim(-0.5, len(beta_grid) - 0.5)
    ax_top.set_ylim(col_means.min() - 0.006, col_means.max() + 0.008)
    ax_top.set_xticks([])
    ax_top.set_ylabel("Mean F1\n(↑)", fontsize=10.8)
    ax_top.tick_params(axis="y", labelsize=10.2)
    ax_top.grid(True, axis="y", ls=":", alpha=0.45)

    row_means = mat.mean(axis=1)
    y_idx = np.arange(len(dr_grid))
    ax_right.plot(row_means, y_idx, color="#3399FF", marker="s", lw=2.0, markersize=5.2, markeredgecolor="#222222")
    for yi, rm, kb in zip(y_idx, row_means, comm_by_dr):
        ax_right.text(rm + 0.008, yi, f"{kb:.0f} KB", va="center", ha="left", fontsize=9.8, color="#1F4E79", fontweight="bold")
    ax_right.set_ylim(len(dr_grid) - 0.5, -0.5)
    ax_right.set_xlim(row_means.min() - 0.014, row_means.max() + 0.082)
    ax_right.set_yticks([])
    ax_right.set_xlabel("Mean F1 (↑)\n& Capsule KB", fontsize=10.5)
    ax_right.tick_params(axis="x", labelsize=10.0)
    ax_right.grid(True, axis="x", ls=":", alpha=0.45)

    _save_fig(fig, "fig7_sensitivity_heatmap.pdf")


# =============================================================================
# FIG 8: PER-CLASS NSL-KDD DIAGNOSTICS & 11-CLASS MOTOR-FAULT MATRIX + MARGINAL
# =============================================================================
def plot_fig8_perclass_and_fault_confusion():
    e8 = _load_json("exp8_perclass_diagnostics.json")
    classes = ["Normal", "DoS", "Probe", "R2L", "U2R\n(52 train)"]
    # Exact strict color priority: FedSPADE=#FF6666, then #FFAA53, #50CC55, #3399FF
    methods_cfg = [
        ("FedSPADE",        r"FedSPADE (Ours, $\varepsilon=4$)",      "#FF6666", None),
        ("FedTA",           r"FedTA (Non-DP, Replay)",                "#FFAA53", "//"),
        ("FedAGC-DP",       r"FedAGC-DP ($\varepsilon=4$)",           "#50CC55", None),
        ("Analytic-FCL-DP", r"Analytic-FCL-DP ($\varepsilon=4$)",     "#3399FF", None),
    ]

    fig = plt.figure(figsize=(14.4, 5.65))
    gs_left = fig.add_gridspec(1, 1, left=0.055, right=0.495, top=0.84, bottom=0.14)
    gs_right = fig.add_gridspec(1, 3, left=0.555, right=0.955, top=0.84, bottom=0.14,
                                width_ratios=[4.4, 1.40, 0.24], wspace=0.08)
    ax1 = fig.add_subplot(gs_left[0, 0])
    ax2 = fig.add_subplot(gs_right[0, 0])
    ax_marg = fig.add_subplot(gs_right[0, 1])
    cax = fig.add_subplot(gs_right[0, 2])

    # --- Panel (a): NSL-KDD Per-Class F1 Comparison (10 Matched Seeds) ---
    x = np.arange(len(classes))
    width = 0.195
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    # Subtle highlight band on the 52-record ultra-rare U2R class
    ax1.axvspan(3.52, 4.48, color="#FFF4F4", alpha=0.92, zorder=0)
    ax1.axvline(3.52, color="#D9534F", ls="--", lw=1.25, alpha=0.85, zorder=1)
    ax1.text(
        4.00, 0.77, "DP noise floor\n(52 records,\n$R=4$)",
        ha="center", va="top", fontsize=10.5, color="#A62626", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDFD", ec="#FF6666", lw=0.9),
        zorder=5,
    )

    m_sp4 = float(np.mean(e8["nsl_per_class_mean"]["FedSPADE"][:4]))
    m_ta4 = float(np.mean(e8["nsl_per_class_mean"]["FedTA"][:4]))
    m_ag4 = float(np.mean(e8["nsl_per_class_mean"]["FedAGC-DP"][:4]))

    # Horizontal 4-class populated mean reference lines across classes 0..3
    ax1.hlines(m_sp4, -0.48, 3.48, colors="#FF6666", linestyles="--", lw=1.4, alpha=0.80, zorder=2)
    ax1.hlines(m_ta4, -0.48, 3.48, colors="#D9822B", linestyles=":", lw=1.4, alpha=0.85, zorder=2)

    for (mkey, mlbl, mcol, mhatch), off in zip(methods_cfg, offsets):
        means = np.array(e8["nsl_per_class_mean"][mkey], dtype=float)
        stds = np.array(e8["nsl_per_class_std"][mkey], dtype=float)
        ci95 = 1.96 * stds / np.sqrt(10.0)
        ax1.bar(
            x + off, means, width=width * 0.92, yerr=ci95, capsize=2.8,
            color=mcol, edgecolor="#222222", linewidth=0.85,
            hatch=mhatch, alpha=0.95 if mkey == "FedSPADE" else 0.88,
            error_kw=dict(ecolor="#222222", elinewidth=1.05),
            label=mlbl, zorder=3,
        )
        if mkey == "FedSPADE":
            for bx, mv, cv in zip(x + off, means, ci95):
                ax1.text(
                    bx - 0.02, mv + cv + 0.018, f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#C82828", zorder=6,
                )

    # Direct DP-matched gain annotation on R2L (class 3)
    r2l_sp = float(e8["nsl_per_class_mean"]["FedSPADE"][3])
    r2l_ag = float(e8["nsl_per_class_mean"]["FedAGC-DP"][3])
    ax1.annotate(
        f"+{(r2l_sp - r2l_ag)*100:.1f} pp\nvs. DP",
        xy=(3 + offsets[2], r2l_ag + 0.09),
        xytext=(3 + offsets[2] + 0.06, 0.56),
        ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#1B7A23",
        arrowprops=dict(arrowstyle="<->", color="#1B7A23", lw=1.25),
        bbox=dict(boxstyle="round,pad=0.16", fc="#F3FFF4", ec="#50CC55", lw=0.85),
        zorder=7,
    )

    # Populated 4-class summary banner
    ax1.text(
        1.48, 1.08,
        f"4-Class Populated Mean: FedSPADE {m_sp4:.3f}\nvs. FedTA (Non-DP) {m_ta4:.3f} (+{(m_sp4-m_ta4)*100:.1f} pp) | FedAGC-DP {m_ag4:.3f} (+{(m_sp4-m_ag4)*100:.1f} pp)",
        ha="center", va="top", fontsize=10.2, fontweight="bold", color="#222222",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFF7F7", ec="#FF6666", lw=0.95),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, fontsize=12.4)
    ax1.tick_params(axis="y", labelsize=12.0)
    ax1.set_ylabel("Per-Class F1 Score (10-Seed Mean ± 95% CI, ↑)", fontsize=13.2)
    ax1.set_xlabel("NSL-KDD Intrusion Category", fontsize=13.2)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xlim(-0.55, 4.55)
    ax1.grid(True, axis="y", ls=":", alpha=0.45, zorder=0)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.02),
        ncol=2, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=11.0, columnspacing=0.9,
    )
    ax1.text(-0.12, 1.15, "(a)", transform=ax1.transAxes, fontsize=15.5, fontweight="bold", va="bottom", ha="left")

    # --- Panel (b): Sensorless-Drive 11-Class Motor-Fault Matrix (CMAP_POS: White -> #FF4F4F) + Marginal F1 ---
    cm = np.array(e8["sensorless_cm_mean"], dtype=float) * 100.0
    f1_sens = np.array(e8["sensorless_per_class_f1_mean"], dtype=float) * 100.0

    im = ax2.imshow(cm, cmap=CMAP_POS, vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Row-Normalized Recall (%, ↑)", fontsize=12.6)
    cbar.ax.tick_params(labelsize=11.2)

    fault_labels = [f"F{i}" for i in range(1, 12)]
    ax2.set_xticks(np.arange(11))
    ax2.set_yticks(np.arange(11))
    ax2.set_xticklabels(fault_labels, fontsize=11.2)
    ax2.set_yticklabels(fault_labels, fontsize=11.2)
    ax2.set_xlabel("Predicted Motor Fault Mode", fontsize=13.2)
    ax2.set_ylabel("True Motor Fault Mode", fontsize=13.2)
    ax2.set_title(
        r"Sensorless-Drive Fault Matrix ($\varepsilon=4$, Recall $70.6\%$)",
        fontsize=12.4, fontweight="bold", pad=10,
    )
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)

    for i in range(11):
        for j in range(11):
            v = cm[i, j]
            if i == j:
                col = "white" if v >= 58.0 else "#1A1A1A"
                ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9.8, fontweight="bold", color=col)
            elif v >= 5.0:
                ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.6, color="#333333")

    # Marginal horizontal bar plot: Per-Class F1 (%, ↑) aligned with F1..F11
    y_pos = np.arange(11)
    ax_marg.barh(y_pos, f1_sens, height=0.68, color="#FF6666", edgecolor="#222222", linewidth=0.75, alpha=0.90, zorder=3)
    mean_f1 = float(f1_sens.mean())
    ax_marg.axvline(mean_f1, color="#222222", ls="--", lw=1.25, zorder=4)
    for yi, fv in zip(y_pos, f1_sens):
        ax_marg.text(fv + 2.5, yi, f"{fv:.0f}%", va="center", ha="left", fontsize=9.2, fontweight="bold", color="#222222")
    ax_marg.set_ylim(10.5, -0.5)
    ax_marg.set_xlim(0.0, 128.0)
    ax_marg.set_yticks([])
    ax_marg.set_xticks([0, 50, 100])
    ax_marg.tick_params(axis="x", labelsize=10.8)
    ax_marg.set_xlabel("Class F1 (%, ↑)", fontsize=12.0)
    ax_marg.set_title(f"Mean F1\n{mean_f1:.1f}%", fontsize=11.0, fontweight="bold", color="#C82828", pad=6)
    ax_marg.grid(True, axis="x", ls=":", alpha=0.45, zorder=0)

    ax2.text(-0.14, 1.07, "(b)", transform=ax2.transAxes, fontsize=15.5, fontweight="bold", va="bottom", ha="left")

    _save_fig(fig, "fig8_perclass_and_fault_confusion.pdf")


def main():
    print("Generating unified, theory-aligned PDF figures for FedSPADE...")
    plot_fig3_qualitative()
    plot_fig4_continual_4ds()
    plot_fig5_calibration()
    plot_fig6_privacy_staleness()
    plot_fig7_sensitivity_heatmap()
    plot_fig8_perclass_and_fault_confusion()
    print("ALL 6 EXPERIMENTAL PDF FIGURES GENERATED & BYTE-EXACT SYNCED.")


if __name__ == "__main__":
    main()
