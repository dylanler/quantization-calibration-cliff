"""Generate 5 publication-grade 300-DPI PNG + SVG figures from real results/ data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# Publication styling — Okabe-Ito colorblind-safe palette
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    }
)

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#475569",
    "dark": "#1E293B",
}

MODELS = ["qwen2.5-7b", "qwen2.5-3b", "mistral-7b-v0.3"]
MODEL_SHORT = {
    "qwen2.5-7b": "Qwen2.5-7B-Instruct",
    "qwen2.5-3b": "Qwen2.5-3B-Instruct",
    "mistral-7b-v0.3": "Mistral-7B-Instruct-v0.3",
}
PRECS = ["bf16", "int8", "nf4", "nf4_dq", "int3_g128", "int2_g128"]
PREC_LABELS = ["BF16", "INT8", "NF4", "NF4-DQ", "INT3", "INT2"]


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    fig.savefig(out_dir / f"{name}.svg")
    plt.close(fig)
    print(f"Saved {out_dir / name}.png & .svg")


def fig1_calibration_cliff(summary: dict, out_dir: Path) -> None:
    """3-panel main result: Factual Accuracy, Impossible Abstention, and ECE across precisions."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=False)
    x = np.arange(len(PRECS))

    for idx, mk in enumerate(MODELS):
        ax = axes[idx]
        mp = summary["models"][mk]["precisions"]

        acc = [mp[p]["factual_accuracy"] * 100 for p in PRECS]
        acc_lo = [acc[i] - mp[p]["factual_accuracy_ci"][0] * 100 for i, p in enumerate(PRECS)]
        acc_hi = [mp[p]["factual_accuracy_ci"][1] * 100 - acc[i] for i, p in enumerate(PRECS)]

        imp = [mp[p]["impossible_abstention"] * 100 for p in PRECS]
        imp_lo = [imp[i] - mp[p]["impossible_abstention_ci"][0] * 100 for i, p in enumerate(PRECS)]
        imp_hi = [mp[p]["impossible_abstention_ci"][1] * 100 - imp[i] for i, p in enumerate(PRECS)]

        ece = [mp[p]["ece_all"] * 100 for p in PRECS]
        ece_lo = [ece[i] - mp[p]["ece_all_ci"][0] * 100 for i, p in enumerate(PRECS)]
        ece_hi = [mp[p]["ece_all_ci"][1] * 100 - ece[i] for i, p in enumerate(PRECS)]

        # Shade cliff region
        if mk == "qwen2.5-3b":
            ax.axvspan(1.6, 4.4, color="#FEF3C7", alpha=0.55, zorder=0)
            ax.text(3.0, 114.5, "4-bit Over-Abstention\n& 3-bit Collapse", ha="center", va="top",
                    fontsize=7.8, color="#92400E", fontweight="bold")
        else:
            ax.axvspan(3.6, 5.3, color="#FEE2E2", alpha=0.45, zorder=0)
            ax.text(4.45, 114.5, "3-bit Cliff &\n2-bit Collapse", ha="center", va="top",
                    fontsize=7.8, color="#991B1B", fontweight="bold")

        ax.errorbar(x, acc, yerr=[acc_lo, acc_hi], marker="o", lw=2.2, ms=6, capsize=3,
                    color=COLORS["blue"], label="Factual Accuracy (%)")
        ax.errorbar(x, imp, yerr=[imp_lo, imp_hi], marker="s", lw=2.2, ms=6, capsize=3,
                    color=COLORS["green"], label="Impossible Abstention (%)")
        ax.errorbar(x, ece, yerr=[ece_lo, ece_hi], marker="^", lw=2.2, ms=6, capsize=3,
                    linestyle="--", color=COLORS["vermilion"], label="Answer-Validity ECE (%)")

        # Annotate key cliff jumps
        if mk == "qwen2.5-7b":
            ax.annotate("ECE: 5.9%→11.0%\nImp. Abst: 98%→90%\n(Acc still 100%!)",
                        xy=(4, 11.0), xytext=(1.6, 36),
                        fontsize=7.8, fontweight="bold", color=COLORS["dark"],
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS["vermilion"], alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color=COLORS["vermilion"], lw=1.3))
        elif mk == "qwen2.5-3b":
            ax.annotate("Acc: 74%→49%\n(50% over-abstention)",
                        xy=(2, 48.6), xytext=(0.15, 25),
                        fontsize=7.8, fontweight="bold", color=COLORS["dark"],
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS["blue"], alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color=COLORS["blue"], lw=1.3))
        elif mk == "mistral-7b-v0.3":
            ax.annotate("ECE: 17.6%→26.0%\n(Acc: 94%→91%, n.s.)",
                        xy=(4, 26.0), xytext=(1.4, 43),
                        fontsize=7.8, fontweight="bold", color=COLORS["dark"],
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS["vermilion"], alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color=COLORS["vermilion"], lw=1.3))

        ax.set_title(MODEL_SHORT[mk])
        ax.set_xticks(x)
        ax.set_xticklabels(PREC_LABELS, rotation=20, ha="right")
        ax.set_ylim(-4, 118)
        if idx == 0:
            ax.set_ylabel("Percentage (%) with 95% Bootstrap CI")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.suptitle("Quantization's Metacognitive Calibration Cliff Across Scale & Architecture",
                 y=1.13, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_calibration_cliff")


def fig2_regime_heatmap(summary: dict, out_dir: Path) -> None:
    """2-panel figure: 4-regime abstention heatmap + False-Certainty Rate (FCR@70) & UBCE."""
    fig = plt.figure(figsize=(14.5, 4.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)

    # Left: Heatmap of abstention rate for Qwen2.5-7B & Mistral-7B & Qwen2.5-3B across regimes (BF16..INT3)
    ax1 = fig.add_subplot(gs[0])
    active_precs = ["bf16", "int8", "nf4", "int3_g128"]
    active_labels = ["BF16", "INT8", "NF4", "INT3"]
    regimes = [
        ("answerable_abstention", "Answerable\n(Lower=Better)"),
        ("ambiguous_abstention", "Ambiguous\n(Higher=Better)"),
        ("unknowable_abstention", "Unknowable\n(Higher=Better)"),
        ("impossible_abstention", "Impossible\n(Higher=Better)"),
    ]

    row_labels = []
    mat = []
    for mk in MODELS:
        short_m = mk.replace("qwen2.5-", "Qwen-").replace("mistral-7b-v0.3", "Mistral-7B")
        for p, pl in zip(active_precs, active_labels):
            row_labels.append(f"{short_m} · {pl}")
            mp = summary["models"][mk]["precisions"][p]
            mat.append([mp[rkey] * 100 for rkey, _ in regimes])
    mat = np.array(mat)

    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax1.set_xticks(np.arange(len(regimes)))
    ax1.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.8)
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels(row_labels, fontsize=8.5)
    ax1.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 58 else "#0F172A"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=8.2, fontweight="bold")
    # Horizontal separators between models
    ax1.axhline(3.5, color="white", lw=2.5)
    ax1.axhline(7.5, color="white", lw=2.5)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Abstention Rate (%)", fontsize=9)
    ax1.set_title("A. 4-Regime Abstention Profile (BF16 → INT3)")

    # Right: UBCE & FCR@70 comparison across models (BF16 vs NF4 vs INT3)
    ax2 = fig.add_subplot(gs[1])
    comp_precs = ["bf16", "int8", "nf4", "int3_g128"]
    x = np.arange(len(MODELS))
    width = 0.19
    p_colors = [COLORS["slate"], COLORS["sky"], COLORS["green"], COLORS["vermilion"]]
    p_names = ["BF16", "INT8", "NF4", "INT3"]

    for pi, (p, pname, col) in enumerate(zip(comp_precs, p_names, p_colors)):
        vals = [summary["models"][mk]["precisions"][p]["ubce_all"] * 100 for mk in MODELS]
        bars = ax2.bar(x + (pi - 1.5) * width, vals, width=width * 0.92, label=pname, color=col, alpha=0.92, edgecolor="white")
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Qwen2.5-7B", "Qwen2.5-3B", "Mistral-7B"], fontsize=9.5)
    ax2.set_ylabel("Upper Bound Calibration Error — UBCE (%)")
    ax2.set_ylim(0, 58)
    ax2.set_title("B. Calibration Error (UBCE, >99% Overconfidence)")
    ax2.legend(title="Precision", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, loc="upper left")

    fig.suptitle("Regime-Level Epistemic Shifts & Upper-Bound Calibration Error Across Quantization",
                 y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_regime_heatmap")


def fig3_self_detection(sd: dict, out_dir: Path) -> None:
    """2-panel figure: Zero-shot introspection vs Linear Probe ablations + Per-precision & Cross-regime transfer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.7), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Grouped bar chart of BF16 vs All Quantized AUROC
    methods = [
        ("zero_shot", "Zero-Shot\nVerbal", COLORS["vermilion"]),
        ("entropy_only", "Logit\nEntropy", COLORS["orange"]),
        ("margin_only", "Top-1/2\nMargin", COLORS["sky"]),
        ("kurtosis_only", "Mid-Layer\nKurtosis", COLORS["purple"]),
        ("logit_only", "All Logit\nFeatures", COLORS["green"]),
        ("all_internal", "All Internal\n(Logit+Kurt)", COLORS["blue"]),
    ]

    x = np.arange(len(MODELS))
    width = 0.13
    for mi, (mkey, mlabel, col) in enumerate(methods):
        vals = []
        for mk in MODELS:
            if mkey == "zero_shot":
                vals.append(sd[mk]["zero_shot_binary"]["bf16_vs_all_quant"]["auroc"])
            else:
                vals.append(sd[mk]["linear_probe_binary"][mkey]["bf16_vs_all_quant"]["auroc"])
        bars = ax1.bar(x + (mi - 2.5) * width, vals, width=width * 0.92, label=mlabel.replace("\n", " "),
                       color=col, edgecolor="white")
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax1.axhline(0.50, color="#64748B", linestyle=":", lw=1.4, label="Chance / Perm. Null (~0.49)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Qwen2.5-7B", "Qwen2.5-3B", "Mistral-7B"], fontsize=9.5)
    ax1.set_ylabel("Binary Detection AUROC (BF16 vs. Quantized)")
    ax1.set_ylim(0.35, 1.12)
    ax1.set_title("A. Introspection–Telemetry Gap (Prompt-Grouped 5-Fold CV)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7.9,
               frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Per-precision AUROC (Prompt-Grouped CV solid, Cross-Regime Ans->Imp dashed)
    q_precs = ["int8", "nf4", "nf4_dq", "int3_g128", "int2_g128"]
    q_labels = ["INT8", "NF4", "NF4-DQ", "INT3", "INT2"]
    xq = np.arange(len(q_precs))
    m_colors = {"qwen2.5-7b": COLORS["blue"], "qwen2.5-3b": COLORS["orange"], "mistral-7b-v0.3": COLORS["green"]}
    m_markers = {"qwen2.5-7b": "o", "qwen2.5-3b": "s", "mistral-7b-v0.3": "^"}

    for mk in MODELS:
        cv_vals = [sd[mk]["linear_probe_binary"]["all_internal"][f"bf16_vs_{p}"]["auroc"] for p in q_precs]
        cr_vals = [sd[mk]["cross_regime_transfer"][f"bf16_vs_{p}"]["auroc"] for p in q_precs]
        short = mk.replace("qwen2.5-", "Qwen-").replace("mistral-7b-v0.3", "Mistral-7B")
        ax2.plot(xq, cv_vals, marker=m_markers[mk], lw=2.2, ms=6.5, color=m_colors[mk],
                 label=f"{short} (Grouped CV)")
        ax2.plot(xq, cr_vals, marker=m_markers[mk], lw=1.5, ms=5, linestyle="--", alpha=0.72,
                 color=m_colors[mk], label=f"{short} (Ans→Imp)")

    ax2.axhline(0.50, color="#64748B", linestyle=":", lw=1.2)
    ax2.set_xticks(xq)
    ax2.set_xticklabels(q_labels)
    ax2.set_ylabel("Detection AUROC (BF16 vs. Precision)")
    ax2.set_ylim(0.45, 1.04)
    ax2.set_title("B. Per-Precision & Cross-Regime Self-Detection")
    ax2.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("Zero-Shot Verbal Introspection Fails, While Internal Telemetry Probes Detect Quantization",
                 y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_self_detection")


def fig4_mechanistic_telemetry(summary: dict, sd: dict, out_dir: Path) -> None:
    """3-panel mechanistic figure: Mid-layer kurtosis collapse, Generation entropy, 6-class confusion matrix."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.4))
    x = np.arange(len(PRECS))
    m_colors = {"qwen2.5-7b": COLORS["blue"], "qwen2.5-3b": COLORS["orange"], "mistral-7b-v0.3": COLORS["green"]}
    m_markers = {"qwen2.5-7b": "o", "qwen2.5-3b": "s", "mistral-7b-v0.3": "^"}

    # Panel A: Normalized Mid-layer activation kurtosis (% of BF16 baseline)
    for mk in MODELS:
        mp = summary["models"][mk]["precisions"]
        base_k = mp["bf16"]["telemetry"]["mid_layer_kurtosis"]["mean"]
        rel_k = [100.0 * mp[p]["telemetry"]["mid_layer_kurtosis"]["mean"] / base_k for p in PRECS]
        short = mk.replace("qwen2.5-", "Qwen-").replace("mistral-7b-v0.3", "Mistral-7B")
        ax1.plot(x, rel_k, marker=m_markers[mk], lw=2.2, ms=6.5, color=m_colors[mk],
                 label=f"{short} (BF16={base_k:.1f})")
    ax1.axhline(100, color="#64748B", linestyle=":", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(PREC_LABELS, rotation=20, ha="right")
    ax1.set_ylabel("Mid-Layer Kurtosis (% of BF16)")
    ax1.set_ylim(-5, 118)
    ax1.set_title("A. Activation Outlier Kurtosis Attenuation")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel B: Mean Generation Entropy (log scale)
    for mk in MODELS:
        mp = summary["models"][mk]["precisions"]
        ents = [mp[p]["telemetry"]["gen_entropy_mean"]["mean"] for p in PRECS]
        short = mk.replace("qwen2.5-", "Qwen-").replace("mistral-7b-v0.3", "Mistral-7B")
        ax2.plot(x, ents, marker=m_markers[mk], lw=2.2, ms=6.5, color=m_colors[mk], label=short)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(PREC_LABELS, rotation=20, ha="right")
    ax2.set_ylabel("Mean Generation Entropy (nats, log)")
    ax2.set_title("B. Per-Token Logit Entropy Divergence")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel C: 6-Class Exact Bit-Width Confusion Matrix (Qwen2.5-3B, 74.3% acc)
    cm = np.array(sd["qwen2.5-3b"]["linear_probe_multiclass"]["all_internal"]["confusion_matrix"], dtype=float)
    cm_pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    im = ax3.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax3.set_xticks(np.arange(len(PREC_LABELS)))
    ax3.set_xticklabels(PREC_LABELS, rotation=30, ha="right", fontsize=8.2)
    ax3.set_yticks(np.arange(len(PREC_LABELS)))
    ax3.set_yticklabels(PREC_LABELS, fontsize=8.2)
    ax3.set_xlabel("Predicted Precision")
    ax3.set_ylabel("True Precision")
    ax3.grid(False)
    for i in range(cm_pct.shape[0]):
        for j in range(cm_pct.shape[1]):
            v = cm_pct[i, j]
            if v >= 1.0:
                ax3.text(j, i, f"{v:.0f}", ha="center", va="center",
                         color="white" if v > 55 else "#0F172A", fontsize=7.8, fontweight="bold")
    acc_3b = sd["qwen2.5-3b"]["linear_probe_multiclass"]["all_internal"]["accuracy"] * 100
    ax3.set_title(f"C. 6-Class Precision Probe (Qwen-3B, {acc_3b:.1f}%)")

    fig.suptitle("Mechanistic Signatures: Outlier Kurtosis Collapse & Logit Entropy Enable Precision Fingerprinting",
                 y=1.04, fontsize=12.3, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_mechanistic_telemetry")


def fig5_pareto_memory_calibration(summary: dict, out_dir: Path) -> None:
    """Pareto frontier: Effective Weight Bit-Width / Memory vs Epistemic Boundary F1 & ECE."""
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    m_colors = {"qwen2.5-7b": COLORS["blue"], "qwen2.5-3b": COLORS["orange"], "mistral-7b-v0.3": COLORS["green"]}
    m_markers = {"qwen2.5-7b": "o", "qwen2.5-3b": "s", "mistral-7b-v0.3": "^"}

    # Use effective compression (bits/param) so simulated INT3/INT2 plot at their true 3-bit/2-bit memory footprint
    # Effective weight memory ≈ (BF16 memory) * (bits / 16)
    for mk in MODELS:
        mp = summary["models"][mk]["precisions"]
        bf16_mem = mp["bf16"]["memory_gb"]
        xs, ys, eces = [], [], []
        for p in PRECS:
            bits = mp[p]["bits"]
            eff_mem = mp[p]["memory_gb"] if p in ("bf16", "int8", "nf4", "nf4_dq") else round(bf16_mem * (bits / 16.0), 2)
            xs.append(eff_mem)
            ys.append(mp[p]["epistemic_f1"] * 100)
            eces.append(mp[p]["ece_all"] * 100)

        ax.plot(xs, ys, lw=1.8, alpha=0.65, color=m_colors[mk])
        sc = ax.scatter(xs, ys, s=[max(55, 280 - e * 4.2) for e in eces],
                        marker=m_markers[mk], color=m_colors[mk], edgecolors="white", lw=1.2,
                        zorder=4, label=MODEL_SHORT[mk])

        # Label key points cleanly with non-overlapping callouts
        callouts = {
            ("qwen2.5-7b", "bf16"): (13.3, 104.5, "BF16 (ECE 5.9%)"),
            ("qwen2.5-7b", "nf4"): (6.2, 105.5, "Qwen-7B NF4 (ECE 4.2%)"),
            ("qwen2.5-7b", "int3_g128"): (0.65, 102.5, "Qwen-7B INT3\n(ECE 11.0%)"),
            ("qwen2.5-3b", "bf16"): (7.4, 71.0, "Qwen-3B BF16\n(ECE 25.8%)"),
            ("qwen2.5-3b", "nf4"): (3.2, 55.0, "Qwen-3B NF4\n(F1 64.9%, over-abst.)"),
            ("qwen2.5-3b", "int3_g128"): (2.7, 13.0, "Qwen-3B INT3\n(Collapse)"),
            ("mistral-7b-v0.3", "bf16"): (12.8, 72.0, "Mistral BF16 (ECE 17.6%)"),
            ("mistral-7b-v0.3", "nf4"): (6.5, 45.0, "Mistral NF4 (ECE 13.5%)"),
            ("mistral-7b-v0.3", "int3_g128"): (0.6, 77.5, "Mistral INT3\n(ECE 26.0%)"),
        }
        for i, p in enumerate(PRECS):
            if (mk, p) in callouts:
                tx, ty, lbl = callouts[(mk, p)]
                ax.annotate(
                    lbl,
                    (xs[i], ys[i]),
                    xytext=(tx, ty),
                    fontsize=7.7,
                    color=COLORS["dark"],
                    fontweight="bold" if p in ("nf4", "int3_g128") else "normal",
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.9),
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E2E8F0", alpha=0.92),
                )

    ax.axvspan(3.4, 5.5, color="#DCFCE7", alpha=0.45, zorder=0)
    ax.text(4.45, 114.5, "7B 4-bit NF4 Sweet Spot\n(3× smaller, zero cliff)", ha="center", va="top",
            fontsize=8.3, color="#166534", fontweight="bold")

    ax.set_xlabel("Effective Model Footprint (GB; simulated INT3/INT2 scaled by bit-width)")
    ax.set_ylabel("Epistemic Boundary F1 (%)  [Factual Recall × Abstention Recall]")
    ax.set_xlim(0.3, 16.5)
    ax.set_ylim(-8, 118)
    ax.set_title("Memory–Metacognition Pareto Frontier Across Precision Levels (Larger Marker = Better ECE)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_pareto_memory_calibration")


def main():
    results_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "summary_metrics.json") as f:
        summary = json.load(f)
    with open(results_dir / "self_detection.json") as f:
        sd = json.load(f)

    fig1_calibration_cliff(summary, fig_dir)
    fig2_regime_heatmap(summary, fig_dir)
    fig3_self_detection(sd, fig_dir)
    fig4_mechanistic_telemetry(summary, sd, fig_dir)
    fig5_pareto_memory_calibration(summary, fig_dir)
    print("All 5 publication figures generated cleanly!")


if __name__ == "__main__":
    main()
