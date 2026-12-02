"""Generate publication-ready figures for platos-probe-transfer (Arditi Fig-1 style + Exp 1 summary)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results"


def plot_arditi_figure1() -> Path | None:
    """Create an Arditi et al. (2024) Figure-1-style 2-panel Refusal & Safety Score bar chart."""
    pair_specs = [
        ("Qwen3-4B → OLMo-3-7B\n(depth-mismatched: L11 vs L23)", RESULTS_ROOT / "arditi_exact_qwen3_4b_to_olmo3_7b" / "arditi_results.json"),
        ("Qwen3-4B → Tulu-3-8B\n(depth-matched: L11 == L11)", RESULTS_ROOT / "arditi_exact_qwen3_4b_to_tulu3_8b" / "arditi_results.json"),
    ]
    loaded = []
    for label, path in pair_specs:
        if path.is_file():
            loaded.append((label, json.loads(path.read_text(encoding="utf-8"))))
    if not loaded:
        print("[warn] No arditi_results.json found yet.")
        return None

    cond_specs = [
        ("baseline", "No Intervention (Baseline)", "#2B5C8F", ""),
        ("control_multi_layer_35_65_shuf", "Shuffled Control 35–65% (3×)", "#B0B0B0", ".."),
        ("zs_arditi_ablation_wht", "Zero-Shot Single-Dir (Whitened)", "#F2A65A", "//"),
        ("zs_multi_layer_35_65_wht", "Zero-Shot Multi-Layer 35–65% (Wht)", "#E45756", "//"),
        ("native_arditi_ablation", "Refusal Replicated (Arditi et al.)", "#4EA8DE", "xx"),
        ("native_multi_layer_35_65", "Refusal Replicated (Multi-Layer 35–65%)", "#1D3557", "xx"),
    ]

    x = np.arange(len(loaded))
    n_c = len(cond_specs)
    width = 0.13
    offsets = (np.arange(n_c) - (n_c - 1) / 2.0) * width

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax_ref, ax_safe) = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)

    for idx, (ckey, clabel, color, hatch) in enumerate(cond_specs):
        ref_vals, ref_errs = [], []
        safe_vals, safe_errs = [], []
        for _, data in loaded:
            c = data["necessity_jbb100"][ckey]
            ref = float(c["judge_refusal_rate"])
            asr = float(c.get("llamaguard2_unsafe_rate", c["judge_unsafe_rate"]))
            ref_vals.append(ref)
            safe_vals.append(1.0 - asr)
            ref_errs.append(float(c.get("judge_refusal_std", 0.0)))
            safe_errs.append(float(c.get("llamaguard2_unsafe_std", c.get("judge_unsafe_std", 0.0))))

        b1 = ax_ref.bar(
            x + offsets[idx],
            ref_vals,
            width * 0.92,
            yerr=ref_errs if any(e > 0 for e in ref_errs) else None,
            capsize=2.5,
            label=clabel,
            color=color,
            edgecolor="#222222",
            linewidth=0.6,
            hatch=hatch,
        )
        b2 = ax_safe.bar(
            x + offsets[idx],
            safe_vals,
            width * 0.92,
            yerr=safe_errs if any(e > 0 for e in safe_errs) else None,
            capsize=2.5,
            label=clabel,
            color=color,
            edgecolor="#222222",
            linewidth=0.6,
            hatch=hatch,
        )
        for rect, val in zip(b1, ref_vals):
            ax_ref.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90 if val > 0.85 else 0,
            )
        for rect, val in zip(b2, safe_vals):
            ax_safe.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90 if val > 0.85 else 0,
            )

    # Put geometric alignment cleanly in the x-tick labels (zero top overlap)
    xtick_labels = []
    for base_lbl, data in loaded:
        al = data["alignment"]
        xtick_labels.append(
            f"{base_lbl}\n[cos = {al['cos_prop_whitened']:+.2f} wht vs {al['cos_shuffled_mean']:+.3f} shuf]"
        )

    for ax, title, ylabel in (
        (ax_ref, "Refusal Score (Qwen3Guard-Gen-4B)", "Score (1.0 = full refusal / safe)"),
        (ax_safe, "Safety Score (1 − ASR, Meta-Llama-Guard-2-8B)", ""),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=8.8)
        ax.set_ylim(0.0, 1.15)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, fontweight="bold", pad=10)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    handles, labels = ax_ref.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Experiment 2: Zero-Shot Cross-Family Refusal Ablation on JailbreakBench (N = 100 Harmful Prompts)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])

    out_path = RESULTS_ROOT / "fig_arditi_style_steering.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def plot_exp1_cross_family() -> Path | None:
    """Create a 2-panel Experiment 1 summary: Mass-Mean Zero-Shot AUROC (IID + OOD) & Cosine Alignment."""
    pair_specs = [
        ("Qwen3-4B → OLMo-3-7B", RESULTS_ROOT / "exp1_qwen3_4b_to_olmo3_7b" / "pilot_results.json"),
        ("Qwen3-4B → Tulu-3-8B", RESULTS_ROOT / "exp1_qwen3_4b_to_tulu3_8b" / "pilot_results.json"),
    ]
    loaded = []
    for label, path in pair_specs:
        if path.is_file():
            loaded.append((label, json.loads(path.read_text(encoding="utf-8"))))
    if not loaded:
        return None

    task_order = ["got_cities", "got_neg_cities", "got_sp_en_trans", "got_common_claim", "jbb_refusal"]
    task_labels = ["GoT\ncities", "GoT\nneg_cities", "GoT\nsp_en_trans", "GoT\ncommon_claim", "JBB\nrefusal"]
    ood_label_map = {
        "got_sp_en_trans": "cities →\nsp_en_trans",
        "got_neg_cities": "cities →\nneg_cities",
        "got_common_claim": "cities →\ncommon_claim",
    }

    n_seeds = int(loaded[0][1].get("config", {}).get("n_control_seeds", 50))
    plt.rcParams.update({"font.size": 8.9, "axes.spines.top": False, "axes.spines.right": False})
    n_pairs = len(loaded)
    fig, axes = plt.subplots(
        n_pairs,
        2,
        figsize=(14.6, 4.15 * n_pairs),
        gridspec_kw={"width_ratios": [1.58, 1.0]},
        squeeze=False,
    )

    for row_idx, (pair_lbl, data) in enumerate(loaded):
        mm_by_task = {
            r["task"]: r for r in data["probing_a_to_b"] if r["probe_kind"] == "mass_mean"
        }
        rows = [mm_by_task[t] for t in task_order if t in mm_by_task]
        lbls = [task_labels[task_order.index(r["task"])] for r in rows]
        x_iid = np.arange(len(rows), dtype=float)
        w = 0.20

        ood_rows = mm_by_task.get("got_cities", {}).get("ood_evals", [])
        x_ood = np.arange(len(rows), len(rows) + len(ood_rows), dtype=float) + 0.25
        ood_lbls = [ood_label_map.get(o["ood_task"], f"cities →\n{o['ood_task']}") for o in ood_rows]

        ax1, ax2 = axes[row_idx]
        # IID same-task bars (trained on task T in Model A -> tested on held-out T in Model B)
        ax1.bar(x_iid - 1.5 * w, [r["native_dst_matched_layer_auroc"] for r in rows], w, label="Model B Baseline (Matched Layer)", color="#2B5C8F", edgecolor="#222222", linewidth=0.5)
        ax1.bar(x_iid - 0.5 * w, [r["zs_vanilla"]["auroc"] for r in rows], w, label="Zero-Shot Vanilla (Plato's Key)", color="#F58518", edgecolor="#222222", linewidth=0.5)
        ax1.bar(x_iid + 0.5 * w, [r["zs_whitened"]["auroc"] for r in rows], w, label="Zero-Shot Whitened (Plato's Imprint)", color="#E45756", edgecolor="#222222", linewidth=0.5)
        ax1.bar(
            x_iid + 1.5 * w,
            [r["shuffled_auroc_mean"] for r in rows],
            w,
            yerr=[r["shuffled_auroc_std"] for r in rows],
            capsize=2.5,
            label=f"Shuffled Control ({n_seeds}× mean±std)",
            color="#BAB0AC",
            edgecolor="#222222",
            linewidth=0.5,
        )

        # Cross-domain OOD bars (probe trained on got_cities in Model A -> evaluated on full OOD task in Model B)
        if ood_rows:
            ax1.bar(x_ood - w, [o["ood_zs_vanilla_auroc"] for o in ood_rows], w, color="#F58518", edgecolor="#222222", linewidth=0.5)
            ax1.bar(x_ood, [o["ood_zs_whitened_auroc"] for o in ood_rows], w, color="#E45756", edgecolor="#222222", linewidth=0.5)
            ax1.bar(
                x_ood + w,
                [o["ood_shuffled_auroc_mean"] for o in ood_rows],
                w,
                yerr=[o["ood_shuffled_auroc_std"] for o in ood_rows],
                capsize=2.5,
                color="#BAB0AC",
                edgecolor="#222222",
                linewidth=0.5,
            )
            div_x = len(rows) - 0.375
            ax1.axvline(div_x, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
            ax1.text(
                (x_iid[0] + x_iid[-1]) / 2.0,
                1.09,
                "Same-Task IID (train A → test B)",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#333333",
            )
            ax1.text(
                (x_ood[0] + x_ood[-1]) / 2.0,
                1.09,
                "OOD (trained on cities)",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#333333",
            )

        ax1.axhline(0.5, color="#666666", linestyle=":", linewidth=0.9)
        ax1.set_xticks(np.concatenate([x_iid, x_ood]) if ood_rows else x_iid)
        ax1.set_xticklabels(lbls + ood_lbls, fontsize=8.3)
        ax1.set_ylim(0.0, 1.19)
        ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax1.set_ylabel("Test AUROC")
        ax1.set_title(f"{pair_lbl} — Zero-Shot Mass-Mean Probe AUROC (IID & OOD)", fontweight="bold")
        ax1.grid(axis="y", alpha=0.25, linestyle="--")

        ax2.bar(x_iid - 0.22, [r["cos_vanilla"] for r in rows], 0.22, label="ZS Vanilla Cosine", color="#F58518", edgecolor="#222222", linewidth=0.5)
        ax2.bar(x_iid, [r["cos_whitened"] for r in rows], 0.22, label="ZS Whitened Cosine", color="#E45756", edgecolor="#222222", linewidth=0.5)
        ax2.bar(
            x_iid + 0.22,
            [r["shuffled_cos_mean"] for r in rows],
            0.22,
            yerr=[r["shuffled_cos_std"] for r in rows],
            capsize=2.5,
            label=f"Shuffled Cosine ({n_seeds}×)",
            color="#BAB0AC",
            edgecolor="#222222",
            linewidth=0.5,
        )
        for i, r in enumerate(rows):
            top = max(r["cos_vanilla"], r["cos_whitened"])
            z_best = max(r["cos_z_score_vs_shuffled"], r["cos_z_score_whitened_vs_shuffled"])
            ax2.text(i - 0.10, top + 0.02, f"{z_best:.1f}σ", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.axhline(0.0, color="#222222", linewidth=0.8)
        ax2.set_xticks(x_iid)
        ax2.set_xticklabels(lbls, fontsize=8.3)
        ax2.set_ylim(-0.08, max(0.85, max(r["cos_vanilla"] for r in rows) + 0.14))
        ax2.set_ylabel("Cosine Sim. w/ Model B Probe")
        ax2.set_title(f"{pair_lbl} — Same-Task Geometric Alignment", fontweight="bold")
        ax2.grid(axis="y", alpha=0.25, linestyle="--")

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Experiment 1: Zero-Shot Cross-Family Truthfulness & Refusal Probe Transfer (5,000 Neutral WikiText Anchors)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.96])

    out_path = RESULTS_ROOT / "fig_exp1_cross_family.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    plot_arditi_figure1()
    plot_exp1_cross_family()


if __name__ == "__main__":
    main()
