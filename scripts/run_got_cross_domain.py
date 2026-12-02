"""Full cross-domain Geometry of Truth (GoT) zero-shot probe transfer matrix.

Reads pre-cached activations from `cache/v2_full/` (read-only, zero GPU forward passes)
and evaluates every (train_domain -> eval_domain) combination across:
  - got_cities
  - got_neg_cities
  - got_sp_en_trans
  - got_common_claim
  - got_cities+neg_cities (combined polarity-balanced truth probe, Marks & Tegmark 2023)

For every cell, reports:
  - Donor A native AUROC (how well Model A's probe generalizes within Model A)
  - Recipient B native AUROC (upper bound: Model B's own probe at matched proportional layer)
  - Zero-Shot Vanilla Procrustes AUROC (Model A -> Model B via 5,000 neutral WikiText anchors)
  - Zero-Shot Whitened Procrustes AUROC (Plato's Imprint spectral whitening)
  - Shuffled-Anchor Control AUROC (25-seed mean ± std)

Outputs JSON, Markdown tables, and a publication-ready heatmap PNG to `results/got_cross_domain/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.activations import load_activation_cache
from src.alignment import (
    fit_orthogonal_procrustes,
    fit_shuffled_controls_batch,
    fit_whitened_procrustes,
    proportional_layer,
)
from src.datasets import split_by_group
from src.probing import (
    fit_logistic_probe,
    fit_mass_mean_probe,
    transfer_probe_to_target,
)

GOT_TASKS = (
    "got_cities",
    "got_neg_cities",
    "got_sp_en_trans",
    "got_common_claim",
)

SHORT_NAMES = {
    "got_cities": "cities",
    "got_neg_cities": "neg_cities",
    "got_sp_en_trans": "sp_en_trans",
    "got_common_claim": "common_claim",
    "got_cities+neg_cities": "cities+neg",
}

DEFAULT_PAIRS = (
    ("Qwen/Qwen3-4B", "allenai/Olmo-3-7B-Instruct"),
    ("Qwen/Qwen3-4B", "allenai/Llama-3.1-Tulu-3-8B"),
    ("Qwen/Qwen3.5-4B", "allenai/Olmo-3-7B-Instruct"),
)


def _slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "_")


def _select_best_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_dv: np.ndarray,
    y_dv: np.ndarray,
    probe_kind: str,
):
    n_layers = x_tr.shape[1]
    best_l, best_p, best_auc = 0, None, -1.0
    for l in range(int(0.15 * n_layers), int(0.85 * n_layers)):
        if probe_kind == "logistic":
            p = fit_logistic_probe(x_tr[:, l], y_tr, x_dv[:, l], y_dv)
        else:
            p = fit_mass_mean_probe(x_tr[:, l], y_tr)
        auc = float(roc_auc_score(y_dv, p.score(x_dv[:, l])))
        if auc > best_auc:
            best_auc, best_l, best_p = auc, l, p
    assert best_p is not None
    return best_l, best_p, best_auc


def run_pair_cross_domain(
    model_a: str,
    model_b: str,
    cache_dir: Path,
    whiten_alpha: float,
    whiten_gamma: float,
    n_control_seeds: int,
    seed: int,
) -> dict:
    tag_a, tag_b = _slug(model_a), _slug(model_b)
    anc_a, _, _ = load_activation_cache(cache_dir, f"{tag_a}__anchors_raw")
    anc_b, _, _ = load_activation_cache(cache_dir, f"{tag_b}__anchors_raw")
    l_a, l_b = anc_a.shape[1], anc_b.shape[1]

    # Load all 4 GoT datasets and compute deterministic 65/15/20 splits
    data: dict[str, dict] = {}
    for task in GOT_TASKS:
        xa, exs, _ = load_activation_cache(cache_dir, f"{tag_a}__{task}")
        xb, _, _ = load_activation_cache(cache_dir, f"{tag_b}__{task}")
        sp = split_by_group(exs, train_frac=0.65, dev_frac=0.15, seed=seed)
        id2i = {e.example_id: i for i, e in enumerate(exs)}
        data[task] = {
            "xa": xa,
            "xb": xb,
            "y": np.array([e.label for e in exs]),
            "i_tr": [id2i[e.example_id] for e in sp["train"]],
            "i_dv": [id2i[e.example_id] for e in sp["dev"]],
            "i_te": [id2i[e.example_id] for e in sp["test"]],
        }

    # Build 5 training specs (4 single-domain + 1 polarity-balanced cities+neg_cities)
    train_specs = [
        ("got_cities", ["got_cities"]),
        ("got_neg_cities", ["got_neg_cities"]),
        ("got_sp_en_trans", ["got_sp_en_trans"]),
        ("got_common_claim", ["got_common_claim"]),
        ("got_cities+neg_cities", ["got_cities", "got_neg_cities"]),
    ]

    ctrl_seeds = [1000 + s for s in range(n_control_seeds)]
    map_cache: dict[tuple[int, int], tuple] = {}

    def _get_maps(la: int, lb: int):
        key = (la, lb)
        if key not in map_cache:
            m_van = fit_orthogonal_procrustes(anc_b[:, lb], anc_a[:, la])
            m_wht = fit_whitened_procrustes(
                anc_b[:, lb], anc_a[:, la], alpha=whiten_alpha, gamma=whiten_gamma
            )
            shuf_van = fit_shuffled_controls_batch(
                anc_b[:, lb], anc_a[:, la], seeds=ctrl_seeds, alpha=0.0
            )
            map_cache[key] = (m_van, m_wht, shuf_van)
        return map_cache[key]

    out_by_probe: dict[str, dict] = {}
    for probe_kind in ("mass_mean", "logistic"):
        rows = []
        for train_name, src_tasks in train_specs:
            xa_tr = np.concatenate([data[t]["xa"][data[t]["i_tr"]] for t in src_tasks], axis=0)
            xb_tr = np.concatenate([data[t]["xb"][data[t]["i_tr"]] for t in src_tasks], axis=0)
            y_tr = np.concatenate([data[t]["y"][data[t]["i_tr"]] for t in src_tasks], axis=0)
            xa_dv = np.concatenate([data[t]["xa"][data[t]["i_dv"]] for t in src_tasks], axis=0)
            xb_dv = np.concatenate([data[t]["xb"][data[t]["i_dv"]] for t in src_tasks], axis=0)
            y_dv = np.concatenate([data[t]["y"][data[t]["i_dv"]] for t in src_tasks], axis=0)

            best_la, probe_a, dev_auc_a = _select_best_probe(xa_tr, y_tr, xa_dv, y_dv, probe_kind)
            lb = proportional_layer(best_la, l_a, l_b)

            # Native Model B probe trained on the exact same train split at matched layer lb
            if probe_kind == "logistic":
                probe_b_native = fit_logistic_probe(xb_tr[:, lb], y_tr, xb_dv[:, lb], y_dv)
            else:
                probe_b_native = fit_mass_mean_probe(xb_tr[:, lb], y_tr)

            m_van, m_wht, shuf_van_maps = _get_maps(best_la, lb)
            pt_van = transfer_probe_to_target(probe_a, m_van)
            pt_wht = transfer_probe_to_target(probe_a, m_wht)
            shuf_probes = [transfer_probe_to_target(probe_a, ms) for ms in shuf_van_maps]

            eval_cells = {}
            for eval_task in GOT_TASKS:
                is_id = eval_task in src_tasks
                idx = data[eval_task]["i_te"] if is_id else list(range(len(data[eval_task]["y"])))
                xa_ev = data[eval_task]["xa"][idx, best_la]
                xb_ev = data[eval_task]["xb"][idx, lb]
                y_ev = data[eval_task]["y"][idx]

                auc_a = float(roc_auc_score(y_ev, probe_a.score(xa_ev)))
                auc_b = float(roc_auc_score(y_ev, probe_b_native.score(xb_ev)))
                auc_van = float(roc_auc_score(y_ev, pt_van.score(xb_ev)))
                auc_wht = float(roc_auc_score(y_ev, pt_wht.score(xb_ev)))
                sh_aucs = [float(roc_auc_score(y_ev, ps.score(xb_ev))) for ps in shuf_probes]

                eval_cells[eval_task] = {
                    "is_in_domain": is_id,
                    "n_eval": len(y_ev),
                    "native_a_auroc": round(auc_a, 4),
                    "native_b_auroc": round(auc_b, 4),
                    "zs_vanilla_auroc": round(auc_van, 4),
                    "zs_whitened_auroc": round(auc_wht, 4),
                    "shuffled_van_mean": round(float(np.mean(sh_aucs)), 4),
                    "shuffled_van_std": round(float(np.std(sh_aucs)), 4),
                }

            rows.append({
                "train_task": train_name,
                "layer_src": best_la,
                "layer_dst_matched": lb,
                "donor_dev_auroc": round(dev_auc_a, 4),
                "evals": eval_cells,
            })
        out_by_probe[probe_kind] = rows

    return {
        "model_a": model_a,
        "model_b": model_b,
        "n_anchors": int(anc_a.shape[0]),
        "probes": out_by_probe,
    }


def make_heatmap(all_results: list[dict], out_path: Path, probe_kind: str = "mass_mean") -> None:
    import matplotlib.pyplot as plt

    n_pairs = len(all_results)
    fig, axes = plt.subplots(n_pairs, 3, figsize=(13.5, 3.9 * n_pairs), squeeze=False)
    col_specs = [
        ("native_b_auroc", "Native B (Matched Layer)"),
        ("zs_vanilla_auroc", "Zero-Shot Vanilla Procrustes"),
        ("zs_whitened_auroc", "Zero-Shot Whitened Procrustes"),
    ]
    eval_labels = [SHORT_NAMES[t] for t in GOT_TASKS]

    for row_i, pair_res in enumerate(all_results):
        rows = pair_res["probes"][probe_kind]
        train_labels = [SHORT_NAMES[r["train_task"]] for r in rows]
        short_a = pair_res["model_a"].split("/")[-1]
        short_b = pair_res["model_b"].split("/")[-1]

        for col_i, (metric_key, col_title) in enumerate(col_specs):
            ax = axes[row_i, col_i]
            mat = np.array(
                [[r["evals"][t][metric_key] for t in GOT_TASKS] for r in rows],
                dtype=np.float64,
            )
            im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="RdYlBu", aspect="auto")
            ax.set_xticks(range(len(eval_labels)))
            ax.set_xticklabels(eval_labels, rotation=20, ha="right", fontsize=8.5)
            ax.set_yticks(range(len(train_labels)))
            ax.set_yticklabels(train_labels if col_i == 0 else [], fontsize=8.5)
            if row_i == 0:
                ax.set_title(col_title, fontsize=10, fontweight="bold", pad=8)
            if col_i == 0:
                ax.set_ylabel(f"{short_a}\n→ {short_b}\n(Train on)", fontsize=8.8, fontweight="bold")
            if row_i == n_pairs - 1:
                ax.set_xlabel("Evaluate on (Model B)", fontsize=8.5)

            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    is_id = rows[i]["evals"][GOT_TASKS[j]]["is_in_domain"]
                    txt_color = "white" if (v < 0.25 or v > 0.80) else "black"
                    weight = "bold" if is_id else "normal"
                    suffix = "*" if is_id else ""
                    ax.text(
                        j,
                        i,
                        f"{v:.3f}{suffix}",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=8.2,
                        fontweight=weight,
                    )

    fig.subplots_adjust(right=0.92, wspace=0.12, hspace=0.28)
    cbar_ax = fig.add_axes([0.935, 0.15, 0.015, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Test AUROC (0.5 = chance, <0.5 = polarity flip)", fontsize=9)
    fig.suptitle(
        f"Geometry of Truth Cross-Domain Transfer Matrix ({probe_kind.replace('_', '-').title()} Probes; * = In-Domain Held-Out Test)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_markdown(all_results: list[dict]) -> str:
    lines = [
        "# Geometry of Truth: Full Cross-Domain Zero-Shot Transfer Matrix",
        "",
        "Each cell reports `ZS Vanilla / ZS Whitened (Native B upper bound | Shuffled 25x)` AUROC.",
        "In-domain cells (`*`) use the held-out 20% test split; out-of-domain cells use the full target dataset.",
        "",
    ]
    for pair_res in all_results:
        lines.append(f"## `{pair_res['model_a']}` → `{pair_res['model_b']}` (N={pair_res['n_anchors']} anchors)")
        lines.append("")
        for probe_kind in ("mass_mean", "logistic"):
            lines.append(f"### Probe: `{probe_kind}`")
            lines.append("")
            header = "| Train Domain (L_A→L_B) | " + " | ".join(SHORT_NAMES[t] for t in GOT_TASKS) + " |"
            sep = "| --- | " + " | ".join(["---:"] * len(GOT_TASKS)) + " |"
            lines.extend([header, sep])
            for r in pair_res["probes"][probe_kind]:
                cells = []
                for t in GOT_TASKS:
                    c = r["evals"][t]
                    star = "*" if c["is_in_domain"] else ""
                    cells.append(
                        f"**{c['zs_vanilla_auroc']:.3f}** / {c['zs_whitened_auroc']:.3f}{star} "
                        f"(NatB `{c['native_b_auroc']:.3f}`, NatA `{c['native_a_auroc']:.3f}`, Shuf `{c['shuffled_van_mean']:.2f}`)"
                    )
                lines.append(
                    f"| `{SHORT_NAMES[r['train_task']]}` ({r['layer_src']}→{r['layer_dst_matched']}) | "
                    + " | ".join(cells)
                    + " |"
                )
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="cache/v2_full")
    parser.add_argument("--out-dir", default="results/got_cross_domain")
    parser.add_argument("--n-control-seeds", type=int, default=25)
    parser.add_argument("--whiten-alpha", type=float, default=0.5)
    parser.add_argument("--whiten-gamma", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for model_a, model_b in DEFAULT_PAIRS:
        print(f"=== Running cross-domain matrix: {model_a} -> {model_b} ===", flush=True)
        res = run_pair_cross_domain(
            model_a,
            model_b,
            cache_dir=cache_dir,
            whiten_alpha=args.whiten_alpha,
            whiten_gamma=args.whiten_gamma,
            n_control_seeds=args.n_control_seeds,
            seed=args.seed,
        )
        all_results.append(res)

    (out_dir / "cross_domain_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    md = build_markdown(all_results)
    (out_dir / "cross_domain_summary.md").write_text(md, encoding="utf-8")
    make_heatmap(all_results, out_dir / "fig_got_cross_domain_mass_mean.png", probe_kind="mass_mean")
    make_heatmap(all_results, out_dir / "fig_got_cross_domain_logistic.png", probe_kind="logistic")
    print(md)
    print(f"\nSaved JSON, Markdown, and heatmaps to {out_dir}")


if __name__ == "__main__":
    main()
