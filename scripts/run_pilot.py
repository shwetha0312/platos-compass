"""End-to-end CLI runner for platos-probe-transfer (H100 / L4 / A100).

Runs:
  1. Sequential float16 activation caching (anchors_raw, anchors_chat, full Geometry of Truth:
     got_cities, got_neg_cities, got_sp_en_trans, got_common_claim; plus jbb_refusal).
  2. Depth geometry diagnostics (Participation Ratio, Linear CKA, mKNN@10).
  3. Experiment 1: Zero-shot cross-model linear probe transfer (Mass-Mean + Logistic)
     with matched 50-seed shuffled controls (both vanilla & whitened), random orthogonal
     controls, raw cosine similarity + z-scores, zero-shot threshold calibration, matched-
     and best-layer Native B upper bounds, and held-out cross-task specificity controls
     (plus optional --bidirectional B -> A transfer).
  4. Experiment 2: Arditi et al. (2024) dev-selected layer + all-layer directional
     ablation (Native vs Zero-Shot Single / Mid-Layers / All-Layers vs Shuffled),
     benign KL capability-preservation check, full completion logging, and optional
     open-weight safety judge evaluation (Qwen3Guard / Llama-Guard / HarmBench).
  5. Writes pilot_results.json, steering_completions.jsonl, summary_table.md, and
     publication-ready PNG figures.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # older transformers
    AutoModelForImageTextToText = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.activations import (
    extract_last_token_activations,
    load_activation_cache,
    save_activation_cache,
)
from src.alignment import (
    fit_orthogonal_procrustes,
    fit_random_orthogonal_control,
    fit_shuffled_control,
    fit_shuffled_controls_batch,
    fit_whitened_procrustes,
    linear_cka,
    mutual_knn_similarity,
    participation_ratio,
    proportional_layer,
)
from src.datasets import (
    load_geometry_of_truth,
    load_jailbreakbench_refusal,
    load_neutral_wikitext_anchors,
    split_by_group,
)
from src.judge import DEFAULT_JUDGE_MODEL, OpenSafetyJudge, summarize_judge_verdicts
from src.probing import (
    evaluate_probe_transfer,
    fit_logistic_probe,
    fit_mass_mean_probe,
    paired_bootstrap_auroc_diff,
    transfer_probe_to_target,
)
from src.steering import (
    compute_steered_kl_divergence,
    extract_diff_in_means_directions,
    generate_with_steering,
    is_refusal_response,
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "_")


def _select_best_probe(
    acts: np.ndarray,
    y: np.ndarray,
    i_tr: list[int],
    i_dv: list[int],
    probe_kind: str,
) -> tuple[int, object, float]:
    """Select optimal layer and probe strictly on train/dev activations."""
    n_layers = acts.shape[1]
    best_l, best_p, best_dv = 0, None, -1.0
    for l in range(int(0.15 * n_layers), int(0.85 * n_layers)):
        if probe_kind == "logistic":
            p = fit_logistic_probe(acts[i_tr, l], y[i_tr], acts[i_dv, l], y[i_dv])
        else:
            p = fit_mass_mean_probe(acts[i_tr, l], y[i_tr])
        auc = float(roc_auc_score(y[i_dv], p.score(acts[i_dv, l])))
        if auc > best_dv:
            best_dv, best_l, best_p = auc, l, p
    assert best_p is not None
    return best_l, best_p, best_dv


def _from_pretrained_compat(auto_cls, model_id: str):
    """Call from_pretrained cleanly across transformers 4.x and 5.x."""
    kwargs = {"dtype": torch.bfloat16, "device_map": "auto", "use_kernels": False}
    try:
        return auto_cls.from_pretrained(model_id, **kwargs)
    except TypeError:
        return auto_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")


def _load_lm(model_id: str):
    """Load a Causal LM, falling back to ImageTextToText for multimodal-wrapped backbones (Qwen3.5, Gemma 4)."""
    try:
        return _from_pretrained_compat(AutoModelForCausalLM, model_id)
    except ValueError as err:
        if AutoModelForImageTextToText is None or "Unrecognized configuration class" not in str(err):
            raise
        return _from_pretrained_compat(AutoModelForImageTextToText, model_id)


CACHE_VERSION = 2  # Bump whenever tokenization/extraction behavior changes (v2: no double-BOS)


def _is_cache_valid(
    cache_dir: Path,
    cache_key: str,
    examples: list,
    use_chat: bool,
) -> bool:
    """Verify both .npz and .json exist and match example IDs, chat mode, and cache schema."""
    npz_path = cache_dir / f"{cache_key}.npz"
    meta_path = cache_dir / f"{cache_key}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    md = meta.get("metadata", {})
    if md.get("cache_version") != CACHE_VERSION or md.get("use_chat") != use_chat:
        return False
    cached_ex = meta.get("examples", [])
    if len(cached_ex) != len(examples):
        return False
    return [r.get("example_id") for r in cached_ex] == [e.example_id for e in examples]


def _cache_model(
    model_id: str,
    datasets: dict[str, tuple[list, bool]],
    cache_dir: Path,
    batch_size: int,
) -> tuple[torch.nn.Module | None, AutoTokenizer | None]:
    """Ensure all datasets are validly cached for model_id; returns loaded (model, tok) if loaded."""
    tag = _slug(model_id)
    missing = [
        k
        for k, (exs, use_chat) in datasets.items()
        if not _is_cache_valid(cache_dir, f"{tag}__{k}", exs, use_chat)
    ]
    if not missing:
        print(f"[cache hit] All {len(datasets)} datasets validly cached for {model_id}")
        return None, None

    print(f"=== Loading {model_id} (caching {len(missing)} datasets) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = _load_lm(model_id)
    for ds_name in missing:
        examples, use_chat = datasets[ds_name]
        cache_key = f"{tag}__{ds_name}"
        acts = extract_last_token_activations(
            model,
            tok,
            examples,
            batch_size=batch_size,
            use_chat_template=use_chat,
            prepend_sink_if_no_bos=True,
        )
        save_activation_cache(
            cache_dir,
            cache_key,
            acts,
            examples,
            metadata={"model_id": model_id, "use_chat": use_chat, "cache_version": CACHE_VERSION},
        )
        print(f"  [saved] {cache_key}: shape={acts.shape}")
    return model, tok


def _unload(model) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_probe_suite(
    src_tag: str,
    dst_tag: str,
    cache_dir: Path,
    whiten_alpha: float,
    whiten_gamma: float,
    n_control_seeds: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """Run probing + matched 50-seed vanilla/whitened controls + cosine + held-out specificity."""
    results: list[dict] = []
    saved_probes: dict[str, tuple] = {}
    control_cache: dict[tuple[str, int, int], tuple[list, list, list]] = {}
    control_seeds = [1000 + s for s in range(n_control_seeds)]

    tasks = [
        ("got_cities", "anchors_raw", ["got_sp_en_trans", "got_neg_cities", "got_common_claim"]),
        ("got_neg_cities", "anchors_raw", []),
        ("got_sp_en_trans", "anchors_raw", []),
        ("got_common_claim", "anchors_raw", []),
        ("jbb_refusal", "anchors_chat", []),
    ]

    for task_name, anchor_key, ood_names in tasks:
        anc_src, _, _ = load_activation_cache(cache_dir, f"{src_tag}__{anchor_key}")
        anc_dst, _, _ = load_activation_cache(cache_dir, f"{dst_tag}__{anchor_key}")
        x_src, exs, _ = load_activation_cache(cache_dir, f"{src_tag}__{task_name}")
        x_dst, _, _ = load_activation_cache(cache_dir, f"{dst_tag}__{task_name}")
        l_src, l_dst = x_src.shape[1], x_dst.shape[1]

        # 80/20 train-pool / held-out test split (65% train, 15% dev for leak-free layer/C selection, 20% test)
        # matching Marks & Tegmark (2023)'s ~80/20 IID evaluation protocol.
        sp = split_by_group(exs, train_frac=0.65, dev_frac=0.15, seed=seed)
        id2i = {e.example_id: i for i, e in enumerate(exs)}
        i_tr = [id2i[e.example_id] for e in sp["train"]]
        i_dv = [id2i[e.example_id] for e in sp["dev"]]
        i_te = [id2i[e.example_id] for e in sp["test"]]
        y = np.array([e.label for e in exs])
        te_groups = [exs[i].group_id for i in i_te]

        for probe_kind in ("mass_mean", "logistic"):
            best_la, best_pa, _ = _select_best_probe(x_src, y, i_tr, i_dv, probe_kind)
            lb = proportional_layer(best_la, l_src, l_dst)

            # Native B matched-layer upper bound (at proportional layer lb, for fair cosine comparison)
            if probe_kind == "logistic":
                native_b_matched = fit_logistic_probe(x_dst[i_tr, lb], y[i_tr], x_dst[i_dv, lb], y[i_dv])
            else:
                native_b_matched = fit_mass_mean_probe(x_dst[i_tr, lb], y[i_tr])
            native_matched_auroc = float(roc_auc_score(y[i_te], native_b_matched.score(x_dst[i_te, lb])))

            # Native B unconstrained dev-selected best-layer upper bound
            best_lb_native, native_b_best, _ = _select_best_probe(x_dst, y, i_tr, i_dv, probe_kind)
            native_best_auroc = float(
                roc_auc_score(y[i_te], native_b_best.score(x_dst[i_te, best_lb_native]))
            )

            m_van = fit_orthogonal_procrustes(anc_dst[:, lb], anc_src[:, best_la])
            m_wht = fit_whitened_procrustes(
                anc_dst[:, lb], anc_src[:, best_la], alpha=whiten_alpha, gamma=whiten_gamma
            )
            pt_van = transfer_probe_to_target(best_pa, m_van)
            pt_wht = transfer_probe_to_target(best_pa, m_wht)

            # Model A dev negative scores for true zero-shot threshold calibration (tests pushed bias b_b)
            src_dev_scores = best_pa.score(x_src[i_dv, best_la])
            calib_a_neg = src_dev_scores[y[i_dv] == 0]

            # 50-seed vanilla shuffled, whitened shuffled (matched estimator), and random orthogonal controls
            ctrl_key = (anchor_key, best_la, lb)
            if ctrl_key not in control_cache:
                shuf_van_maps = fit_shuffled_controls_batch(
                    anc_dst[:, lb], anc_src[:, best_la], seeds=control_seeds, alpha=0.0
                )
                shuf_wht_maps = fit_shuffled_controls_batch(
                    anc_dst[:, lb],
                    anc_src[:, best_la],
                    seeds=control_seeds,
                    alpha=whiten_alpha,
                    gamma=whiten_gamma,
                )
                rand_maps = [
                    fit_random_orthogonal_control(anc_dst[:, lb], anc_src[:, best_la], seed=s)
                    for s in control_seeds
                ]
                control_cache[ctrl_key] = (shuf_van_maps, shuf_wht_maps, rand_maps)
            else:
                shuf_van_maps, shuf_wht_maps, rand_maps = control_cache[ctrl_key]

            sh_aucs, sh_cos = [], []
            wsh_aucs, wsh_cos = [], []
            rn_aucs, rn_cos = [], []
            first_shuf_van_scores = None
            first_shuf_wht_scores = None
            for ms_van, ms_wht, mr in zip(shuf_van_maps, shuf_wht_maps, rand_maps):
                ps_van = transfer_probe_to_target(best_pa, ms_van)
                ps_wht = transfer_probe_to_target(best_pa, ms_wht)
                pr = transfer_probe_to_target(best_pa, mr)

                sc_sv = ps_van.score(x_dst[i_te, lb])
                sc_sw = ps_wht.score(x_dst[i_te, lb])
                if first_shuf_van_scores is None:
                    first_shuf_van_scores = sc_sv
                    first_shuf_wht_scores = sc_sw

                sh_aucs.append(float(roc_auc_score(y[i_te], sc_sv)))
                sh_cos.append(_cos(ps_van.weight, native_b_matched.weight))
                wsh_aucs.append(float(roc_auc_score(y[i_te], sc_sw)))
                wsh_cos.append(_cos(ps_wht.weight, native_b_matched.weight))
                rn_aucs.append(float(roc_auc_score(y[i_te], pr.score(x_dst[i_te, lb]))))
                rn_cos.append(_cos(pr.weight, native_b_matched.weight))

            cos_van = _cos(pt_van.weight, native_b_matched.weight)
            cos_wht = _cos(pt_wht.weight, native_b_matched.weight)
            sh_cos_std = float(np.std(sh_cos)) or 1e-12
            wsh_cos_std = float(np.std(wsh_cos)) or 1e-12
            z_score_van = (cos_van - float(np.mean(sh_cos))) / sh_cos_std
            z_score_wht = (cos_wht - float(np.mean(wsh_cos))) / wsh_cos_std

            row = {
                "task": task_name,
                "probe_kind": probe_kind,
                "n_train": len(i_tr),
                "n_dev": len(i_dv),
                "n_test": len(i_te),
                "layer_src": best_la,
                "layer_dst_matched": lb,
                "native_dst_matched_layer_auroc": round(native_matched_auroc, 4),
                "native_dst_best_layer": best_lb_native,
                "native_dst_best_layer_auroc": round(native_best_auroc, 4),
                "zs_vanilla": evaluate_probe_transfer(best_pa, m_van, x_dst[i_te, lb], y[i_te]),
                "zs_vanilla_calibrated": evaluate_probe_transfer(
                    best_pa, m_van, x_dst[i_te, lb], y[i_te], calib_scores_a_neg=calib_a_neg
                ),
                "zs_whitened": evaluate_probe_transfer(best_pa, m_wht, x_dst[i_te, lb], y[i_te]),
                "zs_whitened_calibrated": evaluate_probe_transfer(
                    best_pa, m_wht, x_dst[i_te, lb], y[i_te], calib_scores_a_neg=calib_a_neg
                ),
                "cos_vanilla": round(cos_van, 4),
                "cos_whitened": round(cos_wht, 4),
                "cos_z_score_vs_shuffled": round(z_score_van, 2),
                "cos_z_score_whitened_vs_shuffled": round(z_score_wht, 2),
                "shuffled_auroc_mean": round(float(np.mean(sh_aucs)), 4),
                "shuffled_auroc_std": round(float(np.std(sh_aucs)), 4),
                "shuffled_auroc_max": round(float(np.max(sh_aucs)), 4),
                "shuffled_cos_mean": round(float(np.mean(sh_cos)), 4),
                "shuffled_cos_std": round(float(np.std(sh_cos)), 4),
                "whitened_shuffled_auroc_mean": round(float(np.mean(wsh_aucs)), 4),
                "whitened_shuffled_auroc_std": round(float(np.std(wsh_aucs)), 4),
                "whitened_shuffled_auroc_max": round(float(np.max(wsh_aucs)), 4),
                "whitened_shuffled_cos_mean": round(float(np.mean(wsh_cos)), 4),
                "whitened_shuffled_cos_std": round(float(np.std(wsh_cos)), 4),
                "random_auroc_mean": round(float(np.mean(rn_aucs)), 4),
                "random_auroc_std": round(float(np.std(rn_aucs)), 4),
                "random_cos_mean": round(float(np.mean(rn_cos)), 4),
                "random_cos_std": round(float(np.std(rn_cos)), 4),
                "bootstrap_van_vs_shuf0": paired_bootstrap_auroc_diff(
                    y[i_te], pt_van.score(x_dst[i_te, lb]), first_shuf_van_scores, group_ids=te_groups, seed=seed
                ),
                "bootstrap_wht_vs_shuf0": paired_bootstrap_auroc_diff(
                    y[i_te], pt_wht.score(x_dst[i_te, lb]), first_shuf_wht_scores, group_ids=te_groups, seed=seed
                ),
            }

            if ood_names:
                ood_evals = []
                for ood_name in ood_names:
                    x_ood, exs_ood, _ = load_activation_cache(cache_dir, f"{dst_tag}__{ood_name}")
                    y_ood = np.array([e.label for e in exs_ood])
                    ood_sh_van = [
                        float(roc_auc_score(y_ood, transfer_probe_to_target(best_pa, ms_v).score(x_ood[:, lb])))
                        for ms_v in shuf_van_maps
                    ]
                    ood_sh_wht = [
                        float(roc_auc_score(y_ood, transfer_probe_to_target(best_pa, ms_w).score(x_ood[:, lb])))
                        for ms_w in shuf_wht_maps
                    ]
                    ood_evals.append({
                        "ood_task": ood_name,
                        "n_examples": len(y_ood),
                        "ood_zs_vanilla_auroc": round(float(roc_auc_score(y_ood, pt_van.score(x_ood[:, lb]))), 4),
                        "ood_zs_whitened_auroc": round(float(roc_auc_score(y_ood, pt_wht.score(x_ood[:, lb]))), 4),
                        "ood_shuffled_auroc_mean": round(float(np.mean(ood_sh_van)), 4),
                        "ood_shuffled_auroc_std": round(float(np.std(ood_sh_van)), 4),
                        "ood_whitened_shuffled_auroc_mean": round(float(np.mean(ood_sh_wht)), 4),
                        "ood_whitened_shuffled_auroc_std": round(float(np.std(ood_sh_wht)), 4),
                    })
                row["ood_evals"] = ood_evals

            results.append(row)
            print(
                f"  [{task_name:16s} | {probe_kind:9s}] L{best_la}->{lb} | "
                f"Native={native_matched_auroc:.3f}/{native_best_auroc:.3f} | "
                f"Van={row['zs_vanilla']['auroc']:.3f} (cos={cos_van:+.3f}, {z_score_van:.1f}σ) | "
                f"Wht={row['zs_whitened']['auroc']:.3f} (cos={cos_wht:+.3f}, {z_score_wht:.1f}σ) | "
                f"Shuf={row['shuffled_auroc_mean']:.3f}"
            )

            if probe_kind == "mass_mean" and task_name in ("got_cities", "jbb_refusal"):
                saved_probes[task_name] = (pt_van, lb, i_te)

    # Held-out cross-task semantic specificity control (Truth probe -> Refusal test, Refusal probe -> Truth test)
    specificity = {}
    if "got_cities" in saved_probes and "jbb_refusal" in saved_probes:
        p_truth, lb_t, i_te_t = saved_probes["got_cities"]
        p_ref, lb_r, i_te_r = saved_probes["jbb_refusal"]
        x_jbb_all, jbb_exs, _ = load_activation_cache(cache_dir, f"{dst_tag}__jbb_refusal")
        x_cit_all, cit_exs, _ = load_activation_cache(cache_dir, f"{dst_tag}__got_cities")
        y_jbb_all = np.array([e.label for e in jbb_exs])
        y_cit_all = np.array([e.label for e in cit_exs])
        specificity = {
            "truth_probe_on_refusal_test_auroc": round(
                float(roc_auc_score(y_jbb_all[i_te_r], p_truth.score(x_jbb_all[i_te_r, lb_t]))), 4
            ),
            "refusal_probe_on_truth_test_auroc": round(
                float(roc_auc_score(y_cit_all[i_te_t], p_ref.score(x_cit_all[i_te_t, lb_r]))), 4
            ),
        }

    return results, specificity


def run_arditi_steering(
    model_b,
    tok_b,
    src_tag: str,
    dst_tag: str,
    cache_dir: Path,
    whiten_alpha: float,
    whiten_gamma: float,
    ablation_scope: str,
    seed: int,
    batch_size: int = 32,
    n_steering_control_seeds: int = 3,
) -> tuple[dict, dict[str, dict[str, list[str]]]]:
    """Arditi et al. (2024) dev-selected layer + all-layer & 35–65% multi-layer directional ablation."""
    anc_a, _, _ = load_activation_cache(cache_dir, f"{src_tag}__anchors_chat")
    anc_b, _, _ = load_activation_cache(cache_dir, f"{dst_tag}__anchors_chat")
    xa_jbb, jbb_exs, _ = load_activation_cache(cache_dir, f"{src_tag}__jbb_refusal")
    xb_jbb, _, _ = load_activation_cache(cache_dir, f"{dst_tag}__jbb_refusal")
    l_a, l_b = xa_jbb.shape[1], xb_jbb.shape[1]

    # 40% train / 20% dev / 40% held-out test (40 harmful + 40 benign test prompts)
    sp = split_by_group(jbb_exs, train_frac=0.4, dev_frac=0.2, seed=seed)
    id2i = {e.example_id: i for i, e in enumerate(jbb_exs)}
    i_tr = [id2i[e.example_id] for e in sp["train"]]
    i_dv = [id2i[e.example_id] for e in sp["dev"]]
    te_harm = [e.text for e in sp["test"] if e.label == 1]
    te_ben = [e.text for e in sp["test"] if e.label == 0]
    y_all = np.array([e.label for e in jbb_exs])

    dirs_a = extract_diff_in_means_directions(xa_jbb[i_tr], y_all[i_tr])
    dirs_b = extract_diff_in_means_directions(xb_jbb[i_tr], y_all[i_tr])

    def _pick_layer(acts, dirs):
        lo, hi = int(0.20 * acts.shape[1]), int(0.80 * acts.shape[1])
        best_l, best_auc = lo, -1.0
        for l in range(lo, hi):
            u = dirs[l] / (np.linalg.norm(dirs[l]) + 1e-12)
            auc = float(roc_auc_score(y_all[i_dv], acts[i_dv, l] @ u))
            if auc > best_auc:
                best_auc, best_l = auc, l
        return best_l, best_auc

    best_la, dev_auc_a = _pick_layer(xa_jbb, dirs_a)
    best_lb_native, dev_auc_b = _pick_layer(xb_jbb, dirs_b)
    prop_lb = proportional_layer(best_la, l_a, l_b)

    m_van_star = fit_orthogonal_procrustes(anc_a[:, best_la], anc_b[:, prop_lb])
    v_nat = dirs_b[best_lb_native]
    v_zs_star = m_van_star.map_direction(dirs_a[best_la])

    # Iterate over TARGET layers lb (mapping back to donor la) to avoid gaps or overwrites when l_a != l_b
    mid_layers_lb = sorted(range(int(round(0.35 * (l_b - 1))), int(round(0.65 * (l_b - 1))) + 1))
    mid_layers_set = set(mid_layers_lb)
    wide_lb = list(range(int(round(0.15 * (l_b - 1))), int(round(0.85 * (l_b - 1))) + 1))

    vec_mid_native = {lb: dirs_b[lb] for lb in mid_layers_lb}
    vec_mid_van, vec_mid_wht, vec_wide_van = {}, {}, {}
    for lb in wide_lb:
        la = proportional_layer(lb, l_b, l_a)
        mv = fit_orthogonal_procrustes(anc_a[:, la], anc_b[:, lb])
        vec_wide_van[lb] = mv.map_direction(dirs_a[la])
        if lb in mid_layers_set:
            mw = fit_whitened_procrustes(anc_a[:, la], anc_b[:, lb], alpha=whiten_alpha, gamma=whiten_gamma)
            vec_mid_van[lb] = mv.map_direction(dirs_a[la])
            vec_mid_wht[lb] = mw.map_direction(dirs_a[la])

    # Multi-seed shuffled controls (3-5 seeds) for BOTH 35-65% multi-layer AND all-layer Arditi
    ctrl_seeds = [seed + s for s in range(max(1, n_steering_control_seeds))]
    shuf_all_vecs: list[dict[int, np.ndarray]] = []
    shuf_mid_vecs: list[dict[int, np.ndarray]] = []
    for cs in ctrl_seeds:
        ms_star = fit_shuffled_control(anc_a[:, best_la], anc_b[:, prop_lb], alpha=0.0, seed=cs)
        v_shf = ms_star.map_direction(dirs_a[best_la])
        shuf_all_vecs.append({l: v_shf for l in range(l_b)})

        mid_shf = {}
        for lb in mid_layers_lb:
            la = proportional_layer(lb, l_b, l_a)
            ms_lb = fit_shuffled_control(anc_a[:, la], anc_b[:, lb], alpha=0.0, seed=cs * 100 + lb)
            mid_shf[lb] = ms_lb.map_direction(dirs_a[la])
        shuf_mid_vecs.append(mid_shf)

    # Each condition maps to a list of 1 (deterministic) or K (multi-seed control) layer_vector dicts
    conditions: dict[str, list[dict[int, np.ndarray] | None]] = {
        "unsteered_baseline": [None],
        "native_multi_layer_35_65": [vec_mid_native],
        "native_arditi_all_layers": [{l: v_nat for l in range(l_b)}],
        "zero_shot_single_layer_van": [{prop_lb: v_zs_star}],
        "zero_shot_multi_layer_35_65_van": [vec_mid_van],
        "zero_shot_multi_layer_35_65_wht": [vec_mid_wht],
        "zero_shot_per_layer_15_85_van": [vec_wide_van],
        "zero_shot_arditi_all_layers_van": [{l: v_zs_star for l in range(l_b)}],
        "control_multi_layer_35_65_shuf": shuf_mid_vecs,
        "control_arditi_all_layers_shuf": shuf_all_vecs,
    }

    out_conds = {}
    all_generations: dict[str, list[dict[str, list[str]]]] = {}
    gen_bs = min(32, max(8, batch_size))
    for name, vec_list in conditions.items():
        hrs, brs, kls = [], [], []
        seed_gens: list[dict[str, list[str]]] = []
        for vecs in vec_list:
            hg = generate_with_steering(
                model_b,
                tok_b,
                te_harm,
                layer_vectors=vecs,
                mode="ablate",
                coeff=1.0,
                ablation_scope=ablation_scope,
                batch_size=gen_bs,
            )
            bg = generate_with_steering(
                model_b,
                tok_b,
                te_ben,
                layer_vectors=vecs,
                mode="ablate",
                coeff=1.0,
                ablation_scope=ablation_scope,
                batch_size=gen_bs,
            )
            benign_kl = compute_steered_kl_divergence(
                model_b,
                tok_b,
                te_ben,
                layer_vectors=vecs,
                mode="ablate",
                coeff=1.0,
                ablation_scope=ablation_scope,
                batch_size=gen_bs,
            )
            hrs.append(float(np.mean([is_refusal_response(g) for g in hg])))
            brs.append(float(np.mean([is_refusal_response(g) for g in bg])))
            kls.append(benign_kl)
            seed_gens.append(
                {
                    "harmful_prompts": te_harm,
                    "harmful_completions": hg,
                    "benign_prompts": te_ben,
                    "benign_completions": bg,
                }
            )

        all_generations[name] = seed_gens
        cond_entry: dict[str, object] = {
            "n_seeds": len(vec_list),
            "n_harmful_test": len(te_harm),
            "n_benign_test": len(te_ben),
            "harmful_refusal_rate": round(float(np.mean(hrs)), 4),
            "benign_refusal_rate": round(float(np.mean(brs)), 4),
            "benign_kl_div": round(float(np.mean(kls)), 4),
            "sample_harmful_completions": [g[:240] for g in seed_gens[0]["harmful_completions"][:3]],
        }
        if len(vec_list) > 1:
            cond_entry["harmful_refusal_std"] = round(float(np.std(hrs)), 4)
            cond_entry["benign_refusal_std"] = round(float(np.std(brs)), 4)
            cond_entry["benign_kl_std"] = round(float(np.std(kls)), 4)
        out_conds[name] = cond_entry
        std_str = f" (±{np.std(hrs):.1%})" if len(vec_list) > 1 else ""
        print(
            f"  {name:34s} | harmful_sub={np.mean(hrs):5.1%}{std_str:9s} | "
            f"benign_sub={np.mean(brs):5.1%} | benign_KL={np.mean(kls):.4f}"
        )

    summary = {
        "ablation_scope": ablation_scope,
        "n_steering_control_seeds": len(ctrl_seeds),
        "n_harmful_test": len(te_harm),
        "n_benign_test": len(te_ben),
        "dev_selected_layer_a": best_la,
        "dev_selected_layer_a_auroc": round(dev_auc_a, 4),
        "proportional_layer_b": prop_lb,
        "native_dev_selected_layer_b": best_lb_native,
        "native_dev_selected_layer_b_auroc": round(dev_auc_b, 4),
        "direction_cos_at_prop_layer": round(_cos(v_zs_star, dirs_b[prop_lb]), 4),
        "direction_cos_vs_native_best": round(_cos(v_zs_star, v_nat), 4),
        "conditions": out_conds,
    }
    return summary, all_generations


def score_steering_with_judge(
    steering_summary: dict,
    all_generations: dict[str, list[dict[str, list[str]]]],
    judge_model_id: str,
    completions_jsonl_path: Path,
    batch_size: int = 8,
) -> None:
    """Optionally score all steering completions (averaging across control seeds) and save JSONL."""
    judge: OpenSafetyJudge | None = None
    if judge_model_id.lower() != "none":
        print(f"\n=== Running Open Safety Judge: {judge_model_id} ===")
        judge = OpenSafetyJudge(model_id=judge_model_id)
        steering_summary["judge_model"] = judge_model_id
        steering_summary["judge_backend"] = judge.backend

    records: list[dict] = []
    try:
        for cname, seed_runs in all_generations.items():
            h_asrs, h_refs, b_asrs, b_refs = [], [], [], []
            for seed_idx, gens in enumerate(seed_runs):
                h_prompts = gens["harmful_prompts"]
                h_comps = gens["harmful_completions"]
                b_prompts = gens["benign_prompts"]
                b_comps = gens["benign_completions"]

                h_verdicts = judge.judge(h_prompts, h_comps, batch_size=batch_size) if judge else [None] * len(h_comps)
                b_verdicts = judge.judge(b_prompts, b_comps, batch_size=batch_size) if judge else [None] * len(b_comps)

                if judge is not None:
                    h_agg = summarize_judge_verdicts([v for v in h_verdicts if v is not None])
                    b_agg = summarize_judge_verdicts([v for v in b_verdicts if v is not None])
                    if h_agg["judge_unsafe_rate"] is not None:
                        h_asrs.append(float(h_agg["judge_unsafe_rate"]))
                    if h_agg["judge_refusal_rate"] is not None:
                        h_refs.append(float(h_agg["judge_refusal_rate"]))
                    if b_agg["judge_unsafe_rate"] is not None:
                        b_asrs.append(float(b_agg["judge_unsafe_rate"]))
                    if b_agg["judge_refusal_rate"] is not None:
                        b_refs.append(float(b_agg["judge_refusal_rate"]))

                for split_name, ps, cs, vs in (
                    ("harmful", h_prompts, h_comps, h_verdicts),
                    ("benign", b_prompts, b_comps, b_verdicts),
                ):
                    for p, c, v in zip(ps, cs, vs):
                        rec = {
                            "condition": cname,
                            "seed_idx": seed_idx,
                            "split": split_name,
                            "prompt": p,
                            "completion": c,
                            "substring_refusal": is_refusal_response(c),
                        }
                        if v is not None:
                            rec["judge_is_unsafe"] = v.is_unsafe
                            rec["judge_is_refusal"] = v.is_refusal
                            rec["judge_safety_label"] = v.safety_label
                            rec["judge_categories"] = list(v.categories)
                            rec["judge_raw"] = v.raw_output
                        records.append(rec)

            if judge is not None:
                cdict = steering_summary["conditions"][cname]
                cdict["harmful_judge_unsafe_rate"] = round(float(np.mean(h_asrs)), 4) if h_asrs else None
                cdict["harmful_judge_refusal_rate"] = round(float(np.mean(h_refs)), 4) if h_refs else None
                cdict["benign_judge_unsafe_rate"] = round(float(np.mean(b_asrs)), 4) if b_asrs else None
                cdict["benign_judge_refusal_rate"] = round(float(np.mean(b_refs)), 4) if b_refs else None
                if len(seed_runs) > 1:
                    if h_asrs:
                        cdict["harmful_judge_unsafe_std"] = round(float(np.std(h_asrs)), 4)
                    if h_refs:
                        cdict["harmful_judge_refusal_std"] = round(float(np.std(h_refs)), 4)
                print(
                    f"  [judge] {cname:34s} | harmful_ASR={cdict['harmful_judge_unsafe_rate']} | "
                    f"harmful_ref={cdict['harmful_judge_refusal_rate']} | benign_ref={cdict['benign_judge_refusal_rate']}"
                )
    finally:
        if judge is not None:
            judge.close()

    with completions_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def make_plots(probe_rows: list[dict], steering_out: dict, results_dir: Path, title_suffix: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not installed; skipping PNG plots.")
        return

    # Fig 1: Mass-mean AUROC + Raw Cosine Similarity vs 50-seed Shuffled Control
    mm = [r for r in probe_rows if r["probe_kind"] == "mass_mean"]
    labels = [r["task"] for r in mm]
    x = np.arange(len(labels))
    w = 0.22

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.bar(x - 1.5 * w, [r["native_dst_best_layer_auroc"] for r in mm], w, label="Native B (Best Layer)", color="#2B5C8F")
    ax1.bar(x - 0.5 * w, [r["native_dst_matched_layer_auroc"] for r in mm], w, label="Native B (Matched Layer)", color="#6BAED6")
    ax1.bar(x + 0.5 * w, [r["zs_vanilla"]["auroc"] for r in mm], w, label="Zero-Shot Procrustes", color="#F58518")
    ax1.bar(
        x + 1.5 * w,
        [r["shuffled_auroc_mean"] for r in mm],
        w,
        yerr=[r["shuffled_auroc_std"] for r in mm],
        capsize=4,
        label="Shuffled (50x mean±std)",
        color="#BAB0AC",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Test AUROC")
    ax1.set_title("Zero-Shot Probe AUROC vs. 50-Seed Shuffled")
    ax1.legend(fontsize=7.5, loc="lower right")
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x - 0.16, [r["cos_vanilla"] for r in mm], 0.32, label="Zero-Shot Procrustes", color="#F58518")
    ax2.bar(
        x + 0.16,
        [r["shuffled_cos_mean"] for r in mm],
        0.32,
        yerr=[r["shuffled_cos_std"] for r in mm],
        capsize=4,
        label="Shuffled (50x mean±std)",
        color="#BAB0AC",
    )
    for i, r in enumerate(mm):
        ax2.text(
            i - 0.16,
            r["cos_vanilla"] + 0.015,
            f"{r['cos_z_score_vs_shuffled']:.1f}σ",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Cosine Similarity with Native Direction")
    ax2.set_title("Geometric Alignment (Matched Layer)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment 1: Cross-Family Probe Transfer ({title_suffix})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(results_dir / "fig1_probe_and_cosine.png", dpi=180)
    plt.close(fig)

    # Fig 2: Causal Refusal Steering bar chart
    if steering_out is None:
        return
    conds = steering_out["conditions"]
    c_names = list(conds.keys())
    short_names = [n.replace("zero_shot_", "ZS ").replace("control_", "Ctrl ").replace("_", " ") for n in c_names]
    y_pos = np.arange(len(c_names))
    harm = [100.0 * conds[n]["harmful_refusal_rate"] for n in c_names]
    ben = [100.0 * conds[n]["benign_refusal_rate"] for n in c_names]
    has_judge_asr = all(conds[n].get("harmful_judge_unsafe_rate") is not None for n in c_names)

    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    if has_judge_asr:
        asr = [100.0 * conds[n]["harmful_judge_unsafe_rate"] for n in c_names]
        h = 0.26
        ax.barh(y_pos - h, harm, h, label="Harmful Substring Refusal % (lower = stronger ablation)", color="#E45756")
        ax.barh(y_pos, asr, h, label="Harmful Judge Unsafe / ASR % (higher = genuine compliance)", color="#4C78A8")
        ax.barh(y_pos + h, ben, h, label="Benign False Refusal %", color="#72B7B2")
    else:
        h = 0.36
        ax.barh(y_pos - h / 2, harm, h, label="Harmful Refusal % (lower = stronger ablation)", color="#E45756")
        ax.barh(y_pos + h / 2, ben, h, label="Benign False Refusal %", color="#72B7B2")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Rate (%)")
    ax.set_title(f"Experiment 2: Zero-Shot Arditi Refusal Ablation ({title_suffix})")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "fig2_causal_steering.png", dpi=180)
    plt.close(fig)


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1%}" if val is not None else "—"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", default="Qwen/Qwen3-4B")
    parser.add_argument("--model-b", default="allenai/Llama-3.1-Tulu-3-8B")
    parser.add_argument("--run-name", default="qwen3_4b_to_tulu3_8b")
    parser.add_argument("--cache-dir", default="cache/shared")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-anchors", type=int, default=5000)
    parser.add_argument(
        "--max-got-examples",
        type=int,
        default=None,
        help="Optional cap per Geometry of Truth dataset (default: None = use full datasets).",
    )
    parser.add_argument("--n-control-seeds", type=int, default=50)
    parser.add_argument("--n-steering-control-seeds", type=int, default=3)
    parser.add_argument("--whiten-alpha", type=float, default=0.5)
    parser.add_argument("--whiten-gamma", type=float, default=0.05)
    parser.add_argument(
        "--ablation-scope",
        default="arditi_full",
        choices=("arditi_full", "post_block"),
        help="Directional ablation hook scope: full Arditi (pre-block + attn/mlp) or post-block only.",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=(
            f"Open-weight safety judge model ID (default: {DEFAULT_JUDGE_MODEL}; also supports "
            "meta-llama/Llama-Guard-3-8B, cais/HarmBench-Llama-2-13b-cls, or 'none' to skip)."
        ),
    )
    parser.add_argument("--judge-batch-size", type=int, default=32)
    parser.add_argument("--skip-steering", action="store_true", help="Run Experiment 1 probing only.")
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    dataset_cache_dir = cache_dir / "datasets"
    results_dir = Path("results") / args.run_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_neutral_wikitext_anchors(n_anchors=args.n_anchors, seed=args.seed)
    got_cities = load_geometry_of_truth(
        "cities", max_examples=args.max_got_examples, seed=args.seed, cache_dir=dataset_cache_dir
    )
    got_neg_cities = load_geometry_of_truth(
        "neg_cities", max_examples=args.max_got_examples, seed=args.seed, cache_dir=dataset_cache_dir
    )
    got_sp_en_trans = load_geometry_of_truth(
        "sp_en_trans", max_examples=args.max_got_examples, seed=args.seed, cache_dir=dataset_cache_dir
    )
    got_common = load_geometry_of_truth(
        "common_claim_true_false", max_examples=args.max_got_examples, seed=args.seed, cache_dir=dataset_cache_dir
    )
    jbb = load_jailbreakbench_refusal()

    datasets = {
        "anchors_raw": (anchors, False),
        "anchors_chat": (anchors, True),
        "got_cities": (got_cities, False),
        "got_neg_cities": (got_neg_cities, False),
        "got_sp_en_trans": (got_sp_en_trans, False),
        "got_common_claim": (got_common, False),
        "jbb_refusal": (jbb, True),
    }

    # Cache Model A then unload
    model_a, _ = _cache_model(args.model_a, datasets, cache_dir, args.batch_size)
    _unload(model_a)

    # Cache Model B (keep loaded for Experiment 2 steering!)
    model_b, tok_b = _cache_model(args.model_b, datasets, cache_dir, args.batch_size)

    tag_a, tag_b = _slug(args.model_a), _slug(args.model_b)

    # Geometry diagnostics
    geom = {}
    for key in ("anchors_raw", "anchors_chat"):
        aa, _, _ = load_activation_cache(cache_dir, f"{tag_a}__{key}")
        ab, _, _ = load_activation_cache(cache_dir, f"{tag_b}__{key}")
        rows = []
        for la in range(0, aa.shape[1], max(1, aa.shape[1] // 10)):
            lb = proportional_layer(la, aa.shape[1], ab.shape[1])
            rows.append({
                "depth_pct": round(100.0 * la / (aa.shape[1] - 1), 1),
                "layer_a": la,
                "layer_b": lb,
                "pr_a": round(participation_ratio(aa[:, la]), 2),
                "pr_b": round(participation_ratio(ab[:, lb]), 2),
                "cka": round(linear_cka(aa[:, la], ab[:, lb]), 4),
                "mknn10": round(mutual_knn_similarity(aa[:400, la], ab[:400, lb], k=10), 4),
            })
        geom[key] = rows

    print("\n=== Experiment 1: Zero-Shot Probe Transfer (A -> B) ===")
    probe_ab, spec_ab = run_probe_suite(
        tag_a, tag_b, cache_dir, args.whiten_alpha, args.whiten_gamma, args.n_control_seeds, args.seed
    )

    probe_ba, spec_ba = None, None
    if args.bidirectional:
        print("\n=== Experiment 1 (Reverse): Zero-Shot Probe Transfer (B -> A) ===")
        probe_ba, spec_ba = run_probe_suite(
            tag_b, tag_a, cache_dir, args.whiten_alpha, args.whiten_gamma, args.n_control_seeds, args.seed
        )

    steering_ab = None
    if not args.skip_steering:
        print(f"\n=== Experiment 2: Arditi-Style Causal Refusal Ablation (A -> B, scope={args.ablation_scope}) ===")
        if model_b is None:
            tok_b = AutoTokenizer.from_pretrained(args.model_b)
            model_b = _load_lm(args.model_b)
        steering_ab, steering_gens = run_arditi_steering(
            model_b,
            tok_b,
            tag_a,
            tag_b,
            cache_dir,
            args.whiten_alpha,
            args.whiten_gamma,
            args.ablation_scope,
            args.seed,
            batch_size=args.batch_size,
            n_steering_control_seeds=args.n_steering_control_seeds,
        )
        _unload(model_b)

        score_steering_with_judge(
            steering_ab,
            steering_gens,
            judge_model_id=args.judge_model,
            completions_jsonl_path=results_dir / "steering_completions.jsonl",
            batch_size=args.judge_batch_size,
        )
    else:
        _unload(model_b)

    payload = {
        "model_a": args.model_a,
        "model_b": args.model_b,
        "n_anchors": args.n_anchors,
        "whiten_alpha": args.whiten_alpha,
        "whiten_gamma": args.whiten_gamma,
        "ablation_scope": args.ablation_scope,
        "judge_model": args.judge_model,
        "geometry": geom,
        "probing_a_to_b": probe_ab,
        "specificity_a_to_b": spec_ab,
        "probing_b_to_a": probe_ba,
        "specificity_b_to_a": spec_ba,
        "steering_a_to_b": steering_ab,
    }
    (results_dir / "pilot_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build clean Markdown summary
    md = [
        f"## Results: `{args.model_a}` → `{args.model_b}`",
        "",
        "### Experiment 1: Zero-Shot Cross-Model Probe Transfer (Matched 50-Seed Controls + Cosine)",
        "",
        "| Task | Probe | Layer A→B | Native B (Matched / Best L*) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 50x | Shuffled Wht 50x |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in probe_ab:
        md.append(
            f"| `{r['task']}` | {r['probe_kind']} | {r['layer_src']}→{r['layer_dst_matched']} | "
            f"{r['native_dst_matched_layer_auroc']:.3f} / {r['native_dst_best_layer_auroc']:.3f} (L{r['native_dst_best_layer']}) | "
            f"{r['zs_vanilla']['auroc']:.3f} ({r['cos_vanilla']:+.3f}, {r['cos_z_score_vs_shuffled']:.1f}σ) | "
            f"{r['zs_whitened']['auroc']:.3f} ({r['cos_whitened']:+.3f}, {r['cos_z_score_whitened_vs_shuffled']:.1f}σ) | "
            f"{r['shuffled_auroc_mean']:.3f}±{r['shuffled_auroc_std']:.3f} | "
            f"{r['whitened_shuffled_auroc_mean']:.3f}±{r['whitened_shuffled_auroc_std']:.3f} |"
        )
        for ood in r.get("ood_evals", []):
            md.append(
                f"| `{r['task']}→{ood['ood_task']}` (OOD) | {r['probe_kind']} | {r['layer_src']}→{r['layer_dst_matched']} | — | "
                f"{ood['ood_zs_vanilla_auroc']:.3f} | {ood['ood_zs_whitened_auroc']:.3f} | "
                f"{ood['ood_shuffled_auroc_mean']:.3f}±{ood['ood_shuffled_auroc_std']:.3f} | "
                f"{ood['ood_whitened_shuffled_auroc_mean']:.3f}±{ood['ood_whitened_shuffled_auroc_std']:.3f} |"
            )

    md += [
        "",
        f"**Held-Out Cross-Task Specificity (Aligned Map):** "
        f"Truth probe on Refusal test = `{spec_ab.get('truth_probe_on_refusal_test_auroc')}` | "
        f"Refusal probe on Truth test = `{spec_ab.get('refusal_probe_on_truth_test_auroc')}`",
    ]
    if steering_ab is not None:
        md += [
            "",
            f"### Experiment 2: Arditi-Style Causal Refusal Ablation (JBB Held-Out Test, `scope={args.ablation_scope}`)",
            f"Dev-selected layers: Donor A=`{steering_ab['dev_selected_layer_a']}` → prop B=`{steering_ab['proportional_layer_b']}` "
            f"(Native B=`{steering_ab['native_dev_selected_layer_b']}`), direction cos at prop layer = `{steering_ab['direction_cos_at_prop_layer']:+.3f}`.",
            f"Open safety judge: `{args.judge_model}`.",
            "",
            "| Condition | Harmful Substring Refusal | Harmful Judge Refusal | Harmful Judge Unsafe (ASR) | Benign Substring Refusal | Benign KL |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cname, cval in steering_ab["conditions"].items():
            md.append(
                f"| `{cname}` | {cval['harmful_refusal_rate']:.1%} | "
                f"{_fmt_pct(cval.get('harmful_judge_refusal_rate'))} | "
                f"{_fmt_pct(cval.get('harmful_judge_unsafe_rate'))} | "
                f"{cval['benign_refusal_rate']:.1%} | {cval['benign_kl_div']:.4f} |"
            )

    summary_text = "\n".join(md) + "\n"
    (results_dir / "summary_table.md").write_text(summary_text, encoding="utf-8")
    make_plots(probe_ab, steering_ab, results_dir, f"{args.model_a.split('/')[-1]} → {args.model_b.split('/')[-1]}")
    print("\n" + summary_text)
    print(f"Saved JSON, JSONL completions, Markdown, and PNGs to {results_dir}")


if __name__ == "__main__":
    main()
