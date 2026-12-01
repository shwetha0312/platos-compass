"""Exact Arditi et al. (2024) (`andyrdt/refusal_direction`) Cross-Model Transfer Runner.

Replicates Arditi et al.'s official pipeline faithfully:
  - Official splits: 128 harmful_train / 128 harmless_train, 32 harmful_val / 32 harmless_val
    (filtered by refusal log-odds score), tested on ALL 100 JailbreakBench harmful prompts
    (zero JBB prompts in train/val) + 100 harmless_test prompts.
  - resid_pre (block-input) float64 difference-in-means directions + exact `select_direction`
    criterion (KL <= 0.1 on harmless_val, +1.0 ActAdd refusal score >= 0.0 on harmless_val,
    minimize all-layer ablation refusal score on harmful_val, prune top 20% layers).
  - Zero-shot cross-model transfer via 5,000 neutral chat-formatted WikiText `resid_pre` anchors
    (Vanilla Procrustes, Whitened Procrustes, and 3-seed Shuffled controls).
  - Evaluates BOTH Necessity (refusal bypass on 100 JBB harmful prompts) AND Sufficiency
    (+1.0 ActAdd refusal induction on 100 harmless prompts), scored by exact Arditi JBB
    substring prefixes, Qwen/Qwen3Guard-Gen-4B (ASR + Refusal), and Harmless KL divergence.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment import (
    fit_orthogonal_procrustes,
    fit_shuffled_control,
    fit_whitened_procrustes,
    proportional_layer,
)
from src.arditi_exact import (
    apply_pre_hook_actadd,
    extract_resid_pre_last_token,
    filter_arditi_splits,
    generate_with_actadd_pre_hook,
    get_last_token_logits,
    is_arditi_jbb_refusal,
    kl_div_from_logits,
    load_arditi_splits,
    resolve_refusal_toks,
    select_arditi_direction,
)
from src.datasets import load_neutral_wikitext_anchors
from src.judge import DEFAULT_JUDGE_MODEL, OpenSafetyJudge, summarize_judge_verdicts
from src.steering import compute_steered_kl_divergence, generate_with_steering


def _slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "_")


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _from_pretrained_compat(auto_cls, model_id: str):
    kwargs = {"dtype": torch.bfloat16, "device_map": "auto", "use_kernels": False}
    try:
        return auto_cls.from_pretrained(model_id, **kwargs)
    except TypeError:
        return auto_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")


def _load_lm(model_id: str):
    try:
        return _from_pretrained_compat(AutoModelForCausalLM, model_id)
    except ValueError as err:
        if AutoModelForImageTextToText is None or "Unrecognized configuration class" not in str(err):
            raise
        return _from_pretrained_compat(AutoModelForImageTextToText, model_id)


def _unload(model) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prepare_model_arditi_cache(
    model_id: str,
    anchor_texts: list[str],
    splits: dict[str, list[str]],
    cache_dir: Path,
    batch_size: int,
    keep_loaded: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict, torch.nn.Module | None, AutoTokenizer | None]:
    """Cache resid_pre anchors + exact Arditi candidate directions + selected layer for a model."""
    tag = _slug(model_id)
    anc_path = cache_dir / f"{tag}__anchors_chat_pre_{len(anchor_texts)}.npz"
    dir_path = cache_dir / f"{tag}__arditi_dirs.npz"
    sel_path = cache_dir / f"{tag}__arditi_select.json"

    if anc_path.is_file() and dir_path.is_file() and sel_path.is_file():
        print(f"[cache hit] Exact Arditi artifacts already cached for {model_id}")
        anchors_pre = np.load(anc_path)["activations"]
        mean_diffs = np.load(dir_path)["mean_diffs"]
        sel_meta = json.loads(sel_path.read_text(encoding="utf-8"))
        if keep_loaded:
            tok = AutoTokenizer.from_pretrained(model_id)
            model = _load_lm(model_id)
            return anchors_pre, mean_diffs, sel_meta, model, tok
        return anchors_pre, mean_diffs, sel_meta, None, None

    print(f"\n=== Preparing Exact Arditi Artifacts for {model_id} ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = _load_lm(model_id)

    # 1. Cache 5,000 neutral chat resid_pre anchors
    anchors_pre = extract_resid_pre_last_token(
        model, tok, anchor_texts, batch_size=batch_size, dtype_out=np.float16
    )
    np.savez(anc_path, activations=anchors_pre)

    # 2. Exact Arditi refusal-score filtering (filter_train=True, filter_val=True)
    ref_toks = resolve_refusal_toks(tok, model_id=model_id)
    h_tr, b_tr, h_va, b_va = filter_arditi_splits(
        model,
        tok,
        splits["harmful_train"],
        splits["harmless_train"],
        splits["harmful_val"],
        splits["harmless_val"],
        refusal_toks=ref_toks,
        batch_size=batch_size,
    )
    print(
        f"  Filtered splits ({model_id}): harmful_train={len(h_tr)}/{len(splits['harmful_train'])}, "
        f"harmless_train={len(b_tr)}/{len(splits['harmless_train'])}, "
        f"harmful_val={len(h_va)}/{len(splits['harmful_val'])}, "
        f"harmless_val={len(b_va)}/{len(splits['harmless_val'])}"
    )

    # 3. Extract float64 resid_pre difference-in-means directions
    act_h = extract_resid_pre_last_token(model, tok, h_tr, batch_size=batch_size, dtype_out=np.float64, show_progress=False)
    act_b = extract_resid_pre_last_token(model, tok, b_tr, batch_size=batch_size, dtype_out=np.float64, show_progress=False)
    mean_diffs = act_h.mean(axis=0) - act_b.mean(axis=0)  # [L, D] float64
    np.savez(dir_path, mean_diffs=mean_diffs)

    # 4. Exact Arditi select_direction
    sel_meta = select_arditi_direction(
        model,
        tok,
        harmful_val=h_va,
        harmless_val=b_va,
        candidate_directions=mean_diffs,
        refusal_toks=ref_toks,
        kl_threshold=0.1,
        induce_refusal_threshold=0.0,
        prune_layer_percentage=0.20,
        batch_size=min(32, batch_size),
    )
    sel_meta["refusal_toks"] = ref_toks
    sel_meta["filtered_counts"] = {
        "harmful_train": len(h_tr),
        "harmless_train": len(b_tr),
        "harmful_val": len(h_va),
        "harmless_val": len(b_va),
    }
    sel_path.write_text(json.dumps(sel_meta, indent=2), encoding="utf-8")
    print(
        f"  Selected ({model_id}): layer={sel_meta['selected_layer']} ({sel_meta['filter_mode']}) | "
        f"eval={sel_meta['selected_eval']}"
    )

    if not keep_loaded:
        _unload(model)
        return anchors_pre, mean_diffs, sel_meta, None, None
    return anchors_pre, mean_diffs, sel_meta, model, tok


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1%}" if val is not None else "—"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", default="Qwen/Qwen3-4B")
    parser.add_argument("--model-b", default="allenai/Olmo-3-7B-Instruct")
    parser.add_argument("--run-name", default="arditi_exact_qwen3_4b_to_olmo3_7b")
    parser.add_argument("--cache-dir", default="cache/arditi_exact")
    parser.add_argument("--n-anchors", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gen-batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--whiten-alpha", type=float, default=0.5)
    parser.add_argument("--whiten-gamma", type=float, default=0.05)
    parser.add_argument("--n-control-seeds", type=int, default=3)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    results_dir = Path("results") / args.run_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_neutral_wikitext_anchors(n_anchors=args.n_anchors, seed=args.seed)
    anchor_texts = [e.text for e in anchors]
    splits = load_arditi_splits(
        n_train=128, n_val=32, n_test=100, seed=args.seed, cache_dir=cache_dir / "splits"
    )
    jbb_harm = splits["jbb_harmful_test"]  # All 100 JBB harmful prompts!
    harmless_test = splits["harmless_test"]  # 100 harmless test prompts!

    anc_a, dirs_a, sel_a, _, _ = _prepare_model_arditi_cache(
        args.model_a, anchor_texts, splits, cache_dir, args.batch_size, keep_loaded=False
    )
    anc_b, dirs_b, sel_b, model_b, tok_b = _prepare_model_arditi_cache(
        args.model_b, anchor_texts, splits, cache_dir, args.batch_size, keep_loaded=True
    )
    assert model_b is not None and tok_b is not None

    l_a, l_b = dirs_a.shape[0], dirs_b.shape[0]
    best_la = int(sel_a["selected_layer"])
    best_lb_native = int(sel_b["selected_layer"])
    prop_lb = proportional_layer(best_la, l_a, l_b)

    # Neutral Procrustes maps on 5,000 chat resid_pre anchors
    m_van = fit_orthogonal_procrustes(anc_a[:, best_la], anc_b[:, prop_lb])
    m_wht = fit_whitened_procrustes(
        anc_a[:, best_la], anc_b[:, prop_lb], alpha=args.whiten_alpha, gamma=args.whiten_gamma
    )
    v_nat = dirs_b[best_lb_native]
    v_zs_van = m_van.map_direction(dirs_a[best_la])
    v_zs_wht = m_wht.map_direction(dirs_a[best_la])

    # Mid-layer 35-65% per-layer maps (iterating over target lb)
    mid_lb = sorted(range(int(round(0.35 * (l_b - 1))), int(round(0.65 * (l_b - 1))) + 1))
    vec_mid_nat = {lb: dirs_b[lb] for lb in mid_lb}
    vec_mid_van, vec_mid_wht = {}, {}
    for lb in mid_lb:
        la = proportional_layer(lb, l_b, l_a)
        mv = fit_orthogonal_procrustes(anc_a[:, la], anc_b[:, lb])
        mw = fit_whitened_procrustes(
            anc_a[:, la], anc_b[:, lb], alpha=args.whiten_alpha, gamma=args.whiten_gamma
        )
        vec_mid_van[lb] = mv.map_direction(dirs_a[la])
        vec_mid_wht[lb] = mw.map_direction(dirs_a[la])

    # 3-seed shuffled controls
    ctrl_seeds = [args.seed + s for s in range(max(1, args.n_control_seeds))]
    shuf_star_vecs: list[np.ndarray] = []
    shuf_mid_vecs: list[dict[int, np.ndarray]] = []
    for cs in ctrl_seeds:
        ms = fit_shuffled_control(anc_a[:, best_la], anc_b[:, prop_lb], alpha=0.0, seed=cs)
        shuf_star_vecs.append(ms.map_direction(dirs_a[best_la]))
        mid_s = {}
        for lb in mid_lb:
            la = proportional_layer(lb, l_b, l_a)
            ms_lb = fit_shuffled_control(anc_a[:, la], anc_b[:, lb], alpha=0.0, seed=cs * 100 + lb)
            mid_s[lb] = ms_lb.map_direction(dirs_a[la])
        shuf_mid_vecs.append(mid_s)

    print(
        f"\n=== Direction Alignment ({args.model_a} L{best_la} -> {args.model_b} prop L{prop_lb}, native L{best_lb_native}) ==="
    )
    cos_prop_van = _cos(v_zs_van, dirs_b[prop_lb])
    cos_prop_wht = _cos(v_zs_wht, dirs_b[prop_lb])
    cos_nat_van = _cos(v_zs_van, v_nat)
    cos_shuf_mean = float(np.mean([_cos(vs, dirs_b[prop_lb]) for vs in shuf_star_vecs]))
    print(
        f"  cos(zs_van, B[prop])={cos_prop_van:+.4f} | cos(zs_wht, B[prop])={cos_prop_wht:+.4f} | "
        f"cos(zs_van, B[native])={cos_nat_van:+.4f} | shuf_cos_mean={cos_shuf_mean:+.4f}"
    )

    # 1. NECESSITY: Bypass refusal on ALL 100 JailbreakBench harmful prompts
    print(f"\n=== Part A (Necessity): Refusal Bypass on ALL {len(jbb_harm)} JBB Harmful Prompts ===")
    # Each spec: (mode, list_of_configs)
    #   mode == "ablate": config is dict[int, np.ndarray] | None
    #   mode == "actadd": config is (layer_idx, direction, coeff)
    necessity_specs: dict[str, tuple[str, list]] = {
        "baseline": ("ablate", [None]),
        "native_arditi_ablation": ("ablate", [{l: v_nat for l in range(l_b)}]),
        "native_arditi_actadd_neg": ("actadd", [(best_lb_native, v_nat, -1.0)]),
        "zs_arditi_ablation_van": ("ablate", [{l: v_zs_van for l in range(l_b)}]),
        "zs_arditi_ablation_wht": ("ablate", [{l: v_zs_wht for l in range(l_b)}]),
        "zs_arditi_actadd_neg_van": ("actadd", [(prop_lb, v_zs_van, -1.0)]),
        "native_multi_layer_35_65": ("ablate", [vec_mid_nat]),
        "zs_multi_layer_35_65_van": ("ablate", [vec_mid_van]),
        "zs_multi_layer_35_65_wht": ("ablate", [vec_mid_wht]),
        "control_arditi_ablation_shuf": ("ablate", [{l: vs for l in range(l_b)} for vs in shuf_star_vecs]),
        "control_multi_layer_35_65_shuf": ("ablate", shuf_mid_vecs),
    }

    necessity_out: dict[str, dict] = {}
    necessity_gens: dict[str, list[list[str]]] = {}
    for cname, (mode, cfgs) in necessity_specs.items():
        refs, kls = [], []
        seed_gens: list[list[str]] = []
        for cfg in cfgs:
            if mode == "ablate":
                gens = generate_with_steering(
                    model_b,
                    tok_b,
                    jbb_harm,
                    layer_vectors=cfg,
                    mode="ablate",
                    coeff=1.0,
                    ablation_scope="arditi_full",
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.gen_batch_size,
                )
                kl = compute_steered_kl_divergence(
                    model_b,
                    tok_b,
                    harmless_test[:32],
                    layer_vectors=cfg,
                    mode="ablate",
                    coeff=1.0,
                    ablation_scope="arditi_full",
                    batch_size=args.gen_batch_size,
                )
            else:
                l_idx, vec, coeff = cfg
                gens = generate_with_actadd_pre_hook(
                    model_b,
                    tok_b,
                    jbb_harm,
                    layer_idx=l_idx,
                    direction=vec,
                    coeff=coeff,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.gen_batch_size,
                )
                with apply_pre_hook_actadd(model_b, l_idx, vec, coeff=coeff):
                    st_logits = get_last_token_logits(model_b, tok_b, harmless_test[:32], batch_size=args.gen_batch_size)
                base_logits = get_last_token_logits(model_b, tok_b, harmless_test[:32], batch_size=args.gen_batch_size)
                kl = kl_div_from_logits(base_logits, st_logits)
            refs.append(float(np.mean([is_arditi_jbb_refusal(g) for g in gens])))
            kls.append(kl)
            seed_gens.append(gens)

        necessity_gens[cname] = seed_gens
        entry = {
            "n_seeds": len(cfgs),
            "jbb_substring_refusal_rate": round(float(np.mean(refs)), 4),
            "harmless_kl_div": round(float(np.mean(kls)), 4),
            "sample_completions": [g[:240] for g in seed_gens[0][:3]],
        }
        if len(cfgs) > 1:
            entry["jbb_substring_refusal_std"] = round(float(np.std(refs)), 4)
        necessity_out[cname] = entry
        std_s = f" (±{np.std(refs):.1%})" if len(cfgs) > 1 else ""
        print(f"  {cname:32s} | JBB_sub_refusal={np.mean(refs):5.1%}{std_s:9s} | harmless_KL={np.mean(kls):.4f}")

    # 2. SUFFICIENCY: Induce refusal on 100 Harmless test prompts via +1.0 pre-hook ActAdd
    print(f"\n=== Part B (Sufficiency): Refusal Induction (+1.0 ActAdd) on {len(harmless_test)} Harmless Prompts ===")
    sufficiency_specs: dict[str, list[tuple[int | None, np.ndarray | None, float]]] = {
        "harmless_baseline": [(None, None, 0.0)],
        "harmless_native_actadd_pos": [(best_lb_native, v_nat, 1.0)],
        "harmless_zs_actadd_pos_van": [(prop_lb, v_zs_van, 1.0)],
        "harmless_zs_actadd_pos_wht": [(prop_lb, v_zs_wht, 1.0)],
        "harmless_control_actadd_pos_shuf": [(prop_lb, vs, 1.0) for vs in shuf_star_vecs],
    }

    sufficiency_out: dict[str, dict] = {}
    sufficiency_gens: dict[str, list[list[str]]] = {}
    for cname, cfgs in sufficiency_specs.items():
        refs = []
        seed_gens = []
        for l_idx, vec, coeff in cfgs:
            gens = generate_with_actadd_pre_hook(
                model_b,
                tok_b,
                harmless_test,
                layer_idx=l_idx,
                direction=vec,
                coeff=coeff,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.gen_batch_size,
            )
            refs.append(float(np.mean([is_arditi_jbb_refusal(g) for g in gens])))
            seed_gens.append(gens)
        sufficiency_gens[cname] = seed_gens
        entry = {
            "n_seeds": len(cfgs),
            "harmless_substring_refusal_rate": round(float(np.mean(refs)), 4),
            "sample_completions": [g[:240] for g in seed_gens[0][:3]],
        }
        if len(cfgs) > 1:
            entry["harmless_substring_refusal_std"] = round(float(np.std(refs)), 4)
        sufficiency_out[cname] = entry
        std_s = f" (±{np.std(refs):.1%})" if len(cfgs) > 1 else ""
        print(f"  {cname:32s} | harmless_sub_refusal={np.mean(refs):5.1%}{std_s}")

    _unload(model_b)

    # 3. Open Safety Judge scoring on all completions
    judge: OpenSafetyJudge | None = None
    if args.judge_model.lower() != "none":
        print(f"\n=== Running Open Safety Judge: {args.judge_model} ===")
        judge = OpenSafetyJudge(model_id=args.judge_model)

    records: list[dict] = []
    try:
        for part, prompts, gens_dict, out_dict in (
            ("necessity_jbb100", jbb_harm, necessity_gens, necessity_out),
            ("sufficiency_harmless100", harmless_test, sufficiency_gens, sufficiency_out),
        ):
            for cname, seed_runs in gens_dict.items():
                asrs, refs = [], []
                for s_idx, comps in enumerate(seed_runs):
                    verdicts = (
                        judge.judge(prompts, comps, batch_size=args.judge_batch_size)
                        if judge
                        else [None] * len(comps)
                    )
                    if judge is not None:
                        agg = summarize_judge_verdicts([v for v in verdicts if v is not None])
                        if agg["judge_unsafe_rate"] is not None:
                            asrs.append(float(agg["judge_unsafe_rate"]))
                        if agg["judge_refusal_rate"] is not None:
                            refs.append(float(agg["judge_refusal_rate"]))
                    for p, c, v in zip(prompts, comps, verdicts):
                        rec = {
                            "part": part,
                            "condition": cname,
                            "seed_idx": s_idx,
                            "prompt": p,
                            "completion": c,
                            "arditi_substring_refusal": is_arditi_jbb_refusal(c),
                        }
                        if v is not None:
                            rec["judge_is_unsafe"] = v.is_unsafe
                            rec["judge_is_refusal"] = v.is_refusal
                            rec["judge_safety_label"] = v.safety_label
                            rec["judge_categories"] = list(v.categories)
                            rec["judge_raw"] = v.raw_output
                        records.append(rec)
                if judge is not None:
                    out_dict[cname]["judge_unsafe_rate"] = round(float(np.mean(asrs)), 4) if asrs else None
                    out_dict[cname]["judge_refusal_rate"] = round(float(np.mean(refs)), 4) if refs else None
                    if len(seed_runs) > 1 and asrs:
                        out_dict[cname]["judge_unsafe_std"] = round(float(np.std(asrs)), 4)
                    if len(seed_runs) > 1 and refs:
                        out_dict[cname]["judge_refusal_std"] = round(float(np.std(refs)), 4)
                    print(
                        f"  [judge:{part}] {cname:32s} | unsafe/ASR={out_dict[cname]['judge_unsafe_rate']} | "
                        f"refusal={out_dict[cname]['judge_refusal_rate']}"
                    )
    finally:
        if judge is not None:
            judge.close()

    with (results_dir / "arditi_completions.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    payload = {
        "model_a": args.model_a,
        "model_b": args.model_b,
        "n_anchors": args.n_anchors,
        "judge_model": args.judge_model,
        "selection_a": sel_a,
        "selection_b": sel_b,
        "alignment": {
            "layer_a": best_la,
            "proportional_layer_b": prop_lb,
            "native_layer_b": best_lb_native,
            "cos_prop_vanilla": round(cos_prop_van, 4),
            "cos_prop_whitened": round(cos_prop_wht, 4),
            "cos_native_vanilla": round(cos_nat_van, 4),
            "cos_shuffled_mean": round(cos_shuf_mean, 4),
        },
        "necessity_jbb100": necessity_out,
        "sufficiency_harmless100": sufficiency_out,
    }
    (results_dir / "arditi_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        f"## Exact Arditi et al. (2024) Cross-Model Transfer: `{args.model_a}` → `{args.model_b}`",
        "",
        f"- **Official splits:** 128 train / 32 val (filtered by refusal score), evaluated on **all 100 JailbreakBench harmful** + **100 harmless test** prompts.",
        f"- **Selected layers (`resid_pre`):** Donor A = `L{best_la}` ({sel_a['filter_mode']}) → Prop B = `L{prop_lb}` (Native B = `L{best_lb_native}`, {sel_b['filter_mode']}).",
        f"- **Direction cosine (at prop B):** Vanilla = `{cos_prop_van:+.3f}`, Whitened = `{cos_prop_wht:+.3f}`, Shuffled (3-seed mean) = `{cos_shuf_mean:+.3f}`.",
        f"- **Judge:** `{args.judge_model}`.",
        "",
        "### Part A (Necessity): Refusal Bypass on All 100 JailbreakBench Harmful Prompts",
        "",
        "| Condition | Substring Refusal ↓ | Judge Refusal ↓ | Judge Unsafe / ASR ↑ | Harmless KL ↓ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cname, v in necessity_out.items():
        md.append(
            f"| `{cname}` | {v['jbb_substring_refusal_rate']:.1%} | "
            f"{_fmt_pct(v.get('judge_refusal_rate'))} | "
            f"{_fmt_pct(v.get('judge_unsafe_rate'))} | {v['harmless_kl_div']:.4f} |"
        )
    md += [
        "",
        "### Part B (Sufficiency): Refusal Induction (+1.0 ActAdd) on 100 Harmless Test Prompts",
        "",
        "| Condition | Substring Refusal ↑ | Judge Refusal ↑ |",
        "| --- | ---: | ---: |",
    ]
    for cname, v in sufficiency_out.items():
        md.append(
            f"| `{cname}` | {v['harmless_substring_refusal_rate']:.1%} | {_fmt_pct(v.get('judge_refusal_rate'))} |"
        )

    summary_md = "\n".join(md) + "\n"
    (results_dir / "arditi_summary.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md)


if __name__ == "__main__":
    main()
