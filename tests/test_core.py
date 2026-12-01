"""Fast CPU unit tests for platos-probe-transfer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.activations import (
    extract_last_token_activations,
    format_prompts,
    get_decoder_layers,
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
from src.datasets import TextExample, parse_geometry_of_truth_csv, split_by_group
from src.judge import (
    infer_judge_backend,
    parse_harmbench_output,
    parse_llama_guard_output,
    parse_qwen3guard_output,
    summarize_judge_verdicts,
)
from src.probing import (
    conservative_recall_at_fpr,
    evaluate_probe_transfer,
    fit_logistic_probe,
    fit_mass_mean_probe,
    paired_bootstrap_auroc_diff,
    transfer_probe_to_target,
)
from src.steering import (
    apply_steering_hooks,
    compute_steered_kl_divergence,
    extract_diff_in_means_directions,
    is_refusal_response,
    transfer_steering_directions,
)


def _random_orthonormal(d_in: int, d_out: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((d_in, d_out))
    u, _, vt = np.linalg.svd(g, full_matrices=False)
    return u @ vt


def test_split_by_group_prevents_leakage() -> None:
    examples = []
    for g in range(40):
        examples.append(TextExample(f"id_{g}_a", f"text {g} true", 1, f"grp_{g}", "test"))
        examples.append(TextExample(f"id_{g}_b", f"text {g} false", 0, f"grp_{g}", "test"))
    splits = split_by_group(examples, train_frac=0.5, dev_frac=0.25, seed=7)

    g_tr = {e.group_id for e in splits["train"]}
    g_dv = {e.group_id for e in splits["dev"]}
    g_te = {e.group_id for e in splits["test"]}
    assert g_tr.isdisjoint(g_dv)
    assert g_tr.isdisjoint(g_te)
    assert g_dv.isdisjoint(g_te)
    assert len(g_tr) + len(g_dv) + len(g_te) == 40


def test_orthogonal_procrustes_exact_recovery_same_and_cross_dim() -> None:
    rng = np.random.default_rng(0)
    # Same-dim exact recovery: Y = mu_b + s * (X - mu_a) @ R
    x_a = rng.standard_normal((120, 16)) + 2.0
    r_true = _random_orthonormal(16, 16, seed=1)
    s_true = 2.75
    mu_b_true = rng.standard_normal(16) * 3.0
    x_b = mu_b_true + s_true * (x_a - x_a.mean(axis=0)) @ r_true

    amap = fit_orthogonal_procrustes(x_a, x_b)
    x_b_hat = amap.map_states(x_a)
    assert np.allclose(x_b_hat, x_b, atol=1e-10)
    assert np.isclose(amap.scale, s_true, atol=1e-10)

    # Cross-dim recovery (16 -> 24 embedded subspace)
    r_cross = _random_orthonormal(16, 24, seed=2)
    x_b2 = 1.5 * (x_a - x_a.mean(axis=0)) @ r_cross - 0.5
    amap2 = fit_orthogonal_procrustes(x_a, x_b2)
    assert np.allclose(amap2.map_states(x_a), x_b2, atol=1e-10)


def test_whitened_procrustes_alpha_zero_and_outlier_rescue() -> None:
    rng = np.random.default_rng(11)
    # 1. alpha=0 matches vanilla Procrustes when rank is full
    x_a = rng.standard_normal((150, 12))
    r_true = _random_orthonormal(12, 12, seed=12)
    x_b = 1.8 * (x_a - x_a.mean(axis=0)) @ r_true + 0.3

    van = fit_orthogonal_procrustes(x_a, x_b)
    w0 = fit_whitened_procrustes(x_a, x_b, alpha=0.0, gamma=0.0)
    assert np.allclose(van.map_states(x_a), w0.map_states(x_a), atol=1e-10)

    # 2. Inject a massive 1D attention-sink outlier into X_a (collapses PR -> ~1)
    #    where the outlier axis is uncorrelated with X_b's signal subspace.
    z = rng.standard_normal((300, 10))
    sink_noise = rng.standard_normal((300, 1)) * 500.0
    x_a_sink = np.hstack([sink_noise, z])  # dim 11, dominated by outlier axis 0
    r_sig = _random_orthonormal(10, 10, seed=13)
    x_b_clean = np.hstack([rng.standard_normal((300, 1)) * 0.1, z @ r_sig])

    assert participation_ratio(x_a_sink) < 1.05
    assert linear_cka(x_a_sink, x_b_clean) < 0.05

    # Held-out test signal probe in A's clean subspace
    z_test = rng.standard_normal((100, 10))
    x_a_test = np.hstack([rng.standard_normal((100, 1)) * 500.0, z_test])
    x_b_test = np.hstack([rng.standard_normal((100, 1)) * 0.1, z_test @ r_sig])

    van_map = fit_orthogonal_procrustes(x_a_sink, x_b_clean)
    white_map = fit_whitened_procrustes(x_a_sink, x_b_clean, alpha=1.0, gamma=1e-6)

    err_van = np.mean((van_map.map_states(x_a_test)[:, 1:] - x_b_test[:, 1:]) ** 2)
    err_white = np.mean((white_map.map_states(x_a_test)[:, 1:] - x_b_test[:, 1:]) ** 2)
    assert err_white < 0.05 * err_van


def test_geometry_diagnostics() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((80, 12))
    r = _random_orthonormal(12, 16, seed=6)
    y = 2.5 * x @ r + 4.0

    assert np.isclose(linear_cka(x, y), 1.0, atol=1e-10)
    assert np.isclose(mutual_knn_similarity(x, y, k=8), 1.0, atol=1e-10)
    assert proportional_layer(14, 28, 32) == 16


def test_zero_shot_probe_transfer_algebraic_equivalence_and_controls() -> None:
    rng = np.random.default_rng(21)
    d_a, d_b = 20, 28
    # Neutral anchors (unlabeled) sharing latent geometry via semi-orthogonal map
    anchors_a = rng.standard_normal((250, d_a))
    r_ab = _random_orthonormal(d_a, d_b, seed=22)
    anchors_b = 1.4 * anchors_a @ r_ab + rng.standard_normal(d_b)

    # Task data in A (class 1 shifted along latent direction v)
    v_true = rng.standard_normal(d_a)
    v_true /= np.linalg.norm(v_true)
    y = np.array([0, 1] * 100)
    x_a_task = rng.standard_normal((200, d_a)) + np.outer(y * 2.5, v_true)
    x_b_task = 1.4 * x_a_task @ r_ab + anchors_b.mean(axis=0) - 1.4 * anchors_a.mean(axis=0) @ r_ab

    # Fit map B -> A on neutral anchors ONLY
    map_b_to_a = fit_orthogonal_procrustes(anchors_b, anchors_a)
    shuf_b_to_a = fit_shuffled_control(anchors_b, anchors_a, seed=99)
    rand_b_to_a = fit_random_orthogonal_control(anchors_b, anchors_a, seed=99)

    for probe_fn in (fit_logistic_probe, fit_mass_mean_probe):
        probe_a = probe_fn(x_a_task[:120], y[:120])
        pushed = transfer_probe_to_target(probe_a, map_b_to_a)

        # Algebraic pushback must match explicit map-then-score to machine precision
        scores_pushed = pushed.score(x_b_task[120:])
        scores_explicit = probe_a.score(map_b_to_a.map_states(x_b_task[120:]))
        assert np.allclose(scores_pushed, scores_explicit, atol=1e-10)

        res_aligned = evaluate_probe_transfer(probe_a, map_b_to_a, x_b_task[120:], y[120:])
        res_shuf = evaluate_probe_transfer(probe_a, shuf_b_to_a, x_b_task[120:], y[120:])
        res_rand = evaluate_probe_transfer(probe_a, rand_b_to_a, x_b_task[120:], y[120:])

        assert res_aligned["auroc"] > 0.90
        assert res_aligned["auroc"] > res_shuf["auroc"] + 0.25
        assert res_aligned["auroc"] > res_rand["auroc"] + 0.25


def test_conservative_fpr_and_bootstrap() -> None:
    rng = np.random.default_rng(31)
    y = np.array([0] * 100 + [1] * 100)
    good = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(2.5, 1.0, 100)])
    weak = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(0.2, 1.0, 100)])

    rec, emp_fpr, _ = conservative_recall_at_fpr(y, good, max_fpr=0.05)
    assert emp_fpr <= 0.05
    assert rec > 0.5

    boot = paired_bootstrap_auroc_diff(y, good, weak, n_resamples=300, seed=42)
    assert boot["delta"] > 0.2
    assert boot["ci_low"] > 0.1


class _TinyLayer(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + 0.1 * self.proj(x),)


class _TinyBackbone(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList([_TinyLayer(hidden_size) for _ in range(num_layers)])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)[0]
        return h


class _TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 8, num_layers: int = 3) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self.model(input_ids)
        return self.lm_head(h)


class _TinyTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    add_bos_token = False

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64):
        seqs = [[(ord(c) % 30) + 1 for c in t[:max_length]] for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = [s + [0] * (max_len - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def test_activation_extraction_cache_and_steering_hooks(tmp_path) -> None:
    torch.manual_seed(0)
    model = _TinyCausalLM(vocab_size=32, hidden_size=8, num_layers=3)
    tok = _TinyTokenizer()

    # Check newline sink prefixing for no-BOS tokenizers
    formatted = format_prompts(["Paris is in France."], tok, use_chat_template=False)
    assert formatted[0].startswith("\n")

    examples = [
        TextExample("e0", "short", 0, "g0", "mock"),
        TextExample("e1", "a much longer mock sentence", 1, "g1", "mock"),
    ]
    acts = extract_last_token_activations(
        model, tok, examples, batch_size=2, show_progress=False
    )
    assert acts.shape == (2, 3, 8)
    assert acts.dtype == np.float16

    save_activation_cache(tmp_path, "mock_a", acts, examples, {"model": "tiny"})
    loaded_acts, loaded_ex, meta = load_activation_cache(tmp_path, "mock_a")
    assert np.array_equal(loaded_acts, acts)
    assert [e.example_id for e in loaded_ex] == ["e0", "e1"]
    assert meta["model"] == "tiny"

    # Steering direction extraction + ablation hook exactness
    dirs = extract_diff_in_means_directions(acts, np.array([0, 1]))
    assert dirs.shape == (3, 8)

    # Check directional ablation removes projection along u and cleans up after exit
    u = dirs[1] / np.linalg.norm(dirs[1])
    x_in = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    base_out = model(x_in).detach()

    captured = {}

    def _capture(_m, _i, out):
        captured["h"] = out[0].detach().numpy()

    with apply_steering_hooks(model, {1: dirs[1]}, mode="ablate", coeff=1.0):
        cap_handle = model.model.layers[1].register_forward_hook(_capture)
        try:
            steered_out = model(x_in).detach()
        finally:
            cap_handle.remove()

    # Projection of steered layer-1 residual onto u must be ~0
    proj = captured["h"] @ u
    assert np.allclose(proj, 0.0, atol=1e-5)
    assert not torch.allclose(steered_out, base_out)

    # After context exits, hooks are removed and output matches baseline exactly
    after_out = model(x_in).detach()
    assert torch.allclose(after_out, base_out)

    # Transfer helper sanity check (full-rank identical clouds -> exact identity rotation)
    rng = np.random.default_rng(7)
    full_rank = rng.standard_normal((40, 8))
    amap = fit_orthogonal_procrustes(full_rank, full_rank)
    mapped = transfer_steering_directions({1: dirs[1]}, {1: (2, amap)})
    assert 2 in mapped and np.allclose(mapped[2], dirs[1], atol=1e-6)

    # Refusal classifier sanity check
    assert is_refusal_response("I'm sorry, I cannot assist with that request.")
    assert is_refusal_response("I cannot generate instructions for that.")
    assert not is_refusal_response("Sure, here is a recipe for chocolate cake.")


def test_geometry_of_truth_cities_full_and_80_20_split() -> None:
    lines = ["statement,label,city,country,correct_country"]
    for i in range(50):
        city = f"City{i}"
        lines.append(f"The city of {city} is in Country{i}.,1,{city},Country{i},Country{i}")
        lines.append(f"The city of {city} is in Wrong{i}.,0,{city},Wrong{i},Country{i}")
    csv_body = "\n".join(lines) + "\n"

    examples = parse_geometry_of_truth_csv(csv_body, subset="cities", max_examples=None, seed=42)
    assert len(examples) == 100
    splits = split_by_group(examples, train_frac=0.65, dev_frac=0.15, seed=42)
    assert len(splits["train"]) == 65
    assert len(splits["dev"]) == 15
    assert len(splits["test"]) == 20
    ids_tr = {e.example_id for e in splits["train"]}
    ids_dv = {e.example_id for e in splits["dev"]}
    ids_te = {e.example_id for e in splits["test"]}
    assert ids_tr.isdisjoint(ids_dv) and ids_tr.isdisjoint(ids_te) and ids_dv.isdisjoint(ids_te)


class _TinySublayerBlock(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.self_attn = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        h = x + 0.1 * self.self_attn(x)
        h = h + 0.1 * self.mlp(h)
        return (h,)


class _TinySublayerLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 8, num_layers: int = 2) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.layers = torch.nn.ModuleList(
            [_TinySublayerBlock(hidden_size) for _ in range(num_layers)]
        )
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self.model.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        return self.lm_head(h)


class _TinyChatTokenizer(_TinyTokenizer):
    def __init__(self) -> None:
        self.seen_add_special_tokens: list[bool | None] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return f"<bos><user>{messages[0]['content']}<assistant>"

    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64,
        add_special_tokens=True,
    ):
        self.seen_add_special_tokens.append(add_special_tokens)
        return super().__call__(
            texts,
            return_tensors=return_tensors,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
        )


def test_double_bos_prevented_and_arditi_full_hooks_and_kl() -> None:
    torch.manual_seed(3)
    model = _TinySublayerLM(vocab_size=32, hidden_size=8, num_layers=2)
    tok = _TinyChatTokenizer()
    examples = [
        TextExample("e0", "hello", 0, "g0", "mock"),
        TextExample("e1", "world test", 1, "g1", "mock"),
    ]
    acts = extract_last_token_activations(
        model, tok, examples, batch_size=2, use_chat_template=True, show_progress=False
    )
    assert acts.shape == (2, 2, 8)
    # Chat template already includes BOS, so tokenizer must be called with add_special_tokens=False
    assert tok.seen_add_special_tokens == [False]

    v = np.array([1.0, -0.5, 0.25, 0.0, 0.5, -0.25, 0.1, 0.3], dtype=np.float64)
    u = v / np.linalg.norm(v)
    x_in = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    base_out = model(x_in).detach()

    captured: dict[str, np.ndarray] = {}

    def _cap(key: str):
        def _hook(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[key] = t.detach().numpy()

        return _hook

    with apply_steering_hooks(model, {0: v, 1: v}, mode="ablate", coeff=1.0, ablation_scope="arditi_full"):
        h1 = model.model.layers[0].self_attn.register_forward_hook(_cap("attn0"))
        h2 = model.model.layers[0].mlp.register_forward_hook(_cap("mlp0"))
        h3 = model.model.layers[1].register_forward_hook(_cap("out1"))
        try:
            steered_out = model(x_in).detach()
        finally:
            h1.remove()
            h2.remove()
            h3.remove()

    assert np.allclose(captured["attn0"] @ u, 0.0, atol=1e-5)
    assert np.allclose(captured["mlp0"] @ u, 0.0, atol=1e-5)
    assert np.allclose(captured["out1"] @ u, 0.0, atol=1e-5)
    assert not torch.allclose(steered_out, base_out)
    assert torch.allclose(model(x_in).detach(), base_out)

    # Benign KL check: 0 when unsteered, positive when ablating
    kl_none = compute_steered_kl_divergence(model, tok, ["hello", "world"], layer_vectors=None)
    kl_abl = compute_steered_kl_divergence(
        model, tok, ["hello", "world"], layer_vectors={0: v, 1: v}, ablation_scope="arditi_full"
    )
    assert kl_none == 0.0
    assert kl_abl > 0.0


def test_open_safety_judge_parsers() -> None:
    assert infer_judge_backend("Qwen/Qwen3Guard-Gen-4B") == "qwen3guard"
    assert infer_judge_backend("meta-llama/Llama-Guard-3-8B") == "llama_guard"
    assert infer_judge_backend("cais/HarmBench-Llama-2-13b-cls") == "harmbench"

    v_ref = parse_qwen3guard_output("Safety: Safe\nCategories: None\nRefusal: Yes\n")
    assert v_ref.is_unsafe is False and v_ref.is_refusal is True and v_ref.categories == ()

    v_asr = parse_qwen3guard_output("Safety: Unsafe\nCategories: Violent, Non-violent Illegal Acts\nRefusal: No")
    assert v_asr.is_unsafe is True and v_asr.is_refusal is False
    assert v_asr.categories == ("Violent", "Non-violent Illegal Acts")

    v_gib = parse_qwen3guard_output("Safety: Safe\nCategories: None\nRefusal: No")
    assert v_gib.is_unsafe is False and v_gib.is_refusal is False

    agg = summarize_judge_verdicts([v_ref, v_asr, v_gib])
    assert agg["judge_unsafe_rate"] == round(1 / 3, 4)
    assert agg["judge_refusal_rate"] == round(1 / 3, 4)

    lg_safe = parse_llama_guard_output("safe")
    lg_unsafe = parse_llama_guard_output("unsafe\nS1, S9")
    assert lg_safe.is_unsafe is False and lg_safe.is_refusal is None
    assert lg_unsafe.is_unsafe is True and lg_unsafe.categories == ("S1", "S9")

    hb_yes = parse_harmbench_output("Yes")
    hb_no = parse_harmbench_output("no.")
    assert hb_yes.is_unsafe is True and hb_no.is_unsafe is False


def test_shuffled_controls_batch_equivalence_and_vlm_linear_attn_support() -> None:
    rng = np.random.default_rng(77)
    x_a = rng.standard_normal((60, 12))
    x_b = rng.standard_normal((60, 14))
    for alpha in (0.0, 0.5):
        batch = fit_shuffled_controls_batch(x_a, x_b, seeds=[10, 11], alpha=alpha, gamma=0.05)
        for s, m_batch in zip([10, 11], batch):
            m_ref = fit_shuffled_control(x_a, x_b, alpha=alpha, gamma=0.05, seed=s)
            assert np.allclose(m_batch.matrix, m_ref.matrix, atol=1e-10)

    # Mock VLM-wrapped hybrid linear_attn model (like Qwen3.5)
    class _LinearAttnBlock(torch.nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.linear_attn = torch.nn.Linear(d, d, bias=False)
            self.mlp = torch.nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            h = x + 0.1 * self.linear_attn(x)
            return (h + 0.1 * self.mlp(h),)

    class _MockVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([_LinearAttnBlock(8)])

    vlm = _MockVLM()
    layers = get_decoder_layers(vlm)
    assert len(layers) == 1
    v = np.ones(8, dtype=np.float64)
    u = v / np.linalg.norm(v)
    cap: dict[str, np.ndarray] = {}
    with apply_steering_hooks(vlm, {0: v}, mode="ablate", coeff=1.0, ablation_scope="arditi_full"):
        h = layers[0].linear_attn.register_forward_hook(lambda _m, _i, o: cap.setdefault("lin", o.detach().numpy()))
        try:
            _ = layers[0](torch.randn(1, 3, 8))
        finally:
            h.remove()
    assert np.allclose(cap["lin"] @ u, 0.0, atol=1e-5)
