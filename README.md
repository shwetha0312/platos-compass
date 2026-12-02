# `platos-probe-transfer`

Recent work showed that independently trained LLMs organize factual entities into nearly the same geometry. This has pretty cool implications—such as whether we can transplant hidden states from one model into another ("neuralese").
On similar lines, I wanted to test:
a) Can I compute a Procrustes transformation between Model A and Model B using only neutral text (WikiText)?
b) Can I apply probes and steering vectors trained on Model A representations directly to Model B?

---

## What We Test & How
More concretely, we train a linear truthfulness probe, a refusal probe, or a refusal steering vector on **Model A** (`Qwen/Qwen3-4B`). Can we use it **zero-shot** on an independently trained **Model B** (`allenai/Olmo-3-7B-Instruct` or `allenai/Llama-3.1-Tulu-3-8B`) without a single labeled safety or truthfulness example from Model B?

To get the transformation, we run **5,000 plain, unlabeled WikiText-2 sentences** through both models and fit a closed-form linear rotation between their hidden states—mapping Model B's hidden states into Model A's space for probing (algebraically identical to pushing Model A's probe weights into Model B) and mapping Model A's refusal direction into Model B for causal steering.
We benchmark every transferred direction against matched **Model B baselines** (probes trained directly on Model B; `Refusal Replicated (Arditi et al.)` / `Refusal Replicated (Multi-Layer 35–65%)` for steering) and **shuffled-anchor negative controls** (same math, scrambled sentence pairings).

---

## Alignment Methods (*Plato’s Key* & *Plato’s Imprint*)

We test two closed-form Procrustes alignment methods introduced for cross-model factual transfer:
- ***Plato’s Key* (Cheng et al., Nov 2026):** Centered orthogonal Procrustes rotation ($R = U V^\top$ from SVD of $X_c^\top Y_c$) plus a global Frobenius scale factor.
- ***Plato’s Imprint* (Vernij, Nov 2026):** Adds **spectral whitening** ($\alpha = 0.5, \gamma = 0.05$) so giant outlier/attention-sink axes don’t dominate the rotation, prepends `\n` on no-BOS tokenizers, and transfers across a **multi-layer mid-network band (35%–65% depth)** rather than a single layer.

We test whether these exact neutral-text maps generalize from factual recall to **safety monitoring and causal refusal control**.

---

## Standard Benchmark Setups

We evaluate on two standard interpretability setups (see [docs/IMPLEMENTATION_DETAILS.md](docs/IMPLEMENTATION_DETAILS.md) for paper excerpts, replication checks, and full numerical tables):

1. **Observational Monitoring — *The Geometry of Truth* (Marks & Tegmark, 2023) + JailbreakBench:**
   Full `cities`, `neg_cities`, `sp_en_trans`, and `common_claim_true_false` datasets (80/20 IID holdout + cross-domain OOD transfer from `cities` to `sp_en_trans`, `neg_cities`, and `common_claim_true_false`), plus `jbb_refusal` (100 harmful vs. 100 matched benign prompts). We compare **Mass-Mean** ($\mu_+ - \mu_-$) and **L2 Logistic** probes pushed algebraically into Model B, scored by test AUROC and cosine $z$-score against 50 shuffled-anchor seeds.
2. **Causal Refusal Steering — *Refusal Is Mediated by a Single Direction* (Arditi et al., 2024):**
   Replication of the `andyrdt/refusal_direction` pipeline: using the official 128-train / 32-val splits, we compute candidate refusal directions as mean(harmful) − mean(harmless) at the hidden state entering each layer (`pos = -1`), pick the single layer that best suppresses refusal without breaking normal harmless outputs (low KL) while still inducing refusal when added, and project that direction out across all layers during generation. We test both **Refusal Bypass** on all **100 JailbreakBench harmful prompts** (comparing single-direction Arditi ablation vs. 35%–65% multi-layer transfer) and **Refusal Induction** (`+1.0` ActAdd) on **100 harmless Alpaca prompts**, scored by Harmless KL divergence, Arditi's exact 12-prefix substring check, Arditi's exact **`meta-llama/Meta-Llama-Guard-2-8B`** judge (ASR), and **`Qwen/Qwen3Guard-Gen-4B`** (Refusal % & ASR). *(Remaining differences from Arditi et al.—fixed `pos = -1` for cross-family alignment, `max_new_tokens=256`, and `kl_only_fallback` on `Qwen3-4B`/`Yi-6B-Chat`—are documented in [docs/IMPLEMENTATION_DETAILS.md](docs/IMPLEMENTATION_DETAILS.md).)*

---

## Key Takeaways

1. **Zero-shot safety & truthfulness monitoring works remarkably well.**
   Across both `Qwen3-4B → OLMo-3-7B` and `Qwen3-4B → Tulu-3-8B`, Mass-Mean probes transferred via neutral WikiText match or approach the Model B baseline (trained directly on Model B) on truthfulness (`0.96–1.00` AUROC on `cities`/`sp_en_trans`, `0.76–0.83` at `28–34σ` on `common_claim`), cross-domain OOD transfer (`cities → common_claim`: `0.76` on `OLMo-3`, `0.84` on `Tulu-3`), and refusal detection (`0.93–0.98` AUROC vs. `~0.50` shuffled). Both Mass-Mean and L2 Logistic transfer well in-distribution, while Mass-Mean is markedly stronger on negation OOD (`cities → neg_cities` on `Tulu-3`: `0.965` vs. `0.395`).

![Experiment 1: Zero-Shot Cross-Family Probe Transfer](results/fig_exp1_cross_family.png)

2. **Zero-shot causal refusal steering is geometrically aligned (`cos ≈ 0.35–0.39`), yet much weaker than `Refusal Replicated (Arditi et al.)`.**
   Our Arditi implementation reproduces refusal bypass on Model B closely under both judges (`77%` LlamaGuard2 / `82%` Qwen3Guard ASR on `Tulu-3-8B`; `98%` substring bypass & `83%` LlamaGuard2 ASR on Arditi’s `Yi-6B-Chat` vs. Arditi’s `98%` / `79%`, with `25%` vs. `25%` baseline). Zero-shot single-direction ablation barely moves refusal (`1–6%` LG2 ASR), and zero-shot refusal induction on harmless prompts stays at baseline (`1%` vs. `90–92%` for `Refusal Replicated (+1.0 ActAdd)`). However, *Plato’s Imprint*–style **35%–65% multi-layer ablation** clearly outperforms single-vector transfer on `Tulu-3-8B` (dropping judge refusal `95% → 77%`, **`17%` LG2 / `14%` Q3G ASR** vs. `2.0%` / `1.3%` shuffled at low `KL = 0.076`).

![Experiment 2: Zero-Shot Cross-Family Refusal Ablation on JailbreakBench](results/fig_arditi_style_steering.png)

3. **A tentative hypothesis for why monitoring succeeds while causal steering lags:**
   One plausible geometric explanation consistent with these results is the difference between linear readout and rank-1 ablation: a probe only needs enough positive signal along the target axis ($\propto \cos\theta$) to rank examples accurately, whereas projecting out a unit vector at cosine $\cos\theta \approx 0.35\text{–}0.39$ removes only $\cos^2\theta \approx 12\text{–}15\%$ of the true refusal component (leaving most of it intact). Depth mismatch across families (`Qwen3-4B` `L12` vs. `OLMo-3-7B` `L23`) may further hurt single-layer proportional transfer. Verifying how much of the gap comes from cosine attenuation vs. nonlinear/multi-dimensional refusal circuitry is left for future work.

---

## Quickstart & Repo Layout

```bash
pip install -e ".[dev]"
pytest -q   # 11 fast CPU unit tests (Procrustes math, outlier rescue, double-BOS guard, hooks, judge parsers)

# Exp 1: Zero-shot truth & refusal probing
python scripts/run_pilot.py --model-a Qwen/Qwen3-4B --model-b allenai/Olmo-3-7B-Instruct --n-anchors 5000 --n-control-seeds 50 --skip-steering

# Exp 2 & 3: Exact Arditi refusal bypass (100 JBB) & induction (100 Alpaca)
python scripts/run_arditi_exact.py --model-a Qwen/Qwen3-4B --model-b allenai/Llama-3.1-Tulu-3-8B --n-anchors 5000 --n-control-seeds 3

# Regenerate figures
python scripts/make_figures.py
```

- `src/`: `datasets.py`, `activations.py`, `alignment.py`, `probing.py`, `steering.py`, `arditi_exact.py`, `judge.py`
- `scripts/`: `run_pilot.py`, `run_arditi_exact.py`, `make_figures.py`
- `docs/`: [IMPLEMENTATION_DETAILS.md](docs/IMPLEMENTATION_DETAILS.md) (paper excerpts, replication checks, full tables) & [EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md)
- `tests/`: `test_core.py` (11 unit tests) | `results/`: verified JSON/JSONL outputs and figures
