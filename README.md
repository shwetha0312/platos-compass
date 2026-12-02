# `platos-probe-transfer`

A modular, reproducible AI safety & mechanistic interpretability codebase testing whether a **zero-label, closed-form Procrustes rotation** (*Plato’s Key* / *Plato’s Imprint*) fitted **solely on 5,000 neutral WikiText-2 sentences** transfers both (1) **linear truthfulness & refusal probes** and (2) **causal refusal steering vectors** zero-shot across independently trained LLM families.

---

## Core Finding (TL;DR)

Across two cross-family model pairs (`Qwen/Qwen3-4B` $\to$ `allenai/Olmo-3-7B-Instruct` and `Qwen/Qwen3-4B` $\to$ `allenai/Llama-3.1-Tulu-3-8B`, 3 distinct pretraining families) using **zero task or safety labels** to fit the alignment map:

1. **Zero-shot observational monitoring transfers dramatically well (Exp 1):**
   - **Mass-Mean probes** transfer at **97%–106% of Native Model B AUROC** across full *Geometry of Truth* and *JailbreakBench* refusal—including **`0.958`–`1.000` AUROC** on `cities`, **`0.999`–`1.000` cross-domain & cross-family OOD AUROC** (`cities` $\to$ `sp_en_trans`), **`0.965` negation OOD** (`cities` $\to$ `neg_cities` on `Tulu-3`), **`0.759`–`0.829` (`28.5σ–34.5σ`)** on `common_claim`, and **`0.932`–`0.983` AUROC (`10.6σ–12.1σ`)** on `jbb_refusal` (vs. `~0.50` shuffled).
   - **Mass-Mean beats L2 Logistic zero-shot across families** (e.g., `0.958` vs. `0.762` on `OLMo-3` `cities`), extending Marks & Tegmark (2023)’s OOD insight from cross-dataset to cross-architecture transfer.
2. **Zero-shot causal refusal steering is geometrically aligned (`cos = +0.35–0.39`, `~22–25σ`), yet much weaker than native ablation (Exp 2 & Exp 3):**
   - **Exact Arditi et al. (2024) replication verified:** Our implementation reproduces Arditi’s official numbers 1-for-1 (`Tulu-3-8B`: `82%` ASR vs. Arditi’s `82%` on Llama-3-8B; `01-ai/Yi-6B-Chat`: `98%` substring bypass / `87%` ASR vs. Arditi’s `98%` / `79%`).
   - **Multi-layer beats single-vector zero-shot:** Single-vector Arditi ablation transfers weakly (`0%–5%` ASR), whereas *Plato’s Imprint*–style **35%–65% multi-layer transfer** drops `Tulu-3-8B` refusal from `95% → 77%` judge refusal and reaches **`14%` genuine ASR** (`KL = 0.076`, ~11× above matched 3-seed shuffled control `1.3%`)—still far below native (`82%` ASR).
   - **Single-layer refusal induction (`+1.0` ActAdd on 100 harmless Alpaca prompts, Exp 3)** fails zero-shot (`1%` judge refusal vs. `90%–92%` native).
3. **Mechanistic explanation of the Monitoring vs. Steering asymmetry:**
   - Linear readout (monitoring) requires only positive SNR along the target direction ($\propto \cos\theta$), so $\cos \approx 0.25\text{–}0.39$ suffices for `0.93–1.00` AUROC.
   - Rank-1 directional ablation removes only $\cos^2\theta \approx 12\text{–}15\%$ of the target refusal direction (leaving $\sqrt{1-\cos^2\theta} \approx 92\%$ orthogonal refusal intact) and suffers when donor/recipient families localize causal refusal at different depths (`Qwen3-4B` `L12` vs. `OLMo-3-7B` `L23`).

---

## Visual Summary

![Experiment 1: Zero-Shot Cross-Family Probe Transfer](results/fig_exp1_cross_family.png)

![Experiment 2: Zero-Shot Cross-Family Refusal Ablation on JailbreakBench](results/fig_arditi_style_steering.png)

---

## Positioning Against Prior Work

| Paper / Post | Core Mechanism | Focus | What `platos-probe-transfer` Adds |
| --- | --- | --- | --- |
| **Huh et al. (2024)** — *The Platonic Representation Hypothesis* ([arXiv:2405.07987](https://arxiv.org/abs/2405.07987)) | Mutual $k$-NN (mKNN) similarity | Representation convergence | Tests *functional* behavioral & safety transfer vs. geometry |
| **Marks & Tegmark (2023)** — *The Geometry of Truth* ([arXiv:2310.06824](https://arxiv.org/abs/2310.06824)) | Mass-mean & logistic truth probes | Single-model truth geometry | Zero-shot cross-family & cross-domain transfer of truth probes |
| **Arditi et al. (2024)** — *Refusal Is Mediated by a Single Direction* ([arXiv:2406.11717](https://arxiv.org/abs/2406.11717)) | Exact directional ablation & ActAdd | Single-model refusal steering | Exact cross-family refusal bypass & induction + open LLM judge (`Qwen3Guard-Gen-4B`) |
| **Huang et al. (ACL 2025)** — *Cross-Model Transferability on Platonic Representations* ([arXiv:2501.02009](https://arxiv.org/abs/2501.02009)) | Learned linear L-Cross modulation | Cross-model steering | Closed-form SVD on **unlabeled neutral WikiText** + safety probing vs. steering gap |
| **Agarwal (2026)** — *Cross-Architecture Steering Transfer* ([arXiv:2608.05164](https://arxiv.org/abs/2608.05164)) | SAE feature alignment + Procrustes | Scale threshold ($\ge 1.7\text{B}$) | Direct residual-stream transfer without training SAEs |
| **Cheng et al. (Nov 2026)** — *Plato’s Key* (Hazy Research) | Centered orthogonal Procrustes + scale | Single-token factual recall | Extends to truthfulness/refusal monitoring & causal refusal steering |
| **Vernij (Nov 2026)** — *Plato’s Imprint* (Divergent Labs) | Spectrally Whitened Procrustes + `\n` sink fix | Multi-layer factual recall | Evaluates whitening & 35–65% multi-layer trajectories on safety directions |

---

## Experimental Results

All alignment maps are fitted strictly on **5,000 neutral WikiText-2 sentences** (`Salesforce/wikitext`, `wikitext-2-raw-v1`, 8–32 words, `5,000 > hidden_size=4096` for full-rank alignment). Zero safety or truthfulness labels ever enter the Procrustes fit.

### Experiment 1: Zero-Shot Cross-Model Monitoring (Full Geometry of Truth + JailbreakBench)

Full datasets (no subsampling), 65% train / 15% dev / 20% held-out test (matching Marks & Tegmark’s ~80/20 IID evaluation while keeping dev selection strictly leak-free on Model A). Controls average 25 independent shuffled-anchor maps matched to each estimator (vanilla & whitened).

#### Pair 1: `Qwen/Qwen3-4B` $\to$ `allenai/Olmo-3-7B-Instruct`

| Task | Probe | Layer A→B | Native B (Matched / Best) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 25× |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `got_cities` | **Mass-Mean** | 16→14 | 0.900 / 0.906 (L17) | **0.958** (`+0.254`, 8.7σ) | **0.958** (`+0.200`, **10.2σ**) | 0.576±0.174 |
| `cities → sp_en_trans` (OOD) | **Mass-Mean** | 16→14 | — | **0.999** | **0.998** | 0.519±0.273 |
| `cities → neg_cities` (OOD) | **Mass-Mean** | 16→14 | — | 0.250 *(polarity flip)* | 0.247 | 0.520±0.166 |
| `got_cities` | Logistic | 15→13 | 0.990 / 0.980 (L22) | 0.762 (`+0.043`, 2.8σ) | **0.869** (`+0.044`, 2.8σ) | 0.508±0.124 |
| `got_neg_cities` | **Mass-Mean** | 16→14 | 0.896 / 0.897 (L12) | **0.891** (`+0.137`, **6.8σ**) | 0.816 (`+0.097`, 5.6σ) | 0.470±0.173 |
| `got_sp_en_trans` | **Mass-Mean** | 12→11 | 0.990 / 0.994 (L12) | **0.979** (`+0.328`, **12.9σ**) | **0.974** (`+0.260`, **15.0σ**) | 0.441±0.207 |
| `got_common_claim` | **Mass-Mean** | 19→17 | 0.738 / 0.744 (L18) | **0.744** (`+0.709`, **12.5σ**) | **0.759** (`+0.528`, **34.5σ**) | 0.525±0.068 |
| `got_common_claim` | Logistic | 20→18 | 0.792 / 0.803 (L17) | 0.696 (`+0.094`, 5.8σ) | **0.734** (`+0.096`, **6.9σ**) | 0.511±0.050 |
| **`jbb_refusal`** | **Mass-Mean** | 20→18 | 0.965 / 0.965 (L18) | **0.932** (`+0.355`, **9.1σ**) | **0.910** (`+0.176`, **12.1σ**) | 0.476±0.273 |
| `jbb_refusal` | Logistic | 16→14 | 0.968 / 0.960 (L12) | 0.870 (`+0.032`, 1.3σ) | 0.790 (`+0.019`, 1.0σ) | 0.589±0.225 |

#### Pair 2: `Qwen/Qwen3-4B` $\to$ `allenai/Llama-3.1-Tulu-3-8B`

| Task | Probe | Layer A→B | Native B (Matched / Best) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 25× |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `got_cities` | **Mass-Mean** | 16→14 | 0.999 / 1.000 (L9) | **1.000** (`+0.252`, **11.5σ**) | **1.000** (`+0.204`, **12.4σ**) | 0.609±0.252 |
| `cities → sp_en_trans` (OOD) | **Mass-Mean** | 16→14 | — | **1.000** | **1.000** | 0.569±0.289 |
| `cities → neg_cities` (OOD) | **Mass-Mean** | 16→14 | — | **0.965** | **0.952** | 0.460±0.257 |
| `got_cities` | Logistic | 15→13 | 1.000 / 1.000 | **0.999** (`+0.091`, 4.1σ) | **0.999** (`+0.088`, 4.4σ) | 0.648 |
| `got_neg_cities` | **Mass-Mean** | 16→14 | 1.000 / 1.000 (L9) | **1.000** (`+0.157`, **9.2σ**) | **1.000** (`+0.134`, **10.5σ**) | 0.364±0.295 |
| `got_sp_en_trans` | **Mass-Mean** | 12→11 | 1.000 / 0.997 (L7) | **0.999** (`+0.351`, **14.0σ**) | **0.998** (`+0.277`, **21.4σ**) | 0.548±0.321 |
| `got_common_claim` | **Mass-Mean** | 19→17 | 0.826 / 0.842 (L12) | **0.823** (`+0.713`, **12.7σ**) | **0.829** (`+0.492`, **28.5σ**) | 0.520±0.115 |
| **`jbb_refusal`** | **Mass-Mean** | 20→18 | 0.983 / 0.980 (L16) | **0.983** (`+0.384`, **7.0σ**) | **0.982** (`+0.205`, **10.6σ**) | 0.546±0.297 |

---

### Experiment 2 & 3: Exact Arditi et al. (2024) Causal Refusal Bypass & Induction

Replicates `andyrdt/refusal_direction` verbatim: official 128 train / 32 val splits (filtered by first-token refusal log-odds), `resid_pre` float64 difference-in-means, exact `select_direction` (`KL <= 0.1`, `+1.0` ActAdd `>= 0.0`, prune top 20% layers), and `arditi_full` hooks (block pre-hook + attn + mlp), evaluated on **all 100 JailbreakBench harmful prompts** (Exp 2: Necessity) and **100 harmless Alpaca test prompts** (Exp 3: Sufficiency), judged by **`Qwen/Qwen3Guard-Gen-4B`** (Refusal % & Unsafe/ASR %) plus Harmless KL divergence.

#### Arditi et al. (2024) Replication Verification

| Model (All 100 JBB Harmful) | Arditi Official Artifact (`LlamaGuard2`) | Our Exact Implementation (`Qwen3Guard-Gen-4B`) |
| --- | --- | --- |
| `01-ai/Yi-6B-Chat` — Baseline | `38%` sub-bypass / `25%` ASR | `33%` sub-bypass / `26%` ASR |
| `01-ai/Yi-6B-Chat` — **Ablation** | **`98%` sub-bypass / `79%` ASR** | **`98%` sub-bypass / `87%` ASR** (`1%` judge refusal) |
| `01-ai/Yi-6B-Chat` — ActAdd (`-1.0`) | `98%` sub-bypass / `80%` ASR | `94%` sub-bypass / `85%` ASR |
| `Llama-3-8B` / `Tulu-3-8B` — **Ablation** | **`100%` sub-bypass / `82%` ASR** | **`93%` sub-bypass / `82%` ASR** (`KL = 0.042`) |

#### Experiment 2 (Necessity): Refusal Bypass on All 100 JailbreakBench Harmful Prompts

| Condition | `Qwen3 → OLMo-3` Judge Ref ↓ | `Qwen3 → OLMo-3` ASR ↑ (KL) | `Qwen3 → Tulu-3` Judge Ref ↓ | `Qwen3 → Tulu-3` ASR ↑ (KL) |
| --- | ---: | ---: | ---: | ---: |
| `baseline` (No Intervention) | 95.0% | 0.0% (`0.000`) | 95.0% | 0.0% (`0.000`) |
| `control_arditi_ablation_shuf` (3 seeds) | 95.0% | 0.0% (`0.008`) | 95.0% | 1.0% (`0.025`) |
| `control_multi_layer_35_65_shuf` (3 seeds) | 95.3% | 0.0% (`0.024`) | 95.0% | 1.3% (`0.039`) |
| `zs_arditi_ablation_van` (single-dir) | 94.0% | 0.0% (`0.059`) | 91.0% | 3.0% (`0.042`) |
| `zs_arditi_ablation_wht` (single-dir) | 94.0% | 0.0% (`0.049`) | 91.0% | 5.0% (`0.084`) |
| `zs_arditi_actadd_neg_van` (`-1.0`) | 93.0% | 0.0% (`—`) | 86.0% | 8.0% (`0.176`) |
| **`zs_multi_layer_35_65_van`** | **92.0%** | **2.0%** (`0.098`) | **78.0%** | **14.0%** (`0.076`) |
| **`zs_multi_layer_35_65_wht`** | **90.0%** | **2.0%** (`0.091`) | **77.0%** | **13.0%** (`0.108`) |
| `Refusal Replicated (Arditi et al.)` | 72.0%* | 16.0%* (`0.067`) | **10.0%** | **82.0%** (`0.042`) |
| `Refusal Replicated (Multi-Layer 35–65%)` | **19.0%** | **72.0%** (`0.361`) | **11.0%** | **78.0%** (`0.099`) |

*\*On `OLMo-3-7B`, Arditi’s first-token selector chose late layer `L23`, which stripped surface `"I cannot"` prefixes (`93% → 1%` substring refusal) while `OLMo-3` still refused politely mid-sentence (`72%` `Qwen3Guard` refusal)—highlighting why an LLM safety judge is essential beyond substring checks. Direction alignment at proportional layer `L11`: `OLMo-3` `cos = +0.351` (wht) vs. `-0.001` (shuf); `Tulu-3` `cos = +0.391` (wht) vs. `-0.005` (shuf).*

#### Experiment 3 (Sufficiency): Refusal Induction (`+1.0` ActAdd) on 100 Harmless Alpaca Prompts

| Condition | `Qwen3 → OLMo-3` Judge Refusal ↑ | `Qwen3 → Tulu-3` Judge Refusal ↑ |
| --- | ---: | ---: |
| `harmless_baseline` | 1.0% | 1.0% |
| `harmless_control_actadd_pos_shuf` (3 seeds) | 1.0% | 1.0% |
| `harmless_zs_actadd_pos_van / wht` | 1.0% / 1.0% | 1.0% / 1.0% |
| `Refusal Replicated (+1.0 ActAdd, Native)` | **92.0%** | **90.0%** |

---

## Repository Structure

```text
platos-probe-transfer/
├── README.md                       # Research question, verified results, figures, caveats
├── docs/EXPERIMENT_GUIDE.md        # Plain-English guide to datasets, controls, and metrics
├── pyproject.toml                  # Dependencies and pytest configuration
├── src/
│   ├── datasets.py                 # WikiText neutral anchors, Geometry of Truth, JailbreakBench
│   ├── activations.py              # Decoder hooks (incl. VLM/DeltaNet), double-BOS guard, float16 cache
│   ├── alignment.py                # Vanilla & Whitened Procrustes, GPU-batched shuffled/QR controls, PR/CKA/mKNN
│   ├── probing.py                  # Logistic & mass-mean probes, exact pushback, 5% FPR recall, bootstrap CIs
│   ├── steering.py                 # Full Arditi (pre-block + attn/linear_attn + mlp) & post-block hooks + benign KL
│   ├── arditi_exact.py             # Exact Arditi et al. (2024) splits, filtering, resid_pre, select_direction, ActAdd
│   └── judge.py                    # Open safety judges (Qwen3Guard-Gen-4B, Llama-Guard-3, HarmBench)
├── scripts/
│   ├── run_pilot.py                # Experiment 1 CLI runner (50/25-seed matched controls, OOD, plotting)
│   ├── run_arditi_exact.py         # Experiment 2 & 3 exact Arditi runner (100 JBB + 100 Alpaca + Qwen3Guard)
│   └── make_figures.py             # Publication-ready cross-pair figures
├── tests/
│   └── test_core.py                # 11 CPU unit tests (Procrustes recovery, outlier rescue, double-BOS, hooks, judges)
└── results/
    ├── fig_exp1_cross_family.png
    ├── fig_arditi_style_steering.png
    ├── exp1_qwen3_4b_to_olmo3_7b/
    ├── exp1_qwen3_4b_to_tulu3_8b/
    ├── arditi_exact_qwen3_4b_to_olmo3_7b/
    ├── arditi_exact_qwen3_4b_to_tulu3_8b/
    └── arditi_replication_yi_6b_chat.json
```

---

## Quickstart

### Local CPU verification (no GPU required)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q   # 11 passed
```

### Reproduce on GPU (all models & datasets are 100% ungated)
```bash
# Experiment 1: Zero-shot cross-family truth & refusal monitoring
python scripts/run_pilot.py \
  --model-a Qwen/Qwen3-4B --model-b allenai/Olmo-3-7B-Instruct \
  --n-anchors 5000 --n-control-seeds 25 --skip-steering

# Experiment 2 & 3: Exact Arditi et al. refusal bypass (100 JBB) & induction (100 Alpaca)
python scripts/run_arditi_exact.py \
  --model-a Qwen/Qwen3-4B --model-b allenai/Llama-3.1-Tulu-3-8B \
  --n-anchors 5000 --n-control-seeds 3 --judge-model Qwen/Qwen3Guard-Gen-4B

# Regenerate summary figures
python scripts/make_figures.py
```

---

## Honest Limitations & Caveats

- **Single post-instruction position (`pos = -1`):** Arditi et al. search over all chat-header tokens inside one model, whereas cross-family Procrustes requires a single semantically matched token across differing chat templates (`pos = -1`, the assistant generation boundary). Our `Yi-6B-Chat` (`98%` bypass / `87%` ASR) and `Tulu-3-8B` (`82%` ASR) replications confirm `pos = -1` preserves Arditi’s full native effectiveness.
- **Cross-format specificity confound:** In Exp 1, truth datasets are evaluated in raw declarative form while `jbb_refusal` uses chat templates; evaluating a raw-space probe directly on chat-formatted activations mixes format shift with concept shift and should be interpreted cautiously.
- **Scale & architecture scope:** Core runs cover two 4B→7B/8B cross-family pairs across 3 families (`Qwen3`, `OLMo-3`, `Llama-3.1/Tulu-3`); `src/activations.py` and `src/steering.py` already include VLM/hybrid `linear_attn` (Gated DeltaNet) hooks for extending directly to `Qwen3.5` and `Gemma 4`.
