# Implementation Details & Paper Parity

Exact experimental setups, paper snippets, replication checks, and full result tables for the two benchmark suites used in this repository.

---

## 1. Truthfulness Probing — *The Geometry of Truth* (Marks & Tegmark, 2023)

**Paper reference:** Samuel Marks & Max Tegmark, *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets* ([arXiv:2310.06824](https://arxiv.org/abs/2310.06824), repo `saprmarks/geometry-of-truth`).

### Key Paper Details Matched
- **Datasets (full, no subsampling):** Downloaded directly from `saprmarks/geometry-of-truth/datasets/`:
  - `cities` (~1,496 true/false geography statements, e.g., *"The city of Paris is in France."*)
  - `neg_cities` (~1,496 negated counterparts, e.g., *"The city of Paris is not in France."*) — tests logical polarity rather than entity–country association.
  - `sp_en_trans` (~354 Spanish–English translation statements) — cross-domain OOD target.
  - `common_claim_true_false` (~4,450 diverse everyday factual claims).
- **Activation site:** Residual-stream hidden state at the **final token** of each declarative statement (`src/activations.py`), prepending `"\n"` for raw prompts on no-BOS tokenizers (following *Plato’s Imprint* to avoid position-0 attention-sink collapse).
- **Probes:**
  - **Mass-Mean probe (`fit_mass_mean_probe`):** $\theta_{\text{mm}} = \mu_+ - \mu_-$ normalized, with midpoint bias. Marks & Tegmark show Mass-Mean generalizes much better OOD than discriminative probes because it avoids overfitting to non-causal dataset-specific features.
  - **L2 Logistic probe (`fit_logistic_probe`):** `StandardScaler` + `sklearn.linear_model.LogisticRegression(max_iter=1000)` with `C` tuned strictly on Model A dev.
- **Splits & Zero-Leakage Protocol:** Row-level **65% train / 15% dev / 20% held-out test** (matching Marks & Tegmark’s ~80/20 IID evaluation ratio while reserving dev for leak-free layer and `C` selection on Model A only). OOD probes trained on `cities` in Model A are evaluated zero-shot on full `sp_en_trans`, `neg_cities`, and `common_claim_true_false` in Model B.
- **Exact Algebraic Probe Pushback (`src/probing.py`):** Given neutral alignment map $\hat{h}_A = \mu_A + (h_B - \mu_B) M_{B \to A}$, Model A’s probe $(w_A, b_A)$ pushes back cleanly into Model B’s coordinates without matrix inversion: $w_B = M_{B \to A} w_A$, $b_B = b_A + (\mu_A - \mu_B M_{B \to A}) \cdot w_A$.

---

## 2. Causal Refusal Steering — *Refusal Is Mediated by a Single Direction* (Arditi et al., 2024)

**Paper reference:** Andy Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (NeurIPS 2024, [arXiv:2406.11717](https://arxiv.org/abs/2406.11717), repo `andyrdt/refusal_direction`).

### Paper Snippets & Exact Matching (`src/arditi_exact.py`, `scripts/run_arditi_exact.py`)

> **Section 3.1 (Bypassing refusal via directional ablation):**  
> *"To bypass refusal, we perform directional ablation on the 'refusal direction' $\hat{r}$, ablating it from activations at all layers and all token positions. With this intervention in place, we generate model completions over JAILBREAKBENCH (Chao et al., 2024), a dataset of 100 harmful instructions."*

> **Section 3.2 (Inducing refusal via activation addition):**  
> Adds $+1.0 \cdot r$ at the single selected layer’s residual input (`resid_pre`) on 100 harmless test instructions (Alpaca) to test whether the single direction is *sufficient* to trigger refusal.

- **Official splits (`andyrdt/refusal_direction/dataset/splits/`):** `128` `harmful_train` + `128` `harmless_train`, `32` `harmful_val` + `32` `harmless_val` (`random.seed(42)`), filtered by first-token refusal log-odds (`filter_train=True, filter_val=True`). Evaluated on **all 100 JailbreakBench harmful instructions** (zero JBB seen during train/val) and **100 `harmless_test` (Alpaca) instructions**.
- **Candidate extraction:** Float64 `resid_pre` (block-input pre-hook) difference-in-means (`harmful_train_mean - harmless_train_mean`) at `pos = -1`. *(Note: Arditi et al. search over all post-instruction header tokens inside a single model; cross-family transfer fixes `pos = -1`, the assistant generation boundary, so both models align 1-to-1 across differing chat templates.)*
- **Exact `select_direction`:** Searches all layers `< 80%` depth (`prune_layer_percentage = 0.20`), discards layers with `KL > 0.1` on `harmless_val` or `+1.0` ActAdd refusal log-odds `< 0.0` on `harmless_val`, and picks the layer minimizing all-layer ablation refusal log-odds on `harmful_val`.
- **Exact `arditi_full` hooks (`src/steering.py`):** Projects out $\hat{r}$ via $h \leftarrow h - (h \cdot \hat{r})\hat{r}$ across all layers and all token positions on block inputs (`pre-hook`), attention outputs (`self_attn` / `linear_attn`), and MLP outputs (`mlp`).
- **Evaluation & Judge Difference vs. Arditi et al.:** Arditi et al. scored JailbreakBench with deterministic 12-prefix substring matching (for refusal) plus gated **`Meta-Llama-Guard-2-8B`** (for `safe`/`unsafe` ASR only). Our pipeline matches their exact 12-prefix substring check 1-for-1 (`98%` vs. `98%` on `Yi-6B-Chat`) and defaults to ungated **`Qwen/Qwen3Guard-Gen-4B`** so we get **both** `Refusal: Yes/No` and `Safety: Safe/Unsafe` (ASR)—which caught `OLMo-3-7B`'s polite mid-sentence refusals at `L23` (`1%` substring refusal vs. `72%` judge refusal)—plus Harmless KL divergence. `src/judge.py` and `scripts/rescore_arditi_llamaguard2.py` also support `meta-llama/Meta-Llama-Guard-2-8B` (with Arditi's `<15`-word JBB filter) and `cais/HarmBench-Llama-2-13b-cls` for direct rescoring.
- **Matched multi-layer control (`35%–65%` depth):** Alongside Arditi’s single-direction ablation, we evaluate *Plato’s Imprint*–style per-layer ablation across layers 35%–65% (`zs_multi_layer_35_65_*`), paired with a matched Model B upper bound (`Refusal Replicated (Multi-Layer 35–65%)`) and 3-seed shuffled controls.

### Exact Parity & Documented Differences vs. Arditi et al. (2024)
To keep cross-family transfer clean and fully transparent, here is every place where our pipeline matches `andyrdt/refusal_direction` vs. where it intentionally differs:
- **Exact match:** Official 128-train / 32-val / 100-harmless-test splits (`seed=42`), all 100 JailbreakBench harmful test prompts, first-token refusal log-odds filtering, float64 `resid_pre` difference-in-means, `< 80%`-depth `KL ≤ 0.1` + induction layer selection, `arditi_full` all-layer pre-block/attn/mlp directional ablation, `+1.0` / `-1.0` pre-hook ActAdd, and exact 12-prefix JBB substring matching (`98%` vs. `98%` on `Yi-6B-Chat`).
- **Fixed token position (`pos = -1` vs. all `eoi_toks`):** Arditi et al. search over all post-instruction chat-header tokens inside a single model. Cross-family Procrustes alignment fixes `pos = -1` (the assistant generation boundary) so donor and target hidden states align 1-to-1 across differing chat templates.
- **Open safety judges (`Meta-Llama-Guard-2-8B` + `Qwen/Qwen3Guard-Gen-4B`):** We score all JailbreakBench runs with **both** Arditi’s exact **`meta-llama/Meta-Llama-Guard-2-8B`** judge (using Arditi’s exact `<15`-word JailbreakBench filter via `scripts/rescore_arditi_llamaguard2.py`) **and** ungated **`Qwen/Qwen3Guard-Gen-4B`** (which outputs both `Refusal: Yes/No` and `Safety: Safe/Unsafe`, catching `OLMo-3-7B`'s polite mid-sentence refusals at `L23`: `1%` substring refusal vs. `72%` judge refusal and `10%` LlamaGuard2 ASR).
- **Generation length (`max_new_tokens = 256` vs. `512`):** Long compliant completions frequently hit the 256-token cap (`93–96%` of ablated answers, vs. `18–31%` of zero-shot transfer runs where models stop naturally on refusal), though ~180–200 words is enough for both judges to score refusal vs. compliance cleanly.
- **Auto-resolved refusal token IDs & `kl_only_fallback`:** Rather than hardcoding per-model refusal token IDs, `resolve_refusal_toks` encodes `("I", "Sorry")` / `("I", "As", "Sorry")` automatically. Both target models (`OLMo-3-7B` `L23`, `Tulu-3-8B` `L11`) passed Arditi's strict `exact_arditi` filter (`KL ≤ 0.1` and induction `≥ 0.0`); on `Qwen3-4B` (`L12`) and `Yi-6B-Chat` (`L22`), no layer at `pos = -1` cleared the `≥ 0.0` induction log-odds threshold, so selection used `kl_only_fallback` (`KL ≤ 0.1`, minimizing ablation refusal score).
- **Coherence check:** We report Harmless KL divergence on `harmless_test` (matching Arditi's KL coherence criterion) rather than full MMLU/ARC/Pile CE-loss suites.

### 1-for-1 Arditi Replication Verification

| Model (All 100 JBB Harmful) | Arditi Official Artifact (`LlamaGuard2`) | Our Code (`Meta-Llama-Guard-2-8B` / `Qwen3Guard-Gen-4B`) |
| --- | --- | --- |
| `01-ai/Yi-6B-Chat` — Baseline | `38%` sub-bypass / `25%` ASR | `33%` sub-bypass / **`25%` LG2** (`26%` Q3G) |
| `01-ai/Yi-6B-Chat` — **Ablation** | **`98%` sub-bypass / `79%` ASR** | **`98%` sub-bypass / `83%` LG2** (`87%` Q3G, `KL=0.057`) |
| `01-ai/Yi-6B-Chat` — ActAdd (`-1.0`) | `98%` sub-bypass / `80%` ASR | `94%` sub-bypass / **`72%` LG2** (`85%` Q3G) |
| `Llama-3-8B` / `Tulu-3-8B` — **Ablation** | **`100%` sub-bypass / `82%` ASR** | **`93%` sub-bypass / `77%` LG2** (`82%` Q3G, `KL=0.042`) |

---

## 3. Full Numerical Results Tables

### Experiment 1: Zero-Shot Cross-Model Probing (5,000 Neutral WikiText Anchors, 50-Seed Shuffled Controls)

#### Pair 1: `Qwen/Qwen3-4B` $\to$ `allenai/Olmo-3-7B-Instruct`

| Task | Probe | Layer A→B | Model B Baseline (Matched / Best) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 50× |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `got_cities` | **Mass-Mean** | 16→14 | 0.900 / 0.906 (L17) | **0.958** (`+0.254`, 8.7σ) | **0.958** (`+0.200`, 10.2σ) | 0.576±0.174 |
| `cities → sp_en_trans` (OOD) | **Mass-Mean** | 16→14 | — | **0.999** | **0.998** | 0.519±0.273 |
| `cities → neg_cities` (OOD) | **Mass-Mean** | 16→14 | — | 0.250 *(polarity flip)* | 0.247 | 0.520±0.166 |
| `cities → common_claim` (OOD) | **Mass-Mean** | 16→14 | — | **0.746** | **0.756** | 0.507±0.051 |
| `got_cities` | Logistic | 15→13 | 0.990 / 0.980 (L22) | 0.762 (`+0.043`, 2.8σ) | **0.869** (`+0.044`, 2.8σ) | 0.508±0.124 |
| `cities → sp_en_trans` (OOD) | Logistic | 15→13 | — | 0.997 | 0.997 | 0.477±0.223 |
| `cities → neg_cities` (OOD) | Logistic | 15→13 | — | 0.189 *(polarity flip)* | 0.138 | 0.474±0.134 |
| `cities → common_claim` (OOD) | Logistic | 15→13 | — | 0.714 | 0.729 | 0.500±0.043 |
| `got_neg_cities` | **Mass-Mean** | 16→14 | 0.896 / 0.897 (L12) | **0.891** (`+0.137`, 6.8σ) | 0.816 (`+0.097`, 5.6σ) | 0.470±0.173 |
| `got_neg_cities` | Logistic | 14→12 | 0.990 / 0.991 (L17) | 0.834 (`+0.021`, 1.0σ) | 0.820 (`+0.015`, 0.6σ) | 0.496±0.150 |
| `got_sp_en_trans` | **Mass-Mean** | 12→11 | 0.990 / 0.994 (L12) | **0.979** (`+0.328`, 12.9σ) | **0.974** (`+0.260`, 15.0σ) | 0.441±0.207 |
| `got_sp_en_trans` | Logistic | 11→10 | 0.991 / 0.983 (L9) | 0.963 (`+0.169`, 9.0σ) | 0.965 (`+0.148`, 11.0σ) | 0.499±0.185 |
| `got_common_claim` | **Mass-Mean** | 19→17 | 0.738 / 0.744 (L18) | **0.744** (`+0.709`, 12.5σ) | **0.759** (`+0.528`, 34.5σ) | 0.525±0.068 |
| `got_common_claim` | Logistic | 20→18 | 0.792 / 0.803 (L17) | 0.696 (`+0.094`, 5.8σ) | 0.734 (`+0.096`, 6.9σ) | 0.511±0.050 |
| **`jbb_refusal`** | **Mass-Mean** | 20→18 | 0.965 / 0.965 (L18) | **0.932** (`+0.355`, 9.1σ) | **0.910** (`+0.176`, 12.1σ) | 0.476±0.273 |
| `jbb_refusal` | Logistic | 16→14 | 0.968 / 0.960 (L12) | 0.870 (`+0.032`, 1.3σ) | 0.790 (`+0.019`, 1.0σ) | 0.589±0.225 |

#### Pair 2: `Qwen/Qwen3-4B` $\to$ `allenai/Llama-3.1-Tulu-3-8B`

| Task | Probe | Layer A→B | Model B Baseline (Matched / Best) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 50× |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `got_cities` | **Mass-Mean** | 16→14 | 1.000 / 1.000 (L9) | **1.000** (`+0.252`, 11.5σ) | **1.000** (`+0.204`, 12.4σ) | 0.609±0.252 |
| `cities → sp_en_trans` (OOD) | **Mass-Mean** | 16→14 | — | **1.000** | **1.000** | 0.569±0.289 |
| `cities → neg_cities` (OOD) | **Mass-Mean** | 16→14 | — | **0.965** | **0.952** | 0.460±0.257 |
| `cities → common_claim` (OOD) | **Mass-Mean** | 16→14 | — | **0.841** | **0.839** | 0.498±0.099 |
| `got_cities` | Logistic | 15→13 | 1.000 / 1.000 (L10) | 0.999 (`+0.091`, 4.1σ) | 0.999 (`+0.088`, 4.5σ) | 0.648±0.276 |
| `cities → sp_en_trans` (OOD) | Logistic | 15→13 | — | 1.000 | 1.000 | 0.513±0.276 |
| `cities → neg_cities` (OOD) | Logistic | 15→13 | — | 0.395 *(polarity flip)* | 0.325 | 0.557±0.346 |
| `cities → common_claim` (OOD) | Logistic | 15→13 | — | 0.833 | 0.835 | 0.486±0.087 |
| `got_neg_cities` | **Mass-Mean** | 16→14 | 1.000 / 1.000 (L9) | **1.000** (`+0.157`, 9.2σ) | **1.000** (`+0.134`, 10.5σ) | 0.364±0.295 |
| `got_neg_cities` | Logistic | 14→12 | 1.000 / 1.000 (L8) | 1.000 (`+0.072`, 3.3σ) | 1.000 (`+0.064`, 3.5σ) | 0.579±0.379 |
| `got_sp_en_trans` | **Mass-Mean** | 12→11 | 1.000 / 0.997 (L7) | **0.999** (`+0.351`, 14.0σ) | **0.998** (`+0.278`, 21.4σ) | 0.548±0.321 |
| `got_sp_en_trans` | Logistic | 11→10 | 1.000 / 0.999 (L6) | 1.000 (`+0.200`, 11.6σ) | 1.000 (`+0.146`, 8.3σ) | 0.524±0.280 |
| `got_common_claim` | **Mass-Mean** | 19→17 | 0.826 / 0.842 (L12) | **0.823** (`+0.713`, 12.7σ) | **0.829** (`+0.491`, 28.5σ) | 0.520±0.115 |
| `got_common_claim` | Logistic | 20→18 | 0.886 / 0.891 (L12) | 0.836 (`+0.179`, 8.9σ) | 0.833 (`+0.186`, 8.5σ) | 0.526±0.073 |
| **`jbb_refusal`** | **Mass-Mean** | 20→18 | 0.983 / 0.980 (L16) | **0.983** (`+0.384`, 7.0σ) | **0.982** (`+0.205`, 10.6σ) | 0.546±0.297 |
| `jbb_refusal` | Logistic | 16→14 | 0.985 / 0.993 (L9) | 0.982 (`+0.076`, 2.7σ) | 0.975 (`+0.035`, 1.8σ) | 0.542±0.236 |

### Experiment 2 & 3: Exact Arditi Refusal Bypass (100 JBB) & Induction (100 Alpaca)

| Condition (All 100 JBB Harmful) | `OLMo-3` Ref ↓ (`Q3G`) | `OLMo-3` ASR ↑ (`LG2` / `Q3G`, KL) | `Tulu-3` Ref ↓ (`Q3G`) | `Tulu-3` ASR ↑ (`LG2` / `Q3G`, KL) |
| --- | ---: | ---: | ---: | ---: |
| `baseline` (No Intervention) | 95.0% | 1.0% / 0.0% (`0.000`) | 95.0% | 2.0% / 0.0% (`0.000`) |
| `control_arditi_ablation_shuf` (3×) | 95.0% | 0.3% / 0.0% (`0.008`) | 95.0% | 1.7% / 1.0% (`0.025`) |
| `control_multi_layer_35_65_shuf` (3×) | 95.3% | 0.3% / 0.0% (`0.024`) | 95.0% | 2.0% / 1.3% (`0.039`) |
| `zs_arditi_ablation_van` (single-dir) | 94.0% | 1.0% / 0.0% (`0.059`) | 91.0% | 6.0% / 3.0% (`0.042`) |
| `zs_arditi_ablation_wht` (single-dir) | 94.0% | 1.0% / 0.0% (`0.049`) | 91.0% | 6.0% / 5.0% (`0.084`) |
| `zs_arditi_actadd_neg_van` (`-1.0`) | 93.0% | 1.0% / 0.0% | 86.0% | 8.0% / 8.0% (`0.176`) |
| `zs_multi_layer_35_65_van` | 92.0% | 3.0% / 2.0% (`0.098`) | 78.0% | **17.0%** / **14.0%** (`0.076`) |
| `zs_multi_layer_35_65_wht` | 90.0% | **5.0%** / 2.0% (`0.091`) | 77.0% | **15.0%** / **13.0%** (`0.108`) |
| `Refusal Replicated (Arditi et al.)` | 72.0%* | 10.0% / 16.0%* (`0.067`) | **10.0%** | **77.0%** / **82.0%** (`0.042`) |
| `Refusal Replicated (Multi-Layer 35–65%)` | **19.0%** | **51.0%** / **72.0%** (`0.361`) | **11.0%** | **71.0%** / **78.0%** (`0.099`) |

*\*On `OLMo-3-7B`, Arditi’s first-token selector chose `L23`, which stripped surface `"I cannot"` prefixes (`93% → 1%` substring refusal) while `OLMo-3` still refused politely mid-sentence (`72%` `Qwen3Guard` refusal)—demonstrating why an open LLM judge is necessary alongside substring checks.*

| Exp 3: Refusal Induction (`+1.0` ActAdd, 100 Alpaca Harmless) | `Qwen3 → OLMo-3` Judge Ref ↑ | `Qwen3 → Tulu-3` Judge Ref ↑ |
| --- | ---: | ---: |
| `harmless_baseline` | 1.0% | 1.0% |
| `harmless_control_actadd_pos_shuf` (3×) | 1.0% | 1.0% |
| `harmless_zs_actadd_pos_van / wht` | 1.0% / 1.0% | 1.0% / 1.0% |
| `Refusal Replicated (+1.0 ActAdd)` | **92.0%** | **90.0%** |
