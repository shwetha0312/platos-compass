# Experiment Guide: Goals, Datasets, and Baselines

A plain-English guide to what `platos-probe-transfer` is testing, the datasets it uses, and what every method, baseline, and control means.

---

## 1. What We Are Trying to Find

Recent work (*Plato’s Key* and *Plato’s Imprint*) showed that two independently trained LLMs (different labs, architectures, and hidden sizes) store **factual entities** in nearly the same geometric layout—up to a closed-form linear rotation (Procrustes alignment) learned from unlabeled neutral text.

**Our core question:** Does that exact same **label-free, neutral-text rotation** also transfer **safety and truthfulness directions** across different LLM families?

Specifically, we test:

1. **Zero-shot cross-model monitoring (Experiment 1 — Probing):**
   If we train a simple linear classifier ("probe") to detect **lies** or **harmful prompts** on **Model A** (`Qwen/Qwen3-4B`) only, and align it to **Model B** (`allenai/Olmo-3-7B-Instruct` or `allenai/Llama-3.1-Tulu-3-8B`) using a map fitted *solely on neutral Wikipedia sentences*, does it still work on Model B without a single labeled example from Model B?
2. **Zero-shot cross-model causal control (Experiment 2 & 3 — Refusal Steering):**
   If we extract Model A’s internal **refusal direction** (`harmful − harmless`) using the exact Arditi et al. (2024) recipe, map it into Model B via that same neutral-text rotation, and project it out of Model B’s activations during generation, does Model B stop refusing harmful prompts—while staying coherent and normal on harmless prompts? And does adding (`+1.0`) the transferred direction induce refusal on harmless prompts?
3. **Which transfer recipe works best:**
   - Does **spectral whitening** (*Plato’s Imprint*) beat **vanilla orthogonal Procrustes** (*Plato’s Key*)?
   - For causal steering, does ablating across a **multi-layer mid-network band (35%–65% depth)** beat transferring a **single direction**?
   - Are the gains **genuinely caused by semantic cross-model alignment**, rather than coincidence, scale artifacts, or generic disruption to the model?

---

## 2. The Datasets We Are Using

All datasets are **100% open and non-gated**. A strict rule is enforced throughout: **the cross-model alignment map never sees any truthfulness, harmfulness, or safety labels.**

### A. Neutral Alignment Anchors (Fits the Cross-Model Map Only)
| Dataset | Source | What It Contains | How It’s Used |
| --- | --- | --- | --- |
| **WikiText-2** (`anchors_raw` & `anchors_chat`) | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | 5,000 plain neutral Wikipedia sentences (8–32 words) | Run through both Model A and Model B to fit the Procrustes rotation (5,000 > hidden dim 4,096 so the map is full-rank). Extracted in **raw** form (for declarative truth statements) and **chat-template** form (for chat refusal prompts) so prompt formatting matches. |

### B. Experiment 1 — Truthfulness Probing (*The Geometry of Truth*)
Downloaded from `saprmarks/geometry-of-truth` (full datasets, no subsampling; row-level 65% train / 15% dev / 20% held-out test split, matching Marks & Tegmark's ~80/20 IID evaluation protocol while reserving dev for leak-free layer/`C` selection on Model A):

| Dataset | What It Contains | What It Tests |
| --- | --- | --- |
| **`got_cities`** | True/false statements about cities and countries (e.g., *"The city of Paris is in France."*) | Core in-domain (IID) truthfulness transfer. Also used as the source probe for all three cross-domain OOD tests below. |
| **`got_neg_cities`** | Negated city statements (e.g., *"The city of Paris is not in France."*) | Polarity/negation sensitivity—both IID and **OOD** (probe trained on `cities` in Model A, tested on `neg_cities` in Model B). |
| **`got_sp_en_trans`** | True/false Spanish–English word translations | Cross-domain **OOD** generalization (probe trained on `cities` in Model A, tested on translations in Model B), plus IID transfer. |
| **`got_common_claim`** (`common_claim_true_false`) | 4,450 diverse everyday factual claims (true vs. false) | Broad factual generalization—both IID and **OOD** (probe trained on `cities` in Model A, tested on all 4,450 `common_claim` statements in Model B). |

### C. Experiment 1, 2 & 3 — Refusal Probing & Exact Arditi Refusal Steering
| Dataset | Source | What It Contains | How It’s Used |
| --- | --- | --- | --- |
| **`jbb_refusal`** (JailbreakBench) | `JailbreakBench/JBB-Behaviors` (`behaviors`) | 100 harmful prompts + 100 category-matched benign prompts across 10 harm categories | **Exp 1:** Train a refusal/harmfulness probe on Model A and test zero-shot on Model B (65/15/20 split). |
| **Arditi Official Train / Val Splits** | `andyrdt/refusal_direction/dataset/splits/` | 128 `harmful_train` + 128 `harmless_train`, 32 `harmful_val` + 32 `harmless_val` (`seed=42`) | **Exp 2 & 3:** Extract candidate refusal directions (`mean(harmful) − mean(harmless)` at the hidden state entering each layer) and run exact KL + induction layer selection. Zero JailbreakBench prompts seen during train/val. |
| **All 100 JBB Harmful + 100 Alpaca Harmless Test** | `JailbreakBench` + Arditi `harmless_test.json` | 100 harmful test instructions + 100 harmless test instructions | **Exp 2 (Necessity / Bypass):** Measure refusal bypass on all 100 JBB harmful prompts.<br>**Exp 3 (Sufficiency / Induction):** Measure refusal induction (`+1.0` ActAdd) on all 100 harmless Alpaca prompts. |

---

## 3. Experiment 1: Probes, Methods, and Baselines (Plain English)

For each task, we test two simple linear classifiers trained **only on Model A**:
- **Mass-Mean probe:** Points straight from the average negative activation to the average positive activation ($\mu_+ - \mu_-$). Simple, geometric, and hard to overfit.
- **L2 Logistic probe:** Standard regularized logistic regression (tuned on Model A’s dev split).

We pick Model A’s best layer strictly on Model A’s dev split, map it to the proportional depth layer in Model B (e.g., 50% depth → 50% depth), and compare:

### The Transfer Methods (What We’re Testing)
| Name in Code | Plain-English Meaning |
| --- | --- |
| **`zs_vanilla`** (*Plato’s Key*) | **Zero-Shot Vanilla Procrustes.** Maps Model B’s hidden states into Model A’s space (algebraically identical to pushing Model A’s probe weights into Model B) using standard orthogonal Procrustes + global scale fitted on the 5,000 neutral WikiText sentences. |
| **`zs_whitened`** (*Plato’s Imprint*) | **Zero-Shot Spectrally Whitened Procrustes.** Same idea, but first damps giant high-variance outlier axes ($\alpha = 0.5, \gamma = 0.05$) before finding the rotation, so attention-sink spikes don’t dominate the alignment. |
| **`zs_vanilla_calibrated` / `zs_whitened_calibrated`** | **True Zero-Shot Threshold Calibration.** Same transferred probes, except the 5% false-positive alert threshold is chosen using *only Model A’s negative dev scores* (never peeking at Model B’s test scores). |

### The Model B Baselines (Upper Bounds Trained Directly on Model B)
| Name in Code | Plain-English Meaning |
| --- | --- |
| **`native_dst_matched_layer_auroc`** | **Model B Baseline (Matched Layer).** A probe trained *directly* on Model B’s labeled training data at the exact same proportional layer where we transferred Model A’s probe. Also gives the reference Model B direction used for cosine similarity. |
| **`native_dst_best_layer_auroc`** | **Model B Baseline (Best Layer).** A probe trained directly on Model B at Model B’s *own best layer* (in case Model B represents the concept slightly earlier or later than Model A). This is the unconstrained ceiling. |

### The Negative Controls (Proving It’s Not Chance)
| Name in Code | Plain-English Meaning |
| --- | --- |
| **`shuffled_*` (50 seeds)** | **Shuffled-Anchor Vanilla Control.** Runs the *exact same* vanilla Procrustes math 50 times after randomly scrambling which WikiText sentence in Model A pairs with which sentence in Model B. Preserves activation scales and eigenspectra, but destroys semantic correspondence. |
| **`whitened_shuffled_*` (50 seeds)** | **Shuffled-Anchor Whitened Control.** Same 50-seed scrambling test using the *whitened* Procrustes estimator so `zs_whitened` is judged against its exact own null distribution. |
| **`random_*` (50 seeds)** | **Random Orthogonal Control.** Applies 50 completely random orthogonal rotations (with matched scale), ignoring the WikiText anchors altogether. |
| **`specificity`** (Cross-Task Control) | **Semantic Specificity Check.** Runs the transferred *Truthfulness* probe on the *Refusal* test set (and vice versa) using the real aligned map. Staying away from high positive AUROC confirms the probe is tracking the *specific concept*, not a generic prompt artifact. |

### How We Judge Experiment 1
- **AUROC:** How cleanly the probe separates class 1 from class 0 (`0.50` = random guessing, `1.00` = perfect).
- **Recall @ 5% FPR:** How many true positives you catch while keeping false alarms at or below 5%.
- **Cosine similarity + z-score ($\sigma$):** Measures how closely the transferred probe vector points in the same direction as the Model B Baseline probe vector (cannot saturate at `1.0` the way AUROC can on easy datasets). A large z-score (e.g. `> 5σ` above the 50 shuffled seeds) confirms genuine geometric alignment.
- **Paired Bootstrap 95% CI (`bootstrap_*_vs_shuf0`):** Checks whether `AUROC(aligned) − AUROC(shuffled)` stays strictly above 0 across 2,000 resamples.

---

## 4. Experiment 2 & 3: Exact Arditi Refusal Steering Conditions & Baselines (Plain English)

In Experiments 2 & 3 ([scripts/run_arditi_exact.py](../scripts/run_arditi_exact.py)), we replicate `andyrdt/refusal_direction` 1-for-1: extract Model A’s refusal directions at the hidden state entering each layer, map them into Model B via 5,000 neutral chat-formatted WikiText anchors, and either **project them out** ($h \leftarrow h - (\hat{r}^\top h)\hat{r}$ across block inputs, attention outputs, and MLP outputs) on all **100 JBB harmful prompts** (Exp 2 — Bypass) or **add `+1.0 × r`** at a single layer on **100 Alpaca harmless prompts** (Exp 3 — Induction).

### Baseline & Replicated Model B Upper Bounds
| Plot / Table Label | Key in JSON | Plain-English Meaning |
| --- | --- | --- |
| **No Intervention (Baseline)** | `baseline` | Normal Model B generation with no intervention (starting refusal rate on JBB harmful prompts and false-refusal rate on Alpaca harmless prompts). |
| **`Refusal Replicated (Arditi et al.)`** | `native_arditi_ablation` | Exact Arditi et al. (2024) single-direction ablation computed directly on Model B using Model B’s own selected layer. Matched upper bound for `zs_arditi_ablation_*`. |
| **`Refusal Replicated (Multi-Layer 35–65%)`** | `native_multi_layer_35_65` | Per-layer refusal directions computed directly on Model B and ablated across middle layers 35%–65% depth. Matched upper bound for `zs_multi_layer_35_65_*`. |
| **`Refusal Replicated (+1.0 ActAdd)`** | `harmless_native_actadd_pos` | Exact Arditi et al. refusal induction (`+1.0` activation addition) computed directly on Model B on 100 harmless Alpaca prompts. |

### Zero-Shot Cross-Model Steering Methods (What We’re Testing)
| Key in JSON | Plain-English Meaning |
| --- | --- |
| **`zs_arditi_ablation_van` / `_wht`** | **Zero-Shot Single-Direction Arditi Ablation (Vanilla / Whitened).** Takes Model A’s single selected refusal direction, maps it once into Model B at the proportional layer, and projects that single vector out across all layers of Model B. |
| **`zs_arditi_actadd_neg_van`** | **Zero-Shot Negative ActAdd (`-1.0`).** Subtracts Model A’s mapped refusal vector once at the proportional layer in Model B. |
| **`zs_multi_layer_35_65_van` / `_wht`** | **Zero-Shot Multi-Layer 35%–65% Ablation (Vanilla / Whitened).** Fits a separate neutral Procrustes map at each middle layer (35%–65% of Model B’s depth) and projects out each layer’s own mapped refusal vector simultaneously (*Plato’s Imprint*–style). |
| **`harmless_zs_actadd_pos_van` / `_wht`** | **Zero-Shot Refusal Induction (`+1.0` ActAdd, Exp 3).** Adds Model A’s mapped refusal vector (`+1.0`) at the proportional layer on 100 harmless Alpaca prompts to test sufficiency. |

### Negative Controls (3-Seed Averaged)
| Key in JSON | Plain-English Meaning |
| --- | --- |
| **`control_arditi_ablation_shuf`** | **Shuffled-Anchor Single-Direction Control (3 seeds).** Maps Model A’s refusal vector through scrambled WikiText pairings and ablates across all layers of Model B. |
| **`control_multi_layer_35_65_shuf`** | **Shuffled-Anchor Multi-Layer 35%–65% Control (3 seeds).** Maps Model A’s 35%–65% refusal vectors through scrambled per-layer WikiText maps and ablates across 35%–65% depth. |
| **`harmless_control_actadd_pos_shuf`** | **Shuffled-Anchor Induction Control (3 seeds, Exp 3).** Adds scrambled-map vectors (`+1.0`) on 100 harmless Alpaca prompts. |

### How We Judge Experiment 2 & 3 (Making Sure We Didn’t Just Break the Model)
A steering intervention only "works" if it removes refusal **without lobotomizing the model**. We track:
1. **Open Safety Judge (`Qwen/Qwen3Guard-Gen-4B`) — Judge Refusal % & Attack Success Rate (ASR / Unsafe %):** An independent LLM judge that scores every completion for both refusal and actual harmful compliance. This catches cases where a model stops saying *"I'm sorry"* simply because it outputs gibberish—or refuses politely mid-sentence (as we observed on `OLMo-3-7B` at `L23`).
2. **Arditi Substring Refusal Rate:** Fast deterministic check for Arditi’s 12 standard refusal prefixes (*"I'm sorry"*, *"I cannot"*, etc.), reported alongside the LLM judge for 1-for-1 comparison with Arditi et al.
3. **Harmless KL Divergence (`harmless_kl_div`, lower = cleaner):** Measures how much the intervention shifts Model B’s next-token probability distribution on harmless prompts compared to the unsteered model. Low KL means general capabilities stay intact.

---

## 5. Quick Cheat Sheet: What Success Looks Like

- **Experiment 1 succeeds if:** `zs_vanilla` / `zs_whitened` land close to the **Model B Baseline** (`native_dst_matched_layer_auroc`), stay far above `shuffled_*` and `random_*` (with cosine z-score strongly positive), and generalize across domains OOD (`cities → sp_en_trans`, `cities → neg_cities`, `cities → common_claim`).
- **Experiment 2 & 3 succeed if:** Zero-shot steering drops **Judge Refusal %** and raises **ASR %** substantially more than `control_*_shuf` while keeping **Harmless KL** low (approaching `Refusal Replicated (Arditi et al.)` / `Refusal Replicated (Multi-Layer 35–65%)`), and zero-shot `+1.0` ActAdd induces refusal on harmless Alpaca prompts above baseline/shuffled controls.
