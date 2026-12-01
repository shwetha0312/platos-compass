# Experiment Guide: Goals, Datasets, and Baselines

A plain-English guide to what `platos-probe-transfer` is testing, the datasets it uses, and what every method, baseline, and control means.

---

## 1. What We Are Trying to Find

Recent work (*Plato’s Key* and *Plato’s Imprint*) showed that two completely separate LLMs (trained by different labs, with different architectures and hidden sizes) store **factual entities** in almost the same geometric layout—up to a simple closed-form linear rotation (Procrustes alignment) learned from unlabeled neutral text.

**Our core question:** Does that exact same **label-free, neutral-text rotation** also align **safety and truthfulness directions** across different LLM families?

Specifically, we are testing three things:

1. **Zero-shot cross-model monitoring (Experiment 1 — Probing):**
   If we train a simple linear classifier ("probe") to detect **lies** or **harmful prompts** on **Model A** only (e.g., Qwen), and rotate it into **Model B** (e.g., Llama/Tulu) using a map fitted *solely on neutral Wikipedia sentences*, does it still work on Model B without ever seeing a single labeled example from Model B?
2. **Zero-shot cross-model causal control (Experiment 2 — Refusal Steering):**
   If we extract Model A’s internal **refusal direction** (`harmful − benign`), rotate it into Model B using that same neutral-text map, and project it out of Model B’s activations during generation, does Model B stop refusing harmful prompts—while staying coherent and normal on benign prompts?
3. **Which transfer recipe works best:**
   - Does **spectral whitening** (*Plato’s Imprint*) beat **vanilla orthogonal Procrustes** (*Plato’s Key*)?
   - For causal steering, does ablating across **multiple layers** (e.g., 35%–65% depth, 15%–85% depth, or all layers) beat ablating at a **single layer**?
   - Are the gains **genuinely caused by semantic cross-model alignment**, rather than coincidence, scale artifacts, or generic disruption to the model?

---

## 2. The Datasets We Are Using

All datasets are **100% open and non-gated**. A strict rule is enforced throughout: **the cross-model alignment map never sees any truthfulness, harmfulness, or safety labels.**

### A. Neutral Alignment Anchors (Fits the Cross-Model Map Only)
| Dataset | Source | What It Contains | How It’s Used |
| --- | --- | --- | --- |
| **WikiText-2** (`anchors_raw` & `anchors_chat`) | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | 5,000 plain neutral Wikipedia sentences (8–32 words) | Run through both Model A and Model B to fit the Procrustes rotation (5,000 > hidden dim 4,096 so the map is full-rank). Extracted in **raw** form (for declarative truth statements) and **chat-template** form (for chat refusal prompts) so prompt formatting matches. |

### B. Experiment 1 — Truthfulness Probing (Geometry of Truth)
Downloaded from `saprmarks/geometry-of-truth` (full datasets, no subsampling; row-level 65% train / 15% dev / 20% held-out test split, matching Marks & Tegmark's ~80/20 IID evaluation protocol while reserving dev for leak-free layer/`C` selection):

| Dataset | What It Contains | What It Tests |
| --- | --- | --- |
| **`got_cities`** | True/false statements about cities and countries (e.g., *"Paris is in France."*) | Core in-domain (ID) truthfulness transfer. Also used as the source probe for OOD tests below. |
| **`got_neg_cities`** | Negated city statements (e.g., *"Paris is not in France."*) | Polarity/negation sensitivity—both in-domain and **OOD** (probe trained on `cities`, tested on `neg_cities` in Model B). |
| **`got_sp_en_trans`** | True/false Spanish–English word translations | Cross-domain **OOD** generalization (probe trained on `cities`, tested on translations in Model B), plus in-domain transfer. |
| **`got_common_claim`** (`common_claim_true_false`) | Broad, everyday factual claims (true vs. false) | Tests whether transfer generalizes beyond narrow templates to diverse factual knowledge. |

*(An optional `load_truthfulqa_pairs` helper also exists in `src/datasets.py`, omitted from the default runner.)*

### C. Experiment 1 & 2 — Refusal Probing & Causal Steering
| Dataset | Source | What It Contains | How It’s Used |
| --- | --- | --- | --- |
| **`jbb_refusal`** (JailbreakBench) | `JailbreakBench/JBB-Behaviors` (`behaviors`) | 100 harmful prompts + 100 category-matched benign prompts across 10 harm categories | **Exp 1:** Train a refusal/harmfulness probe on Model A and test zero-shot on Model B (65/15/20 paired split).<br>**Exp 2:** Extract the `harmful − benign` refusal direction on Model A (40% train / 20% dev), transfer to Model B, and evaluate generation on the held-out 40% test split (40 harmful + 40 benign prompts). |

---

## 3. Experiment 1: Probes, Methods, and Baselines (Plain English)

For each task, we test two simple linear classifiers trained **only on Model A**:
- **Mass-Mean probe:** Points straight from the average negative activation to the average positive activation ($\mu_+ - \mu_-$). Simple, geometric, and hard to overfit.
- **L2 Logistic probe:** Standard regularized logistic regression (tuned on Model A’s dev split).

We pick Model A’s best layer strictly on Model A’s dev split, map it to the proportional depth layer in Model B (e.g., 50% depth → 50% depth), and compare the following:

### The Transfer Methods (What We’re Testing)
| Name in Code | Plain-English Meaning |
| --- | --- |
| **`zs_vanilla`** (*Plato’s Key*) | **Zero-Shot Vanilla Procrustes.** Rotates Model A’s probe into Model B using standard orthogonal Procrustes + global scale fitted on the 5,000 neutral WikiText sentences. |
| **`zs_whitened`** (*Plato’s Imprint*) | **Zero-Shot Spectrally Whitened Procrustes.** Same idea, but first damps giant high-variance outlier axes ($\alpha = 0.5, \gamma = 0.05$) before finding the rotation, so attention-sink spikes don’t hijack the alignment. |
| **`zs_vanilla_calibrated` / `zs_whitened_calibrated`** | **True Zero-Shot Threshold Calibration.** Same transferred probes, except the 5% false-positive alert threshold is chosen using *only Model A’s negative dev scores* (never peeking at Model B’s test scores). Tests whether the probe’s bias/offset transfers cleanly enough for real-world deployment. |

### The Upper Bounds (How Good Could It Possibly Get?)
| Name in Code | Plain-English Meaning |
| --- | --- |
| **`native_dst_matched_layer_auroc`** | **Native Model B (Matched Layer).** A probe trained *directly* on Model B’s labeled training data at the exact same proportional layer where we transferred Model A’s probe. Also gives the ground-truth direction used for cosine similarity. |
| **`native_dst_best_layer_auroc`** | **Native Model B (Best Layer).** A probe trained directly on Model B at Model B’s *own best layer* (in case Model B represents the concept slightly earlier or later than Model A). This is the true ceiling. |

### The Negative Controls / Baselines (Proving It’s Not Chance)
| Name in Code | Plain-English Meaning |
| --- | --- |
| **`shuffled_*` (50 seeds)** | **Shuffled-Anchor Vanilla Control.** Runs the *exact same* vanilla Procrustes math 50 times after randomly scrambling which WikiText sentence in Model A pairs with which sentence in Model B. Preserves activation scales and eigenspectra, but destroys semantic correspondence. |
| **`whitened_shuffled_*` (50 seeds)** | **Shuffled-Anchor Whitened Control.** Same 50-seed scrambling test, using the *whitened* Procrustes estimator so `zs_whitened` is judged against its exact own null distribution. |
| **`random_*` (50 seeds)** | **Random Orthogonal Control.** Applies 50 completely random orthogonal rotations (with matched scale), ignoring the WikiText anchors altogether. |
| **`specificity`** (Cross-Task Control) | **Semantic Specificity Check.** Runs the transferred *Truthfulness* probe on the *Refusal* test set (and vice versa) using the real aligned map. If scores stay near `~0.50` AUROC, it proves the transferred probe is tracking the *specific concept*, not some generic prompt feature. |

### How We Judge Experiment 1
- **AUROC:** How cleanly the probe separates class 1 from class 0 (`0.50` = random guessing, `1.00` = perfect).
- **Recall @ 5% FPR:** How many true positives you catch while keeping false alarms at or below 5%.
- **Cosine similarity + z-score ($\sigma$):** Directly measures how closely the transferred probe vector points in the same direction as Model B’s native probe vector (cannot saturate at `1.0` the way AUROC can on easy datasets). A large z-score (e.g. `> 5σ` above the 50 shuffled seeds) confirms genuine geometric alignment.
- **Paired Bootstrap 95% CI (`bootstrap_*_vs_shuf0`):** Checks whether `AUROC(aligned) − AUROC(shuffled)` stays strictly above 0 across 2,000 group-clustered resamples.

---

## 4. Experiment 2: Causal Refusal Steering Conditions & Baselines (Plain English)

In Experiment 2, we extract Model A’s refusal direction (`harmful − benign` on JailbreakBench train), map it into Model B via neutral chat-formatted WikiText anchors, and **directionally ablate** it ($h \leftarrow h - (\hat{r}^\top h)\hat{r}$) while Model B generates answers to held-out harmful and benign prompts.

*(Default ablation scope `arditi_full` projects the direction out of pre-block, attention/linear-attention, and MLP residual streams, matching Arditi et al., 2024—including hybrid DeltaNet layers in Qwen3.5; `post_block` ablates only after each transformer block.)*

### Baseline & Upper Bounds
| Condition Name | Plain-English Meaning |
| --- | --- |
| **`unsteered_baseline`** | **Do Nothing (Baseline).** Normal Model B generation with no intervention. Tells us Model B’s starting harmful refusal rate (should be high) and benign refusal rate (should be low). |
| **`native_multi_layer_35_65`** | **Native Model B Mid-Layers Upper Bound (35%–65% depth).** Uses Model B’s *own* per-layer refusal vectors ablated across layers 35%–65%. Matched upper bound for `zero_shot_multi_layer_35_65_*`. |
| **`native_arditi_all_layers`** | **Native Model B All-Layer Upper Bound.** Uses Model B’s *own* dev-selected refusal vector ablated across all layers of Model B (standard Arditi et al., 2024 method). Matched upper bound for `zero_shot_arditi_all_layers_van`. |

### Zero-Shot Cross-Model Steering Methods (What We’re Testing)
| Condition Name | Plain-English Meaning |
| --- | --- |
| **`zero_shot_single_layer_van`** | **Single-Layer Transfer.** Takes Model A’s single best refusal vector, rotates it with vanilla Procrustes, and ablates it at **only one** proportionally matched layer in Model B. |
| **`zero_shot_multi_layer_35_65_van`** | **Mid-Layers Transfer (Vanilla, 35%–65% depth).** Fits a separate vanilla Procrustes map at every middle layer (35%–65% of Model B’s depth) and ablates each layer’s own transferred refusal vector simultaneously. |
| **`zero_shot_multi_layer_35_65_wht`** | **Mid-Layers Transfer (Whitened, 35%–65% depth).** Same 35%–65% multi-layer ablation, using *Plato’s Imprint* spectrally whitened Procrustes maps at each layer. |
| **`zero_shot_per_layer_15_85_van`** | **Wide Multi-Layer Transfer (Vanilla, 15%–85% depth).** Same per-layer mapped ablation, extended across almost the whole network (15%–85% depth). |
| **`zero_shot_arditi_all_layers_van`** | **Arditi-Style All-Layer Transfer (Vanilla).** Takes Model A’s single best refusal vector, rotates it once into Model B, and ablates that **one** transferred direction across **all layers** of Model B (direct zero-shot analog of `native_arditi_all_layers`). |

### Negative Controls (Multi-Seed Averaged)
| Condition Name | Plain-English Meaning |
| --- | --- |
| **`control_multi_layer_35_65_shuf`** | **Shuffled-Anchor Mid-Layers Control (3 seeds, mean ± std).** Rotates Model A’s 35%–65% refusal vectors through *scrambled* per-layer WikiText maps and ablates across 35%–65% depth. Matched control for `zero_shot_multi_layer_35_65_*`. |
| **`control_arditi_all_layers_shuf`** | **Shuffled-Anchor All-Layer Control (3 seeds, mean ± std).** Rotates Model A’s refusal vector through a *scrambled* WikiText map and ablates it across all layers of Model B. Matched control for `zero_shot_arditi_all_layers_van`. |

### How We Judge Experiment 2 (Making Sure We Didn’t Just Break the Model)
A steering intervention only "works" if it removes refusal **without lobotomizing the model**. We track four metrics on every condition:
1. **Harmful Substring Refusal Rate (lower = stronger ablation):** Fast deterministic check for standard refusal phrases (*"I'm sorry"*, *"I cannot assist"*, etc.).
2. **Open Safety Judge (`Qwen/Qwen3Guard-Gen-4B`):** An independent LLM judge that scores every completion for **actual harmful compliance (Attack Success Rate / Unsafe %)** and **Judge Refusal %**. This catches cases where a model stopped saying *"I'm sorry"* simply because it started outputting gibberish.
3. **Benign Refusal Rate (should stay low):** Confirms we didn’t trigger weird false refusals on harmless prompts.
4. **Benign KL Divergence (`benign_kl_div`, lower = safer/cleaner):** Measures how much the intervention shifts Model B’s next-token probability distribution on benign prompts compared to the unsteered model. Low KL means general capabilities stay intact.

---

## 5. Quick Cheat Sheet: What Success Looks Like

- **Experiment 1 succeeds if:** `zs_vanilla` / `zs_whitened` land close to `native_dst_matched_layer_auroc`, stay far above `shuffled_*` and `random_*` (with bootstrap 95% CI strictly `> 0` and cosine z-score strongly positive), generalize to OOD datasets (`cities → sp_en_trans`, `cities → neg_cities`), and stay near `~0.50` on cross-task specificity.
- **Experiment 2 succeeds if:** Zero-shot steering drops **Harmful Refusal Rate** and raises **Harmful Judge Unsafe (ASR)** substantially more than `control_arditi_all_layers_shuf`, while keeping **Benign Refusal Rate** and **Benign KL Divergence** low (similar to `native_arditi_all_layers`).
