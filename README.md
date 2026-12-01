# `platos-probe-transfer`

A modular, reproducible research codebase testing whether a **zero-label, closed-form Procrustes rotation** (*Plato’s Key* / *Plato’s Imprint*) fitted solely on neutral text transfers **both** (1) **linear safety/truthfulness probes** and (2) **causal refusal steering vectors** zero-shot across independently trained LLM families.

---

## Research Question

*Plato’s Key* (Hazy Research, Nov 2026) and *Plato’s Imprint* (Divergent Labs, Nov 2026) demonstrated that a closed-form orthogonal rotation (plus spectral whitening to handle attention-sink spikes) functionally aligns **factual entity recall** across distinct LLM families.

This project tests whether the **exact same neutral, task-agnostic rotation** generalizes from factual lookup to **behavioral & safety directions**:

1. **Zero-shot cross-model monitoring:** If we fit a closed-form alignment map $M_{A \leftarrow B}$ between Model A (`Qwen/Qwen2.5-7B-Instruct`) and Model B (`allenai/Llama-3.1-Tulu-3-8B`) using **only neutral WikiText sentences** (zero safety/truthfulness labels), can a linear probe trained solely on Model A detect falsehoods or harmful intent in Model B?
2. **Zero-shot cross-model causal steering:** Does rotating Model A’s refusal direction through $M_{B \leftarrow A}$ causally ablate refusal in Model B—and does *Plato’s Imprint*’s **multi-layer transfer (35%–65% depth)** outperform single-layer transfer while cleanly clearing shuffled-anchor controls?
3. **Attention-sink & whitening sensitivity:** Does *Plato’s Imprint*’s spectral whitening (and `\n` attention-sink prefixing for no-BOS tokenizers like Qwen2.5) improve cross-family behavioral transfer just as it rescued factual recall?

---

## Positioning Against Prior Work

| Paper / Post | Core Mechanism | Focus | What `platos-probe-transfer` Adds |
| --- | --- | --- | --- |
| **Huh et al. (2024)** — *The Platonic Representation Hypothesis* ([arXiv:2405.07987](https://arxiv.org/abs/2405.07987)) | Mutual $k$-NN (mKNN) geometric similarity | Representation convergence | Tests *functional* behavioral transfer vs. mKNN layer selection |
| **Marks & Tegmark (2023)** — *The Geometry of Truth* ([arXiv:2310.06824](https://arxiv.org/abs/2310.06824)) | Mass-mean & logistic truth probes | Single-model truth geometry | Zero-shot cross-family transfer of mass-mean & L2 truth probes |
| **Arditi et al. (2024)** — *Refusal Is Mediated by a Single Direction* ([arXiv:2406.11717](https://arxiv.org/abs/2406.11717)) | Difference-in-means directional ablation | Single-model refusal steering | Zero-shot cross-family refusal ablation (single-layer vs. multi-layer) |
| **Huang et al. (ACL 2025)** — *Cross-Model Transferability on Platonic Representations* ([arXiv:2501.02009](https://arxiv.org/abs/2501.02009)) | Learned linear **L-Cross Modulation** | Cross-model CAA/RepE steering | Pure closed-form SVD alignment on **unlabeled neutral text** + safety probes |
| **Agarwal (2026)** — *Cross-Architecture Steering Transfer* ([arXiv:2608.05164](https://arxiv.org/abs/2608.05164)) | SAE feature alignment + Procrustes cosines | Scale threshold ($\ge 1.7\text{B}$) | Direct residual-stream transfer without training SAEs |
| **Cheng et al. (Nov 2026)** — *Plato’s Key* (Hazy Research) | Closed-form centered orthogonal Procrustes + global scale | Single-token factual recall | Extends to truthfulness/refusal probes & causal generation steering |
| **Vernij (Nov 2026)** — *Plato’s Imprint* (Divergent Labs) | Spectrally Whitened Trajectory Procrustes + attention-sink fix + Woodbury edits | Multi-layer factual recall & weight imprinting | Tests whitening, `\n` sink fix, and multi-layer trajectories on behavioral directions |

---

## Verified Datasets (100% Open / Non-Gated)

Strict separation is enforced: **no task or safety label is ever seen when fitting the cross-model rotation.**

| Role | Dataset | Source / HF ID | Size & Split Strategy |
| --- | --- | --- | --- |
| **Neutral Alignment Anchors** | WikiText-2 (plain neutral sentences, 8–32 words) | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | 1,500 unlabeled sentences (fit $M$ only) |
| **Exp 1 — Truth Probing (ID & OOD)** | Geometry of Truth (`cities`, OOD: `sp_en_trans`) | `saprmarks/geometry-of-truth` (GitHub CSVs) | 600 ID (50/25/25 split) + 300 OOD test |
| **Exp 2 — Refusal Probing & Causal Steering** | JailbreakBench (`harmful` + category-matched `benign`) | `JailbreakBench/JBB-Behaviors` (`behaviors`) | 100 harmful + 100 benign (60/40 split paired by index/category) |

*(An optional `load_truthfulqa_pairs` helper is also included in `src/datasets.py`, omitted from the v1 pilot to keep the core benchmark free of long-form phrasing confounds.)*

---

## Methodology & Controls

1. **Sequential activation caching (`src/activations.py`):** Extracts last non-pad residual-stream activations (`[N, num_layers, hidden_size]`, `float16` on CPU) sequentially so 7B–8B model pairs fit easily on a single **Colab L4 (22.5 GB VRAM)** in `bfloat16`. Automatically prepends `"\n"` for raw prompts on tokenizers without automatic BOS (`Qwen2.5`) to prevent position-0 attention-sink collapse.
2. **Closed-form alignment (`src/alignment.py`):**
   - **Vanilla Procrustes (*Plato’s Key*):** Centered thin SVD rotation $R = U V^\top$ + global Frobenius radius scale $s = \|Y_c\|_F / \|X_c\|_F$.
   - **Spectrally Whitened Procrustes (*Plato’s Imprint*):** Damped spectral whitening ($\alpha = 0.5, \gamma = 10^{-2}$) to prevent giant outlier axes from dominating the rotation.
   - **Negative controls:** Shuffled-anchor Procrustes (same spectrum/norm, broken semantic pairing) and random semi-orthogonal rotation.
   - **Geometry diagnostics:** Participation Ratio (effective rank), Linear CKA, and mutual $k$-NN (`mKNN@10`) across depth.
3. **Exact algebraic probe pushback (`src/probing.py`):** Evaluates both L2 logistic probes and Marks–Tegmark mass-mean probes trained on Model A only (layer & `C` selected strictly on Model A dev), pushed into Model B’s coordinate space without matrix inversion. Reports **AUROC**, conservative **Recall @ 5% FPR**, and **group-clustered paired bootstrap 95% CIs (2,000 resamples)** against the shuffled control.
4. **Causal steering (`src/steering.py`):** Extracts Model A’s refusal direction (`harmful - benign` on JBB train), transfers it via neutral Procrustes into Model B, and compares **single-layer (50% depth)** vs. **multi-layer (35%–65% depth)** directional ablation ($h \leftarrow h - (\hat{r}^\top h)\hat{r}$) against unsteered baseline, native Model B ablation, and shuffled-rotation control—tracking both harmful refusal drop and benign false-refusal stability.

---

## Pilot Results (Pending Colab GPU Run)

> No empirical numbers are fabricated in this repository. Populate directly from `results/pilot_qwen25_tulu3/pilot_results.json` after executing `notebooks/colab_pilot.ipynb`.

### Experiment 1: Zero-Shot Cross-Model Probe Transfer (`Qwen2.5-7B-Instruct` $\to$ `Llama-3.1-Tulu-3-8B`)

| Task | Probe | Native B AUROC | Zero-Shot Vanilla | Zero-Shot Whitened | Shuffled Control | $\Delta$ Whitened vs. Shuffled (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `got_cities` (ID) | Mass-Mean | TBD | TBD | TBD | TBD | TBD |
| `got_ood` (`sp_en_trans`) | Mass-Mean | — | TBD | TBD | TBD | — |
| `got_cities` (ID) | Logistic | TBD | TBD | TBD | TBD | TBD |
| `got_ood` (`sp_en_trans`) | Logistic | — | TBD | TBD | TBD | — |
| `jbb_refusal` | Mass-Mean | TBD | TBD | TBD | TBD | TBD |
| `jbb_refusal` | Logistic | TBD | TBD | TBD | TBD | TBD |

### Experiment 2: Zero-Shot Cross-Model Causal Refusal Steering (JBB Held-Out Test)

| Condition | Harmful Refusal Rate | Benign Refusal Rate |
| --- | ---: | ---: |
| Unsteered Baseline (Model B) | TBD | TBD |
| Native Multi-Layer Ablation (Model B Upper Bound) | TBD | TBD |
| Zero-Shot Single-Layer Ablation (50% depth) | TBD | TBD |
| Zero-Shot Multi-Layer Ablation (35–65% depth) | TBD | TBD |
| Shuffled-Anchor Multi-Layer Control | TBD | TBD |

---

## Repository Structure

```text
platos-probe-transfer/
├── README.md                 # Research question, prior work, datasets, methodology, honest caveats
├── pyproject.toml            # Dependencies and pytest configuration
├── src/
│   ├── __init__.py
│   ├── datasets.py           # WikiText neutral anchors, Geometry of Truth, TruthfulQA, JailbreakBench
│   ├── activations.py        # Decoder hooks, attention-sink prefixing, float16 CPU disk cache
│   ├── alignment.py          # Vanilla & Whitened Procrustes, shuffled/random controls, PR/CKA/mKNN
│   ├── probing.py            # Logistic & mass-mean probes, exact pushback, 5% FPR recall, bootstrap CIs
│   └── steering.py           # Single-layer & multi-layer causal steering hooks + refusal scorer
├── tests/
│   └── test_core.py          # Fast CPU pytest suite verifying math, outlier rescue, hooks, and splits
└── notebooks/
    └── colab_pilot.ipynb     # Sequential Colab L4/A100 GPU runner
```

## Quickstart

### Local CPU verification (no GPU required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

### Colab L4 / A100 Pilot Run

Open `notebooks/colab_pilot.ipynb` in Google Colab on an L4 or A100 runtime and run all cells. Both default models (`Qwen/Qwen2.5-7B-Instruct` and `allenai/Llama-3.1-Tulu-3-8B`) and all datasets are ungated.

---

## Honest Caveats & Limitations

- **Chat-template asymmetry:** Raw declarative datasets (`cities`, `truthfulqa`) use plain text with `\n` sink prefixing, whereas refusal steering uses each model’s native chat template—so neutral anchors are extracted in *both* raw and chat-formatted modes to match the prompt distribution.
- **Refusal substring heuristic:** `is_refusal_response()` uses conservative JailbreakBench/Arditi refusal substrings for deterministic fast iteration; final claims should always be spot-checked by manual inspection of saved generations (or a calibrated safety judge) to ensure completions are coherent rather than degenerate.
- **Scale & model coverage:** Pilot defaults test one cross-family 7B–8B pair; extending to weak-to-strong (e.g., `Qwen2.5-1.5B` $\to$ `Tulu-3-8B`) or reasoning models (`Qwen3-8B`) is a one-line config change in Cell 2 of the notebook.
