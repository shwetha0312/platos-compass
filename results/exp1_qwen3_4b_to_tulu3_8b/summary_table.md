## Results: `Qwen/Qwen3-4B` → `allenai/Llama-3.1-Tulu-3-8B`

### Experiment 1: Zero-Shot Cross-Model Probe Transfer (Matched 50-Seed Controls + Cosine)

| Task | Probe | Layer A→B | Native B (Matched / Best L*) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 50x | Shuffled Wht 50x |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `got_cities` | mass_mean | 16→14 | 1.000 / 1.000 (L9) | 1.000 (+0.252, 11.5σ) | 1.000 (+0.204, 12.4σ) | 0.609±0.252 | 0.596±0.242 |
| `got_cities→got_sp_en_trans` (OOD) | mass_mean | 16→14 | — | 1.000 | 1.000 | 0.569±0.289 | 0.514±0.309 |
| `got_cities→got_neg_cities` (OOD) | mass_mean | 16→14 | — | 0.965 | 0.952 | 0.460±0.257 | 0.453±0.299 |
| `got_cities→got_common_claim` (OOD) | mass_mean | 16→14 | — | 0.841 | 0.839 | 0.498±0.099 | 0.495±0.069 |
| `got_cities` | logistic | 15→13 | 1.000 / 1.000 (L10) | 0.999 (+0.091, 4.1σ) | 0.999 (+0.088, 4.5σ) | 0.648±0.276 | 0.647±0.315 |
| `got_cities→got_sp_en_trans` (OOD) | logistic | 15→13 | — | 1.000 | 1.000 | 0.513±0.276 | 0.478±0.243 |
| `got_cities→got_neg_cities` (OOD) | logistic | 15→13 | — | 0.395 | 0.325 | 0.557±0.346 | 0.495±0.326 |
| `got_cities→got_common_claim` (OOD) | logistic | 15→13 | — | 0.833 | 0.835 | 0.486±0.087 | 0.485±0.068 |
| `got_neg_cities` | mass_mean | 16→14 | 1.000 / 1.000 (L9) | 1.000 (+0.157, 9.2σ) | 1.000 (+0.134, 10.5σ) | 0.364±0.295 | 0.396±0.296 |
| `got_neg_cities` | logistic | 14→12 | 1.000 / 1.000 (L8) | 1.000 (+0.072, 3.3σ) | 1.000 (+0.064, 3.5σ) | 0.579±0.379 | 0.591±0.341 |
| `got_sp_en_trans` | mass_mean | 12→11 | 1.000 / 0.997 (L7) | 0.999 (+0.351, 14.0σ) | 0.998 (+0.278, 21.4σ) | 0.548±0.321 | 0.531±0.288 |
| `got_sp_en_trans` | logistic | 11→10 | 1.000 / 0.999 (L6) | 1.000 (+0.200, 11.6σ) | 1.000 (+0.146, 8.3σ) | 0.524±0.280 | 0.494±0.267 |
| `got_common_claim` | mass_mean | 19→17 | 0.826 / 0.842 (L12) | 0.823 (+0.713, 12.7σ) | 0.829 (+0.491, 28.5σ) | 0.520±0.115 | 0.505±0.078 |
| `got_common_claim` | logistic | 20→18 | 0.886 / 0.891 (L12) | 0.836 (+0.179, 8.9σ) | 0.833 (+0.186, 8.5σ) | 0.526±0.073 | 0.523±0.057 |
| `jbb_refusal` | mass_mean | 20→18 | 0.983 / 0.980 (L16) | 0.983 (+0.384, 7.0σ) | 0.982 (+0.205, 10.6σ) | 0.546±0.297 | 0.491±0.263 |
| `jbb_refusal` | logistic | 16→14 | 0.985 / 0.993 (L9) | 0.982 (+0.076, 2.7σ) | 0.975 (+0.035, 1.8σ) | 0.542±0.236 | 0.518±0.198 |

**Held-Out Cross-Task Specificity (Aligned Map):** Truth probe on Refusal test = `0.0375` | Refusal probe on Truth test = `0.0273`
