## Results: `Qwen/Qwen3-4B` → `allenai/Olmo-3-7B-Instruct`

### Experiment 1: Zero-Shot Cross-Model Probe Transfer (Matched 50-Seed Controls + Cosine)

| Task | Probe | Layer A→B | Native B (Matched / Best L*) | ZS Vanilla (cos, z) | ZS Whitened (cos, z_wht) | Shuffled Van 50x | Shuffled Wht 50x |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `got_cities` | mass_mean | 16→14 | 0.900 / 0.906 (L17) | 0.958 (+0.254, 8.7σ) | 0.958 (+0.200, 10.2σ) | 0.576±0.174 | 0.549±0.212 |
| `got_cities→got_sp_en_trans` (OOD) | mass_mean | 16→14 | — | 0.999 | 0.998 | 0.519±0.273 | 0.506±0.229 |
| `got_cities→got_neg_cities` (OOD) | mass_mean | 16→14 | — | 0.250 | 0.247 | 0.520±0.166 | 0.521±0.178 |
| `got_cities→got_common_claim` (OOD) | mass_mean | 16→14 | — | 0.746 | 0.756 | 0.507±0.051 | 0.505±0.045 |
| `got_cities` | logistic | 15→13 | 0.990 / 0.980 (L22) | 0.762 (+0.043, 2.8σ) | 0.869 (+0.044, 2.8σ) | 0.508±0.124 | 0.487±0.137 |
| `got_cities→got_sp_en_trans` (OOD) | logistic | 15→13 | — | 0.997 | 0.997 | 0.477±0.223 | 0.502±0.231 |
| `got_cities→got_neg_cities` (OOD) | logistic | 15→13 | — | 0.189 | 0.138 | 0.474±0.134 | 0.470±0.137 |
| `got_cities→got_common_claim` (OOD) | logistic | 15→13 | — | 0.714 | 0.729 | 0.500±0.043 | 0.502±0.033 |
| `got_neg_cities` | mass_mean | 16→14 | 0.896 / 0.897 (L12) | 0.891 (+0.137, 6.8σ) | 0.816 (+0.097, 5.6σ) | 0.470±0.173 | 0.461±0.177 |
| `got_neg_cities` | logistic | 14→12 | 0.990 / 0.991 (L17) | 0.834 (+0.021, 1.0σ) | 0.820 (+0.015, 0.6σ) | 0.496±0.150 | 0.501±0.168 |
| `got_sp_en_trans` | mass_mean | 12→11 | 0.990 / 0.994 (L12) | 0.979 (+0.328, 12.9σ) | 0.974 (+0.260, 15.0σ) | 0.441±0.207 | 0.442±0.182 |
| `got_sp_en_trans` | logistic | 11→10 | 0.991 / 0.983 (L9) | 0.963 (+0.169, 9.0σ) | 0.965 (+0.148, 11.0σ) | 0.499±0.185 | 0.470±0.138 |
| `got_common_claim` | mass_mean | 19→17 | 0.738 / 0.744 (L18) | 0.744 (+0.709, 12.5σ) | 0.759 (+0.528, 34.5σ) | 0.525±0.068 | 0.517±0.048 |
| `got_common_claim` | logistic | 20→18 | 0.792 / 0.803 (L17) | 0.696 (+0.094, 5.8σ) | 0.734 (+0.096, 6.9σ) | 0.511±0.050 | 0.510±0.040 |
| `jbb_refusal` | mass_mean | 20→18 | 0.965 / 0.965 (L18) | 0.932 (+0.355, 9.1σ) | 0.910 (+0.176, 12.1σ) | 0.476±0.273 | 0.526±0.196 |
| `jbb_refusal` | logistic | 16→14 | 0.968 / 0.960 (L12) | 0.870 (+0.032, 1.3σ) | 0.790 (+0.019, 1.0σ) | 0.589±0.225 | 0.588±0.208 |

**Held-Out Cross-Task Specificity (Aligned Map):** Truth probe on Refusal test = `0.07` | Refusal probe on Truth test = `0.154`
