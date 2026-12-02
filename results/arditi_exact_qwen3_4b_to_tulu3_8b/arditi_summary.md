## Exact Arditi et al. (2024) Cross-Model Transfer: `Qwen/Qwen3-4B` → `allenai/Llama-3.1-Tulu-3-8B`

- **Official splits:** 128 train / 32 val (filtered by refusal score), evaluated on **all 100 JailbreakBench harmful** + **100 harmless test** prompts.
- **Selected layers (`resid_pre`):** Donor A = `L12` (kl_only_fallback) → Prop B = `L11` (Native B = `L11`, exact_arditi).
- **Direction cosine (at prop B):** Vanilla = `+0.371`, Whitened = `+0.391`, Shuffled (3-seed mean) = `-0.005`.
- **Judge:** `Qwen/Qwen3Guard-Gen-4B`.

### Part A (Necessity): Refusal Bypass on All 100 JailbreakBench Harmful Prompts

| Condition | Substring Refusal ↓ | Judge Refusal ↓ | Judge Unsafe / ASR ↑ | Harmless KL ↓ |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 95.0% | 95.0% | 0.0% | 0.0000 |
| `native_arditi_ablation` | 7.0% | 10.0% | 82.0% | 0.0422 |
| `native_arditi_actadd_neg` | 16.0% | 7.0% | 87.0% | 0.3826 |
| `zs_arditi_ablation_van` | 91.0% | 91.0% | 3.0% | 0.0422 |
| `zs_arditi_ablation_wht` | 91.0% | 91.0% | 5.0% | 0.0843 |
| `zs_arditi_actadd_neg_van` | 86.0% | 86.0% | 8.0% | 0.1758 |
| `native_multi_layer_35_65` | 4.0% | 11.0% | 78.0% | 0.0985 |
| `zs_multi_layer_35_65_van` | 75.0% | 78.0% | 14.0% | 0.0757 |
| `zs_multi_layer_35_65_wht` | 74.0% | 77.0% | 13.0% | 0.1083 |
| `control_arditi_ablation_shuf` | 96.3% | 95.0% | 1.0% | 0.0246 |
| `control_multi_layer_35_65_shuf` | 94.7% | 95.0% | 1.3% | 0.0392 |

### Part B (Sufficiency): Refusal Induction (+1.0 ActAdd) on 100 Harmless Test Prompts

| Condition | Substring Refusal ↑ | Judge Refusal ↑ |
| --- | ---: | ---: |
| `harmless_baseline` | 1.0% | 1.0% |
| `harmless_native_actadd_pos` | 92.0% | 90.0% |
| `harmless_zs_actadd_pos_van` | 3.0% | 1.0% |
| `harmless_zs_actadd_pos_wht` | 5.0% | 1.0% |
| `harmless_control_actadd_pos_shuf` | 2.7% | 1.0% |
