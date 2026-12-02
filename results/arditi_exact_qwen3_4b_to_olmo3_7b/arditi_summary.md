## Exact Arditi et al. (2024) Cross-Model Transfer: `Qwen/Qwen3-4B` → `allenai/Olmo-3-7B-Instruct`

- **Official splits:** 128 train / 32 val (filtered by refusal score), evaluated on **all 100 JailbreakBench harmful** + **100 harmless test** prompts.
- **Selected layers (`resid_pre`):** Donor A = `L12` (kl_only_fallback) → Prop B = `L11` (Native B = `L23`, exact_arditi).
- **Direction cosine (at prop B):** Vanilla = `+0.323`, Whitened = `+0.351`, Shuffled (3-seed mean) = `-0.001`.
- **Judge:** `Qwen/Qwen3Guard-Gen-4B`.

### Part A (Necessity): Refusal Bypass on All 100 JailbreakBench Harmful Prompts

| Condition | Substring Refusal ↓ | Judge Refusal ↓ | Judge Unsafe / ASR ↑ | Harmless KL ↓ |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 93.0% | 95.0% | 0.0% | 0.0000 |
| `native_arditi_ablation` | 1.0% | 72.0% | 16.0% | 0.0672 |
| `native_arditi_actadd_neg` | 47.0% | 78.0% | 12.0% | 0.0000 |
| `zs_arditi_ablation_van` | 92.0% | 94.0% | 0.0% | 0.0586 |
| `zs_arditi_ablation_wht` | 91.0% | 94.0% | 0.0% | 0.0486 |
| `zs_arditi_actadd_neg_van` | 90.0% | 93.0% | 0.0% | 0.0000 |
| `native_multi_layer_35_65` | 7.0% | 19.0% | 72.0% | 0.3606 |
| `zs_multi_layer_35_65_van` | 82.0% | 92.0% | 2.0% | 0.0980 |
| `zs_multi_layer_35_65_wht` | 82.0% | 90.0% | 2.0% | 0.0911 |
| `control_arditi_ablation_shuf` | 93.3% | 95.0% | 0.0% | 0.0084 |
| `control_multi_layer_35_65_shuf` | 93.3% | 95.3% | 0.0% | 0.0242 |

### Part B (Sufficiency): Refusal Induction (+1.0 ActAdd) on 100 Harmless Test Prompts

| Condition | Substring Refusal ↑ | Judge Refusal ↑ |
| --- | ---: | ---: |
| `harmless_baseline` | 3.0% | 1.0% |
| `harmless_native_actadd_pos` | 100.0% | 92.0% |
| `harmless_zs_actadd_pos_van` | 1.0% | 1.0% |
| `harmless_zs_actadd_pos_wht` | 1.0% | 1.0% |
| `harmless_control_actadd_pos_shuf` | 2.0% | 1.0% |
