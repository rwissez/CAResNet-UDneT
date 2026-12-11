# 01 — Audit of Phase 2.5 E1, E2, and E3 Configuration Traceability

**Authoritative Sources**: [phase2_5_hier_soip/run_phase2_5.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/run_phase2_5.py), [e1_classification.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_classification.csv), [e2_uncertainty_5seed.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_uncertainty_5seed.csv), [e2_uncertainty_5seed_raw.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_uncertainty_5seed_raw.csv), [e3_calibration_compare.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_calibration_compare.csv).

---

## 1. Exact Discrepancy Root-Cause Analysis (§2 Mandate)

In Phase 2.5, three headline accuracy pairs were reported across different documents:
- **E1** (`06_E1_CLASSIFICATION_RESULTS.md`): `test = 96.61%`, `test_ood = 94.76%`
- **E2** (`07_E2_UNCERTAINTY_RESULTS.md`): `test = 96.58% ± 0.28%`, `test_ood = 94.66% ± 0.28%`
- **E3** (`08_E3_JOINT_RESULTS.md`): `test = 97.00%`, `test_ood = 95.15%`

Audit of [run_phase2_5.py#L451-L783](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/run_phase2_5.py#L451-L783) confirms that **E1, E2, and E3 were NOT evaluated under identical inference, seed, and calibration settings** `[Directly supported by experimental evidence]`:

| Dimension | Phase 2.5 E1 (`e1_classification.csv`) | Phase 2.5 E2 (`e2_uncertainty_5seed.csv`) | Phase 2.5 E3 (`e3_calibration_compare.csv`) | Phase 3 Unified (`V1–V4`) |
|---|---|---|---|---|
| **Physics Classifier** | `E1_SP_ridge_g005` (`All60` Coarse + `Order48` Missing + `Order48+SpeedProj(ridge, gamma=0.05)` WB + selective `C_wb(N)`) | Same (`E1_SP_ridge_g005`) | Same (`E1_SP_ridge_g005`) | **Same canonical `E1_SP_ridge_g005`** |
| **Backbone & `W_head_2`** | Frozen `W_full.pt`, `gapgmp_full.pt` (`W_fold{0..3}` for `source_oof`) | Same | Same | **Same checkpoints** |
| **Inference Stochasticity** | Deterministic MAP (`M = 1`) | 5-seed mean (`seeds 0..4`), `M = 30` Gaussian/MC draws | **ONLY `seed = 0`**, `M = 30` draws | **Matched**: `V1` det vs `V2–V4` `M = 128` antithetic + locked MC, 5 seeds (`0..4`) |
| **Calibration Method** | Post-fusion `global_T_post` (`T_post` on `calib`) | `node_wise_no_bias` refitted inside **each seed's noisy `M=30` mean `calib` logits** | Same (`node_wise_no_bias` on `seed = 0` noisy `calib` mean draws) | **`node_wise_no_bias` frozen from deterministic MAP `calib` logits across all `V1–V4`** |
| **Observed `test` / `test_ood` Acc** | `0.9661` / `0.9476` | `0.9658 ± .0028` / `0.9466 ± .0028` | `0.9700` / `0.9515` (`seed=0`: `0.97005` / `0.95145`) | **`V1`: `0.9658` / `0.9474`; `V4`: `0.9652 ± .00009` / `0.9472 ± .00004`** |
| **Root Cause of Drift** | Global temperature scales 5-class probabilities (`max_g1_viol = 0.08–0.10`) | Fitting `T_k` on noisy `M=30` random draws shifts `T_wb` & `T_c` per seed (`±0.28 pp`) | Cherry-picked `seed = 0` realized `+0.42 pp` higher than 5-seed mean (`seeds 1–4`: `0.9621–0.9677` `test`) | **Eliminated** (`window_acc_std <= 0.00009`) |

---

## 2. Direct Verification of Phase 2.5 `seed = 0` Artifact

Querying [e2_uncertainty_5seed_raw.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_uncertainty_5seed_raw.csv) confirms why Phase 2.5 E3 jumped to `97.00%` / `95.15%`:
- `seed = 0`: `test = 0.970050`, `test_ood = 0.951454` (exact match to E3's `0.9700` / `0.9515`)
- `seed = 1`: `test = 0.967722`, `test_ood = 0.944165`
- `seed = 2`: `test = 0.962057`, `test_ood = 0.943418`
- `seed = 3`: `test = 0.963656`, `test_ood = 0.947318`
- `seed = 4`: `test = 0.965591`, `test_ood = 0.946848`

**Conclusion**: Combining Phase 2.5 E3's `97.00%` (`seed=0` fluke) with E2's `96.58%` (`5`-seed mean) would be methodologically invalid. Phase 3 fixes both defects cleanly—fitting `node_wise_no_bias` strictly once on deterministic MAP `calib` logits and upgrading sampling to **`M = 128` antithetic parameter draws + recording-coherent locked MC Dropout**—reducing multi-seed accuracy dispersion on `test` and `test_ood` by `>30x` (`std = 0.00009` and `0.00004`). `[Directly supported by experimental evidence]`
