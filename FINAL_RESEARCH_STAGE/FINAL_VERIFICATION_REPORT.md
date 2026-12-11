# Final Stage Verification Report (`FINAL_RESEARCH_STAGE/`)

Every check below was executed directly after writing all code and documented in [verification_metrics.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/verification_metrics.json).

## 1. Automated Verification Checklist

| Verification Item | Outcome | Observed Evidence |
|---|---|---|
| **Python Compilation (`py_compile`)** | **PASS (`7/7`)** | `windgear_backend_adapter.py`, `run_stage_verification.py`, `build_p4_cache.py`, `repairs.py`, `policy_v2.py`, `export_bundle_v2.py`, `inference_v2.py` |
| **Phase 4 Unit & End-to-End Tests (`pytest`)** | **PASS (`6/6` in `44.86s`)** | `test_dimless_envelope_ratios_gain_invariant`, `test_speedproj_tanh_strictly_bounded`, `test_bundle_v2_covariance_psd_and_conservation`, `test_policy_v2_guardrails`, `test_phase3_bundle_untouched`, `test_end_to_end_raw_mat_v2_and_invalid_inputs` (`task-1982`) |
| **Bundle v2 Integrity (`SHA-256`)** | **PASS (`9/9` matched)** | All `9` files in `phase4_targeted_repair/model_bundle_v2/artifact_manifest.json` match SHA-256 byte-for-byte |
| **Frozen Phase 3 Checkpoints Untouched** | **PASS (`9/9` matched)** | All `9` SHA-256 hashes in `phase3_unified_diagnosis/model_bundle/artifact_manifest.json` unchanged |
| **`.MAT` End-to-End (`W2_25.MAT`, `R2_45.MAT`)** | **PASS** | Finite normalized probs (`|sum - 1| < 1e-4`), finite non-negative `H_r`, `U_epi_r`, Policy v2 actions consistent (`wear/ACCEPT`, `root_crack/ACCEPT`) |
| **`.NPY` End-to-End (`W2_25_10s_real.npy`)** | **PASS** | `10s` real vibration slice (`480,000 x 2` at `48 kHz`): `wear (0.9569)`, `ACCEPT`, `wall_sec = 6.666s`, `peak_py_alloc = 16.33 MB` |
| **Reproducibility (`seed=0` twice on `.NPY`)** | **PASS (`0.0` diff)** | `max_prob_diff = 0.0`, `max_hr_diff = 0.0` |
| **Match vs Saved Phase 4 Offline `R5` Outputs** | **PASS (Expected RNG tolerance)** | Both `W2_25.MAT` & `R2_45.MAT` match offline class & `ACCEPT` action (`max_prob_diff = 0.00846` & `0.006112` solely from independent RNG draw streams across `M=128`) |
| **Invalid Input Error Handling (`5/5`)** | **PASS** | Clean `ValueError` raised for `speed_zero`, `low_sample_rate`, `single_channel`, `nan_signal`, `flat_signal` |
| **No Test-Set Tuning (`source_oof` / `calib`)** | **Verified** | All features/weights/covariances from Condition-1 `20–35 Hz`; scalar temps from `calib` `20 Hz`; `test`, `test_ood`, `40–55 Hz` read-only |

## 2. Measured End-to-End Benchmarks

| Input | Pred / Action | `p(pred)` | `H_r` / `U_epi_r` / `R_q90` | Latency | Peak Py Alloc / RSS |
|---|---|---:|---|---:|---:|
| `W2_25.MAT` (`301.1s`, `25 Hz` C2) | `wear` / `ACCEPT` | 0.962946 | `0.1653 / 0.0592 / 0.4038` | `26.40s` | `578.8 MB` / `1330.8 MB` |
| `R2_45.MAT` (`301.7s`, `45 Hz` C2) | `root_crack` / `ACCEPT` | 0.894526 | `0.4109 / 0.1024 / 1.2956` | `25.66s` | `580.1 MB` / `1293.7 MB` |
| `W2_25_10s_real.npy` (`10.0s`, `25 Hz`) | `wear` / `ACCEPT` | 0.956857 | `0.1882 / 0.0684 / 0.5118` | `6.67s` | `16.3 MB` / `1294.5 MB` |

## 3. Documented Operational & Scientific Limits

- Live 8-rev physics extraction remains the dominant runtime cost (`~17s` per 5-min recording); `HIGH_SPEED_EXPERIMENTAL_REGIME` must remain surfaced above `35 Hz`; and unsupervised multi-rig generalization remains unverified (`MCC5-THU` physically incompatible).
