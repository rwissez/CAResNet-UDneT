# 10 — Standalone Inference Package & Frontend Agent Interface (`schema_v1.0.0`)

**Package Root**: `phase3_unified_diagnosis/inference_pkg/` ([__init__.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/__init__.py), [engine.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/engine.py), [preprocessing.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/preprocessing.py), [schema.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/schema.py), [cli.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/cli.py), [api_server.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/api_server.py)).

---

## 1. Zero-Leakage Standalone Capability

`WindGearDiagnosticEngine` loads **exclusively** from the exported frozen `model_bundle/` directory (`device="auto"` uses CUDA if present, else CPU) and **never** touches ground-truth labels, dataset split manifests, OOF caches, or historical branch modules (`024–027`, `phase1_study`, `phase2_5_hier_soip`). Supported raw inputs: `.mat` (v5/v7 and HDF5 v7.3 via `h5py`), `.npy`, `.npz`, `.csv/.txt`, or `np.ndarray [T, >=2]`. `[Directly supported by experimental evidence]`

---

## 2. Versioned Input & Output Schema (`schema_v1.0.0`)

Defined in [schema.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/schema.py) and exported at [model_bundle/schema_v1.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle/schema_v1.json):

### Required Inputs (`diagnose_file` / `diagnose_array`)
- `file_path` or `signal_2ch` (`np.ndarray [T, >=2]`, ch0 & ch1 finite signals)
- `speed_hz` (`float > 0`, shaft rotational frequency in Hz)
- `sample_rate` (`int > 12600` Hz; auto-read from `.MAT` `SampleRate` when omitted)
- `channel_map` (optional `[ch0_idx, ch1_idx]`, defaults to `[0, 1]`)

### Output Fields (`InferenceReport.to_dict()`)
| Top-Level Key | Contents / Types | Null / Unsupported Behavior |
|---|---|---|
| `schema_version`, `run_id`, `model_id`, `model_version` | `"1.0.0"`, UUID-12, `"hier-soip-unified-wt-planetary"`, `"1.0.0"` | Never null |
| `input_metadata` | `source`, `sample_rate_hz`, `rotational_speed_hz`, `n_samples`, `duration_sec`, `recording_id`, `kinematics_wt_planetary` | `tachometer_signal: null` (explicitly unsupported) |
| `window_predictions` | `n_windows`, `window_length=4096`, `window_stride=2048`, `window_starts[]`, `predicted_class_indices[]`, `probs[N, 5]` | Exact window indexing |
| `record_probabilities` | Dict over `{healthy, broken, missing_tooth, root_crack, wear}` summing to `1.0` | Non-negative calibrated posterior |
| `predicted_class` | Final class name (`initial` if accepted, `reassessed` if executed) | Deterministic argmax |
| `predictive_uncertainty` | `record_entropy_H_r`, `window_entropy_mean`, `window_entropy_q90`, `window_entropy_series[]` | `aleatoric_conditional_entropy_null: null` (unidentifiable in softmax head) |
| `parameter_uncertainty` | `record_epistemic_mi_U_epi_r`, `window_epistemic_mi_mean`, `window_epistemic_mi_series[]`, `window_snr_z_q10`, `window_snr_z_series[]`, `window_sigma_z_mean`, `mc_and_param_draws_M` | Full per-window curve for UI plots |
| `branch_disagreement` | `d_js_mean`, `delta_g1_mean`, `d_phys_mahalanobis_q90_info`, `d_wave_mahalanobis_q90_info` | Mahalanobis fields tagged `_info` only |
| `record_risk` | `expected_cost_R_acc`, `epistemic_q90_cost_R_acc_q90`, `cost_review_threshold`, `cost_reassess_assumed` | Engineering cost basis noted |
| `warnings`, `agent_action`, `decision_evidence` | Rule list (`R0–R3`), telemetry warnings, `ACCEPT`/`REASSESS`->`ACCEPT`/`HUMAN_REVIEW`, initial vs reassessment state | `reassessment_result: null` if `REASSESS` did not run |
| `processing_time`, `limitations` | Per-stage timings (`windowing`, `physics_8rev`, `waveform_mc`, `uncertainty_fusion`, `reassessment`, `total`) + explicit model caveats | Always populated |

---

## 3. Progressive Streaming Events for Frontend UI

Pass `progress_cb(event_dict)` to `diagnose_file(...)` / `diagnose_array(...)` for live stage streaming:
1. `{"stage": "loading", "source": ...}`
2. `{"stage": "windowing", "n_windows": 7055, "duration_sec": 301.056}`
3. `{"stage": "physics_progress", "done_windows": 441..7055, "total_windows": 7055}`
4. `{"stage": "waveform_progress", "done_windows": 512..7055, "total_windows": 7055}`
5. `{"stage": "uncertainty_fusion", "initial_prediction": ..., "H_r": ..., "R_acc_q90": ...}`
6. `{"stage": "reassessment", "tool": "phys_16rev_plus_8rev_icc_logodds"}` *(emitted iff triggered)*
7. `{"stage": "completed", "final_prediction": ..., "agent_action": ..., "total_sec": ...}`

---

## 4. Verified Reproducibility & Error-Handling Examples

- **End-to-End Pytest ([test_phase3_reproducibility.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/tests/test_phase3_reproducibility.py))**: **`3/3 PASSED in 103.99s`** (0 skipped). Confirmed raw 8-rev feature diff `< 1e-4`, `M=128` stochastic probability max diff `< 5e-4` (matching seed) & `< 5e-3` (across seeds) on real raw `.MAT` files (`W2_25.MAT`, `R2_20.MAT`), and clean rejection of `NaN`, 1D signals, `< 8 rev` short arrays, `speed <= 0`, `fs <= 12600`, and missing files.
- **Standalone CLI Command (`19.61s` live execution -> [cli_example_W2_25.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/cli_example_W2_25.json))**:
  ```powershell
  C:\Users\34748\anaconda3\python.exe windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/cli.py --input windgear_ud/windgear_ud/data/wt_split/test/wear/W2_25.MAT --speed-hz 25.0 --bundle windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle --out-json windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/cli_example_W2_25.json
  ```
- **Decoupled Local JSON Server**: `create_server(bundle_dir, host="127.0.0.1", port=8765)` in [api_server.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/api_server.py) exposes `/health`, `/schema`, and `POST /diagnose`. `[Directly supported by experimental evidence]`
