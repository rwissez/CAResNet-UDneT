# Frontend Integration Handover (`model_bundle_v2/` & `inference_v2.py`)

Source files: [inference_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py), [export_bundle_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/export_bundle_v2.py), [schema.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/schema.py), [schema_v1.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/schema_v1.json).

## 1. Entry Points & Backward Compatibility

`WindGearDiagnosticEngineV2` loads strictly from `phase4_targeted_repair/model_bundle_v2/` (`model_version = "2.0.0"`) and emits the exact Phase 3 **`InferenceReport` (`schema_version = "1.0.0"`)** dataclass without touching `phase3_unified_diagnosis/model_bundle/`.

- **Python API**:
  ```python
  from phase4_targeted_repair.inference_v2 import WindGearDiagnosticEngineV2
  engine = WindGearDiagnosticEngineV2("windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2", device="auto")
  report = engine.diagnose_file(file_path, speed_hz=45.0, sample_rate=None, m_samples=128, seed=0, progress_cb=cb)
  # Or in-memory:
  report = engine.diagnose_array(signal_2ch, sample_rate=48000, speed_hz=45.0, recording_id="rec_01")
  payload = report.to_dict()
  ```
- **CLI**:
  ```bash
  python windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py --input R2_45.MAT --speed-hz 45 --output-json report.json
  ```

## 2. Input Contract & Validation

- **Supported inputs**: `.mat`, `.npy`, `.npz`, `.csv`, or `np.ndarray` of shape `[T, >=2]` (default channels `[0, 1]`).
- **Required parameter**: `speed_hz > 0` (`ValueError` otherwise; raw tachometer signals are unsupported and reported as `"tachometer_signal": null`).
- **Sampling rate**: `sample_rate > 12600 Hz` (`ValueError` otherwise; auto-read from `.MAT` `SampleRate` when available, WT-Planetary nominal `48,000 Hz`).

## 3. Output Payload, Warnings, & Reassessment Telemetry

- **Core Fields**: `schema_version="1.0.0"`, `model_version="2.0.0"`, `predicted_class`, `record_probabilities`, `agent_action` (`ACCEPT` | `HUMAN_REVIEW`), `record_risk`, `predictive_uncertainty`, `parameter_uncertainty`, `branch_disagreement` (now includes `g1_w5_mean`), `decision_evidence`, `processing_time`, `limitations`.
- **Progress Events**: `"loading"`, `"windowing"`, `"physics_progress"`, `"waveform_progress"`, `"uncertainty_fusion"`, `"reassessment"` (`tool="phys_16rev_repaired_plus_8rev_icc"`), `"completed"`.
- **Warning Codes**:
  - `HIGH_SPEED_EXPERIMENTAL_REGIME` (automatically emitted + flagged in `input_metadata.speed_regime_status` when `speed_hz > 35.0`)
  - Informational telemetry (`raw_shift_gating = false`): `WAVEFORM_FEATURE_SHIFT_INFO_ONLY`, `PHYSICS_FEATURE_SHIFT_INFO_ONLY`
  - Decision/guardrail flags: `CROSS_BRANCH_DISAGREEMENT`, `LOW_LOGIT_MARGIN_SNR`, `HIGH_EXPECTED_MISCLASSIFICATION_RISK`, `G2_WAVEFORM_GUARDRAIL_TRIPPED`, `POST_REASSESS_CONFLICT`, `ESCALATED_AFTER_REASSESSMENT`

## 4. Verified Standalone CLI Benchmarks (RTX 5060 GPU + 8-Worker CPU Pool)

| Recording | Speed / Cond | Init -> Final Pred | Record Probabilities (`H / B / M / R / W`) | Init Risk / Reassess Risk | Policy Action (`Rules`) | Latency (`Phys8 / WF / Unc / Re16 / Total`) |
|---|---|---|---|---|---|---|
| [`W2_25.MAT`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/cli_demo_W2_25.json) | `25 Hz` C2 | `wear -> wear` | `0.00005 / 0.03545 / 0.00001 / 0.00155 / 0.96295` | `R_q90: 2.118 -> 0.404` | **`ACCEPT`** (`R2A-D -> R3_ACCEPT`) | `17.01 / 1.21 / 3.79 / 0.30 / 22.48s` |
| [`R2_45.MAT`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/cli_demo_R2_45.json) | `45 Hz` C2 | `root_crack -> root_crack` | `0.00651 / 0.01983 / 0.00000 / 0.89453 / 0.07914` | `R_q90: 1.567 -> 1.296` | **`ACCEPT`** (`R2A,B,D -> R3_ACCEPT`) | `15.52 / 1.40 / 3.91 / 0.41 / 21.45s` |

Frontend integration should surface `warnings` (especially `HIGH_SPEED_EXPERIMENTAL_REGIME`) and always route `agent_action == "HUMAN_REVIEW"` to an engineer queue rather than overriding it automatically.
