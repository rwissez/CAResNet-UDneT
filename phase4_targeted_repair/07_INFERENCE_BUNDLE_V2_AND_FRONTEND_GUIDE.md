# Standalone Bundle v2.0.0 and Frontend Integration Guide

Source artifacts: [export_bundle_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/export_bundle_v2.py), [inference_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py), [artifact_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/artifact_manifest.json), [model_config_v2.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/model_config_v2.json).

## 1. Versioned Separation and Schema Compatibility

- Phase 3's frozen `phase3_unified_diagnosis/model_bundle/` remains **100% untouched** (verified via SHA-256 against its `artifact_manifest.json`).
- Phase 4 exports a separately versioned bundle at `phase4_targeted_repair/model_bundle_v2/` (`9` files):
  - `checkpoints/W_full.pt`, `checkpoints/gapgmp_full.pt`
  - `physics_v2.npz`, `reassess_16rev_v2.npz`, `shift_detectors.npz`
  - `calibration_v2.json`, `policy_config_v2.json`, `model_config_v2.json`, `schema_v1.json`, plus `artifact_manifest.json`
- **`model_version`**: `"2.0.0"`; **`schema_version`**: `"1.0.0"` — directly consumable by the existing WindGear AI frontend without breaking schema contracts.
- **Additional Telemetry**: `branch_disagreement.g1_w5_mean`, `input_metadata.speed_regime_status`, and `HIGH_SPEED_EXPERIMENTAL_REGIME` warning when `speed_hz > 35.0`.

## 2. Verified Live Standalone CLI Demonstrations (Zero Labels / Zero Caches)

1. **`R2_45.MAT` (`root_crack`, Condition 2, `45 Hz` — previously misrouted in Phase 3)**:
   - Output: [cli_demo_R2_45.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/cli_demo_R2_45.json)
   - `predicted_class = "root_crack"`, `p(root_crack) = 0.894526`, `agent_action = "ACCEPT"` (via `REASSESS -> ACCEPT`), `total_sec = 21.45s`.
   - Emits `HIGH_SPEED_EXPERIMENTAL_REGIME` warning and documented high-speed caveat in `limitations`.
2. **`W2_25.MAT` (`wear`, Condition 2, `25 Hz` — development test split)**:
   - Output: [cli_demo_W2_25.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/cli_demo_W2_25.json)
   - `predicted_class = "wear"`, `p(wear) = 0.962946`, `agent_action = "ACCEPT"` (via `REASSESS -> ACCEPT`), `total_sec = 22.48s`.

## 3. Minimal CLI Invocation

```bash
python windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py ^
  --input <path_to_recording.MAT> ^
  --speed-hz 45 ^
  --output-json report_v2.json
```
