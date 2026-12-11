# Data Governance and External Dataset Compatibility Audit

Source artifacts: [phase4_provenance.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/phase4_provenance.json), [EXTERNAL_DATASET_AUDIT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/EXTERNAL_DATASET_AUDIT.md), [holdout_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/holdout_manifest.json).

## 1. Strict Split Separation Preserved in Phase 4

| Split / Dataset | Files | Windows | Role in Phase 4 |
|---|---:|---:|---|
| `source_oof` (`20–35 Hz`, Cond 1) | 20 | 143,404 | Model training, feature fitting, covariance estimation (`Hybrid CR1+FPNull`), `SoftWave` combiner fit, Task A selection, extrapolative LOSO Task B selection, and policy threshold reference. |
| `calib` (`20 Hz`, Cond 2) | 5 | 36,347 | Strictly deterministic MAP `node_wise_no_bias` temperature calibration (8-rev & 16-rev). |
| `test` (`25 Hz`, Cond 2) | 5 | 35,659 | Read-only in-domain preservation evaluation. |
| `test_ood` (`30–35 Hz`, Cond 2) | 10 | 72,302 | Read-only Condition-2 speed extrapolation evaluation within `20–35 Hz`. |
| `40–55 Hz` (Cond 1 + Cond 2) | 40 | 285,464 | **Documented failure-analysis & repair-evaluation benchmark ONLY.** Never used for fitting/calibration/LOSO selection, and explicitly NOT reported as untouched confirmatory holdout because Phase 3 error modes on these 40 files motivated Tasks A/B/C. |

No test or holdout labels were used during feature scaling, covariance fitting, `SpeedProjectorV2` slope estimation, or MAP temperature calibration.

## 2. External Cross-Rig Compatibility Audit (`MCC5-THU` & Other Gearboxes)

- Per [EXTERNAL_DATASET_AUDIT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/EXTERNAL_DATASET_AUDIT.md), `MCC5-THU` is a **two-stage parallel-shaft** (helical/spur) gearbox sampled at **12.8 kHz** (`Nyquist = 6.4 kHz`), whereas WT-Planetary uses a **planetary gearset** sampled at **48 kHz** (`fault_order = 3.125`, `carrier_order = 0.21875`) with envelope filter bands `[400, 1300, 3700, 6300] Hz` (whose upper band spans right to `6.3 kHz`, virtually at `MCC5-THU`'s Nyquist edge).
- **Zero-Shot Physical Incompatibility**: Executing the fixed 60-dim WT-Planetary extractor directly on `MCC5-THU` or other parallel-shaft datasets is physically invalid without kinematics/order and envelope-band reparameterization. Consequently, Phase 4 makes **no claim of cross-device or cross-rig generalization** beyond the BJUT WT-Planetary test rig (`20–55 Hz`).
