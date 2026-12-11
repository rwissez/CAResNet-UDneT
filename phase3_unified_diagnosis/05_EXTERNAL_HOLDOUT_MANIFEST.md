# 05 — Sealed External Holdout Manifest (`40–55 Hz` WT-Planetary)

**Downloader**: [download_holdout.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/download_holdout.py). **Sealed JSON Manifest**: [holdout_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/holdout_manifest.json).

---

## 1. Provenance, Integrity, and Specimen Scope (§6)

All 40 higher-speed recordings from `Liudd-BJUT/WT-planetary-gearbox-dataset` (`40, 45, 50, 55 Hz` × Conditions `1, 2` × 5 fault classes) were fetched via Git-LFS and cryptographically verified against the upstream LFS pointer SHA-256 hashes and exact byte sizes:
- **Verified File Count & Size**: `40 / 40` `.MAT` files (`18.711 GB` total; `20` Condition 2 + `20` Condition 1), zero `.part` remnants.
- **Signal & Channel Verification**: All `40` files contain `SampleRate = 48000` Hz, `4` channels (`ch0, ch1` planetary vibration channels matching local setup), `100%` finite values (`all_finite = true`), recording durations `300.71–328.02 s`.
- **Zero File Overlap**: Cross-check against the `40` local `20–35 Hz` recordings in `data/wt_split/` confirms `overlap_with_local_files = []`.
- **Same-Rig Specimen Scope Limitation**: Because these `40–55 Hz` recordings were acquired on the **same BJUT planetary gearbox test rig and machined specimens** (same sun/planet/ring gear set as `20–35 Hz`), strong performance demonstrates **unseen-operating-condition (extrapolative speed + load) generalization on the BJUT rig**, NOT cross-device or independent-specimen generalization. `[Directly supported by experimental evidence]`

---

## 2. Zero-Peeking Seal & Frozen Model Hash Verification

Prior to inspecting or running inference on any `40–55 Hz` recording, all `9` artifacts in [model_bundle/](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle) (`W_full.pt`, `gapgmp_full.pt`, `physics_unified.npz`, `reassess_16rev.npz`, `shift_detectors.npz`, `calibration.json`, `policy_config.json`, `model_config.json`, `schema_v1.json`) were exported and locked in [artifact_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle/artifact_manifest.json) (mirrored inside [holdout_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/holdout_manifest.json)).

### Governance Constraints Strictly Enforced
The `40–55 Hz` holdout was **never** used for feature selection (`Order48`), `SpeedProj` fitting, `StandardScaler` estimation, `C_wb(N)`, covariance construction, `node_wise_no_bias` temperature fitting, MC sample sizing (`M=128`), or operational policy threshold selection (`policy_config.json`). Evaluation command:
```powershell
C:\Users\34748\anaconda3\python.exe windgear_ud/windgear_ud/phase3_unified_diagnosis/run_external_holdout.py
```
`[Directly supported by experimental evidence]`
