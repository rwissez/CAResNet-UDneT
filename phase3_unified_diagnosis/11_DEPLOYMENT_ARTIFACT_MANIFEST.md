# 11 — Deployment Artifact Manifest (`model_bundle/`)

**Export Script**: [export_bundle.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/export_bundle.py). **Machine Manifest**: [model_bundle/artifact_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle/artifact_manifest.json).

All 9 deployment artifacts were frozen and cryptographically hashed **prior to unsealing any `40–55 Hz` external holdout recordings**:

| Artifact (`model_bundle/...`) | Purpose | Size (bytes) | SHA-256 Digest |
|---|---|---:|---|
| `checkpoints/W_full.pt` | Frozen 1D `CAResNet` (`length=4096`, Cond-1 20 files) | `829,613` | `1ec41a59579ba3b8b7864e5cbc12ed18968ed0790483bda8fd5d60a9857441a8` |
| `checkpoints/gapgmp_full.pt` | Frozen `GAP+GMP` binary head (`W_head_2`, `1,538` params) | `8,773` | `90290f1b30dfb5e2ae1760b48339088d9edc1cc1753e6609f0bdfacd0876fb2d` |
| `physics_unified.npz` | 8-rev Nodes C (`All60`), M (`Order48`), WB (`Order48 + SpeedProj`) weights, `StandardScaler`s, `SpeedProj` slopes, & `Hybrid` PSD covariance factors | `134,121` | `ef4e8889fd14576a7bf2f0ab2cb74e0c54c473a26a1a5cf27e14ebcf61643491` |
| `reassess_16rev.npz` | 16-rev (`0.0625X`) Nodes C, M, WB weights, scalers, `SpeedProj`, & `Hybrid` covariances (`24` segs/file Cond-1 fit) | `134,605` | `0508610618e9e9bc2dec1c32592c11b980302bcb8405535a32074e7e740972fe` |
| `shift_detectors.npz` | Informational Ledoit-Wolf class-conditional Mahalanobis parameters (`All60` physics + `384`-d waveform) | `1,172,027` | `218ec8ccf36b82c8273f7cd31617fda2fbf23e8006f0b56d4efaa8b54f5b567c` |
| `calibration.json` | Frozen MAP-fitted `node_wise_no_bias` temperatures (`8-rev` & `16-rev`) | `387` | `937908cd25ea3388f8146426e1edac1f352468480cebb13198879a1f3b6f6828` |
| `policy_config.json` | Traceable decision rules, `COST` matrix, `C_REVIEW=1.5`, `C_REASSESS=0.25`, `raw_shift_gating=false` | `756` | `c8440d4abce0953fc4efd312bd4c4525b8eca48ac4b5d787bf0eff0cd7c4d752` |
| `model_config.json` | Exact column lists (`All60`, `Order48`), `C_wb(N)`, windowing geometry, class order `0..4` | `3,760` | `eee0782049a7a70787e94f45555f8d5e2ed1716cab44c8f128667ac273e3f20f` |
| `schema_v1.json` | Machine-readable contract for `schema_v1.0.0` I/O & streaming events | `918` | `d89a7584890ed024e5be0ad76de3a80243fbfd6c6047ffdb5c8e5839bad26be7` |

**Integrity Guarantee**: Zero runtime parameter estimation (`StandardScaler`, `SpeedProj`, LogisticRegression, or temperature scaling) occurs during inference. `[Directly supported by experimental evidence]`
