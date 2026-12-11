# Frontend-Backend Integration Contract (`WindGearBackendAdapter v2.1.0`)

Interface module: [windgear_backend_adapter.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/windgear_backend_adapter.py) | Model bundle: [model_bundle_v2](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/artifact_manifest.json).

> **Strict Rule**: The frontend **MUST** invoke `WindGearBackendAdapter` (actual end-to-end neural + physics inference) and **NEVER** simulate predictions from historical CSVs.

## 1. Python Inference API

```python
from FINAL_RESEARCH_STAGE.windgear_backend_adapter import WindGearBackendAdapter

adapter = WindGearBackendAdapter(
    bundle_dir="windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2",
    device="auto",  # "cuda" when available, falls back cleanly to "cpu"
)

# 1) File upload (.mat, .npy, .npz, .csv)
report = adapter.diagnose_file(
    file_path="path/to/recording.MAT",
    speed_hz=45.0,
    sample_rate=None,       # Auto-reads .MAT SampleRate; required for .npy/.csv
    channel_map=None,       # Default [0, 1]
    m_samples=128,
    seed=0,
    progress_cb=lambda ev: print(ev["stage"], ev),
)

# 2) Direct NumPy array [T, >=2]
report = adapter.diagnose_array(signal_2ch, sample_rate=48000, speed_hz=25.0, recording_id="upload_01")
```

## 2. Working CLI Demonstration & Verified Example Artifacts

```bash
python windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/windgear_backend_adapter.py ^
  --input windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy ^
  --speed-hz 25 ^
  --sample-rate 48000 ^
  --output-json windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/cli_demo_npy.json
```

Verified real-signal examples committed in `FINAL_RESEARCH_STAGE/examples/`:
- Real `.npy` (`10s`, `480,000 x 2` sliced from `W2_25.MAT`): [W2_25_10s_real.npy](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy) $\rightarrow$ [cli_demo_npy.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/cli_demo_npy.json) (`wear`, `ACCEPT`, `0.74s` adapter overhead; `6.67s` full physics+waveform).
- Full `.MAT` Cond 2 `25 Hz`: [output_W2_25_mat.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/output_W2_25_mat.json) (`wear`, `ACCEPT`, `p=0.962946`).
- Full `.MAT` Cond 2 `45 Hz`: [output_R2_45_mat.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/output_R2_45_mat.json) (`root_crack`, `ACCEPT`, `p=0.894526`, flags `HIGH_SPEED_EXPERIMENTAL_REGIME`).

## 3. JSON Output Contract (`schema_version = "1.0.0"`)

Preserves all Phase 3 `InferenceReport` keys (`schema_version`, `run_id`, `model_id`, `model_version="2.0.0"`, `input_metadata`, `window_predictions`, `record_probabilities`, `predicted_class`, `predictive_uncertainty`, `parameter_uncertainty`, `branch_disagreement`, `record_risk`, `warnings`, `agent_action`, `decision_evidence`, `processing_time`, `limitations`) plus:
- `adapter_version`: `"2.1.0"`
- `signal_quality`: channel RMS, peak, std, crest factor, clipping ratio, NaN/Inf & zero-variance status
- `branch_comparison`: `w5_record_probabilities`, `w5_predicted_class`, `g2_waveform_root_crack_given_g2_prob`, `physics_node_*`, `physics_g1_sub_probabilities`

## 4. Input Error Handling (`ValueError` Raised Explicitly)

All 5 malformed cases verified live in [verification_metrics.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/verification_metrics.json):
- `speed_hz <= 0`: `Valid positive rotational speed_hz is required ... raw tachometer extraction is unsupported`
- `sample_rate <= 12600`: `Valid sample_rate > 12600 Hz required`
- 1-channel input: `At least 2 vibration channels are required`
- Non-finite samples: `Input vibration signal contains NaN or Inf values`
- Dead/disconnected channel: `Input vibration signal has near-zero variance (flat channel).`

## 5. Provenance & Measured Runtime / Memory Benchmarks

- **Version Provenance**: `model_version="2.0.0"`, `schema_version="1.0.0"`, `adapter_version="2.1.0"`, `calib` MAP temps (`calibration_v2.json`: `T_c=1.3722`, `T_m=0.8172`, `T_w=1.1267`, `T_g2=3.7446`), verified SHA-256 hashes in [artifact_manifest.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/artifact_manifest.json).
- **Measured Benchmarks (RTX 5060 GPU + 8-worker CPU pool)**:
  - Full `301s` `.MAT` (`~14.45M x 2` samples): **`25.66s–26.40s` wall time**, peak Python alloc **`~580 MB`**, peak process RSS **`~1.33 GB`**.
  - Short `10s` `.NPY` (`480k x 2` samples): **`6.67s` wall time**, peak Python alloc **`16.33 MB`**, process RSS **`~1.29 GB`** (dominated by loaded PyTorch CUDA context).
