# External Dataset Expansion Audit

## 1. Local Baseline Dataset Inventory (Confirmed On Disk)
- Source directory: `data/wt_split` (identical canonical 40-recording set to `data/wt_planetary`).
- Fault classes (5): `healthy`, `broken` (broken tooth), `missing_tooth`, `root_crack`, `wear`.
- Sampling rate & channels: `48 kHz`, 4 channels (`ch0, ch1` horizontal/vertical planetary vibration channels used by waveform & physics branches), `~300.7–334.2 s` per recording (`~14.43M–16.04M` samples/file).
- Current file coverage:
  - Condition 1 (`20, 25, 30, 35 Hz`): `20` files (`train`, 4 speeds × 5 classes).
  - Condition 2 (`20 Hz`): `5` files (`calib`).
  - Condition 2 (`25 Hz`): `5` files (`test`).
  - Condition 2 (`30, 35 Hz`): `10` files (`test_ood`, **strictly exploratory** because previously inspected).
- Missing from local disk: speeds **`40, 45, 50, 55 Hz`** (`40` additional `.MAT` recordings across Condition 1 & 2, **verified present** via live GitHub API query on `Liudd-BJUT/WT-planetary-gearbox-dataset` tree — all 80 `.MAT` files `*{1,2}_{20,25,30,35,40,45,50,55}.MAT` are hosted on `master`). `scripts/download_wt.py` had previously restricted `SPEEDS = (20, 25, 30, 35)`, leaving the 40 higher-speed recordings un-downloaded (~18–19 GB LFS download required).

## 2. Candidate Dataset 1: `Liudd-BJUT/WT-planetary-gearbox-dataset` (40 / 45 / 50 / 55 Hz)
- **Source**: https://github.com/Liudd-BJUT/WT-planetary-gearbox-dataset (Liu, Cui, & Cheng, *Measurement Science and Technology* / *MDPI Machines*).
- **Compatibility**: **100% physically and schema-compatible**:
  - Identical planetary gearbox kinematics (28-tooth sun, 36-tooth planets × 4, 100-tooth ring; fault order `3.125`, carrier order `0.21875`).
  - Identical 5 fault definitions (`Normal/Healthy`, `Broken`, `Missing`, `Root Crack`, `Wear`).
  - Identical `48 kHz` sampling rate, 5-minute continuous records, dual vibration axes.
- **Confirmatory Value & Specimen Limitation**:
  - Acquiring untouched `40, 45, 50, 55 Hz` recordings (especially Condition 2 `40–55 Hz`) provides **genuinely untouched high-speed extrapolative OOD recordings** that have never been seen during branches `001–027`.
  - **Limitation**: All 80 recordings originate from the **same physical BJUT planetary test rig** and **single machined specimen per fault class**, meaning they test cross-speed and cross-load generalization on the same rig rather than cross-rig/cross-specimen generalization.

## 3. Candidate Dataset 2: `MCC5-THU` Gearbox Dataset
- **Source**: Tsinghua University & MCC5 Group (*Data in Brief* 2024; Mendeley Data & GitHub mirrors).
- **Experimental Rig & Signals**:
  - **Gearbox type**: Two-stage **parallel-shaft** helical/spur gearbox (NOT planetary), driven by a 2.2 kW motor with magnetic powder brake variable loading.
  - **Sampling rate**: `12.8 kHz` (vs `48 kHz` on WT-Planetary).
  - **Fault states**: Normal, missing tooth, wear, pitting, root crack, broken tooth (multiple severities) plus compound gear-bearing faults, across steady and time-varying speed/load profiles.
- **Compatibility Verdict**:
  - Useful as an **external cross-rig, cross-architecture negative/transfer benchmark** for waveform architectures (`CAResNet`) and uncertainty-based OOD rejection (testing whether the agent escalates to human review under severe rig/architecture shift).
  - **Incompatible directly with WT-Planetary's fixed 60-dim physics order extractor (`012/physical.py`)** unless the physical kinematics (`fault_order=3.125`, `carrier_order=0.21875`, carrier sidebands) and sampling bands (`[400, 1300, 3700, 6300] Hz` relative to `12.8 kHz` Nyquist `6400 Hz`) are parameterized to the MCC5-THU two-stage parallel gear tooth counts and speed tachometer signal.

## 4. Confirmatory Holdout & Governance Protocol
1. Never mix newly downloaded `40–55 Hz` WT-Planetary Condition-2 recordings into `train`, `calib`, model selection, or `T_post` fitting.
2. Freeze all model checkpoints and thresholds fitted on `train` (Condition 1 `20–35 Hz`) + `calib` (Condition 2 `20 Hz`) before touching any newly acquired `40–55 Hz` files.
3. Evaluate both **within-rig high-speed confirmatory generalization** (`WT-Planetary 40–55 Hz`) and **cross-rig OOD rejection/human-review escalation** (`MCC5-THU`) separately without pooling metrics.
