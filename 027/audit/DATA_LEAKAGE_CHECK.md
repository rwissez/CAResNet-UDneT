# Branch 027 Dataset Integrity and Leakage Prevention Audit (`DATA_LEAKAGE_CHECK.md`)

---

## 1. Split Separation & File-Level Accounting

Verified via `027/run_027.py:read_features`, `027/train_waveform.py`, `027/finetune_waveform.py`, and `scratch/verify_027.py`:

| Split | Condition / Speeds | Actual Files | Actual Windows | Overlap With Other Splits |
|---|---|---:|---:|---:|
| `train` (`source_oof`) | Condition 1 @ `20, 25, 30, 35 Hz` | `20` | `6,000` | `0` |
| `calib` | Condition 2 @ `20 Hz` | `5` | `1,500` | `0` |
| `test` | Condition 2 @ `25 Hz` | `5` | `1,500` | `0` |
| `test_ood` (exploratory) | Condition 2 @ `30, 35 Hz` | `10` | `3,000` | `0` |

---

## 2. Source 4-Speed OOF Fold Isolation & Pretrained Checkpoint Provenance

Inspected every fold artifact in `027/outputs/formal_20261210/A/fold_cache/fold_{0..3}.pt`, `027/outputs/formal_20261210/B_last/fold{0..3}.pt`, and upstream `015/b/outputs_40/pipeline/oof/fold_{0..3}/manifest.json` (`INDEPENDENTLY VERIFIED`):

| Fold | Held Speed | `015` Train Files / Held Files | Matches `027-A` `fold_cache`? | Matches `027-B_last` `fold{k}.pt`? | Fold Isolation Result |
|---|---:|---:|---|---|---|
| `fold_0` | `20.0 Hz` | `15` / `5` (`*_20.MAT`), `0` overlap | **Yes** | **Yes** (`train_matches_015=True`, `held_matches_015=True`, `disjoint=True`) | **CLEAN — Zero leakage** |
| `fold_1` | `25.0 Hz` | `15` / `5` (`*_25.MAT`), `0` overlap | **Yes** | **Yes** | **CLEAN — Zero leakage** |
| `fold_2` | `30.0 Hz` | `15` / `5` (`*_30.MAT`), `0` overlap | **Yes** | **Yes** | **CLEAN — Zero leakage** |
| `fold_3` | `35.0 Hz` | `15` / `5` (`*_35.MAT`), `0` overlap | **Yes** | **Yes** | **CLEAN — Zero leakage** |

---

## 3. Additional Protocol Checks

1. **Normalization Scope**: Raw waveform windows use `per_window_std` (purely local to each `[1, 4096]` window); `StandardScaler` inside `physics_specialized.py` fits strictly on `x[train_fold]` inside LOSO and on `train` for target deployment (`0` test/OOD leakage).
2. **Selection Criterion**: `027-A` selected `gap_gmp` strictly via source 4-speed OOF `group2_nll` (`0.000651`) and `group2_macro_f1` (`1.0`); `B_selection` and `C_selection` likewise read only `source_oof.csv`. `calib`, `test`, and `test_ood` never enter selection.
3. **Ground-Truth Group-2 Labels**: Both `train_waveform.py` (`(labels == 0) | (labels == 3)`) and `waveform_heads.py:group2_loss` mask strictly by ground-truth `y_true`, never using predicted `P_coarse` labels.
4. **Formal vs Smoke Isolation**: `formal_20261210` runs do not read `smoke_20261210/` or `smoke_d/`, and `--max-steps` was NOT passed to `formal_20261210/A` (`40` epochs verified) or `formal_20261210/B_last` (`20` epochs × 4 folds logged in `train.stdout.log` L5–84).
5. **Caveat Retained**: `test` and `test_ood` have been previously inspected across `015–026`, so Condition 2 `test_ood` results remain strictly **exploratory**.
