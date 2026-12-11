# Final Research Completion Status (`FINAL_RESEARCH_STAGE/`)

Source evidence: [ABLATION_COMPARISON.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_COMPARISON.csv), [FINAL_ARCHITECTURE_AUDIT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/FINAL_ARCHITECTURE_AUDIT.md), [FINAL_VERIFICATION_REPORT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/FINAL_VERIFICATION_REPORT.md), [verification_metrics.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/verification_metrics.json).

## 1. Explicit Epistemic Status Categorization (§9 Requirement)

### A. Completed and Independently Verified
- **Full `A0–A5` Ablation Table & Architecture Audit**: Every module (`CAResNet` `W_full`, `GAPGMPHead`, `Dimless58` Node C, `Order48` Node M, `B4_TanhShrink_k05` Node W, `Hybrid CR1+FPNull`, `calib` MAP scaling, `Policy v2 R5`) verified directly against code, checkpoints, and saved predictions across `source_oof`, `calib`, `test`, `test_ood`, and `40–55 Hz`.
- **Software & Regression Verification**: `7/7` scripts compile cleanly, `6/6` Phase 4 tests pass in `44.86s` (with `44/44` passing across all 8 branches in `task-1843`), all `9` Phase 3 & `9` Phase 4 bundle SHA-256 hashes match, `.MAT` and `.NPY` end-to-end inference reproduces identically (`0.0` diff at `seed=0`), and all `5` invalid input modes fail gracefully.
- **Dev Preservation (`20–35 Hz`)**: `A4_WavePlusPhys_JointUnc` preserves `100%` file accuracy (`20/20` `source_oof`, `5/5` `calib`, `5/5` `test`, `10/10` `test_ood`) with strong uncertainty ordering (`test` `AUROC(SNR_z) = 0.9230`, `Risk@80 = 0.01020`, `ECE = 0.0497`).

### B. Experimentally Supported (Strictly Governed Source-Only Selection)
- **`A2b_Dimless58` Coarse Node C**: Selected purely on `source_oof` (`98.98%` coarse acc), drives `+13.65 pp` accuracy gain (`66.80% -> 80.15%` in `R4`) and `818x` better Hybrid covariance conditioning (`1,245,230 -> 1,522.9`).
- **Physics Parameter Uncertainty Necessity**: `A3`/`A4` (`AUROC(SNR_z) = 0.7586`, `ECE = 0.0284`) cleanly refute waveform-only uncertainty (`A2_WaveMC_Only` `AUROC(SNR_z) = 0.5104`) on `all_40_55`.
- **Policy v2 Safety**: Eliminates all false `ACCEPT`s across all `80` files (`4 -> 0` on `40–55 Hz` while lifting acceptance coverage `42.5% -> 45.0%`, `100.0%` accepted-set accuracy, cost `1.4062 -> 1.0250`).

### C. Exploratory Findings
- **`40–55 Hz` Benchmark Metrics (`40` files, `285,464` windows)**: Because Phase 3 error modes on these `40` files motivated Tasks A/B/C repairs, `all_40_55` results (`80.15%`, `35/40` files, `0/40` false accepts) represent a **post-inspection repair benchmark**, NOT untouched confirmatory generalization.
- **`test_ood` (`30–35 Hz`, `10` files, `93.18%`, `10/10`)**: Condition-2 speed shift within dev range remains exploratory due to small recording count (`2` files/class).

### D. Implemented but Not Fully Validated
- **16-Rev Epistemic Node C Uncertainty**: `reassess_16rev_v2.npz` runs live cleanly (`0.3–0.4s`) and eliminates false accepts alongside `Policy v2`, **but** its `480`-segment Node C Fisher covariance remains poorly conditioned (`cond = 9.20e8`), making `16-rev` parameter samples less smooth than `8-rev` (`cond = 1,522.9`).
- **Frontend End-to-End Integration**: Backend contract `WindGearBackendAdapter` (`v2.1.0`) is verified via Python/CLI and ready for frontend consumption; the UI itself was not modified (per instructions).

### E. Remaining Research Limitations
1. **Condition-2 High-Speed `Wear -> Broken` Trade-off**: Under `B4_TanhShrink_k05`, `cond2_40_55` `wear_r` drops to `38.80%` (`19,798` Wear->Broken windows across `all_40_55`) while protecting `broken_r` (`93.25%`). See [CLASSIFICATION_IMPROVEMENT_PLAN.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/CLASSIFICATION_IMPROVEMENT_PLAN.md).
2. **Single-Rig Dataset & Untested Cross-Rig Generalization**: Only BJUT WT-Planetary (`48 kHz`) data was evaluated; `MCC5-THU` (`12.8 kHz`, parallel-shaft) is physically incompatible without kinematic/filter-band reparameterization.
3. **No Raw Tachometer Extraction & Assumed Costs**: Requires manual positive `speed_hz` and uses synthetic engineering costs (`C_REVIEW=1.5`, `C_REASSESS=0.25`).

## 2. Final Answer to §11 Core Research Goal

The project now delivers a **single coherent, reproducible diagnostic backend (`WindGearBackendAdapter` wrapping `model_bundle_v2/` v2.0.0)** that:
1. Classifies WT-Planetary faults accurately (`94.14%` dev `test`, `93.18%` `test_ood`, `80.15%` post-repair `40–55 Hz`, `75/80` record predictions correct) by combining frozen `CAResNet` (`G2` `GAP+GMP`) with scale-invariant hierarchical order physics; and
2. Quantifies its own reliability rigorously (`H`, `U_epi`, `SNR_z`, `R_acc_q90`, cross-branch discrepancy, signal quality) so `Policy v2` accepts clean diagnoses safely while routing all `5` high-speed misclassified files (`0/80` false accepts) to `HUMAN_REVIEW`.

Full deliverable index under `FINAL_RESEARCH_STAGE/`:
[FINAL_ARCHITECTURE_AUDIT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/FINAL_ARCHITECTURE_AUDIT.md), [ABLATION_DESIGN.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_DESIGN.md), [ABLATION_RESULTS.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_RESULTS.md), [ABLATION_COMPARISON.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_COMPARISON.csv), [CLASSIFICATION_IMPROVEMENT_PLAN.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/CLASSIFICATION_IMPROVEMENT_PLAN.md), [FINAL_AGENT_INTERFACE.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/FINAL_AGENT_INTERFACE.md), [FRONTEND_BACKEND_CONTRACT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/FRONTEND_BACKEND_CONTRACT.md), [FINAL_VERIFICATION_REPORT.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/FINAL_VERIFICATION_REPORT.md), [RESEARCH_COMPLETION_STATUS.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/RESEARCH_COMPLETION_STATUS.md).
