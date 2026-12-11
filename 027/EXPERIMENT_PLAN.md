# Branch 027 Experiment Plan: Progressive Evaluation of Specialized Hierarchical Heads

> **Status**: Planned — awaiting user approval of the revised mathematical & architectural design before launching training.  
> **Frozen References**: `024/E2_factorized` and `024/E2b_factorized_wb` (`024/outputs/run_300win/`).

---

## 1. Canonical Evaluation Protocol & Anti-Overfitting Safeguards

- **Dataset**: 40 WT-Planetary `.MAT` files × 300 windows/file = **12,000 SHA-256-verified windows** (`length=4096`, `stride=2048`, `per_window_std`, `fs=48 kHz`).
- **File-Level Splits**: `train` (Cond 1 @ 20/25/30/35 Hz, `20` files / `6,000` win; `12` $G_1$ files, `8` $G_2$ files), `calib` (Cond 2 @ 20 Hz, `5` files / `1,500` win), `test` (Cond 2 @ 25 Hz, `5` files / `1,500` win), `test_ood` (Cond 2 @ 30/35 Hz, `10` files / `3,000` win, **exploratory**).
- **Strict 4-Speed OOF Isolation**:
  - Fold $k \in \{0,1,2,3\}$ initializes `CAResNet` from frozen `015/b/outputs_40/pipeline/oof/fold_{k}/stage_a_best.pt` (which has never seen fold $k$'s held-out speed).
  - Because $G_2$ has only **8 independent source files**, overlapping windows from the same file are **never** treated as independent samples; all Group 2 head comparisons report **file-level Macro-F1 / accuracy + file bootstrap 95% CIs**, and hyperparameters ($\text{head type}, \text{LR}, \lambda_{\text{mtl}}$) are selected strictly on **4-speed source OOF** (never `calib`, `test`, or `test_ood`).

---

## 2. Progressive Experimental Sequence (`027-A` through `027-E`)

| ID | Focus | Exact Models & Comparisons | Control Group | Primary Evaluation Metrics | Acceptance / Kill Criteria |
|---|---|---|---|---|---|
| **027-A** | **Waveform Representation & `W_head_2` Pooling (Frozen Backbone)** | On frozen `[B,192,64]` (`015/feature_cache` & `oof/held_stream`), train `W_head_2` on ground-truth $G_2$ labels (`2,400` win). Compare 4 pooling heads: `GAP`, `GAP+GMP`, `AttnPool`, `RegFlatten`. | Inference-restricted `015` 5-class `W`: $P_W(0)/(P_W(0)+P_W(3))$ | $G_2$ `source_oof` Macro-F1, NLL, `healthy` & `root_crack` recall, file-level acc (and `calib` check only for $T$, never head selection) | Winning `W_head_2` must match or beat restricted `W` on `source_oof` $G_2$ NLL/Macro-F1 without collapsing `healthy` or `root_crack`; if `GAP` degrades vs `Flatten`/`AttnPool`, select the best localized pooling |
| **027-B** | **Partial Fine-Tuning of `CAResNet` (`stage3` + `W_head_2`)** | Starting from winning `W_head_2` head in `027-A`, unfreeze **(B1)** last `ResECABlock` of `stage3` vs **(B2)** full `stage3` (`lr=1e-5` + head `1e-4`, 20 epochs) on $G_2$ windows only. | `027-A` (frozen backbone) & restricted 5-class `W` | $G_2$ `source_oof`, `test`, `test_ood` accuracy, `healthy` recall, `root_crack` recall, NLL, source-to-target gap | Must improve `source_oof` $G_2$ NLL/F1 over `027-A` and preserve `test/OOD` `healthy >= 90%` & `root_crack >= 95%`; if overfitting drops `OOD` $G_2$ acc below `027-A`, discard fine-tuning |
| **027-C** | **Multi-Task Learning (`fc_5 + W_head_2` across 20 Files)** | Train `fc_5` (all 20 files) + `W_head_2` ($G_2$-masked CE, $\lambda_{\text{mtl}} \in \{0.5, 1.0, 2.0\}$ selected on source OOF) jointly with `stage3` unfrozen. | `027-A`, `027-B`, & restricted 5-class `W` | $G_2$ `source_oof` & `test/OOD` Macro-F1, NLL, auxiliary 5-class `W` accuracy (checking regularization vs gradient conflict) | Wins if `027-C` beats both `027-A` and `027-B` on $G_2$ `source_oof` NLL and avoids 8-file memorization |
| **027-D** | **Physics Coarse (`P_coarse`) & Specialized 3-Class (`P_tooth3`)** | **D0**: Restricted 5-class `P`. **D1**: Dedicated `P_coarse` (`3:2` vs `1:1` prior on source OOF) + dedicated `P_tooth3` (`{1,2,4}`). **D2**: 2-stage physics (`missing_tooth` vs `{broken,wear}` + `WB`). | `027-D0` & `024/E2b` (`P` + `WB`) | Coarse acc/AUROC/NLL (`G1` vs `G2`), `G1` Macro-F1, `wear` recall & precision, `broken_harm` | `P_coarse` must achieve $\ge 97\%$ `test`/`OOD` coarse acc; `D1` or `D2` must beat `D0` on `wear` recall (`> 56.67%` OOD) with `broken_harm <= 19` |
| **027-E** | **Complete Specialized Hierarchical Architecture** | Combine winning `W_head_2` (`A/B/C`) + winning `P_coarse` & `P_tooth3`/`D2` (`D`). Compare **E-Soft** vs **E-Hard** routing, post-fusion `calib` $T_{\text{post}}$, coarse-error propagation table, and `decision_024` Agent metrics. | Frozen `024/E2`, frozen `024/E2b`, and `027-E-Hard` | Full canonical metric suite (below) + conditional error rate given coarse misclassification | Beats `024/E2` on `test`/`OOD` window acc & NLL; matches or beats `024/E2b` (`10/10` OOD record acc, `ECE <= 0.0959`, `<= 10%` selective risk @ `80%` cov, `100%` `wear` capture) |

---

## 3. Mandatory Full Evaluation Suite (`source_oof`, `calib`, `test`, `test_ood`)

- Window-level Accuracy & Macro-F1 (+ file-level bootstrap 95% CI), class-wise Precision/Recall, `broken_harm`, $5\times 5$ confusion matrices, Record-level Accuracy (Scheme B & vote).
- ECE (10 bins), NLL, Brier score, $T_{\text{post}}$, error-detection AUROC/AUPRC (`1 - max_p`, total entropy, coarse group entropy $H(g_1, g_2)$).
- Record & window Risk-Coverage curves, AURC, selective risk at `50% / 60% / 70% / 80% / 100%` (`None` if 0 accepted), operational cost (`COST`, $C_{\text{review}}=1.5$), and human review rate.
