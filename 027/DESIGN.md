# Branch 027 Design: Physics-Guided Hierarchical Classification with Specialized Heads

> **Status**: Revised design complete — awaiting user review and approval before implementation/execution.  
> **Frozen Reference Baselines**: `024/E2_factorized` and `024/E2b_factorized_wb` ([`024/outputs/run_300win/RESULTS.md`](../024/outputs/run_300win/RESULTS.md)) — strictly frozen and unmodified.  
> **Mathematical Details**: Complete derivations, NLL decomposition theorem, coarse-error propagation analysis, and gradient flow equations are in [`027/MATHEMATICAL_DERIVATION.md`](MATHEMATICAL_DERIVATION.md).

---

## 1. Review of Previous Branch 027 Design (Retained / Revised / Abandoned)

| Design Element | Previous `027` Status | Critical Audit Finding | Decision |
|---|---|---|---|
| **Core hierarchical decomposition (`P_coarse` + `P_tooth3` + `W_head_2`)** | Proposed | Correctly moves from inference-time restriction of 5-class heads (`024/E2b`) to task-specialized training objectives. | **Retain** |
| **Assumption that `GAP` (`192 -> 2`) is automatically superior to `Flatten` for `W_head_2`** | Assumed `GAP` should be favored solely for low parameter count (`386` vs `24.6K`) | **Flawed**: Phase 2 (`二期结果/00_README.md`) proved `CAResNet-GAP` (`m0_gap`) dropped `-6.2pp` test accuracy (`59.73%` vs `65.93%`) and `-6.3pp` OOD (`46.64%` vs `52.91%`) vs `Flatten` because plain mean-pooling dilutes short localized `root_crack` impulses across `64` time frames. | **Abandon** `GAP`-only bias; systematically compare **Regularized Flatten**, **Attentive Temporal Pooling**, **GAP+GMP**, and **GAP** on source OOF |
| **Partial Fine-Tuning (`027-B`: unfreeze entire `stage3`)** | Unfroze all of `stage3` (`121,638` params) on `8` Group 2 files | High overfitting risk on `8` correlated source recordings (`2,400` windows). | **Revise**: compare unfreezing **last `ResECABlock` of `stage3`** (`~65K` params) vs full `stage3` (`121.6K` params) on 4-speed OOF |
| **Physics 3-Class Specialization (`P_tooth3`)** | Assumed dedicated 3-class LR automatically beats 5-class `P` on `wear` | `wear -> broken` is caused by Condition 1 $\to$ 2 spectral-envelope shift, not purely 5-class negative anchors; `024/E2b` already showed continuous `WB` helps. | **Revise**: benchmark `027-D0` (restricted 5-class `P`), `027-D1` (dedicated `P_tooth3`), `027-D2` (2-stage physics `missing_tooth` vs `{broken, wear}`), and `024/E2b` `WB` |
| **Coarse Prior (`3:2` vs `1:1`) & Soft vs Hard Routing** | Mentioned qualitatively | Existing 5-class `P` already reaches `98.0%` OOF / `97.7%` test / `98.8%` OOD coarse accuracy, but `calib` drops to `94.0%` (`80` `G1->G2` FNs). Hard routing irreversibly destroys misrouted windows. | **Retain** soft primary + hard control, and **add** explicit coarse-error propagation audit & `3:2` vs `1:1` prior derivation |

---

## 2. Audit of Existing `CAResNet` & `P` Coarse Baseline

### 2.1 `CAResNet` (`length=4096`, `windgear/models/caresnet.py`) Layer Audit
Inspected `CAResNet(in_channels=1, num_classes=5, dropout=0.0, head="flatten", length=4096)` (`201,903` total params):
- **`stem` (`2,864` params)**: `Conv1d(1->32, k=5, s=2) -> ChannelNorm -> ReLU -> Conv1d(32->16, k=5, s=2) -> ChannelNorm -> ReLU`, output `[B, 16, 1024]`.
- **`stage1` (`6,662` params)**: 2× `ResECABlock(16)` with **channel concatenation** (`16 -> 32 -> 48`), output `[B, 48, 1024]`.
- **`stage2` (`9,294` params)**: 2× strided `ConvBlock(48->8->16, s=2)` + 2× `ResECABlock(16)` concat (`16 -> 32 -> 48`), output `[B, 48, 256]`.
- **`stage3` (`121,638` params, `60.2%`)**: 2× strided `ConvBlock(48->32->64, s=2)` + 2× `ResECABlock(64)` concat (`64 -> 128 -> 192`), output feature map **$F \in \mathbb{R}^{B \times 192 \times 64}$**.
- **`fc` (`61,445` params, `30.4%`)**: `F.flatten(1)` $\to$ `[B, 12288]` $\to$ `Linear(12288, 5)`.

**Implication for `W_head_2`**: Each of the `64` temporal slices in $F \in \mathbb{R}^{B \times 192 \times 64}$ spans `64` raw samples (`1.33 ms` @ `48 kHz`), while one tooth-mesh / root-crack impulse spans a small fraction of the `85.3 ms` window. `GAP` averages `64` frames uniformly, diluting sparse transient root-crack spikes against stationary mesh background. Therefore, `W_head_2` must evaluate temporal-preserving heads alongside `GAP`:
1. **Regularized Flatten**: `LayerNorm(12288) -> Dropout(0.5) -> Linear(12288, 2)` (`49,154` params) — preserves full time-channel localization (if regularized against 8-file overfitting).
2. **Attentive Temporal Pooling (`AttnPool`)**: `h_t` `[B, 192, 64]` $\to$ attention score $a_t = \text{softmax}_t(v^\top \tanh(W_a h_t))$ (`192->32->1`) $\to$ weighted sum $\sum_t a_t h_t$ `[B, 192]` $\to$ `Linear(192, 2)` (`6,594` params) — **shift-invariant** localization of transient root-crack impulses with `~4×` fewer params than Flatten.
3. **Concatenated `GAP + GMP`**: `[mean_t(h_t); max_t(h_t)]` `[B, 384]` $\to$ `LayerNorm(384) -> Dropout(0.3) -> Linear(384, 2)` (`1,538` params) — captures both stationary background (`GAP`) and peak impulse (`GMP`).
4. **Plain `GAP` Control**: `mean_t(h_t)` `[B, 192]` $\to$ `LayerNorm(192) -> Dropout(0.3) -> Linear(192, 2)` (`770` params).

### 2.2 Existing 5-Class `P` Coarse Separation (`G1={1,2,4}` vs `G2={0,3}`)
Auditing `024/outputs/run_300win/window_transitions.csv` shows the existing 5-class `P` already separates $G_1$ vs $G_2$ at:
- `source_oof`: `98.00%` (`G1->G2 FN=104`, `G2->G1 FP=16` / `6,000`)
- `calib` (`20 Hz`): `94.00%` (`FN=80`, `FP=10` / `1,500`)
- `test` (`25 Hz`): `97.67%` (`FN=18`, `FP=17` / `1,500`)
- `test_ood` (`30/35 Hz`): `98.83%` (`FN=20`, `FP=15` / `3,000`)

Notice that `calib` (`20 Hz`) has `80` `G1->G2` misses (mostly `wear` misclassified as `healthy`/`root_crack` under low-speed Condition 2). Thus `027-D` must explicitly test whether a dedicated `P_coarse` reduces `calib`/`test` `G1->G2` false negatives compared to summing the 5-class `P` probabilities (`027-D0`).

---

## 3. Proposed Hierarchical Architecture Overview

Partition $\mathcal{Y} = G_1 \sqcup G_2$, where $G_1 = \{1:\text{broken},\; 2:\text{missing\_tooth},\; 4:\text{wear}\}$ and $G_2 = \{0:\text{healthy},\; 3:\text{root\_crack}\}$:
1. **Coarse Physics Classifier (`P_coarse`)**: `[N, 60] -> [g2, g1]`, outputting $g_1 = P_{\text{coarse}}(G_1 \mid x_p)$, $g_2 = 1 - g_1$.
2. **Specialized Physics Classifier (`P_tooth3`)**: Trained exclusively on $G_1$ (`12` source files / `3,600` win), outputting $q_{\text{tooth}}(c \mid x_p)$ for $c \in \{1, 2, 4\}$ (compared against `027-D0` restricted 5-class `P` and `027-D2` 2-stage `missing_tooth` vs `{broken, wear}`).
3. **Specialized Waveform Binary Head (`W_head_2`)**: Attached to `CAResNet` feature map `[B, 192, 64]`, trained using **ground-truth $G_2$ labels** (`healthy` vs `root_crack`, never predicted physics groups!) under three strategies:
   - **Strategy A (`027-A`)**: Frozen `CAResNet` backbone (`015/oof/fold_*/stage_a_best.pt` & `stage_a.pt`), train `W_head_2` only (selecting best pooling from `{Flatten, AttnPool, GAP+GMP, GAP}` strictly on 4-speed source OOF).
   - **Strategy B (`027-B`)**: Partially unfreeze last `ResECABlock` of `stage3` (and compare vs full `stage3`) + `W_head_2` on `G_2` windows (`lr=1e-5` backbone / `1e-4` head).
   - **Strategy C (`027-C`)**: Multi-task learning across all `20` source files (`6,000` win), retaining 5-class `fc_5` alongside `W_head_2` with masked binary loss $\mathcal{L}_{\text{CE},5} + \lambda \mathbb{I}[y \in G_2]\mathcal{L}_{\text{CE},2}$.
4. **Hierarchical Probability Fusion & Calibration**:
   - **Soft Hierarchical Fusion (Primary)**: $p_{\text{soft}}(c) = g_1 q_{\text{tooth}}(c)$ for $c \in G_1$, $g_2 q_{W2}(c)$ for $c \in G_2$.
   - **Hard Routing (Controlled Ablation)**: Switch deterministically at $g_1 \ge 0.5$.
   - **Post-Fusion Calibration**: Fit single scalar $T_{\text{post}}$ on `calib` (`n=1,500` win) *after* fusion, then evaluate record-level decision (`024/decision_024.py`).
