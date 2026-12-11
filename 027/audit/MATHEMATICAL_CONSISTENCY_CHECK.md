# Branch 027 Mathematical and Architectural Consistency Check (`MATHEMATICAL_CONSISTENCY_CHECK.md`)

---

## 1. Physics-Guided Coarse & 3-Class Specialization (`027/physics_specialized.py`)

- **Class Partition Verified**: `TOOTH = np.array([1, 2, 4])` (`broken, missing_tooth, wear`), complementary Group 2 = `{0: healthy, 3: root_crack}`.
- **Dedicated vs Restricted Reuse**:
  - `fit_coarse(x, y, balanced=False)` trains `StandardScaler + LogisticRegression(C=0.1)` on `np.isin(y, [1, 2, 4]).astype(int)`.
  - `fit_tooth3(x, y)` filters strictly with `mask = np.isin(y, TOOTH)` and `class_weight="balanced"`.
  - `fit_two_stage(x, y)` fits binary `{2}` vs `{1,4}` inside $G_1$ and `{4}` vs `{1}` (`balanced=True`) inside `{1,4}`, returning exact conditional probabilities `[(1-pm)*(1-pw), pm, (1-pm)*pw]` summing identically to `1.0`.
- **Gap Found (`P1`)**: `027/EXPERIMENT_PLAN.md` specifies evaluating `027-D0` (restricted 5-class `P`) and comparing `P_coarse` natural (`3:2`) vs balanced (`1:1`) priors, neither of which is wired into `027/run_027.py`.

---

## 2. Specialized Waveform Binary Head `W_head_2` (`027/waveform_heads.py`)

- **Independence from 5-Class Head**: All four variants (`AttnPoolHead`, `GAPGMPHead`, `RegFlattenHead`, `GAPHead`) construct brand-new `nn.Linear(..., 2)` heads reading backbone feature map $F \in \mathbb{R}^{B \times 192 \times 64}$ directly—never slicing or renormalizing outputs `[0, 3]` from `backbone.fc` (`12288 -> 5`).
- **Actual Trainable Parameter Counts (`verify_027.py` GPU verified)**:
  - `gap`: `770` (`LN(192)=384` + `Linear(192,2)=386`)
  - `gap_gmp`: `1,538` (`LN(384)=768` + `Linear(384,2)=770`)
  - `attn`: `6,979` (`Conv1d(192,32,1)=6,176` + `Conv1d(32,1,1)=33` + `LN(192)=384` + `Linear(192,2)=386`) — note `027/DESIGN.md` L33 mentions `6,594` (omitting `LN` or biases, classified `P2`).
  - `flatten`: `49,154` (`LN(12288)=24,576` + `Linear(12288,2)=24,578`).
- **Label Remapping & Masking**: In `train_waveform.py` and `waveform_heads.py` (`group2_loss`), ground-truth mask `(labels == 0) | (labels == 3)` is used strictly with `(labels[mask] == 3).long()`—predicted physics groups are **never** used as training targets.

---

## 3. Loss Functions, Gradients & Fine-Tuning (`027/finetune_waveform.py`)

- **Multi-Task Objective (`027-C`)**:
  `multitask_loss(z5, z2, y, weight) = F.cross_entropy(z5, y) + weight * group2_loss(z2, y)`.
  - Verified on GPU batch `y_no_g2 = [1, 2, 4, 1]` containing **zero** Group-2 samples: `group2_loss` returns `logits2.sum() * 0`, total loss is finite, `head2` receives **exact `0.0` gradient**, while `fc_5` and `stage3` receive normal gradients.
- **Layer Freeze Verification**: `ChannelNorm` in `windgear/models/caresnet.py` uses `nn.LayerNorm(channels)` (`has_batchnorm_running_stats = False`), so there are zero BatchNorm running statistics to drift in `027-A/B/C`. Actual post-step parameter deltas on GPU confirmed exact isolation for `A`, `B_last`, `B_full`, and `C`.

---

## 4. Hierarchical Probability Fusion & Post-Fusion Calibration (`027/hierarchical_fusion.py`)

- **Equations Verified**:
  $$p_{\text{soft}}(c) = \begin{cases} g_1\, q_{\text{tooth}}(c), & c \in \{1,2,4\}, \\ (1 - g_1)\, q_{W2}(c), & c \in \{0,3\}. \end{cases}$$
  Simplex normalization ($\sum_{c=0}^4 p = 1$) and exact group-mass preservation ($\sum_{c \in G_1} p(c) = g_1$) hold before post-fusion temperature scaling.
- **Post-Fusion Temperature Caveat Verified (`P1`/`P2`)**: Applying scalar post-fusion temperature $p_{\text{cal}} = \text{softmax}(\log(p_{\text{soft}}+\epsilon)/T)$ mathematically alters coarse group mass whenever $T \neq 1$: e.g. for `g1 = [0.80, 0.30]`, `T = 2.0` shifts group mass to `[0.7167, 0.4141]`. Therefore documentation must explicitly state that group-mass conservation holds **prior to global 5-class temperature scaling** (identical to `024/E2b`).

---

## 5. Severity Classification Summary (`P0` / `P1` / `P2`)

| Severity | ID | Location | Finding & Action |
|---|---|---|---|
| **P0** | `P0-1` | Sandbox / `027/outputs/formal_20261210/train.stderr.log` | Formal GPU execution failed under sandbox with `CUDA unavailable`; resolved outside sandbox (`RTX 5060 Laptop GPU` verified). |
| **P0** | `P0-2` | `027/run_027.py` L266–268 | `evaluate(...)` hardcodes `wave = a.output / "A"`, completely ignoring `B_selection.json` and `C_selection.json` winners during `--stage all` / `--stage E`. **Fix before formal Stage D/E run.** |
| **P1** | `P1-1` | `027/run_027.py` `physical_run` & `evaluate` | Missing `027-D0` restricted 5-class control, `P_coarse` balanced vs natural comparison, `coarse_audit.csv`, and explicit `024/E2` & `024/E2b` baseline comparison rows in `comparison.csv` / `RESULTS.md`. **Fix before formal Stage D/E run.** |
| **P1** | `P1-2` | `027/audit/` vs reporting | Post-fusion $T_{\text{post}} \neq 1$ shifts $g_1/g_2$ mass slightly; pre-calibration mass conservation must be distinguished from calibrated 5-class output. |
| **P2** | `P2-1` | `027/train_waveform.py` L62 | Float32 `softmax(1)` causes `~1.1e-7` row sum drift warning in `sklearn.metrics.log_loss`. Normalize in float64 minimally. |
| **P2** | `P2-2` | `027/DESIGN.md` L33 | `AttnPool` reported `6,594` vs actual `6,979` params (`LayerNorm` + bias terms). Record only; no code change. |
