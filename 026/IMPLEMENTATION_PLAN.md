# Branch 026 Implementation Plan

> **Phase Gate**: Do **NOT** create `.py` files or launch training runs until the user reviews and approves `026/DESIGN.md`, `026/MATHEMATICAL_DERIVATION.md`, `026/ARCHITECTURE.md`, `026/EXPERIMENT_PLAN.md`, and this `026/IMPLEMENTATION_PLAN.md`.
> **Isolation Rules**: Modify/create files strictly inside `windgear_ud/026/`. Read frozen artifacts from `024/`, `012/`, `015/`, and `021/` in read-only mode.

---

## 1. Planned Module Layout Under `windgear_ud/026/`

| File Path | Role | Reused Frozen Dependencies |
|---|---|---|
| `026/alignment_026.py` | `SpectralEnergyExtractor`, `LoadInvariantWB`, `MeanAligner` (primary), `CoralAligner` (ablation), `aligned_mahalanobis` | `021/train.py` (`PCOLS`), `sklearn.covariance.LedoitWolf`, `sklearn.linear_model.LogisticRegression` |
| `026/calibration_026.py` | `HierarchicalWBCalibrator` (`026-B1` primary), `QuadraticRegBCTS` (`026-B2` control), `ShiftModTemp` (`026-C1` ablation) | `024/routing_factorized.py` (`factorized_posterior`, `fit_post_temperature`, `apply_temperature`), `scipy.optimize.minimize` |
| `026/reassess_16rev.py` | Stitches contiguous recording segments per file and calls `012/physical.py` with `REVOLUTIONS=16` (`0.0625X` order resolution) | `012/physical.py` (`physical_features`) |
| `026/decision_026.py` | `aggregate_record_026` (`Scheme A` vs `Scheme B`), `StrictPriorityAgent` (Priority 1–4 + 16-rev trigger), `proxy_error_metrics` | `024/decision_024.py` (`COST`, `C_REVIEW`, `operational_cost`, `post_hoc_risk_coverage_table`) |
| `026/run_026.py` | End-to-end deterministic runner: verifies `026-Base == 024/E2b`, runs Source 4-speed LOSO selection, fits `calib`-only params, evaluates `test` and exploratory `test_ood` | `024/outputs/features_300` & `024/outputs/run_300win` cached predictions/arrays + `compute_metrics` |
| `026/tests/test_026.py` | Mathematical invariant, convexity, partition preservation, asymptotic gain invariance, priority safety, and leak-free unit tests | `pytest` |

---

## 2. Exact Tensor Contracts & Data Flow Signatures

### 2.1 `026/alignment_026.py`
```python
def extract_spectral_energy_ratios(u_raw: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Input:  u_raw [B, 60] (non-negative 012/physical.py output ordered as 021/train.py PCOLS)
    Output: v_wb  [B, 30] (dimensionless squared-RMS band energy ratios, log broadband ratios,
                           cross-channel energy balance, normalized fault-harmonic energy fractions,
                           and crest/kurtosis shape stats)
    """

class MeanAligner:
    # Primary (eta = 0): translation isometry using mu_1 [60] (Train) & mu_2_hat [60] (Unlabeled Calib)
    def fit(self, u_src: np.ndarray, u_tgt_unlabeled: np.ndarray, alpha: float = 1.0) -> "MeanAligner": ...
    def transform(self, u_p: np.ndarray) -> np.ndarray: ...         # -> [B, 60]
    def shift_distance(self, u_p_tilde: np.ndarray) -> np.ndarray: ... # -> [B], Mahalanobis via Sigma_1^{-1}

class CoralAligner(MeanAligner):
    # Secondary Ablation (026-A3, eta in (0,1]): adds damped Ledoit-Wolf Sigma_1^{1/2} Sigma_2^{-1/2}
    def fit(self, u_src: np.ndarray, u_tgt_unlabeled: np.ndarray, alpha: float = 1.0, eta: float = 0.0) -> "CoralAligner": ...

class LoadInvariantWB:
    # Trained strictly on labeled Train {1: broken, 4: wear} only
    def fit(self, X_wb_train14: np.ndarray, y_bin14: np.ndarray, C: float = 0.1) -> "LoadInvariantWB": ...
    def predict_q_wear(self, X_wb: np.ndarray) -> np.ndarray: ...   # -> [B] in (0, 1)
```

### 2.2 `026/calibration_026.py`
```python
class HierarchicalWBCalibrator:
    """
    026-B1 (Primary): 3 parameters total on Calib:
      (tau_wb, b_wb) in [0.1, 4.0] x R fitted on Calib I_{14} via L-BFGS-B (strongly convex)
      T_post in [0.25, 10.0] fitted on all Calib via 024/fit_post_temperature
    """
    def fit(
        self,
        w_prob_cal: np.ndarray,   # [N_cal, 5]
        p_prob_cal: np.ndarray,   # [N_cal, 5]
        q_wear_cal: np.ndarray,   # [N_cal]
        y_cal: np.ndarray,        # [N_cal]
        lam_tau_wb: float = 0.1,
        lam_b_wb: float = 0.1,
        tau_ref: float = 1.0 / 2.1530,
        eps: float = 1e-12,
    ) -> "HierarchicalWBCalibrator": ...
    def predict_proba(self, w_prob: np.ndarray, p_prob: np.ndarray, q_wear: np.ndarray) -> np.ndarray: ... # -> [B, 5]

class QuadraticRegBCTS:
    """
    026-B2 (Control): Global 5-class Reg-BCTS with globally strictly convex quadratic penalty
      0.5 * lam_tau * (tau - tau_ref)^2 + 0.5 * lam_b * ||b||^2
    Domain: tau in [0.1, 4.0], sum(b) == 0 via scipy.optimize.minimize(..., method="SLSQP")
    """
    def fit(self, p_base_cal: np.ndarray, y_cal: np.ndarray, lam_tau: float, lam_b: float, tau_ref: float = 1.0 / 2.1530) -> "QuadraticRegBCTS": ...
    def predict_proba(self, p_base: np.ndarray) -> np.ndarray: ...  # -> [B, 5]

def apply_shift_mod_temperature(
    p_hier: np.ndarray,   # [B, 5]
    d_align: np.ndarray,  # [B]
    t_post: float,
    beta: float,
    d_0: float,
    eps: float = 1e-12,
) -> np.ndarray:          # -> [B, 5], softmax(log(p_hier + eps) / T_eff)
```

### 2.3 `026/reassess_16rev.py` & `026/decision_026.py`
```python
def extract_16rev_record_features(
    record_windows: np.ndarray,  # [N_r, 2, 4096] with stride 2048
    speed_hz: float,
    fs: int = 48000,
) -> np.ndarray:                 # -> [K, 60] raw 16-rev physics features (0.0625X order res)

def decide_record_priority(
    P_r: np.ndarray,             # [5] record posterior (Scheme A or B)
    d_r: float,                  # mean record aligned shift proxy
    tau_shift: float,            # calibrated from Calib/Source shift quantiles
    tau_conf: float,             # calibrated confidence threshold
    reassess_fn=None,            # callable returning P_r^(16) [5] when top-2 == {1, 4}
    reassess_margin: float = 0.15,
    wear_guard: bool = True,
) -> dict:
    # Enforces strict ordering: Priority 1 (d_r > tau_shift -> human_review)
    # -> Priority 2 (accept) -> Priority 3 (16-rev reassess) -> Priority 4 (human_review)
```

---

## 3. Mandatory Verification Suite (`026/tests/test_026.py`)

When implementation begins, `pytest windgear_ud/026/tests/test_026.py -q` must verify all of the following before running `run_026.py`:
1. **`test_exact_e2b_reduction`**: With `(alpha=0, eta=0, tau_wb=1, b_wb=0, beta=0, tau_post=1/2.1530)`, `026` matches `024/routing_factorized.py` (`factorized_posterior` + `apply_temperature`) within `1e-12`.
2. **`test_mean_alignment_isometry`**: Confirms pairwise Euclidean distances $\|\tilde{u}_a - \tilde{u}_b\|_2 = \|u_a - u_b\|_2$ hold to `1e-12` for arbitrary $\alpha \in [0, 1]$.
3. **`test_asymptotic_gain_invariance`**: Evaluates $v_{\text{wb}}(\kappa x)$ vs $v_{\text{wb}}(x)$ across $\kappa \in \{0.01, 0.1, 10, 100\}$, checking error follows $O(\epsilon_e / (\kappa^2 E_{\text{tot}}))$ while non-zero $\epsilon_e$ error matches exact algebraic bound.
4. **`test_bcts_convexity_and_zero_sum`**: Checks multi-start SLSQP initialization from different seeds converges to the exact same $(\tau^*, b^*)$ within `1e-6`, with $|\sum b_c^*| < 10^{-8}$ and $\tau^* \in [0.1, 4.0]$.
5. **`test_b1_partition_preservation`**: Verifies $|(p_{\text{hier}}(1) + p_{\text{hier}}(4)) - (p_{\text{E2b}}(1) + p_{\text{E2b}}(4))| < 10^{-12}$ and $|(p_{\text{hier}}(0) + p_{\text{hier}}(3)) - (p_{\text{E2b}}(0) + p_{\text{E2b}}(3))| < 10^{-12}$ for all inputs.
6. **`test_uniform_limit_and_cost_safety`**: Verifies $\text{argmax}$ convergence of `apply_shift_mod_temperature` toward $(0.2,\dots,0.2)$ as $d_{\text{align}} \to \infty$ when $\beta > 0$, exact uniform expected costs `[7.60, 2.60, 2.80, 2.60, 3.00]`, and Priority 1 `d_r > tau_shift` preemption of `accept` even if $E_{\text{accept}} = 0.0$.
7. **`test_no_test_ood_leakage`**: Static/unit check ensuring fit methods accept only `train` and `calib` arrays and never consume `test` or `test_ood` indices during model selection.
8. **`test_16rev_resolution_smoke`**: Confirms `extract_16rev_record_features` reconstructs contiguous samples cleanly from stride-`2048` `[300, 2, 4096]` windows and executes `012/physical.py` with `REVOLUTIONS=16` cleanly without NaN/Inf.
