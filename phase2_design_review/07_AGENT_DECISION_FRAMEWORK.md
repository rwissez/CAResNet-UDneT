# 07. Mathematical Decision Interface for the Diagnostic Agent

*(Design specification only — Agent implementation waits until Classification and Uncertainty foundations pass Phase 2/Stage 1 validation.)*

---

## 1. Exact Model-to-Agent Output Contract

For every window $x_n$ inside recording $r$ ($n = 1, \dots, N_r$), the Candidate 1 diagnostic model outputs a structured dictionary (`{}` per window + recording aggregation):

- `P_5_mean` $\bar{p}_n \in \Delta^4$: calibrated 5-class posterior (`[healthy, broken, missing_tooth, root_crack, wear]`).
- `P_5_draws` $\{p_n^{(m)}\}_{m=1}^M \in \mathbb{R}^{M \times 5}$: joint MC draws (`Hybrid P + Head-MC W2`) conserving intra-recording correlation.
- `pred_class` $\hat{y}_n = \arg\max_c \bar{p}_{n,c}$.
- `u_vector`:
  - `H_pred` $H(\bar{p}_n)$ (predictive entropy, nats),
  - `U_epi` $U_{\text{epi}}^{\text{MI}}(x_n)$ (epistemic MI, nats),
  - `SNR_z` $\min_{e \in \text{active}} |\mu_{z,e}| / \sqrt{\sigma_{z,e}^2 + \epsilon}$ (margin-to-std ratio),
  - `d_phys`, `d_wave`, and `s_shift` (conformal `source_oof` CDF tail exceedance $\in [0, 1]$),
  - `D_JS` (cross-branch disagreement $\operatorname{JSD}(\bar{p}_n \| p_{W5,n})$ and $|\tilde{g}_1 - p_{W5}(G_1)|$).
- `group_probs`: `g1 = P(G1|x)`, `q_tooth = [q_b, q_m, q_w]`, `q_w2 = [q_h, q_c]`.

---

## 2. Same-Draw Recording Aggregation & Cost Matrix

Using the canonical asymmetric cost matrix from [`decision_024.py`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/024/decision_024.py) L22–32 (`classes 0..4`):
$$
C_{\text{err}}[y_{\text{true}}, \hat{y}] =
\begin{pmatrix}
0 & 2 & 2 & 2 & 2 \\
10 & 0 & 3 & 3 & 5 \\
8 & 3 & 0 & 3 & 4 \\
8 & 3 & 3 & 0 & 4 \\
12 & 5 & 6 & 5 & 0
\end{pmatrix}, \qquad C_{\text{review}} = 1.5, \qquad C_{\text{reassess}} = 0.25,
$$
where `C_err[1, 0] = 10`, `C_err[4, 0] = 12` reflect severe safety penalties for missing a fault as `Healthy`, `C_err[4, 1] = 5` reflects `Wear <-> Broken` confusion, `C_review = 1.5` is human expert inspection cost, and `C_reassess = 0.25` is extra multi-window/16-rev reassessment compute cost `[Directly supported by existing experimental evidence]`, `[Plausible but not yet experimentally validated]`.

Given recording $r$ with entropy-gated window weights $w_n = \frac{\max(1 - H(\bar{p}_n)/\log 5,\; 10^{-6})}{\sum_j \max(1 - H(\bar{p}_j)/\log 5,\; 10^{-6})}$ (`agent_decision_025.py` L37–42):
- **Same-Draw Recording Posterior:** $P_r^{(m)} = \sum_{n=1}^{N_r} w_n p_n^{(m)} \in \Delta^4$, with mean $\bar{P}_r = \frac{1}{M}\sum_{m=1}^M P_r^{(m)}$ and prediction $\hat{Y}_r = \arg\min_{a \in \{0..4\}} \sum_{y=0}^4 \bar{P}_{r,y} C_{\text{err}}[y, a]$ (cost-optimal Bayes action; note default classification uses $\arg\max \bar{P}_r$) `[Supported by mathematical derivation]`.
- **Bayes Expected Acceptance Risk:**
  $$
  R_{\text{acc}}(r) = \sum_{y=0}^4 \bar{P}_{r,y}\, C_{\text{err}}[y, \hat{Y}_r].
  $$
- **Epistemic-Conservative Upper Risk Bound ($90\%$ quantile over parameter uncertainty draws):**
  $$
  R_{\text{acc}}^{(0.90)}(r) = \operatorname{Quantile}_{0.90}\!\left\{\, \sum_{y=0}^4 P_{r,y}^{(m)}\, C_{\text{err}}[y, \hat{Y}_r] \;\Big|\; m = 1, \dots, M \,\right\}.
  $$
  Why `R_acc^(0.90)` instead of `"Accept if confidence > 90%"`? Confidence `0.91` on `Broken` (`C_err[1,0]=10`) has vastly higher expected failure harm than confidence `0.91` on `Healthy` (`C_err[0,1]=2`), and using the $90\%$ quantile directly converts parameter epistemic covariance (`Hybrid P` + `Head MC W2`) into conservative risk pricing `[Supported by mathematical derivation]`.

---

## 3. Formal Three-Action Cost-Sensitive Decision Policy (`ACCEPT`, `REASSESS`, `HUMAN_REVIEW`)

Evaluating strictly in priority order for recording $r$:

1. **`HUMAN_REVIEW` (Safety Escalation under Extreme Shift or Unresolvable High Risk):** Trigger if **any** holds:
   - Severe unmodeled feature/manifold shift: $s_{\text{shift},r} = q_{90}(\max(\hat{F}_{\text{src}}^{\text{phys}}(d_{\text{phys}}), \hat{F}_{\text{src}}^{\text{wave}}(d_{\text{wave}}))) > \tau_{\text{shift}}$ (e.g., cross-rig `MCC5-THU`), OR
   - High recording predictive/epistemic risk even after epistemic bound: $R_{\text{acc}}^{(0.90)}(r) > C_{\text{review}} = 1.5$ and neither branch dominates cleanly (`top2` not inside reversible `{Broken, Wear}` or `SNR_z_r < tau_snr`).
   *(Cost incurred: $C_{\text{review}} = 1.5$; zero automated classification harm assumed only when labeled as escalated, and true automated errors verified separately.)*

2. **`REASSESS` (Targeted Multi-Window / Reassessment Compute Action, cost `C_reassess = 0.25`):** Trigger if not `HUMAN_REVIEW` and **any** holds:
   - **Cross-Branch Conflict:** Coarse disagreement $D_{\text{JS}, r} > \tau_{\text{JS}}$ or $|\bar{g}_{1,r} - \bar{p}_{W5,r}(G_1)| > \tau_{\Delta G1}$ → invoke **longer-horizon waveform/16-rev coarse physical audit** (`reassess_16rev.py`-style multi-revolution check), OR
   - **Boundary Ambiguity within $G_1$ (`Wear <-> Broken`) or high `z_std` variance:** `top2 == {Broken, Wear}` with marginal $R_{\text{acc}}(r) \in (C_{\text{reassess}}, C_{\text{review}}]$ or low `SNR_z,wb` → invoke **ICC-discounted multi-window pooling (`Candidate 3 TempPool-HierState`, $K=16$)** to collapse estimation variance $\sigma_z$ cleanly before re-evaluating Stage 1 rules!
   After `REASSESS`, recompute $(R_{\text{acc}}^{(0.90)'}(r), s_{\text{shift},r}')$: either **`ACCEPT` (with `C_reassess = 0.25`)** if risk drops below acceptance threshold, or escalate to **`HUMAN_REVIEW` (with `C_reassess + C_review = 1.75`)** `[Supported by mathematical derivation]`, `[Plausible but not yet experimentally validated]`.

3. **`ACCEPT` (Automatic Acceptance):** Only if neither `HUMAN_REVIEW` nor `REASSESS` fires AND $R_{\text{acc}}^{(0.90)}(r) \le \tau_{\text{cost}}$ (`\tau_cost <= C_review = 1.5`) `[Supported by mathematical derivation]`.

---

## 4. Calibration & Agent Evaluation Metrics

- **Threshold Fitting:** Fit $\tau_{\text{cost}}, \tau_{\text{JS}}, \tau_{\text{shift}}, \tau_{\text{snr}}$ strictly via **`source_oof` + `calib` nested cross-validation** (`zero test/ood peeking`), with hard empirical bound that `calib` Incorrect Automatic Acceptance Rate (`IAAR`) is $\le 5\%$ (`target 0%`) `[Requires additional experiments]`.
- **Mandatory Reporting Table (separating classification correctness from selective policy):**
  1. Unconditional All-Record Accuracy (`vote` / `prob`).
  2. Automatic Acceptance Coverage (`AAC` = `% ACCEPT`) and **Incorrect Automatic Acceptance Rate (`IAAR`)** (errors among `ACCEPT` records).
  3. **Reassessment Rate (`RR`)** and **Actual Net Reassessment Accuracy Gain** (must verify reassessment actually improves accuracy rather than trivially deferring).
  4. **Human Intervention Rate (`HIR` = `% HUMAN_REVIEW`)**.
  5. **Average Operational Cost** (`mean(C_err * 1_accept_err + C_reassess * 1_reassess + C_review * 1_review)`) vs. always-accept and always-review baselines, plus window/record **Risk-Coverage & AURC** `[Supported by mathematical derivation]`.
