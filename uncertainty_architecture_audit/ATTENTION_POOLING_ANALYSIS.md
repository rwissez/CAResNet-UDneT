# Attention Pooling and Uncertainty Estimation Analysis

Verified against source code in [027/waveform_heads.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/027/waveform_heads.py) and empirical results in [027/outputs/formal_20261210/A/pooling_comparison.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/027/outputs/formal_20261210/A/pooling_comparison.csv).

## 1. Deconstructing the Three Hypotheses Separately

Let the shared `CAResNet` feature map be $H \in \mathbb{R}^{B \times 192 \times 64}$ (each temporal slice $h_t \in \mathbb{R}^{192}$, $t=1,\dots,64$). In `AttnPoolHead`, scalar temporal attention weights $\alpha_t \in (0, 1)$ ($\sum_{t=1}^{64}\alpha_t = 1$) are produced via:
$$s_t = w_2^\top \tanh(W_1 h_t + b_1) + b_2, \qquad \alpha_t = \frac{\exp(s_t)}{\sum_{u=1}^{64}\exp(s_u)}, \qquad z_{\text{attn}} = \sum_{t=1}^{64} \alpha_t h_t \in \mathbb{R}^{192}$$

We evaluate the three hypotheses independently:

1. **Does Attention Pooling improve classification feature aggregation?**  
   *Mathematically conditional; empirically unnecessary here.* Weighted averaging $\sum_t \alpha_t h_t$ can isolate localized impulses (e.g., broken/cracked teeth) inside a 4096-sample window better than uniform `GAP` ($\frac{1}{64}\sum_t h_t$) alone, **provided** extreme peak amplitude is discarded. However, concatenating Global Average Pooling and Global Max Pooling (`GAP+GMP`, $[ \frac{1}{64}\sum_t h_t \,\|\, \max_t h_t ] \in \mathbb{R}^{384}$) already preserves both stationary background energy (`GAP`) and worst-case transient impulse peak (`GMP`) cleanly with **zero extra attention parameters**. Empirically on `027-A` `source_oof` (`pooling_comparison.csv`):
   - **`GAP+GMP`**: `1,538` trainable parameters, **`group2_macro_f1 = 1.0000`**, **`group2_nll = 0.000651`**
   - **`AttnPoolHead`**: `6,979` trainable parameters (`4.5x` larger), `group2_macro_f1 = 0.999583`, `group2_nll = 0.001281` (`1.97x` higher NLL)
   - `RegFlattenHead`: `24,578` trainable parameters (`LayerNorm(12288)+Dropout(0.5)+Linear(12288,2)` — not counting its `24,576` LayerNorm scale/bias + `24,578` Linear params = `49,154` total trainable params), `group2_macro_f1 = 0.999583`, `group2_nll = 0.000975`
   - `GAPHead`: `770` trainable parameters, `group2_macro_f1 = 0.999167`, `group2_nll = 0.001988`

2. **Do attention-derived representations improve predictive uncertainty estimation?**  
   *Only indirectly if they create cleaner class-conditional margins, and at higher overfitting risk.* Attention weights $\alpha_t$ are **not** uncertainty estimates: $\alpha_t$ sums to $1$ over temporal positions $t$, not over fault classes or parameter hypotheses. A uniform $\alpha_t \approx 1/64$ occurs cleanly on **stationary healthy** vibration, while sharp $\alpha_t \to 1$ can occur on a high-amplitude OOD disturbance or shifted harmonic noise! Using $H(\alpha) = -\sum_t \alpha_t \log \alpha_t$ as classification uncertainty would conflate stationary fault types (wear/healthy) with epistemic ignorance.

3. **Do attention weights provide useful diagnostic evidence?**  
   *Only as qualitative temporal saliency within a 4096-pt window, not calibrated physics evidence.* Because $t \in \{1,\dots,64\}$ indexes raw time (with stride `64` samples/step $\approx 1.33\text{ ms}$ at `48 kHz`), high $\alpha_t$ locates transient bursts in time, whereas WT-Planetary's fault signature (`Wear` vs `Broken` vs `Root Crack`) is primarily discriminated in **angle/order harmonics** (`fault_order = 3.125`, `carrier_order = 0.21875`). Without angle-phase alignment, temporal $\alpha_t$ is weaker diagnostic evidence than the 60-dim / `Dimless58` physical features already exported.

## 2. Architectural & Uncertainty Head Matrix

| Candidate Pooling / Head | Trainable Params (on `192` ch) | Inductive Bias on `4096` Window | Epistemic & Aleatoric Behavior | Recommendation |
|---|---:|---|---|---|
| **`GAP + GMP` (Current Phase 3/4 `G2`)** | `1,538` | Captures both mean vibration (`GAP`) and transient peak (`GMP`); shift-invariant across window phase. | Compatible with `LayerNorm -> Dropout(0.3) -> Linear` locked MC Dropout (`p=0.3`) and closed-form last-layer Laplace (`384x384`). | **RETAIN.** Best `source_oof` NLL (`0.000651`), zero attention overfitting, smallest footprint. |
| **Temporal Attention Pooling (`AttnPoolHead`)** | `6,979` | Learns `192->32->1` softmax weighting over $t=1..64$; sensitive to speed-dependent SNR changes in gating logits $s_t$. | Softmax saturation can amplify high-speed Condition-2 shifts; worse `source_oof` NLL (`0.001281`). | **Do not replace `GAP+GMP`.** |
| **Multi-Head Attention Pooling ($K$ heads)** | $> 4\times 6,979$ | Extracts $K$ distinct temporal prototypes $[K \times 192]$ across the window. | Increases parameter-to-cluster ratio across only 20 Cond-1 source files without improving `G2` ceiling (`1.0` F1 already achieved by `GAP+GMP`). | **Unnecessary** on current single-rig binary `G2` task. |
| **Attention + MC Dropout** | `>= 6,979` | Dropout can perturb either post-attention vector or pre-softmax keys, creating stochastic $\alpha_t^{(m)}$. | Stochastic $\alpha_t^{(m)}$ adds temporal-saliency noise rather than identifiable epistemic uncertainty; increases inference cost without fixing `G1` errors. | **Reject.** |
| **Attention + Heteroscedastic Scale Head** | `>= 7,363` | Outputs $(\mu(x), \sigma(x))$ for Monte Carlo Softmax likelihood. | Inherits strict non-identifiability proven in `025-B` (`rho_epi_alea = 0.9924`, degraded NLL and `test` AUROC). | **Reject.** |

## 3. Placement Conclusion

If Attention Pooling were ever revisited (only for a *new multi-class* waveform bottleneck such as un-gated 5-class `Wear` vs `Broken`, never on the already solved `G2` head), it belongs **after** the shared convolutional feature map $H \in \mathbb{R}^{B\times 192\times 64}$ (`192->d->1`) **in parallel with or augmenting `GAP+GMP`**, not replacing it, and its attention weights must **never** be presented or thresholded as uncertainty scores. Under our frozen Phase 4 architecture, **replacing `GAP+GMP` has negative scientific ROI and is not recommended.**
