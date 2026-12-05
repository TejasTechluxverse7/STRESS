# Methodology: Counterfactual Disentanglement of Stress from Exertion Using Wrist-Wearable Physiological Signals

## 1. Research Problem and Formulated Targets

Wearable stress detectors frequently conflate **psychological stress** with **physical exertion** because both activate sympathetic cardiac acceleration (elevated HR, reduced vagal HRV) and electrodermal sweating (elevated tonic SCL and phasic SCRs). This system models four outputs independently and coherently from Empatica E4 wrist-wearable modalities (**BVP** @ 64 Hz, **ACC** @ 32 Hz, **EDA** @ 4 Hz, **TEMP** @ 4 Hz):

1. Marginal probability of psychological stress: $p_{\text{stress}} = P(S = 1 \mid x) \in [0, 1]$
2. Marginal probability of physical exertion: $p_{\text{exertion}} = P(E = 1 \mid x) \in [0, 1]$
3. Coherent joint probability of simultaneous stress and exertion: $p_{\text{joint}} = P(S = 1, E = 1 \mid x)$ constrained strictly within exact Fréchet–Hoeffding probability bounds:
   $$\max(0, p_{\text{stress}} + p_{\text{exertion}} - 1) \le p_{\text{joint}} \le \min(p_{\text{stress}}, p_{\text{exertion}})$$
4. Continuous physical exertion intensity: $\hat{I} \in [0, 1]$ calibrated to normalized Compendium physical activity intensity (METs).

## 2. Signal Conditioning, Quality Assessment, and Feature Extraction

- **Filtering (`src/stress_disentangle/preprocessing/filtering.py`)**:
  - **BVP (64 Hz)**: 4th-order zero-phase Butterworth bandpass (`0.5–8.0 Hz`).
  - **EDA (4 Hz)**: 4th-order zero-phase Butterworth low-pass (`1.0 Hz`), clipped to `[0, 150] µS`.
  - **TEMP (4 Hz)**: 2nd-order zero-phase Butterworth low-pass (`0.5 Hz`).
  - **ACC (32 Hz)**: Raw Empatica `1/64 g` counts scaled to physical `g` units, then separated via 4th-order `0.3 Hz` zero-phase low-pass / high-pass filters into gravity/posture $\mathbf{a}_{\text{grav}}(t)$, dynamic bodily acceleration $\mathbf{a}_{\text{dyn}}(t)$, and Euclidean Norm Minus One $\text{ENMO}(t) = \max(0, \|\mathbf{a}(t)\|_2 - g_{\text{ref}})$.
- **Windowing (`windowing.py`)**: 60-second windows with 5-second stride (`min_label_purity >= 0.85`, excluding protocol transition codes `0` and WESAD questionnaire codes `5–7`).
- **Signal Quality Index (`quality.py`)**: Composite quality $\text{SQI} \in [0, 1]$ combining BVP cardiac-band spectral SNR (`0.7–3.5 Hz` / `0.4–10.0 Hz`), EDA range/step-jump checks, TEMP physiological bounds, and ACC saturation checks. Windows below `min_sqi_score = 0.35` are excluded.
- **BVP/HRV (`bvp_hrv.py`)**: Sub-sample parabolic systolic peak refinement, physiological `[280, 1500] ms` + Malik 5-beat median `25%` artifact filter, adjacent-beat time-domain HRV (`SDNN`, `RMSSD`, `SDSD`, `pNN50`), and Lomb–Scargle periodogram frequency-domain HRV (`LF: 0.04–0.15 Hz`, `HF: 0.15–0.40 Hz`).
- **Convex EDA Decomposition (`eda_features.py`)**: Solves the cvxEDA convex objective
  $$\min_{t,\, u \ge 0} \frac{1}{2}\|y - t - H u\|_2^2 + \frac{\lambda_{\text{smooth}}}{2}\|D_2 t\|_2^2 + \lambda_1 \|u\|_1$$
  where $H$ is the Bateman bi-exponential convolution dictionary ($\tau_{\text{rise}} = 0.75\text{ s}, \tau_{\text{decay}} = 4.0\text{ s}$) and $D_2$ is the second-order difference matrix. Eliminating $t^*(u) = A^{-1}(y - H u)$ with $A = I + \lambda_{\text{smooth}} D_2^\top D_2$ yields an exact positive-semidefinite nonnegative LASSO problem solved deterministically via FISTA.
- **TEMP & ACC (`temp_acc_features.py`)**: Linear temperature slope (`°C/min`), half-window delta, derivative RMS; triaxial ENMO/RMS/SMA/jerk, orientation-invariant summed triaxial Welch PSD cadence (`0.8–3.5 Hz`), spectral entropy, and posture tilt angles.

## 3. Leakage-Free Normalization

In every Leave-One-Subject-Out (LOSO) fold (`LeakageSafeNormalizer`), physiological autonomic features (`bvp_hrv`, `eda`, `temp`) are centered using **only** each subject's resting baseline windows (`is_baseline_window == True`: WESAD Baseline `1`, PPG-DaLiA Sitting `1`). Biomechanical ACC features and SQI metrics remain in absolute physical units. Population mean and standard deviation are then fit **exclusively** on the training fold. Automated unit tests verify that mutating non-baseline or test windows never alters training statistics or baseline normalization.

## 4. Activity-Conditioned Residuals and Disentangled Counterfactual Model

1. **Activity-Conditioned Physiological Predictor (`activity_physiology.py`)**:
   Trained strictly on non-stress training windows (`train_mask & (y_stress != 1)`) using heteroscedastic Gaussian negative log-likelihood:
   $$\mathcal{L}_{\text{NLL}} = \frac{1}{2} \left( \frac{(y_{\text{phys}} - \hat{\mu}(a))^2}{\hat{\sigma}^2(a)} + \log \hat{\sigma}^2(a) \right), \quad \hat{\sigma}^2(a) \ge \sigma_{\min}^2$$
2. **Standardized Physiological Residuals (`residuals.py`)**:
   $$r = \frac{y_{\text{phys}} - \hat{\mu}(a)}{\sqrt{\hat{\sigma}^2(a) + \epsilon}}$$
   Physical exercise produces high $y_{\text{phys}}$ matched by $\hat{\mu}(a)$, yielding $r \approx 0$. Psychological stress produces elevated HR/EDA/SCR at low $a$, yielding large autonomic residuals.
3. **Dual-Latent Encoder & Disentanglement (`disentangled_model.py`, `losses.py`)**:
   - $z_{\text{activity}} = E_{\text{act}}(x_{\text{act}}, x_{\text{phys}})$ predicts exertion and intensity.
   - $z_{\text{affect}} = E_{\text{aff}}(r, x_{\text{phys}})$ predicts psychological stress.
   - **Scale-Invariant Normalized RBF-HSIC**: $\text{nHSIC}(z_{\text{activity}}, z_{\text{affect}}) = \frac{\langle \tilde{K}_a, \tilde{K}_s \rangle_F}{\|\tilde{K}_a\|_F \|\tilde{K}_s\|_F} \in [0, 1]$.
   - **Adversarial Gradient Reversal (GRL)**: Prevents cross-attribute leakage (`z_affect -> exertion`, `z_activity -> stress`) and prevents dataset-identity shortcuts (`z_affect -> dataset_id` on non-stress windows).
4. **Counterfactual Latent Swapping (`counterfactual.py`)**:
   Within training batches only, swapped pairs $(z_{\text{activity}}^{(\pi)}, z_{\text{affect}})$ are decoded to counterfactual physiology $\hat{x}_{\text{phys}}^{\text{cf}}$, residualized against $x_{\text{act}}^{(\pi)}$, and re-encoded to enforce cycle consistency, attribute invariance, and synthetic mixed-condition joint calibration. Counterfactual samples are strictly excluded from real test splits.

## 5. Observational Lagged Conditional Dependencies and Counterfactual Swapping

Condition-specific trajectories (5s stride) are analyzed using panel **PCMCI** (two-stage $\text{PC}_1$ condition selection + Momentary Conditional Independence partial correlation across lags $\tau \in \{1,\dots,6\}$ with Benjamini–Hochberg FDR correction at $q < 0.05$) and **Linear-Gaussian Transfer Entropy** with circular-shift surrogate permutation testing. Because these series are observational (not physical interventions), PCMCI and Transfer Entropy outputs represent **lagged conditional temporal dependencies**, not identified causal effects. Mechanistic interventional claims are restricted strictly to latent-space counterfactual perturbations (`counterfactual.py`), flagged `is_real = False`.

## 6. Identifiability-Aware Stress Detectability & Selective Abstention

During vigorous physical exertion, sympathetic cardiac acceleration and sweating mask subtle psychological stress signatures, inflating activity-conditioned prediction variance $\hat{\sigma}^2(a)$ and predicted exertion intensity $\hat{I}(z_{\text{activity}})$. To quantify this observability bottleneck (`disentangled_model.py`):
- A detached head outputs stress correctness logit $\ell_{\text{det}}(x) = h_{\text{id}}(\text{sg}[z_{\text{activity}}, z_{\text{affect}}, \log \bar{\sigma}(a), \hat{I}, 4p_s(1-p_s)])$, trained strictly against whether the detached classifier is correct on stress-labeled training windows ($c_{\text{conf}} = \sigma(\ell_{\text{det}})$).
- Baseline non-exertion uncertainty $\sigma_{\text{base}}$ is anchored strictly on training-fold non-exertion windows (`y_exertion != 1`).
- Final detectability combines correctness confidence with an exertion-masking attenuation factor:
  $$d(x) = \text{clip}\!\left(c_{\text{conf}}(x) \cdot \exp\big(-\alpha_{\sigma}\max(0, \bar{\sigma}(a) - \sigma_{\text{base}}) - \alpha_I \hat{I}\big),\; 0,\; 1\right) \in [0, 1]$$
- Selective abstention declines to emit a stress alarm whenever $d(x) < \tau$, calibrated either on a training-fold WESAD quantile (`tau_q15_train`, 15th percentile) or fixed operating points ($\tau \in \{0.50, 0.60\}$).

## 7. Confound Audit & Multiple-Hypothesis Protocol (`shortcut_baselines.py`, `metrics.py`)

Under strict Leave-One-Subject-Out (LOSO) splits, target models are audited against non-physiological shortcut baselines fit on training folds only (`protocol_position`, `dataset_id`, `acc_only`, `subject_id`, and `all_confounds`). Paired subject-level Wilcoxon signed-rank tests across held-out subjects use Holm–Bonferroni family-wise error correction (`paired_wilcoxon_holm`).
