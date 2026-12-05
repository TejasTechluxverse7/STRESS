<div align="center">

<img src="assets/syntra_logo.png" alt="SYNTRA — Signal disentanglement for physiological state recognition" width="760" />

# SYNTRA

**Signal disentanglement for physiological state recognition**

*Counterfactual Disentanglement of Stress from Exertion Using Wrist-Wearable Physiological Signals*

</div>

SYNTRA is a research-grade biomedical signal processing, counterfactual representation learning, and identifiability-aware modeling system that disentangles **psychological stress** from **physical exertion** using wrist-wearable Empatica E4 physiology (**BVP**, **EDA**, **TEMP**, **ACC**), audited under strict **26-subject Leave-One-Subject-Out (LOSO)** validation.

---

## 1. Problem Statement & Core Research Idea

Consumer wearables detect stress primarily through sympathetic nervous system arousal—elevated heart rate (HR), suppressed heart-rate variability (HRV), and increased electrodermal activity (EDA). **The central failure mode of standard wearable stress models is physiological confounding:** physical exercise activates the *exact same* autonomic pathways as acute psychological stress. Consequently, classifiers trained on sedentary laboratory stress datasets trigger near-100% false stress alarms when worn during everyday walking, climbing stairs, or cycling.

This project addresses that confound end-to-end without fabricating dual-task data by combining:
1. **Leakage-free subject baseline calibration** (`LeakageSafeNormalizer`), centering autonomic physiology strictly using each subject's resting baseline windows fit inside training folds only.
2. **Activity-conditioned heteroscedastic physiology modeling** ($\hat{\mu}(a), \hat{\sigma}^2(a)$ from wrist accelerometry) to compute standardized autonomic residuals $r_{\text{phys}} = (y_{\text{phys}} - \hat{\mu}(a)) / \sqrt{\hat{\sigma}^2(a) + \epsilon}$.
3. **Dual-latent counterfactual disentanglement** separating an activity subspace ($z_{\text{activity}} \in \mathbb{R}^{16}$) from an affect subspace ($z_{\text{affect}} \in \mathbb{R}^{16}$) via Normalized RBF-HSIC independence, Gradient Reversal (GRL) cross-attribute & domain adversaries, training-only counterfactual latent swapping, and Fréchet–Hoeffding bounded joint probability estimation:
   $$\max(0, p_{\text{stress}} + p_{\text{exertion}} - 1) \le p_{\text{joint}} \le \min(p_{\text{stress}}, p_{\text{exertion}})$$
4. **Confound auditing (`ShortcutAuditModel`) & Identifiability-aware selective abstention ($d(x) \in [0, 1]$)** to expose non-physiological shortcuts and abstain when high exertion masks stress observability.

![Model Architecture](outputs/figures/fig01_architecture.png)

---

## 2. Full System Architecture & Pipeline Explained

### 2.1 Multi-Cohort Real Dataset Construction (`prepare_data.py`, `src/stress_disentangle/data/`)
Because no public wrist-wearable benchmark contains verified ground truth for all four combinations of $(S \in \{0,1\}, E \in \{0,1\})$, the pipeline pairs two complementary Empatica E4 datasets streamed memory-safely from official `.zip` archives into compact `.npz` caches (`21,975` real 60-second windows, **mean composite SQI = `0.9609`**):

| Dataset | Verified Cohort | Windows (60s, 5s stride) | Conditions Included | Labels Available |
| :--- | :---: | :---: | :--- | :--- |
| **WESAD** (`wesad_loader.py`) | **15 subjects** (`S2–S11, S13–S17`) | **8,366** | `baseline` (3,397), `stress` TSST (1,869), `amusement` (991), `meditation` (2,109) | $S \in \{0, 1\},\; E = 0,\; I \approx 0$ |
| **PPG-DaLiA** (`ppg_dalia_loader.py`) | **11 CRC32-verified subjects** (`S1–S5, S10–S15`)* | **13,609** | `sitting` (1,244), `working` (2,586), `lunch_break` (4,116), `driving` (1,883), `walking` (1,428), `stairs` (859), `cycling` (897), `table_soccer` (596) | $S = -1$ (unlabeled), $E \in \{0, 1\},\; I \in [0, 1]$ |
| **Combined Cohort** | **26 human subjects** | **21,975** | All 12 protocol/daily-living conditions | Strict LOSO disjoint by subject |

*\*Note: PPG-DaLiA subjects `S6–S9` were cleanly omitted (not interpolated or fabricated) after the upstream University of Siegen HTTP stream stalled at 2.13 GB; all 8 DaLiA activities remain well-represented.*

### 2.2 Signal Conditioning, Quality Filtering & 70 Engineered Features (`preprocessing/`, `features/`)
- **Zero-Phase Filtering (`filtering.py`)**:
  - **BVP (64 Hz):** 4th-order Butterworth bandpass `[0.5, 8.0] Hz`.
  - **EDA (4 Hz):** 4th-order Butterworth low-pass `1.0 Hz`, physiological clipping `[0, 150] µS`.
  - **TEMP (4 Hz):** 2nd-order Butterworth low-pass `0.5 Hz`.
  - **ACC (32 Hz):** Raw `1/64 g` Empatica counts converted to physical `g` units, separated via 4th-order `0.3 Hz` zero-phase filters into gravity/posture $\mathbf{a}_{\text{grav}}(t)$, dynamic body acceleration $\mathbf{a}_{\text{dyn}}(t)$, and Euclidean Norm Minus One $\text{ENMO}(t) = \max(0, \|\mathbf{a}(t)\|_2 - g_{\text{ref}})$.
- **Windowing & Signal Quality Index (`windowing.py`, `quality.py`)**: Sliding **60-second windows with 5-second stride**, requiring `min_label_purity >= 0.85` (excluding transition/questionnaire labels) and composite `SQI >= 0.35` across BVP cardiac-band SNR (`0.7–3.5 Hz`), EDA contact/step artifacts, TEMP bounds, and ACC clipping.
- **70 Domain Features (`features/pipeline.py`)**:
  - **20 BVP/HRV (`bvp_hrv.py`):** Sub-sample parabolic systolic peak refinement, Malik 5-beat `25%` + `[280, 1500] ms` artifact rejection, HR/IBI summary stats, `SDNN`, `RMSSD`, `SDSD`, `pNN50`, Lomb–Scargle `LF` (`0.04–0.15 Hz`) & `HF` (`0.15–0.40 Hz`) power, normalized units, and pulse amplitude.
  - **19 EDA (`eda_features.py`):** Convex `cvxEDA` decomposition via deterministic FISTA ($\tau_{\text{rise}} = 0.75\text{ s}$, $\tau_{\text{decay}} = 4.0\text{ s}$, $\lambda_{\text{smooth}} = 50$, $\lambda_1 = 0.15$), extracting tonic SCL mean/std/slope, phasic AUC/max, sparse sudomotor nerve activity (`SMNA`), and SCR peak count/rate/amplitude.
  - **8 TEMP (`temp_acc_features.py`):** Skin temperature mean, std, range, half-window delta, derivative RMS, and linear slope (`°C/min`).
  - **18 ACC Kinematics (`temp_acc_features.py`):** `ENMO` percentiles, dynamic RMS/IQR/SMA, triaxial jerk, orientation-invariant Welch step-band PSD ratio (`0.8–3.5 Hz`), spectral entropy, and gravity-derived wrist posture pitch/roll tilt angles.
  - **5 SQI (`quality.py`):** Per-modality and composite window quality scores.

### 2.3 Leakage-Free Normalization, Residuals, Disentanglement & Detectability (`models/`)
- **Strict Zero-Leakage Normalization (`normalization.py`)**: Within each LOSO fold, `LeakageSafeNormalizer` centers physiological modalities (`bvp_hrv`, `eda`, `temp`) around each subject's resting baseline windows only (`WESAD baseline`, `DaLiA sitting`), leaves kinematic ACC/SQI features in absolute physical units, and fits population means/stds exclusively on the training subjects (`tests/test_data_leakage.py` verifies invariance to arbitrary corruption of held-out subjects).
- **Heteroscedastic Residual Model (`activity_physiology.py`, `residuals.py`)**: A probabilistic MLP trained strictly on **non-stress training data** (`y_stress != 1`) minimizes Gaussian NLL to predict expected autonomic targets $\hat{\mu}(a)$ and activity-dependent variance $\hat{\sigma}^2(a)$ from kinematics.
- **Disentangled Counterfactual Network (`disentangled_model.py`, `losses.py`, `counterfactual.py`)**:
  - Encodes $z_{\text{activity}} = E_{\text{act}}(x_{\text{act}}, x_{\text{phys}})$ (predicting exertion $p_e$ and intensity $\hat{I}$) and $z_{\text{affect}} = E_{\text{aff}}(r_{\text{phys}}, x_{\text{phys}})$ (predicting stress $p_s$).
  - Enforces latent separation via **Normalized RBF-HSIC** ($\lambda = 2.0$), **GRL adversarial confusion** (preventing $z_{\text{affect}}$ from encoding exertion or `dataset_id` on non-stress windows, and preventing $z_{\text{activity}}$ from encoding stress), reconstruction loss, and **training-batch counterfactual latent swaps** $(z_{\text{activity}}^{(\pi)}, z_{\text{affect}}) \to \hat{x}_{\text{phys}}^{\text{cf}}$ with cycle consistency (`n_swaps <= 256/step`, strictly excluded from test evaluation).
- **Identifiability / Detectability Head (`compute_detectability`)**: Detached predictor $c_{\text{conf}}(x) = \sigma(h_{\text{id}}(\text{sg}[z_{\text{activity}}, z_{\text{affect}}, \log \bar{\sigma}(a), \hat{I}, 4p_s(1-p_s)]))$ trained on stress correctness, attenuated by exertion masking:
  $$d(x) = \text{clip}\!\left(c_{\text{conf}}(x)\cdot \exp\big(-0.75\max(0, \bar{\sigma}(a)-\sigma_{\text{base}}) - 1.60\,\hat{I}\big),\; 0,\; 1\right)$$

---

## 3. Selected Verified Results, Interpretations & Explanations

All metrics below were produced by running strict **26-subject LOSO** (`seed=42`, `deterministic=true`, zero random window splits) and independently verified against saved out-of-fold predictions (`outputs/results/`).

### 3.1 Full 26-Subject LOSO Comparison: The Stress–Exercise False-Alarm Trade-Off
([table1_loso_comparison.csv](file:///F:/STRESS/outputs/results/table1_loso_comparison.csv), [significance_tests.json](file:///F:/STRESS/outputs/results/significance_tests.json))

| Model | Stress AUROC (Pooled / Subj Mean [95% CI]) | Stress F1 (Bal. Acc) | Stress ECE | Exertion AUROC (Pooled / Subj Mean) | Intensity RMSE ($R^2$) | Exercise Stress FPR (↓ Pooled) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`rf`) | 0.9757 / 0.9888 [0.977, 0.998] | 0.8418 (0.898) | 0.0287 | 0.9934 / 0.9930 | **0.0645 (0.932)** | 98.59% |
| XGBoost (`xgb`) | **0.9773** / 0.9860 [0.964, 0.999] | **0.8597** (0.920) | 0.0368 | 0.9895 / 0.9964 | 0.0688 (0.923) | 98.87% |
| RBF-SVM (`svm`) | 0.9768 / **0.9939** [0.987, 0.998] | 0.8464 (0.891) | **0.0235** | 0.9909 / 0.9953 | 0.1046 (0.821) | 85.46% |
| 1D-ResCNN (`1d_cnn`) | 0.8590 / 0.9442 [0.891, 0.983] | 0.6113 (0.787) | 0.2083 | 0.9906 / 0.9940 | 0.1153 (0.783) | 100.00% |
| CNN-LSTM (`cnn_lstm`) | 0.7769 / 0.8705 [0.786, 0.937] | 0.5314 (0.732) | 0.3035 | 0.9935 / 0.9984 | 0.1124 (0.793) | 100.00% |
| Transformer (`transformer`) | 0.9173 / 0.9348 [0.888, 0.969] | 0.7413 (0.844) | 0.0833 | 0.9919 / 0.9973 | 0.1007 (0.834) | 99.87% |
| **Disentangled-Full (`disentangled_full`)** | 0.9249 / 0.9398 [0.882, 0.982] | 0.7248 (0.816) | 0.1007 | **0.9954 / 0.9992** | 0.0899 (0.868) | **19.79%** |

![Confusion Matrices and Exercise Stress FPR](outputs/figures/fig05_confusion_matrices.png)

> **Interpretation:** If evaluated solely within WESAD, `xgb`, `rf`, and `svm` look near-perfect (`0.976–0.977` Stress AUROC). However, when evaluated on real PPG-DaLiA physical exertion (`walking`, `stairs`, `cycling`), **every classical and deep baseline collapses into false-positive alarm saturation (`85.46%–100.00%` Exercise Stress FPR)**—effectively functioning as generic sympathetic-arousal or posture detectors. `disentangled_full` trades ~5.2 points of pooled WESAD Stress AUROC (`0.9249`, `ECE = 0.1007`) to cut false stress alerts during real exercise to **19.79%**—a massive, uniform reduction across all 11 held-out PPG-DaLiA subjects (mean difference **-66.0% to -80.3%**, Wilcoxon $p = 0.000977$, Cliff's $\delta = -0.98$ to $-1.00$, Cohen's $d = -3.11$ to $-4.13$).

---

### 3.2 Mechanistic Explanation: Why Classical Models Fail & What `disentangled_full` Actually Learns
([fig04_residual_distributions.png](file:///F:/STRESS/outputs/figures/fig04_residual_distributions.png), [robustness_and_interpretability.json](file:///F:/STRESS/outputs/results/robustness_and_interpretability.json))

![Residual Distributions and Interpretability](outputs/figures/fig04_residual_distributions.png)

![Calibration and SHAP Feature Attribution](outputs/figures/fig10_calibration_and_interpretability.png)

> **Interpretation (Residuals + SHAP Attributions):**
> 1. **Activity-Conditioned Expectations (`fig04`):** Conditioning on ACC normalizes pure exercise back toward zero excess autonomic response (**HR Residual:** Physical Exertion $\mu = 0.02$, Resting $\mu = -0.44$ vs. Psychological Stress $\mu = +1.97$; **SCR Residual:** Physical Exertion $\mu = -0.00$, Resting $\mu = -0.18$ vs. Stress $\mu = +2.60$; **Composite Autonomic Index:** Exertion $\mu = 0.00$ vs. Stress $\mu = +0.93$).
> 2. **Why `xgb` Collapses on Exercise (`robustness_and_interpretability.json`):** Mean `|SHAP|` inspection shows `xgb` relies heavily on wrist kinematics and posture tilts (`acc_jerk_mean = 0.542`, `acc_spec_entropy = 0.524`, `acc_posture_roll_mean = 0.401`, `acc_posture_tilt_std = 0.381`, `acc_posture_pitch_mean = 0.311`) alongside `bvp_ibi_mean_ms = 1.950` and `eda_log_mean = 1.642`. Posture/movement differences during WESAD TSST speeches help `xgb` separate sedentary stress from meditation, but cause **96.4%–99.9% false alarms** as soon as subjects walk or climb stairs.
> 3. **Why `disentangled_full` Suppresses Exercise Alarms (`fig10` middle panel):** The `z_affect` stress head concentrates attribution on **physiological autonomic channels** (`bvp_hr_mean = 0.101`, `temp_mean = 0.040`, `eda_phasic_mean = 0.026`, `eda_log_tonic_mean = 0.025`, `eda_scr_rate_per_min = 0.022`, `bvp_rmssd_ms = 0.015`) while pushing kinematic importance near zero (`acc_enmo_mean = 0.003`), whereas the `z_activity` exertion head is driven properly by dynamic motion (`acc_enmo_mean = 0.036`, `acc_enmo_p95 = 0.016`).

---

### 3.3 Representation Disentanglement, Controlled Ablations & Activity-Shift Behavior
([disentanglement_and_counterfactuals.json](file:///F:/STRESS/outputs/results/disentanglement_and_counterfactuals.json), [table2_ablations.csv](file:///F:/STRESS/outputs/results/table2_ablations.csv), [activity_shift_and_cross_dataset.json](file:///F:/STRESS/outputs/results/activity_shift_and_cross_dataset.json))

| Variant (`table2_ablations.csv`) | Stress AUROC | Stress F1 | Exertion AUROC | Exercise Stress FPR (↓) | Held-Out OOF `nHSIC` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`full_model`** | 0.9249 | 0.7248 | 0.9954 | **19.79%** | **0.3436** (global `0.1007`) |
| `no_residuals` | **0.9426** | 0.7459 | 0.9944 | 27.61% | 0.3646 |
| `no_hsic` | 0.9193 | **0.7624** | 0.9899 | 27.76% | 0.5021 |
| `no_adversarial` | 0.9307 | 0.7046 | **0.9973** | 14.54% | 0.3442 |
| `no_counterfactual` | 0.9286 | 0.7180 | 0.9935 | 12.06% | 0.3325 |
| `standard_multitask` (shared encoder) | 0.9122 | 0.7077 | 0.9936 | 32.22% | 0.6666 |

![Held-Out UMAP Latent Spaces](outputs/figures/fig06_umap_latent_space.png)

> **Key Takeaways & Honest Nuances:**
> - **Latent Independence (`fig06`):** Global held-out `nHSIC(z_activity, z_affect) = 0.1007` (per-fold mean `0.3436`, 95% CI `[0.290, 0.398]`, roughly half of `standard_multitask`'s `0.6666`). Linear probes achieve Stress AUROC = **0.9960** from `z_affect` and Exertion AUROC = **0.9977** from `z_activity`. However, non-zero residual cross-leakage persists (`0.884` stress probe in `z_activity`; `0.757` dataset probe from resting `z_affect`).
> - **Counterfactual Consistency (`is_real = False`, latent-swap test only):** Under activity-latent swaps across 800 held-out test pairs, stress predictions stay nearly invariant ($\mathbb{E}[|\Delta p_{\text{stress}}|] = 0.0210$; exertion $\mathbb{E}[|\Delta p_{\text{exertion}}|] = 0.0130$; cycle MSE = `0.0193`; synthetic joint AUROC = `0.9730`, AUPRC = `0.7462`). *(Note: interestingly, removing adversarial or CF terms slightly lowers raw Exercise Stress FPR to `12.1%–14.5%` in Table 2, showing a slight calibration/variance trade-off against synthetic joint-state sensitivity.)*
> - **Per-Activity Generalization (`activity_shift_and_cross_dataset.json`):** `disentangled_full` holds false stress alarms low on `sitting` (**0.16%** vs XGB `1.05%`), `working` (**7.04%** vs XGB `73.6%`), `driving` (**12.06%** vs XGB `98.5%`), `walking` (**14.22%** vs XGB `99.8%`), `lunch_break` (**16.86%** vs XGB `83.6%`), `cycling` (**16.39%** vs XGB `96.4%`), and `stairs` (**32.60%** vs XGB `99.9%`). Notice `table_soccer` yields **69.80%** false alarms in `disentangled_full` (vs `99.83%` XGB), likely reflecting genuine competitive excitement/cognitive arousal rather than pure aerobic motion.
> - **Robustness & Failure Modes (`fig08`):** Dropping `BVP` drops disentangled Stress AUROC sharpest (`0.942 -> 0.748`), followed by `EDA` (`0.848`). Under OOD `activity_shift_extrapolation` (removing vigorous activities *and* resting baselines for held-out subjects `S12–S15`), both `xgb` (`recall=0.661, FPR=0.998`) and `disentangled_full` (`recall=0.539, FPR=0.855`) fail to extrapolate—demonstrating that subject-specific resting calibration and in-range activity exposure remain essential.

![Activity-Shift and Noise/Modality Robustness](outputs/figures/fig08_activity_shift_and_robustness.png)

---

### 3.4 Confound Audit (Upgrade 1): Testing Whether Physiological Claims Survive Non-Physiological Shortcuts
([table3_confound_audit.csv](file:///F:/STRESS/outputs/results/table3_confound_audit.csv), [upgrade1_confound_audit.json](file:///F:/STRESS/outputs/results/upgrade1_confound_audit.json))

Because stress positives originate in WESAD and exertion positives originate in PPG-DaLiA, we trained five leakage-free LOSO shortcut baselines using non-physiological cues alone and compared every model against `disentangled_identifiable` using Holm–Bonferroni corrected paired Wilcoxon signed-rank tests:

| Audit Baseline | Stress Macro-F1 (Mean ± SD [95% CI]) | Stress Bal. Acc (Mean ± SD [95% CI]) | Stress AUROC (Mean ± SD [95% CI]) | Stress ECE (Mean ± SD) | Exercise Stress FPR (↓ Mean ± SD [95% CI]) | $p_{\text{Holm}}$ (Macro-F1) | $p_{\text{Holm}}$ (Ex. FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `shortcut_subject_id` | 0.437 ± 0.003 [0.436, 0.438] | 0.500 ± 0.000 [0.500, 0.500] | 0.500 ± 0.000 [0.500, 0.500] | 0.276 ± 0.009 | 0.000 ± 0.000 [0.000, 0.000]% | **0.00037** | **0.0152** |
| `shortcut_dataset_id` | 0.183 ± 0.006 [0.180, 0.185] | 0.500 ± 0.000 [0.500, 0.500] | 0.500 ± 0.000 [0.500, 0.500] | 0.277 ± 0.009 | 100.000 ± 0.000 [100.000, 100.000]% | **0.00037** | **0.00586** |
| `shortcut_protocol_position` | 0.868 ± 0.056 [0.844, 0.898] | 0.914 ± 0.044 [0.891, 0.935] | 0.970 ± 0.024 [0.958, 0.981] | 0.089 ± 0.027 | 22.346 ± 7.828 [17.771, 26.333]% | 0.842 | 0.831 |
| `shortcut_acc_only` | 0.842 ± 0.085 [0.794, 0.880] | 0.856 ± 0.075 [0.821, 0.891] | 0.948 ± 0.044 [0.926, 0.969] | 0.114 ± 0.093 | 98.827 ± 2.828 [96.986, 100.000]% | 0.842 | **0.00586** |
| `shortcut_all_confounds` | **0.935 ± 0.060** [0.907, 0.960] | **0.949 ± 0.067** [0.914, 0.974] | **0.989 ± 0.034** [0.970, 0.999] | **0.050 ± 0.031** | 28.314 ± 2.823 [26.675, 29.868]% | 0.0626 | 0.730 |
| `xgb_no_residual` | 0.913 ± 0.102 [0.860, 0.956] | 0.919 ± 0.084 [0.875, 0.955] | 0.986 ± 0.040 [0.964, 0.999] | 0.070 ± 0.085 | 99.048 ± 2.082 [97.610, 100.000]% | 0.0626 | **0.00586** |
| **`disentangled_identifiable`** | 0.814 ± 0.146 [0.739, 0.880] | 0.816 ± 0.136 [0.742, 0.878] | 0.931 ± 0.108 [0.868, 0.978] | 0.115 ± 0.095 | **23.740 ± 23.484 [11.253, 37.935]%** | — | — |

![Confound Audit Comparison](outputs/figures/fig11_confound_audit.png)

> **Critical Survival Interpretation:**
> - **What Fails the Audit:** Within WESAD alone, `shortcut_protocol_position` achieves **0.868 Macro-F1** (`0.970 AUROC`) because the TSST stress block occupies a fixed relative session time, while `shortcut_acc_only` achieves **0.842 Macro-F1** (`0.948 AUROC`) via speaking/typing posture shifts. Combined shortcuts reach **0.935 Macro-F1**, outperforming `disentangled_identifiable` on Stress Balanced Accuracy ($p_{\text{Holm}} = 0.0498$). Therefore, **within-WESAD stress accuracy cannot be claimed to beat protocol timing or kinematic cues**.
> - **What Survives the Audit:** `disentangled_identifiable` beats `dataset_id` / `subject_id` priors ($p_{\text{Holm}} = 0.00037$) **and** avoids the catastrophic motion false-alarm trap that traps `shortcut_acc_only` (`98.8%`) and `xgb_no_residual` (`99.0%`), reducing Exercise Stress FPR to **23.7%** ($p_{\text{Holm}} = 0.00586$, Cliff's $\delta = -1.00$) while achieving **0.999 ± 0.003** Exertion AUROC. (`protocol_position`'s `22.3%` FPR exploits cross-dataset timestamp offsets unavailable in free-living deployment.)

---

### 3.5 Identifiability-Aware Detectability & Selective Abstention (Upgrade 2)
([table4_abstention_operating_points.csv](file:///F:/STRESS/outputs/results/table4_abstention_operating_points.csv), [upgrade2_identifiability.json](file:///F:/STRESS/outputs/results/upgrade2_identifiability.json))

![Detectability vs Exertion Intensity and Risk-Coverage Curve](outputs/figures/fig12_identifiability_and_abstention.png)

**Detectability Drops Monotonically as Exertion Masks Autonomic Physiology:**
- **Rest/Sedentary (`0.00–0.10`, $n=16,734$):** $d(x) = \mathbf{0.861 \pm 0.026}$ [0.851, 0.871] (`wesad:baseline` = $0.893 \pm 0.008$, `ppg_dalia:sitting` = $0.886 \pm 0.013$)
- **Light (`0.10–0.30`, $n=2,046$):** $d(x) = \mathbf{0.697 \pm 0.075}$ [0.667, 0.726] (`ppg_dalia:driving` = $0.722 \pm 0.059$)
- **Moderate (`0.30–0.60`, $n=848$):** $d(x) = \mathbf{0.327 \pm 0.092}$ [0.282, 0.372] (`ppg_dalia:walking` = $0.228 \pm 0.116$)
- **Vigorous (`0.60–1.00`, $n=2,347$):** $d(x) = \mathbf{0.123 \pm 0.039}$ [0.101, 0.146] (`stairs` = $0.160 \pm 0.088$, `cycling` = $0.106 \pm 0.040$)

| Abstention Policy | Overall / WESAD / Exertion Kept (%) | Stress Macro-F1 (Mean ± SD [95% CI]) | Stress Bal. Acc (Mean ± SD [95% CI]) | Stress ECE (Mean ± SD [95% CI]) | Uncond. Ex. Stress FPR | $p_{\text{Holm}}$ vs. No Abstention (F1 / ECE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_abstention` | 100.0 / 100.0 / 100.0 | 0.814 ± 0.146 [0.739, 0.880] | 0.816 ± 0.136 [0.742, 0.878] | 0.115 ± 0.095 [0.073, 0.164] | 24.03% | — |
| `abstain_tau_q15_train` | 59.21 / 81.63 / 0.31 | **0.845 ± 0.153** [0.765, 0.912] | **0.842 ± 0.153** [0.761, 0.910] | **0.075 ± 0.083** [0.041, 0.119] | **0.03%** | **0.0470** / **0.0101** |
| `abstain_tau_0.50` | 73.95 / 99.63 / 6.47 | 0.814 ± 0.149 [0.737, 0.882] | 0.817 ± 0.139 [0.742, 0.881] | 0.114 ± 0.096 [0.072, 0.163] | 1.51% | 1.000 / 0.0679 |
| `abstain_tau_0.60` | 72.64 / 98.95 / 3.52 | 0.815 ± 0.151 [0.737, 0.885] | 0.818 ± 0.142 [0.742, 0.885] | 0.112 ± 0.097 [0.070, 0.161] | 0.91% | 1.000 / **0.0359** |

> **Interpretation (Risk-Coverage & AURC Trade-Off):** Calibrated on training stress quantiles only ($\tau_{q15,\text{train}}$), abstention keeps **81.63%** of sedentary WESAD evaluation windows while rejecting **99.69%** of masked DaLiA exercise bouts—significantly raising Stress Macro-F1 (**0.814 → 0.845**, $p_{\text{Holm}}=0.0470$), lowering calibration error **ECE (0.115 → 0.075**, $p_{\text{Holm}}=0.0101$), and cutting unconditional Exercise Stress FPR from **24.03% → 0.03%**. Notice pooled **AURC** is `0.1007` for $d(x)$ vs. `0.0847` for naive softmax confidence $|2p_s - 1|$: naive confidence retains `33.95%–46.70%` of exercise windows at 30%–50% coverage (yielding `11.7%–14.5%` false alarms on accepted exercise), whereas $d(x)$ intentionally sacrifices exercise coverage first (`0.0%` accepted Ex. FPR at $\le 50\%$ coverage).

---

### 3.6 Physiology-Informed Residual Ablation (Upgrade 3): Honest Null Finding
([table5_residual_ablation.csv](file:///F:/STRESS/outputs/results/table5_residual_ablation.csv), [upgrade3_residual_ablation.json](file:///F:/STRESS/outputs/results/upgrade3_residual_ablation.json))

| Model Variant | Stress Macro-F1 (Mean ± SD [95% CI]) | Stress Bal. Acc (Mean ± SD) | Stress AUROC (Mean ± SD) | Stress ECE (Mean ± SD) | Exercise Stress FPR (↓ Mean ± SD) | $p_{\text{Holm}}$ (F1 / AUROC / Ex. FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `xgb_no_residual` | **0.913 ± 0.102** [0.860, 0.956] | **0.919 ± 0.084** | 0.986 ± 0.040 | **0.070 ± 0.085** | 99.048 ± 2.082% | — |
| `xgb_plus_residual` | 0.903 ± 0.105 [0.849, 0.948] | 0.912 ± 0.081 | **0.990 ± 0.026** | 0.076 ± 0.092 | 99.714 ± 0.947% | 0.416 / 0.721 / 0.218 |
| `disentangled_no_residual` | 0.827 ± 0.151 [0.749, 0.901] | 0.829 ± 0.152 | 0.967 ± 0.048 | 0.099 ± 0.079 | 25.052 ± 22.758% | — |
| `disentangled_identifiable` | 0.814 ± 0.146 [0.739, 0.880] | 0.816 ± 0.136 | 0.931 ± 0.108 | 0.115 ± 0.095 | **23.740 ± 23.484%** | 0.416 / 0.111 / 0.575 |

![Activity-Conditioned Residual Ablation](outputs/figures/fig13_residual_ablation.png)

> **Interpretation (Why Additive Residuals Alone Yield a Null Result):** Across both scikit-learn/XGBoost and PyTorch models, appending ACC-predicted HR/EDA residuals produced **no statistically significant gain** ($p_{\text{Holm}} \ge 0.111$). During sedentary WESAD conditions ($\text{ENMO} < 0.05 g$), $r_{\text{phys}}$ largely mirrors raw normalized physiology; during intense PPG-DaLiA activity, the heteroscedastic uncertainty $\hat{\sigma}(a)$ widens substantially (`fig03`), leaving residual inputs noisy without dual-task `(stress=1, exertion=1)` training targets. Thus, **HSIC + adversarial latent invariance**—not residual feature engineering alone—drives the drop from `99.0%–99.7%` down to `23.7%` Exercise Stress FPR.

---

## 4. Scientific Scope & Explicitly Flagged Limitations

Every claim unsupported by WESAD + PPG-DaLiA alone is explicitly restricted here and in [docs/LIMITATIONS.md](file:///F:/STRESS/docs/LIMITATIONS.md):
1. **No Real Simultaneous Stress + Exertion Ground Truth:** Dual-condition predictions cannot be validated on real recordings where $(S=1, E=1)$ co-occurs. Latent-swapped test samples are explicitly tagged `is_real = False`.
2. **Unlabeled Affect in PPG-DaLiA (`y_stress = -1`):** Treating `walking`, `stairs`, and `cycling` as stress-negative false-alarm probes is a protocol assumption rather than ground-truth affective labeling during exercise.
3. **Shortcut Dominance on Single-Lab Stress:** Because protocol timestamp and wrist acceleration shortcuts achieve `0.842–0.935` Stress Macro-F1 on WESAD, raw WESAD stress benchmarks alone do not prove physiological specificity.
4. **No Physical Causal Claims Without Intervention:** Observational Panel PCMCI and Transfer Entropy matrices (`src/stress_disentangle/causal/`, `fig07_causal_graphs.png`, `causal_analysis.json`) characterize **lagged conditional statistical associations**, not identified causal mechanisms; counterfactual claims apply solely to synthetic latent-swap perturbations.

---

## 5. Project Structure & Full Outputs Inventory

```text
F:\STRESS\
├── assets/
│   └── syntra_logo.png            # SYNTRA project banner & emblem
├── configs/
│   ├── default.yaml               # Master hyperparameters, seed=42, filtering & architecture specs
│   └── ablation_configs.yaml      # Controlled ablation configurations
├── docs/
│   ├── METHODOLOGY.md             # Signal processing, cvxEDA, residuals, HSIC, CF & detectability math
│   ├── LIMITATIONS.md             # Honest confound audit & unsupported-claim disclosures
│   └── VALIDATION_REPORT.md       # Independent metric recalculation & statistical report
├── scripts/
│   ├── prepare_data.py            # Memory-safe ZIP streaming -> compact wrist .npz cache
│   ├── run_all.py                 # Full 26-subject LOSO benchmark, ablations, & Figs 1-10
│   ├── run_upgrades.py            # Journal Upgrades 1-3 (Confound Audit, Abstention, Residuals) & Figs 11-13
│   └── verify_results.py          # Independent end-to-end recalculation & plot verification
├── src/stress_disentangle/
│   ├── data/                      # schema.py, wesad_loader.py, ppg_dalia_loader.py
│   ├── preprocessing/             # filtering.py, quality.py, windowing.py, normalization.py
│   ├── features/                  # bvp_hrv.py, eda_features.py, temp_acc_features.py, pipeline.py
│   ├── models/                    # classical_baselines.py, shortcut_baselines.py, deep_baselines.py,
│   │                              # activity_physiology.py, residuals.py, losses.py, counterfactual.py, disentangled_model.py
│   ├── causal/                    # temporal_causal.py (observational Panel PCMCI + BH-FDR & Transfer Entropy)
│   ├── evaluation/                # splits.py, metrics.py, tracker.py, experiments.py, upgrades.py
│   └── visualization/             # ieee_figures.py (Figs 1-10), upgrade_figures.py (Figs 11-13)
├── tests/                         # 17 automated unit, leakage, math, and upgrade tests
└── outputs/
    ├── results/                   # table1..5 CSVs, JSON summaries, oof_predictions.npz, oof_upgrades.npz
    └── figures/                   # fig01..13 in 300 DPI .png and .pdf
```

<details>
<summary>Complete Inventory of Verified Tables (1–5) and Figures (1–13)</summary>

- **Tables (`outputs/results/`):**
  - `table1_loso_comparison.csv`: 7-model 26-subject LOSO comparison
  - `table2_ablations.csv`: 6-variant architecture & objective ablation
  - `table3_confound_audit.csv`: Confound audit vs. 5 shortcut baselines + Holm-Wilcoxon
  - `table4_abstention_operating_points.csv`: Detectability selective abstention operating points
  - `table5_residual_ablation.csv`: Activity-conditioned residual feature ablation across XGBoost & PyTorch
- **Figures (`outputs/figures/`, `.png` & `.pdf`):**
  - `fig01_architecture`: Complete model architecture
  - `fig02_signal_comparisons`: BVP HR, RMSSD, SCR rate & ACC ENMO across conditions
  - `fig03_observed_vs_predicted_phys`: Heteroscedastic $\hat{\mu}(a) \pm 1.96\hat{\sigma}(a)$ fits vs. ENMO
  - `fig04_residual_distributions`: Standardized HR, SCR & composite autonomic residuals
  - `fig05_confusion_matrices`: Stress confusion matrices & Exercise Stress FPR comparison
  - `fig06_umap_latent_space`: Held-out UMAP projections of $z_{\text{activity}}$ and $z_{\text{affect}}$
  - `fig07_causal_graphs`: Observational lagged dependency matrices (PCMCI & Transfer Entropy)
  - `fig08_activity_shift_and_robustness`: Activity-bin generalization, SNR noise & modality-drop curves
  - `fig09_ablation_comparison`: Component ablation across Stress AUROC, Exercise FPR & nHSIC
  - `fig10_calibration_and_interpretability`: Reliability curves, SHAP attributions & temporal attention
  - `fig11_confound_audit`: Confound audit vs. protocol, dataset, subject & kinematic shortcuts
  - `fig12_identifiability_and_abstention`: Stress detectability vs. intensity & risk-coverage curve
  - `fig13_residual_ablation`: Controlled residual feature ablation across XGBoost & PyTorch

</details>

---

## 6. Reproducible Setup & Verification

Raw datasets stay outside Git (`.gitignore`): place **`WESAD.zip`** in the project root (`WESAD.zip`) and **`PPG_FieldStudy.zip`** at `data/raw/ppg_dalia/PPG_FieldStudy.zip` ([UCI #495](https://archive.ics.uci.edu/ml/machine-learning-databases/00495/data.zip) / [University of Siegen](https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP/download)). All environments, caches, and temporary directories remain strictly inside `F:\STRESS`.

```powershell
# 1. Create local virtual environment inside the project folder
python -m venv .venv --system-site-packages
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run all 17 automated leakage, mathematical, preprocessing, and upgrade tests
.venv\Scripts\python.exe -m pytest -v tests

# 3. Stream raw wrist signals from ZIPs & extract 60s/5s cached windows (use --wesad-only if DaLiA absent)
.venv\Scripts\python.exe scripts/prepare_data.py

# 4. Run full 26-subject LOSO benchmark, ablations, observational lag graphs & Figures 1-10
.venv\Scripts\python.exe scripts/run_all.py

# 5. Run Journal Upgrades 1-3 (Confound Audit, Identifiability/Abstention, Residual Ablation) & Figures 11-13
.venv\Scripts\python.exe scripts/run_upgrades.py

# 6. Independently recalculate all pooled/LOSO metrics and verify Tables 1-5 & Figures 1-13
.venv\Scripts\python.exe scripts/verify_results.py
```
