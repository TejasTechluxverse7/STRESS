# Independent Project Validation Report

**Project:** Counterfactual Disentanglement of Stress from Exertion Using Wrist-Wearable Physiological Signals  
**Date:** 2026-12-05  
**Seed:** `42` (`deterministic: true`)  

## 1. Dataset Integrity & Scope Verification

- **WESAD (`WESAD.zip`)**: All **15 subjects** (`S2–S11, S13–S17`) streamed directly from `WESAD.zip` into compact wrist-only `.npz` caches (`data/interim/wesad/`), yielding **8,366** 60-second windows (5s stride, `min_label_purity >= 0.85`, `min_sqi_score >= 0.35`):
  - `baseline`: 3,397 windows (`stress=0, exertion=0`)
  - `stress` (TSST): 1,869 windows (`stress=1, exertion=0`)
  - `amusement`: 991 windows (`stress=0, exertion=0`)
  - `meditation`: 2,109 windows (`stress=0, exertion=0`)
- **PPG-DaLiA (`data/interim/ppg_dalia/`)**: **11 of 15 subjects** (`S1–S5, S10–S15`) extracted and byte-for-byte **CRC32-verified** from the University of Siegen `PPG_FieldStudy.zip` stream prior to an upstream HTTP proxy stall at `2,129,494,016` bytes (`S6–S9` omitted rather than interpolated or fabricated), yielding **13,609** 60-second windows across all 8 daily-living activities (`cycling`: 897, `driving`: 1,883, `lunch_break`: 4,116, `sitting`: 1,244, `stairs`: 859, `table_soccer`: 596, `walking`: 1,428, `working`: 2,586).
- **Combined Dataset**: **26 real human subjects**, **21,975 real 60-second windows**, composite mean SQI = **0.9609**.

## 2. Leakage, Contamination & Mathematical Verification

- **Automated Test Suite (`pytest -v tests`)**: **13 / 13 tests passed** covering:
  - LOSO subject & index disjointness (`assert_disjoint_subject_splits`)
  - Strict zero-leakage normalization (`LeakageSafeNormalizer` invariant to arbitrary mutation of test non-baseline/stress windows and never fitting population stats on held-out subjects)
  - Zero-phase Butterworth filtering & triaxial gravity separation
  - Sub-sample BVP HRV recovery & convex FISTA Bateman EDA decomposition
  - Scale-invariant Normalized RBF-HSIC, Gradient Reversal sign inversion, Fréchet–Hoeffding joint bounds, and counterfactual backward pass
  - Panel PCMCI + BH-FDR and Transfer Entropy causal graph recovery on synthetic VAR(2) ground truth
- **Independent Metric Recalculation (`scripts/verify_results.py`)**:
  - Verified `is_real == True` on **100%** of `21,975` OOF test predictions (`oof_predictions.npz`).
  - Independently recalculated pooled Stress AUROC, Stress F1, ECE, Exertion AUROC, and Exercise-Induced Stress FPR for all 7 models (`rf`, `xgb`, `svm`, `1d_cnn`, `cnn_lstm`, `transformer`, `disentangled_full`) matching `loso_summaries.json` within `< 1e-6`.
  - Verified existence of all 10 IEEE figures (both `.png` and `.pdf`) and row integrity of `table1_loso_comparison.csv`.

## 3. Summary of Verified 26-Subject Experimental Findings

| Model | Stress AUROC (Pooled / Subj Mean [95% CI]) | Stress F1 | Exertion AUROC (Pooled / Subj Mean) | Intensity RMSE ($R^2$) | Exercise Stress FPR (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rf` | 0.9757 / 0.9888 [0.977, 0.998] | 0.8418 | 0.9934 / 0.9930 | **0.0645 (0.932)** | 98.59% |
| `xgb` | **0.9773** / 0.9860 [0.964, 0.999] | **0.8597** | 0.9895 / 0.9964 | 0.0688 (0.923) | 98.87% |
| `svm` | 0.9768 / **0.9939** [0.987, 0.998] | 0.8464 | 0.9909 / 0.9953 | 0.1046 (0.821) | 85.46% |
| `1d_cnn` | 0.8590 / 0.9442 [0.891, 0.983] | 0.6113 | 0.9906 / 0.9940 | 0.1153 (0.783) | 100.00% |
| `cnn_lstm` | 0.7769 / 0.8705 [0.786, 0.937] | 0.5314 | 0.9935 / 0.9984 | 0.1124 (0.793) | 100.00% |
| `transformer` | 0.9173 / 0.9348 [0.888, 0.969] | 0.7413 | 0.9919 / 0.9973 | 0.1007 (0.834) | 99.87% |
| `disentangled_full` | 0.9249 / 0.9398 [0.882, 0.982] | 0.7248 | **0.9954 / 0.9992** | 0.0899 (0.868) | **19.79%** |

- **Statistical Significance on Exercise-Induced Stress FPR** (`disentangled_full` vs. every baseline across 11 PPG-DaLiA LOSO subjects):
  - vs. `xgb`: mean diff = **-79.36%**, Wilcoxon $p = 0.000977$, paired-$t$ $p = 1.62 \times 10^{-7}$, Cohen's $d = -3.85$, Cliff's $\delta = -1.00$.
  - vs. `rf`: mean diff = **-78.92%**, Wilcoxon $p = 0.000977$, Cohen's $d = -4.13$, Cliff's $\delta = -1.00$.
  - vs. `svm`: mean diff = **-66.01%**, Wilcoxon $p = 0.000977$, Cohen's $d = -3.11$, Cliff's $\delta = -0.98$.
  - vs. `1d_cnn` / `cnn_lstm` / `transformer`: mean diff = **-80.22% to -80.32%**, Wilcoxon $p = 0.000977$, Cohen's $d \le -4.00$.
- **Disentanglement & Counterfactual Diagnostics**:
  - LOSO per-fold `nHSIC`: **0.3436** (95% CI [0.290, 0.398]) vs. **0.6666** for `standard_multitask`.
  - Coherent held-out `nHSIC`: **0.1007**; Stress probe AUROC from $z_{\text{affect}}$ = **0.9960**; Exertion probe AUROC from $z_{\text{activity}}$ = **0.9977**.
  - Counterfactual activity swap stress invariance: $\mathbb{E}[|\Delta p_{\text{stress}}|] = 0.0210$, cycle MSE = $0.0193$, synthetic mixed-condition joint AUROC (`is_real = False`) = **0.9730** (AUPRC = **0.7462**).
- **Honest Trade-Offs & Limitations Observed**:
  - Un-disentangled `xgb`/`rf`/`svm` achieve ~0.976–0.977 pooled Stress AUROC on sedentary WESAD only by triggering **85.5%–98.9%** false stress alarms during real physical exertion; `disentangled_full` trades ~5.2 points of pooled WESAD Stress AUROC (`0.9249`) to eliminate **~79%–80%** of exercise false stress alarms.
  - On held-out resting windows, a linear probe still distinguishes WESAD vs. PPG-DaLiA from $z_{\text{affect}}$ at AUROC **0.757**, showing partial residual session/dataset shift.
  - In `activity_shift_extrapolation` (unseen subjects `S12–S15` + unseen vigorous `cycling`/`stairs`), both XGBoost (`recall = 0.661, stress FPR = 0.998`) and Disentangled (`recall = 0.539, stress FPR = 0.855`) struggle on completely out-of-distribution vigorous intensities when baseline sitting windows of those held-out subjects are absent — confirming the necessity of resting baseline calibration and in-range activity coverage.
