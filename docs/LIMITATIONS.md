# Scientific Limitations and Scope Constraints

1. **Absence of Real Simultaneous Stress + Exertion Ground Truth**:
   - **WESAD** induces acute psychosocial stress (TSST) alongside baseline, amusement, and meditation under stationary/low-movement laboratory conditions (`y_exertion = 0`).
   - **PPG-DaLiA** records real-world daily-living physical exertion (stairs, cycling, walking, sitting, working, driving, lunch break) with chest-ECG ground-truth HR, **without psychological stress labels** (`y_stress = -1`).
   - Consequently, real-world dual-condition `(stress=1, exertion=1)` accuracy **cannot be directly verified on real ground truth** with these two datasets alone. Joint detection metrics evaluated on latent-swapped counterfactual combinations are explicitly flagged as **counterfactual/synthetic (`is_real = False`)** and never claimed as real-world dual-task validation.

2. **Dataset-Level & Protocol Confounding Exposed by Confound Audit**:
   - Because stress positives originate from WESAD and physical exertion positives originate from PPG-DaLiA, classifiers can exploit sensor/session cues, protocol timing, or wrist posture kinematics rather than pure autonomic physiology.
   - Under strict 26-subject LOSO, `shortcut_protocol_position` alone reaches `0.868 ± 0.056` Stress Macro-F1 (`0.970 ± 0.024` AUROC) on WESAD because the TSST stress block occurs at a stereotyped relative session offset, and `shortcut_acc_only` reaches `0.842 ± 0.085` Stress Macro-F1 (`0.948 ± 0.044` AUROC) due to posture/typing/speech movement differences in WESAD while triggering `98.8% ± 2.8%` false stress alarms during real PPG-DaLiA exercise.
   - Combined `shortcut_all_confounds` achieves `0.935 ± 0.060` WESAD Stress Macro-F1 (`0.989 ± 0.034` AUROC), exceeding `disentangled_identifiable` (`0.814 ± 0.146` Macro-F1, Holm $p = 0.0626$; BalAcc Holm $p = 0.0498$). Thus, **within-WESAD Stress detection accuracy cannot be claimed to surpass non-physiological protocol/kinematic shortcuts**; only **suppression of motion-induced false stress alarms under exertion (`23.7%` vs `98.8%–99.0%` Exercise Stress FPR, Holm $p = 0.00586$)** survives the confound audit.

3. **Unlabeled Affect During PPG-DaLiA Daily Living (`y_stress = -1`)**:
   - Activities such as `driving` (`code 5`) or `table_soccer` (`code 3`) may involve mild cognitive workload or emotional arousal. Treating PPG-DaLiA vigorous aerobic bouts (`cycling`, `stairs`, `walking`) as stress-negative for Exercise Stress FPR and risk-coverage computations rests on a protocol assumption (`stress alarm = false positive` during daily exercise) rather than ground-truth affective self-reports during PPG-DaLiA.

4. **Ultra-Short-Term 60-Second Window HRV Constraints**:
   - A 60-second window contains approximately 2.4 cycles of the 0.04 Hz lower LF boundary, limiting low-frequency spectral precision compared to 5-minute clinical ECG recordings. Time-domain vagal metrics (`RMSSD`, `SDNN`) and HF power (`0.15–0.40 Hz`) remain reliable at 60s.

5. **Observational Time-Series Associations Cannot Support Causal Claims**:
   - Sliding 60-second windows with a 5-second stride induce mechanical overlap across consecutive lags (`tau = 1..11`). Although panel standardization, lag conditioning on $Y_{t-1}$ in Transfer Entropy, and Momentary Conditional Independence conditioning on past states in PCMCI mitigate autocorrelation, observed PCMCI and Transfer Entropy edges represent **predictive lagged statistical associations**, NOT causal identification, and are not backed by randomized or physical autonomic interventions.

6. **PPG-DaLiA Subject Coverage**:
   - Eleven of fifteen PPG-DaLiA subjects (`S1–S5, S10–S15`) were extracted with verified byte-for-byte CRC32 integrity from the official University of Siegen archive prior to an upstream HTTP proxy stall at `2.13 GB`. Subjects `S6–S9` are cleanly omitted rather than partially reconstructed or imputed. All 8 PPG-DaLiA daily-living activities remain well-represented across `13,609` windows.

7. **Null Effect of Additive ACC-Conditioned Residuals & Identifiability Trade-Off**:
   - Under 26-subject LOSO ablation (`table5_residual_ablation.csv`), adding heteroscedastic ACC-predicted HR/EDA/TEMP residuals (`r_phys`) did NOT produce statistically significant gains in either XGBoost (`xgb_plus_residual` vs `xgb_no_residual`: Stress Macro-F1 `0.903` vs `0.913`, Holm $p = 0.416$; Exercise Stress FPR `99.7%` vs `99.0%`, Holm $p = 0.218$) or PyTorch (`disentangled_identifiable` vs `disentangled_no_residual`: Stress Macro-F1 `0.814` vs `0.827`, Holm $p = 0.416$; Exercise Stress FPR `23.7%` vs `25.1%`, Holm $p = 0.575$). Residuals cannot be claimed to improve performance on these datasets without dual-task training supervision.
   - Furthermore, under detectability-based abstention, pooled AURC (`0.1007`) is slightly higher than naive softmax confidence `|2p_s - 1|` (`0.0847`) because detectability aggressively abstains on vigorous exertion windows first (`0.31%` exertion kept at $\tau_{q15}$, driving unconditional Exercise Stress FPR from `24.03%` down to `0.03%` and improving WESAD ECE from `0.115` to `0.075`, Holm $p = 0.0101$), whereas naive confidence preserves `33.95%–46.70%` of exertion windows while making `11.7%–14.5%` false stress errors on them.
