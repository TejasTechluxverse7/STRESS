# Scientific Limitations and Scope Constraints

1. **Absence of Real Simultaneous Stress + Exertion Ground Truth**:
   - **WESAD** induces acute psychosocial stress (TSST) alongside baseline, amusement, and meditation under stationary/low-movement laboratory conditions (`y_exertion = 0`).
   - **PPG-DaLiA** records real-world daily-living physical exertion (stairs, cycling, walking, sitting, working, driving, lunch break) with chest-ECG ground-truth HR, **without psychological stress labels** (`y_stress = -1`).
   - Consequently, real-world dual-condition `(stress=1, exertion=1)` accuracy **cannot be directly verified on real ground truth** with these two datasets alone. Joint detection metrics evaluated on latent-swapped counterfactual combinations are explicitly flagged as **counterfactual/synthetic (`is_real = False`)** and never claimed as real-world dual-task validation.

2. **Dataset-Level Confounding Risks**:
   - Because stress positives originate from WESAD and physical exertion positives originate from PPG-DaLiA, any naive classifier could exploit subtle session or sensor-gain shortcuts unless prevented by resting-baseline calibration, domain-adversarial GRL regularization on `z_affect`, and cross-dataset negative/false-positive testing. We explicitly audit `z_affect` dataset-identity probe AUROC on resting windows.

3. **Potential Cognitive Arousal in PPG-DaLiA Non-Exercise Activities**:
   - Activities such as `driving` (`code 5`) or `table_soccer` (`code 3`) may involve mild cognitive workload or emotional arousal even though they are not aerobic exercise. Therefore, stress-vs-exercise false-positive metrics are reported specifically on clear physical exertion (`cycling`, `stairs`, `walking`) as well as broken down per individual PPG-DaLiA activity.

4. **Ultra-Short-Term 60-Second Window HRV Constraints**:
   - A 60-second window contains approximately 2.4 cycles of the 0.04 Hz lower LF boundary, limiting low-frequency spectral precision compared to 5-minute clinical ECG recordings. Time-domain vagal metrics (`RMSSD`, `SDNN`) and HF power (`0.15–0.40 Hz`) remain reliable at 60s.

5. **Temporal Causal Inference Caveats**:
   - Sliding 60-second windows with a 5-second stride induce mechanical overlap across consecutive lags (`tau = 1..11`). Although panel standardization, lag conditioning on $Y_{t-1}$ in Transfer Entropy, and Momentary Conditional Independence conditioning on past states in PCMCI mitigate autocorrelation, observed causal edges represent predictive temporal dependencies within wrist-derived physiological aggregates rather than randomized interventional causal identification free of unmeasured autonomic confounders.

6. **PPG-DaLiA Subject Coverage**:
   - Eleven of fifteen PPG-DaLiA subjects (`S1–S5, S10–S15`) were extracted with verified byte-for-byte CRC32 integrity from the official University of Siegen archive prior to an upstream HTTP proxy stall at `2.13 GB`. Subjects `S6–S9` are cleanly omitted rather than partially reconstructed or imputed. All 8 PPG-DaLiA daily-living activities remain well-represented across `13,609` windows.
