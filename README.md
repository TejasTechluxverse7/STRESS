# Counterfactual Disentanglement of Stress from Exertion Using Wrist-Wearable Physiological Signals

A research-grade biomedical signal processing, counterfactual representation learning, and identifiability-aware modeling system that disentangles psychological stress from physical exertion using Empatica E4 wrist-wearable signals (**BVP**, **EDA**, **TEMP**, **ACC**), audited under strict 26-subject Leave-One-Subject-Out (LOSO) evaluation.

## Project Structure

```text
F:\STRESS\
├── configs/
│   ├── default.yaml               # Reproducible hyperparameters, paths, seeds
│   └── ablation_configs.yaml      # Controlled ablation suite definitions
├── docs/
│   ├── METHODOLOGY.md             # Signal processing, detectability & residual formulations
│   ├── LIMITATIONS.md             # Honest scope, confound audit & unsupported-claim flags
│   └── VALIDATION_REPORT.md       # Independent verification summary (Tables 1-5)
├── scripts/
│   ├── prepare_data.py            # Memory-safe ZIP extraction & 60s/5s feature cache
│   ├── run_all.py                 # Full LOSO benchmark, 11 validations & IEEE figures 1-10
│   ├── run_upgrades.py            # Confound Audit, Identifiability/Abstention & Residual Ablation (Figs 11-13)
│   └── verify_results.py          # Independent metric & plot verification
├── src/stress_disentangle/
│   ├── data/                      # WESAD & PPG-DaLiA streaming loaders
│   ├── preprocessing/             # Zero-phase filters, SQI, 60s/5s windowing, baseline normalizer
│   ├── features/                  # BVP/HRV, convex cvxEDA FISTA, TEMP & ACC kinematics
│   ├── models/                    # RF/XGB/SVM, shortcuts, 1D-CNN/CNN-LSTM/Transformer, Residuals, Disentangled + Detectability
│   ├── causal/                    # Panel PCMCI (PC1 + MCI + BH-FDR) & Transfer Entropy (observational lagged associations)
│   ├── evaluation/                # Strict LOSO splits, Holm-Wilcoxon tests, benchmark & upgrade experiments
│   └── visualization/             # Publication-quality IEEE figures (Fig 1-13)
├── tests/                         # Automated unit, leakage, math, and upgrade tests (17 tests)
├── outputs/
│   ├── checkpoints/               # Trained model checkpoints
│   ├── results/                   # JSON metrics & CSV summary tables (Tables 1-5)
│   └── figures/                   # 300 DPI PNG + PDF IEEE figures (Figs 1-13)
├── pyproject.toml
├── requirements.txt
└── requirements-lock.txt
```

## Dataset Setup

Raw datasets are kept outside version control (`.gitignore`):

1. **WESAD**: Place `WESAD.zip` (or extracted `WESAD/` folder) at `WESAD.zip` in the repository root.
2. **PPG-DaLiA**: Place `PPG_FieldStudy.zip` or UCI `data.zip` at `data/raw/ppg_dalia/PPG_FieldStudy.zip`.
   - Official UCI ID `495`: `https://archive.ics.uci.edu/ml/machine-learning-databases/00495/data.zip`
   - Official University of Siegen host: `https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP/download`

The loaders stream subject pickles directly from `.zip` archives one subject at a time into compact wrist-only `.npz` caches under `data/interim/`, avoiding >30 GB raw disk expansion.

## Reproducible Environment & Execution

```powershell
# 1. Create local virtual environment inside project folder
python -m venv .venv --system-site-packages
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run automated unit, leakage, math, and upgrade tests (17 tests)
.venv\Scripts\python.exe -m pytest -v tests

# 3. Extract and cache wrist signals + 60s/5s features
.venv\Scripts\python.exe scripts/prepare_data.py

# 4. Run complete LOSO benchmark & IEEE figures 1-10
.venv\Scripts\python.exe scripts/run_all.py

# 5. Run Journal Upgrades 1-3 (Confound Audit, Identifiability/Abstention, Residual Ablation) & Figs 11-13
.venv\Scripts\python.exe scripts/run_upgrades.py

# 6. Independently verify all metrics, splits, tables 1-5, and figures 1-13
.venv\Scripts\python.exe scripts/verify_results.py
```

## Key Verified Results (26 Subjects: 15 WESAD + 11 PPG-DaLiA, 21,975 60s Windows)

| Model | Stress AUROC (Pooled) | Exertion AUROC (Pooled) | Intensity RMSE | Exercise Stress FPR (↓) |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest (`rf`) | 0.9757 | 0.9934 | **0.0645** | 98.59% |
| XGBoost (`xgb`) | **0.9773** | 0.9895 | 0.0688 | 98.87% |
| RBF-SVM (`svm`) | 0.9768 | 0.9909 | 0.1046 | 85.46% |
| 1D-ResCNN (`1d_cnn`) | 0.8590 | 0.9906 | 0.1153 | 100.00% |
| CNN-LSTM (`cnn_lstm`) | 0.7769 | 0.9935 | 0.1124 | 100.00% |
| Transformer (`transformer`) | 0.9173 | 0.9919 | 0.1007 | 99.87% |
| **Disentangled-Full (Ours)** | 0.9249 | **0.9954** | 0.0899 | **19.79%** |

## Journal Upgrade Audit Summary (`table3`–`table5`, Holm-Corrected LOSO)

1. **Confound Audit (`table3_confound_audit.csv`, `fig11_confound_audit.png`)**: `shortcut_protocol_position` (`0.868 ± 0.056` Macro-F1) and `shortcut_acc_only` (`0.842 ± 0.085` Macro-F1, `98.8%` Ex FPR) reveal that within-WESAD stress accuracy is matched/exceeded by non-physiological timing and movement cues (`all_confounds` = `0.935 ± 0.060`). What survives is suppressing motion-induced Exercise Stress FPR from `98.8%–99.0%` down to `23.7% ± 23.5%` (Holm-Wilcoxon $p = 0.00586$).
2. **Identifiability & Abstention (`table4_abstention_operating_points.csv`, `fig12_identifiability_and_abstention.png`)**: Stress detectability $d(x)$ declines monotonically from rest (`0.861 ± 0.026`) to vigorous exertion (`0.123 ± 0.039`). Selective abstention at $\tau_{q15,\text{train}}$ (59.2% coverage) raises WESAD Stress Macro-F1 to `0.845 ± 0.153` (Holm $p = 0.0470$), improves ECE (`0.115 -> 0.075`, Holm $p = 0.0101$), and reduces unconditional Exercise Stress FPR from `24.03%` to `0.03%`.
3. **Residual Ablation (`table5_residual_ablation.csv`, `fig13_residual_ablation.png`)**: Additive ACC-predicted HR/EDA residuals alone yield no statistically significant gain in XGBoost (Holm $p \ge 0.218$) or PyTorch (Holm $p \ge 0.111$) across single-attribute datasets.

- **Scope & Unsupported Claims**: See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) for explicit reporting of unsupported claims (no real simultaneous stress+exertion ground truth, unlabeled PPG-DaLiA affect during exertion, observational PCMCI/TE associations cannot support causal claims without intervention).

For WESAD-only verification when PPG-DaLiA is absent, append `--wesad-only` to `prepare_data.py` and `run_all.py`.
