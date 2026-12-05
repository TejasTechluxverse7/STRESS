# Counterfactual Disentanglement of Stress from Exertion Using Wrist-Wearable Physiological Signals

A research-grade biomedical signal processing, counterfactual representation learning, and temporal causal analysis system that disentangles psychological stress from physical exertion using Empatica E4 wrist-wearable signals (**BVP**, **EDA**, **TEMP**, **ACC**).

## Project Structure

```text
F:\STRESS\
├── configs/
│   ├── default.yaml               # Reproducible hyperparameters, paths, seeds
│   └── ablation_configs.yaml      # Controlled ablation suite definitions
├── docs/
│   ├── METHODOLOGY.md             # Signal processing & mathematical formulations
│   ├── LIMITATIONS.md             # Honest scope & dataset constraints
│   └── VALIDATION_REPORT.md       # Independent verification summary
├── scripts/
│   ├── prepare_data.py            # Memory-safe ZIP extraction & 60s/5s feature cache
│   ├── run_all.py                 # Full LOSO benchmark, 11 validations & IEEE figures
│   └── verify_results.py          # Independent metric & plot verification
├── src/stress_disentangle/
│   ├── data/                      # WESAD & PPG-DaLiA streaming loaders
│   ├── preprocessing/             # Zero-phase filters, SQI, 60s/5s windowing, baseline normalizer
│   ├── features/                  # BVP/HRV, convex cvxEDA FISTA, TEMP & ACC kinematics
│   ├── models/                    # RF/XGB/SVM, 1D-CNN/CNN-LSTM/Transformer, Activity-Physiology, Residuals, Disentangled + CF
│   ├── causal/                    # Panel PCMCI (PC1 + MCI + BH-FDR) & Transfer Entropy
│   ├── evaluation/                # Strict LOSO splits, bootstrap CIs, significance tests, 11 experiments
│   └── visualization/             # Publication-quality IEEE figures
├── tests/                         # Automated unit, leakage, mathematical & causal tests
├── outputs/
│   ├── checkpoints/               # Trained model checkpoints
│   ├── results/                   # JSON metrics & CSV summary tables
│   └── figures/                   # 300 DPI PNG + PDF IEEE figures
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

# 2. Run automated unit, leakage, math, and causal tests
.venv\Scripts\python.exe -m pytest -v tests

# 3. Extract and cache wrist signals + 60s/5s features
.venv\Scripts\python.exe scripts/prepare_data.py

# 4. Run complete LOSO evaluation, ablations, causal discovery & IEEE figure generation
.venv\Scripts\python.exe scripts/run_all.py

# 5. Independently verify all metrics, splits, and plots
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

- **Statistical Significance**: Disentangled-Full reduces false stress alerts during non-stress physical exertion from `85.5%–100.0%` down to `19.8%` across all held-out PPG-DaLiA subjects (Wilcoxon $p = 0.000977$, Cohen's $d = -3.11$ to $-4.13$, Cliff's $\delta = -0.98$ to $-1.00$).
- **Scope Note**: See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) for honest reporting of dataset bounds (11 of 15 PPG-DaLiA subjects CRC32-verified before upstream proxy stall; absence of real dual-task simultaneous stress + exertion ground truth).

For WESAD-only verification when PPG-DaLiA is absent, append `--wesad-only` to `prepare_data.py` and `run_all.py`.
