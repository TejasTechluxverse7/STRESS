"""Unit tests for biomedical filtering, SQI assessment, and 60s/5s windowing."""

from __future__ import annotations

import numpy as np

from stress_disentangle.config import load_config
from stress_disentangle.data.schema import SubjectRecord
from stress_disentangle.preprocessing.filtering import (
    bandpass_bvp,
    preprocess_subject_signals,
    separate_acc_gravity,
)
from stress_disentangle.preprocessing.quality import compute_window_sqi
from stress_disentangle.preprocessing.windowing import extract_subject_windows


def test_bvp_bandpass_and_acc_gravity_separation():
    fs_bvp = 64.0
    t_bvp = np.arange(int(30 * fs_bvp)) / fs_bvp
    cardiac = np.sin(2.0 * np.pi * 1.2 * t_bvp)
    drift = 5.0 * np.sin(2.0 * np.pi * 0.05 * t_bvp)
    hf_noise = 2.0 * np.sin(2.0 * np.pi * 22.0 * t_bvp)
    filt = bandpass_bvp(cardiac + drift + hf_noise, fs=fs_bvp, low_hz=0.5, high_hz=8.0)

    mid = slice(int(5 * fs_bvp), int(25 * fs_bvp))
    corr = np.corrcoef(filt[mid], cardiac[mid])[0, 1]
    assert corr > 0.97

    # Gravity separation: static [0, 0, 1g] + 2 Hz 0.4g vertical oscillation
    fs_acc = 32.0
    t_acc = np.arange(int(30 * fs_acc)) / fs_acc
    acc = np.zeros((len(t_acc), 3), dtype=np.float32)
    acc[:, 2] = 1.0 + 0.4 * np.sin(2.0 * np.pi * 2.0 * t_acc)
    grav, dyn, enmo = separate_acc_gravity(acc, fs=fs_acc, cutoff_hz=0.3)

    mid_a = slice(int(5 * fs_acc), int(25 * fs_acc))
    assert abs(float(np.mean(grav[mid_a, 2])) - 1.0) < 0.05
    assert float(np.std(dyn[mid_a, 2])) > 0.22
    assert float(np.mean(enmo[mid_a])) > 0.05


def test_sqi_clean_vs_corrupted():
    t64 = np.arange(60 * 64) / 64.0
    bvp_clean = np.sin(2.0 * np.pi * 1.25 * t64)
    eda_clean = 2.5 + 0.2 * np.sin(2.0 * np.pi * 0.05 * (np.arange(240) / 4.0))
    temp_clean = np.full(240, 32.5)
    acc_clean = np.tile([0.0, 0.0, 1.0], (1920, 1))

    sqi_good = compute_window_sqi(bvp_clean, eda_clean, temp_clean, acc_clean)
    assert sqi_good["sqi_composite"] > 0.80

    sqi_bad = compute_window_sqi(np.zeros_like(bvp_clean), np.full_like(eda_clean, -5.0), np.full_like(temp_clean, 5.0), acc_clean)
    assert sqi_bad["sqi_composite"] < 0.30


def test_60s_5s_windowing_and_purity_filter():
    cfg = load_config()
    t_sec = 130  # 130 seconds -> stride 5s -> up to 15 candidate windows of 60s
    t64 = np.arange(t_sec * 64) / 64.0
    bvp = np.sin(2 * np.pi * 1.2 * t64).astype(np.float32)
    acc = np.tile([0.0, 0.0, 1.0], (t_sec * 32, 1)).astype(np.float32)
    eda = np.full(t_sec * 4, 3.0, dtype=np.float32)
    temp = np.full(t_sec * 4, 33.0, dtype=np.float32)

    # First 70s label 1 (baseline), 70..130s label 2 (stress)
    lbl = np.ones(t_sec * 4, dtype=np.int16)
    lbl[70 * 4 :] = 2

    rec = SubjectRecord(
        dataset="wesad",
        subject_id="wesad_S_test",
        bvp=bvp,
        acc=acc,
        eda=eda,
        temp=temp,
        label_4hz=lbl,
        duration_sec=float(t_sec),
    )
    filt = preprocess_subject_signals(rec.bvp, rec.acc, rec.eda, rec.temp, cfg)
    wins = extract_subject_windows(rec, filt, cfg)

    assert len(wins) > 0
    for w in wins:
        assert w.seq_32hz.shape == (7, 60 * 32)
        assert w.y_exertion == 0
    # Windows starting at 0, 5, 10 are pure baseline (100% purity -> kept)
    starts = [w.start_sec for w in wins]
    assert 0.0 in starts and 5.0 in starts and 10.0 in starts
    # Window starting at 40s spans 40..100s (50% label 1, 50% label 2) -> rejected by 0.85 purity!
    assert 40.0 not in starts
