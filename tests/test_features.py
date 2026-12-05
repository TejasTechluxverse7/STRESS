"""Unit tests for BVP/HRV, convex EDA decomposition, and TEMP/ACC features."""

from __future__ import annotations

import numpy as np

from stress_disentangle.features.bvp_hrv import extract_bvp_hrv_features
from stress_disentangle.features.eda_features import decompose_eda_convex, extract_eda_features
from stress_disentangle.features.temp_acc_features import extract_acc_features, extract_temp_features
from stress_disentangle.preprocessing.filtering import separate_acc_gravity


def test_bvp_hrv_recovery_on_synthetic_pulse():
    fs = 64.0
    t = np.arange(60 * fs) / fs
    # 75 bpm = 1.25 Hz with gentle respiratory sinus arrhythmia (+/- 4% frequency modulation @ 0.25 Hz)
    phase = 2.0 * np.pi * (1.25 * t + 0.04 * np.sin(2.0 * np.pi * 0.25 * t))
    bvp = (np.sin(phase) + 0.25 * np.sin(2.0 * phase)).astype(np.float64)
    feats = extract_bvp_hrv_features(bvp, fs=fs)

    assert abs(feats["bvp_hr_mean"] - 75.0) < 1.5
    assert feats["bvp_valid_ibi_frac"] > 0.90
    assert feats["bvp_rmssd_ms"] > 5.0
    assert feats["bvp_hf_power"] > 0.0


def test_convex_eda_decomposition_recovery():
    fs = 4.0
    n = 60 * 4
    t = np.arange(n) / fs
    tonic_true = 3.0 + 0.01 * t
    # Plant two sharp sudomotor impulses at t=15s and t=35s
    h_t = np.arange(n) / fs
    bateman = np.exp(-h_t / 4.0) - np.exp(-h_t / 0.75)
    bateman[0] = 0.0
    bateman /= np.max(bateman)

    u_true = np.zeros(n)
    u_true[15 * 4] = 1.5
    u_true[35 * 4] = 1.2
    phasic_true = np.convolve(u_true, bateman)[:n]
    y = tonic_true + phasic_true

    tonic_est, phasic_est, smna_est = decompose_eda_convex(y, fs=fs, l1_lambda=0.10, smooth_lambda=50.0)
    assert np.all(smna_est >= 0.0)
    assert np.corrcoef(phasic_est, phasic_true)[0, 1] > 0.92
    assert np.mean(np.abs(tonic_est - tonic_true)) < 0.25

    feats = extract_eda_features(y, fs=fs)
    assert feats["eda_scr_count"] >= 2.0


def test_temp_slope_and_acc_cadence_recovery():
    fs_t = 4.0
    t = np.arange(60 * fs_t) / fs_t
    # Linear drop of -0.30 degC/min
    temp = 33.5 - 0.30 * (t / 60.0)
    tf = extract_temp_features(temp, fs=fs_t)
    assert abs(tf["temp_slope_c_per_min"] - (-0.30)) < 0.01

    fs_a = 32.0
    ta = np.arange(60 * fs_a) / fs_a
    acc = np.zeros((len(ta), 3), dtype=np.float32)
    acc[:, 2] = 1.0 + 0.5 * np.sin(2.0 * np.pi * 2.0 * ta)  # 2.0 Hz locomotion step rate
    grav, dyn, enmo = separate_acc_gravity(acc, fs=fs_a)
    af = extract_acc_features(dyn, grav, enmo, fs=fs_a)
    assert abs(af["acc_dom_freq_hz"] - 2.0) < 0.2
    assert af["acc_step_band_ratio"] > 0.70
