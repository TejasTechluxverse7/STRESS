"""Automated data-leakage and split-integrity unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from stress_disentangle.evaluation.splits import (
    assert_disjoint_subject_splits,
    iter_loso_splits,
)
from stress_disentangle.preprocessing.normalization import LeakageSafeNormalizer


def test_loso_disjoint_and_contamination_guards():
    subject_ids = np.array(["s1", "s1", "s2", "s2", "s3", "s3"], dtype=object)
    dataset_ids = np.array(["wesad", "wesad", "wesad", "wesad", "ppg_dalia", "ppg_dalia"], dtype=object)
    is_real = np.array([True, True, True, True, True, False], dtype=bool)

    folds = list(iter_loso_splits(subject_ids, dataset_ids, is_real=is_real))
    assert len(folds) == 3
    for f in folds:
        assert not np.any(f.train_mask & f.test_mask)
        assert np.all(is_real[f.test_mask])

    # Verify explicit leakage assertion triggers on shared subject or non-real test sample
    bad_train = np.array([True, False, True, True, True, False])
    bad_test = np.array([False, True, False, False, False, False])
    with pytest.raises(AssertionError, match="Subject leakage"):
        assert_disjoint_subject_splits(subject_ids, bad_train, bad_test)

    bad_cf_test = np.array([False, False, False, False, False, True])
    good_tr = np.array([True, True, True, True, False, False])
    with pytest.raises(AssertionError, match="Contamination"):
        assert_disjoint_subject_splits(subject_ids, good_tr, bad_cf_test, is_real=is_real)


def test_normalizer_zero_test_leakage():
    rng = np.random.default_rng(7)
    n = 40
    # Features: 0..2 physiological (calibrated), 3..4 activity (uncentered physical units)
    X = rng.normal(0.0, 1.0, size=(n, 5)).astype(np.float32)
    X[20:, :3] += 10.0  # Huge subject baseline shift on test subject s2
    X_seq = rng.normal(0.0, 1.0, size=(n, 7, 64)).astype(np.float32)

    fg = {"bvp_hrv": [0, 1], "eda": [2], "activity": [3, 4]}
    subject_ids = np.array(["s1"] * 20 + ["s2"] * 20, dtype=object)
    is_base = np.zeros(n, dtype=bool)
    is_base[:6] = True       # s1 resting baseline
    is_base[20:26] = True    # s2 resting baseline
    train_mask = subject_ids == "s1"
    test_mask = subject_ids == "s2"

    norm1 = LeakageSafeNormalizer(mode="baseline_calibrated")
    norm1.fit(X, fg, subject_ids, is_base, train_mask=train_mask, X_seq=X_seq)
    X_tr_1 = norm1.transform(X[train_mask], subject_ids[train_mask], is_base[train_mask])
    X_te_base_1 = norm1.transform(
        X[test_mask & is_base], subject_ids[test_mask & is_base], is_base[test_mask & is_base]
    )

    # Mutate test subject's NON-baseline stress/exercise windows violently!
    X_mut = X.copy()
    X_mut[26:, :] += 500.0
    X_seq_mut = X_seq.copy()
    X_seq_mut[26:, :, :] += 500.0

    norm2 = LeakageSafeNormalizer(mode="baseline_calibrated")
    norm2.fit(X_mut, fg, subject_ids, is_base, train_mask=train_mask, X_seq=X_seq_mut)
    X_tr_2 = norm2.transform(X_mut[train_mask], subject_ids[train_mask], is_base[train_mask])
    X_te_base_2 = norm2.transform(
        X_mut[test_mask & is_base], subject_ids[test_mask & is_base], is_base[test_mask & is_base]
    )

    # Training stats and test baseline transformation must be bit-for-bit invariant!
    np.testing.assert_allclose(norm1.pop_mean_, norm2.pop_mean_, atol=1e-7)
    np.testing.assert_allclose(norm1.pop_std_, norm2.pop_std_, atol=1e-7)
    np.testing.assert_allclose(X_tr_1, X_tr_2, atol=1e-7)
    np.testing.assert_allclose(X_te_base_1, X_te_base_2, atol=1e-7)

    # Activity features (cols 3, 4) must NOT be shifted by subject s2 baseline offset
    X_te_all = norm1.transform(X[test_mask], subject_ids[test_mask], is_base[test_mask])
    # Cols 0..2 should be near 0 on s2 baseline because s2's +10 offset was calibrated out
    assert abs(float(np.mean(X_te_all[:6, 0]))) < 1.0


def test_activity_shift_split_has_zero_subject_overlap():
    subject_ids = np.array(["dalia_S1", "dalia_S1", "dalia_S2", "dalia_S2", "wesad_S2"], dtype=object)
    conditions = np.array(["sitting", "cycling", "sitting", "cycling", "stress"], dtype=object)
    is_real = np.ones(5, dtype=bool)
    vigorous = np.isin(conditions, ["cycling", "stairs"])
    holdout = {"dalia_S2"}
    tr_shift = (~vigorous) & (~np.isin(subject_ids, list(holdout))) & is_real
    te_shift = vigorous & np.isin(subject_ids, list(holdout)) & is_real
    assert_disjoint_subject_splits(subject_ids, tr_shift, te_shift, is_real=is_real)

