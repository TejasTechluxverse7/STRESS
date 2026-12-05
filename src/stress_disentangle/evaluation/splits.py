"""Leave-One-Subject-Out (LOSO) splitting and strict subject-disjointness guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class LOSOFold:
    """Single Leave-One-Subject-Out fold indices and metadata."""

    fold_idx: int
    test_subject: str
    test_dataset: str
    train_mask: np.ndarray
    test_mask: np.ndarray


def assert_disjoint_subject_splits(
    subject_ids: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    is_real: np.ndarray | None = None,
) -> None:
    """Verify zero subject overlap, zero index overlap, and real-only test windows."""
    if np.any(train_mask & test_mask):
        raise AssertionError("Leakage detected: overlapping window indices between train and test!")
    train_subjs = set(str(s) for s in np.unique(subject_ids[train_mask]))
    test_subjs = set(str(s) for s in np.unique(subject_ids[test_mask]))
    overlap = train_subjs & test_subjs
    if overlap:
        raise AssertionError(f"Subject leakage detected! Shared subjects: {sorted(overlap)}")
    if is_real is not None and not np.all(is_real[test_mask]):
        raise AssertionError("Contamination detected: synthetic/counterfactual samples in test split!")


def iter_loso_splits(
    subject_ids: np.ndarray,
    dataset_ids: np.ndarray,
    is_real: np.ndarray | None = None,
    target_datasets: tuple[str, ...] | None = None,
) -> Iterator[LOSOFold]:
    """Yield strict LOSO folds holding out one subject at a time across datasets."""
    unique_subjs = sorted(set(str(s) for s in np.unique(subject_ids)))
    fold_idx = 0
    for sid in unique_subjs:
        test_mask = subject_ids == sid
        ds_vals = np.unique(dataset_ids[test_mask])
        ds_name = str(ds_vals[0])
        if target_datasets is not None and ds_name not in target_datasets:
            continue
        train_mask = ~test_mask
        if is_real is not None:
            test_mask = test_mask & is_real
        assert_disjoint_subject_splits(subject_ids, train_mask, test_mask, is_real=is_real)
        yield LOSOFold(
            fold_idx=fold_idx,
            test_subject=sid,
            test_dataset=ds_name,
            train_mask=train_mask,
            test_mask=test_mask,
        )
        fold_idx += 1
