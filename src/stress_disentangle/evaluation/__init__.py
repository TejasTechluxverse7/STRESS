"""Evaluation splits, metrics, statistical tests, and experiment tracking."""

from .metrics import (
    bootstrap_subject_ci,
    cohens_d_paired,
    cliffs_delta,
    compute_binary_metrics,
    compute_ece,
    compute_regression_metrics,
    paired_significance_test,
)
from .splits import assert_disjoint_subject_splits, iter_loso_splits
from .tracker import ExperimentTracker

__all__ = [
    "iter_loso_splits",
    "assert_disjoint_subject_splits",
    "compute_binary_metrics",
    "compute_regression_metrics",
    "compute_ece",
    "bootstrap_subject_ci",
    "paired_significance_test",
    "cohens_d_paired",
    "cliffs_delta",
    "ExperimentTracker",
]
