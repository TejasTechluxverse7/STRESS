"""Reproducible JSON/CSV experiment tracker."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        val = obj.item()
        return None if (isinstance(val, float) and np.isnan(val)) else val
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


class ExperimentTracker:
    """Logs metrics, configs, tables, and predictions deterministically."""

    def __init__(self, results_dir: str | Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.log_records: list[dict[str, Any]] = []

    def save_json(self, name: str, payload: Any) -> Path:
        path = self.results_dir / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_to_serializable(payload), f, indent=2)
        return path

    def save_table(self, name: str, df: pd.DataFrame) -> Path:
        path = self.results_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        return path

    def record_run_metadata(self, cfg: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": cfg["experiment"]["seed"],
            "config": cfg,
            "extra": extra or {},
        }
        return self.save_json("run_metadata", meta)
