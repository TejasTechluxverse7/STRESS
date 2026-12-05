"""Prepare compact wrist-wearable subject caches and 60s windowed feature dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stress_disentangle.config import load_config, set_global_seed
from stress_disentangle.data import load_ppg_dalia_subjects, load_wesad_subjects
from stress_disentangle.data.schema import SubjectRecord, WindowedDataset
from stress_disentangle.features import build_windowed_dataset


def save_windowed_cache(dataset: WindowedDataset, out_path: Path) -> None:
    """Save extracted windowed dataset to compressed NPZ + JSON schema."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X_features=dataset.X_features,
        X_seq=dataset.X_seq,
        sqi_scores=dataset.sqi_scores,
        dataset_ids=np.asarray(dataset.dataset_ids, dtype="U32"),
        subject_ids=np.asarray(dataset.subject_ids, dtype="U32"),
        condition_names=np.asarray(dataset.condition_names, dtype="U32"),
        raw_label_codes=dataset.raw_label_codes,
        y_stress=dataset.y_stress,
        y_exertion=dataset.y_exertion,
        y_intensity=dataset.y_intensity,
        is_baseline_window=dataset.is_baseline_window,
        window_start_sec=dataset.window_start_sec,
        ecg_hr_bpm=dataset.ecg_hr_bpm,
        is_real=dataset.is_real,
    )
    meta_path = out_path.with_suffix(".json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_names": dataset.feature_names,
                "feature_groups": dataset.feature_groups,
                "channel_names": dataset.channel_names,
                "n_windows": int(len(dataset.y_stress)),
            },
            f,
            indent=2,
        )


def load_windowed_cache(cache_path: Path) -> WindowedDataset:
    """Load extracted windowed dataset from NPZ + JSON schema."""
    with open(cache_path.with_suffix(".json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with np.load(cache_path) as d:
        return WindowedDataset(
            X_features=d["X_features"].astype(np.float32),
            feature_names=meta["feature_names"],
            feature_groups=meta["feature_groups"],
            X_seq=d["X_seq"].astype(np.float32),
            channel_names=meta["channel_names"],
            sqi_scores=d["sqi_scores"].astype(np.float32),
            dataset_ids=d["dataset_ids"].astype(object),
            subject_ids=d["subject_ids"].astype(object),
            condition_names=d["condition_names"].astype(object),
            raw_label_codes=d["raw_label_codes"].astype(np.int32),
            y_stress=d["y_stress"].astype(np.int32),
            y_exertion=d["y_exertion"].astype(np.int32),
            y_intensity=d["y_intensity"].astype(np.float32),
            is_baseline_window=d["is_baseline_window"].astype(bool),
            window_start_sec=d["window_start_sec"].astype(np.float32),
            ecg_hr_bpm=d["ecg_hr_bpm"].astype(np.float32),
            is_real=d["is_real"].astype(bool),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract wrist signals and 60s features.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--wesad-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg["experiment"]["seed"]))
    interim_dir = Path(cfg["paths"]["interim_dir"])

    cache_file = interim_dir / (
        "windowed_wesad_only.npz" if args.wesad_only else "windowed_combined.npz"
    )
    if cache_file.exists() and not args.force:
        ds = load_windowed_cache(cache_file)
        print(f"Loaded cached windowed dataset ({len(ds.y_stress)} windows) from {cache_file}")
        return

    subjects: list[SubjectRecord] = []
    print("Loading WESAD subjects...", flush=True)
    wesad_subjs = load_wesad_subjects(
        cfg["paths"]["wesad_source"], cache_dir=interim_dir / "wesad"
    )
    print(f"  Loaded {len(wesad_subjs)} WESAD subjects.", flush=True)
    subjects.extend(wesad_subjs)

    if not args.wesad_only:
        print("Loading PPG-DaLiA subjects...", flush=True)
        dalia_subjs = load_ppg_dalia_subjects(
            cfg["paths"]["ppg_dalia_source"], cache_dir=interim_dir / "ppg_dalia"
        )
        print(f"  Loaded {len(dalia_subjs)} PPG-DaLiA subjects.", flush=True)
        subjects.extend(dalia_subjs)

    print("Filtering, windowing (60s/5s), and extracting BVP/EDA/TEMP/ACC features...", flush=True)
    ds = build_windowed_dataset(subjects, cfg)
    save_windowed_cache(ds, cache_file)

    # Summarize dataset statistics
    summary = {
        "n_total_windows": int(len(ds.y_stress)),
        "n_subjects": int(len(np.unique(ds.subject_ids))),
        "datasets": {
            str(k): int(np.sum(ds.dataset_ids == k)) for k in np.unique(ds.dataset_ids)
        },
        "conditions": {
            f"{ds_id}:{cond}": int(np.sum((ds.dataset_ids == ds_id) & (ds.condition_names == cond)))
            for ds_id in np.unique(ds.dataset_ids)
            for cond in np.unique(ds.condition_names[ds.dataset_ids == ds_id])
        },
        "mean_sqi": float(np.mean(ds.sqi_scores)),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
