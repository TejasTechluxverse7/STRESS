"""Memory-safe PPG-DaLiA dataset loader supporting direct ZIP streaming and NPZ caching."""

from __future__ import annotations

import gc
import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .schema import SubjectRecord
from .wesad_loader import _convert_e4_acc_to_g, _sort_subject_key


def _sanitize_meta(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_meta(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_meta(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


def _subject_from_dalia_dict(
    data: dict[str, Any],
    subj_code: str,
) -> SubjectRecord:
    """Convert a loaded PPG-DaLiA subject pickle dictionary into a SubjectRecord."""
    wrist = data["signal"]["wrist"]
    bvp = np.asarray(wrist["BVP"], dtype=np.float32).reshape(-1)
    acc_raw = np.asarray(wrist["ACC"], dtype=np.float32).reshape(-1, 3)
    eda = np.asarray(wrist["EDA"], dtype=np.float32).reshape(-1)
    temp = np.asarray(wrist["TEMP"], dtype=np.float32).reshape(-1)
    activity_4hz = np.asarray(data["activity"], dtype=np.int16).reshape(-1)

    t_sec = min(
        len(bvp) // 64,
        len(acc_raw) // 32,
        len(eda) // 4,
        len(temp) // 4,
        len(activity_4hz) // 4,
    )
    bvp = bvp[: t_sec * 64]
    acc, scale = _convert_e4_acc_to_g(acc_raw[: t_sec * 32])
    eda = eda[: t_sec * 4]
    temp = temp[: t_sec * 4]
    activity_4hz = activity_4hz[: t_sec * 4]

    ecg_hr = None
    if "label" in data and data["label"] is not None:
        ecg_hr = np.asarray(data["label"], dtype=np.float32).reshape(-1)

    meta = _sanitize_meta(data.get("questionnaire", {}))

    return SubjectRecord(
        dataset="ppg_dalia",
        subject_id=f"dalia_{subj_code}",
        bvp=bvp,
        acc=acc,
        eda=eda,
        temp=temp,
        label_4hz=activity_4hz,
        duration_sec=float(t_sec),
        bvp_hz=64,
        acc_hz=32,
        eda_hz=4,
        temp_hz=4,
        acc_unit_scale=scale,
        ecg_hr_2s=ecg_hr,
        meta=meta if isinstance(meta, dict) else {"raw_meta": meta},
    )


def _save_cached_dalia(rec: SubjectRecord, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{rec.subject_id}.npz"
    meta_path = cache_dir / f"{rec.subject_id}_meta.json"
    arrays: dict[str, np.ndarray] = {
        "bvp": rec.bvp,
        "acc": rec.acc,
        "eda": rec.eda,
        "temp": rec.temp,
        "label_4hz": rec.label_4hz,
        "duration_sec": np.array([rec.duration_sec], dtype=np.float64),
        "acc_unit_scale": np.array([rec.acc_unit_scale], dtype=np.float32),
    }
    if rec.ecg_hr_2s is not None:
        arrays["ecg_hr_2s"] = rec.ecg_hr_2s
    np.savez_compressed(npz_path, **arrays)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": rec.dataset,
                "subject_id": rec.subject_id,
                "duration_sec": rec.duration_sec,
                "acc_unit_scale": rec.acc_unit_scale,
                "meta": rec.meta,
            },
            f,
            indent=2,
        )


def _load_cached_dalia(npz_path: Path, meta_path: Path) -> SubjectRecord:
    with np.load(npz_path) as d:
        bvp = d["bvp"].astype(np.float32)
        acc = d["acc"].astype(np.float32)
        eda = d["eda"].astype(np.float32)
        temp = d["temp"].astype(np.float32)
        label_4hz = d["label_4hz"].astype(np.int16)
        duration_sec = float(d["duration_sec"][0])
        acc_unit_scale = float(d["acc_unit_scale"][0])
        ecg_hr_2s = d["ecg_hr_2s"].astype(np.float32) if "ecg_hr_2s" in d.files else None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_json = json.load(f)
    return SubjectRecord(
        dataset=meta_json["dataset"],
        subject_id=meta_json["subject_id"],
        bvp=bvp,
        acc=acc,
        eda=eda,
        temp=temp,
        label_4hz=label_4hz,
        duration_sec=duration_sec,
        acc_unit_scale=acc_unit_scale,
        ecg_hr_2s=ecg_hr_2s,
        meta=meta_json.get("meta", {}),
    )


def _find_dalia_source(source_path: str | Path) -> Path:
    p = Path(source_path)
    if p.exists():
        return p
    # Also check alternate filenames in same parent directory (data.zip / PPG_FieldStudy)
    if p.parent.exists():
        for cand in ["PPG_FieldStudy.zip", "data.zip", "PPG_FieldStudy"]:
            cp = p.parent / cand
            if cp.exists():
                return cp
    raise FileNotFoundError(
        f"PPG-DaLiA dataset not found at {source_path}. "
        "Please place PPG_FieldStudy.zip or data.zip in data/raw/ppg_dalia/."
    )


def load_ppg_dalia_subjects(
    source_path: str | Path,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> list[SubjectRecord]:
    """Load PPG-DaLiA subjects from cached verified NPZ files, zip archive, or directory."""
    cache = Path(cache_dir) if cache_dir is not None else None

    if use_cache and cache is not None and cache.exists():
        cached_npz = sorted(cache.glob("dalia_S*.npz"), key=lambda p: _sort_subject_key(p.stem))
        # Load cached subjects if complete (15) or if raw zip archive is absent (e.g. partial verified extraction)
        has_raw = False
        try:
            _find_dalia_source(source_path)
            has_raw = True
        except FileNotFoundError:
            has_raw = False
        if len(cached_npz) >= 15 or (not has_raw and len(cached_npz) > 0):
            records = []
            for npz_p in cached_npz:
                meta_p = cache / f"{npz_p.stem}_meta.json"
                if meta_p.exists():
                    records.append(_load_cached_dalia(npz_p, meta_p))
            if len(records) == len(cached_npz):
                return records

    source = _find_dalia_source(source_path)
    records: list[SubjectRecord] = []

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            names = zf.namelist()
            pkl_entries = [n for n in names if n.endswith(".pkl") and "/S" in n]
            if not pkl_entries:
                # Some UCI archives wrap PPG_FieldStudy.zip inside data.zip
                inner_zips = [n for n in names if n.endswith(".zip")]
                if inner_zips:
                    with zf.open(inner_zips[0], "r") as inner_f:
                        inner_bytes = io.BytesIO(inner_f.read())
                    with zipfile.ZipFile(inner_bytes, "r") as izf:
                        inner_pkls = sorted(
                            [n for n in izf.namelist() if n.endswith(".pkl") and "/S" in n],
                            key=lambda n: _sort_subject_key(Path(n).stem),
                        )
                        for entry in inner_pkls:
                            subj_code = Path(entry).stem
                            with izf.open(entry, "r") as f:
                                data = pickle.load(f, encoding="latin1")
                            rec = _subject_from_dalia_dict(data, subj_code)
                            del data
                            gc.collect()
                            if use_cache and cache is not None:
                                _save_cached_dalia(rec, cache)
                            records.append(rec)
                    return records

            pkl_entries.sort(key=lambda n: _sort_subject_key(Path(n).stem))
            for entry in pkl_entries:
                subj_code = Path(entry).stem
                if use_cache and cache is not None:
                    npz_p = cache / f"dalia_{subj_code}.npz"
                    meta_p = cache / f"dalia_{subj_code}_meta.json"
                    if npz_p.exists() and meta_p.exists():
                        records.append(_load_cached_dalia(npz_p, meta_p))
                        continue
                with zf.open(entry, "r") as f:
                    data = pickle.load(f, encoding="latin1")
                rec = _subject_from_dalia_dict(data, subj_code)
                del data
                gc.collect()
                if use_cache and cache is not None:
                    _save_cached_dalia(rec, cache)
                records.append(rec)
    elif source.is_dir():
        pkl_paths = sorted(source.rglob("S*.pkl"), key=lambda p: _sort_subject_key(p.stem))
        for pkl_path in pkl_paths:
            subj_code = pkl_path.stem
            if use_cache and cache is not None:
                npz_p = cache / f"dalia_{subj_code}.npz"
                meta_p = cache / f"dalia_{subj_code}_meta.json"
                if npz_p.exists() and meta_p.exists():
                    records.append(_load_cached_dalia(npz_p, meta_p))
                    continue
            with open(pkl_path, "rb") as f:
                data = pickle.load(f, encoding="latin1")
            rec = _subject_from_dalia_dict(data, subj_code)
            del data
            gc.collect()
            if use_cache and cache is not None:
                _save_cached_dalia(rec, cache)
            records.append(rec)
    else:
        raise FileNotFoundError(f"Unsupported PPG-DaLiA source: {source}")

    return records
