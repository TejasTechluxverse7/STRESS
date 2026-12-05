"""Memory-safe WESAD dataset loader supporting direct ZIP streaming and compact NPZ caching."""

from __future__ import annotations

import gc
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .schema import SubjectRecord


def _downsample_labels_700_to_4hz(labels_700: np.ndarray, n_4hz: int) -> np.ndarray:
    """Downsample 700 Hz integer protocol labels to 4 Hz using 175-sample majority vote."""
    usable = n_4hz * 175
    blocks = labels_700[:usable].reshape(n_4hz, 175)
    # Fast mode for small non-negative integer labels (0..7)
    out = np.empty(n_4hz, dtype=np.int16)
    for i in range(n_4hz):
        row = blocks[i]
        if row[0] == row[-1] and np.all(row == row[0]):
            out[i] = row[0]
        else:
            vals, counts = np.unique(row, return_counts=True)
            out[i] = int(vals[np.argmax(counts)])
    return out


def _parse_wesad_readme(text: str) -> dict[str, Any]:
    """Extract subject metadata fields from WESAD S*_readme.txt."""
    meta: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if ":" in line and not line.startswith("#"):
            key, val = line.split(":", 1)
            key_norm = key.strip().lower().replace(" ", "_")
            meta[key_norm] = val.strip()
    return meta


def _convert_e4_acc_to_g(acc: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert Empatica E4 raw accelerometer counts (1/64 g) to physical g units."""
    acc = np.asarray(acc, dtype=np.float32).reshape(-1, 3)
    norms = np.linalg.norm(acc, axis=1)
    med_norm = float(np.median(norms))
    if med_norm > 16.0:
        return (acc / 64.0).astype(np.float32), 64.0
    return acc, 1.0


def _subject_from_pickle_dict(
    data: dict[str, Any],
    subj_code: str,
    meta: dict[str, Any] | None = None,
) -> SubjectRecord:
    """Convert a loaded WESAD pickle dictionary into a SubjectRecord."""
    wrist = data["signal"]["wrist"]
    bvp = np.asarray(wrist["BVP"], dtype=np.float32).reshape(-1)
    acc_raw = np.asarray(wrist["ACC"], dtype=np.float32).reshape(-1, 3)
    eda = np.asarray(wrist["EDA"], dtype=np.float32).reshape(-1)
    temp = np.asarray(wrist["TEMP"], dtype=np.float32).reshape(-1)
    labels_700 = np.asarray(data["label"], dtype=np.int16).reshape(-1)

    t_sec = min(
        len(bvp) // 64,
        len(acc_raw) // 32,
        len(eda) // 4,
        len(temp) // 4,
        len(labels_700) // 700,
    )
    bvp = bvp[: t_sec * 64]
    acc, scale = _convert_e4_acc_to_g(acc_raw[: t_sec * 32])
    eda = eda[: t_sec * 4]
    temp = temp[: t_sec * 4]
    label_4hz = _downsample_labels_700_to_4hz(labels_700[: t_sec * 700], t_sec * 4)

    return SubjectRecord(
        dataset="wesad",
        subject_id=f"wesad_{subj_code}",
        bvp=bvp,
        acc=acc,
        eda=eda,
        temp=temp,
        label_4hz=label_4hz,
        duration_sec=float(t_sec),
        bvp_hz=64,
        acc_hz=32,
        eda_hz=4,
        temp_hz=4,
        acc_unit_scale=scale,
        ecg_hr_2s=None,
        meta=meta or {},
    )


def _save_cached_subject(rec: SubjectRecord, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{rec.subject_id}.npz"
    meta_path = cache_dir / f"{rec.subject_id}_meta.json"
    np.savez_compressed(
        npz_path,
        bvp=rec.bvp,
        acc=rec.acc,
        eda=rec.eda,
        temp=rec.temp,
        label_4hz=rec.label_4hz,
        duration_sec=np.array([rec.duration_sec], dtype=np.float64),
        acc_unit_scale=np.array([rec.acc_unit_scale], dtype=np.float32),
    )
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


def _load_cached_subject(npz_path: Path, meta_path: Path) -> SubjectRecord:
    with np.load(npz_path) as d:
        bvp = d["bvp"].astype(np.float32)
        acc = d["acc"].astype(np.float32)
        eda = d["eda"].astype(np.float32)
        temp = d["temp"].astype(np.float32)
        label_4hz = d["label_4hz"].astype(np.int16)
        duration_sec = float(d["duration_sec"][0])
        acc_unit_scale = float(d["acc_unit_scale"][0])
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
        meta=meta_json.get("meta", {}),
    )


def _sort_subject_key(code: str) -> tuple[int, str]:
    digits = "".join(ch for ch in code if ch.isdigit())
    return (int(digits) if digits else 999, code)


def load_wesad_subjects(
    source_path: str | Path,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
) -> list[SubjectRecord]:
    """Load all WESAD subjects from WESAD.zip or extracted WESAD directory.

    Only wrist-wearable Empatica E4 channels (BVP, ACC, EDA, TEMP) and protocol
    labels are retained, avoiding multi-gigabyte disk expansion.
    """
    source = Path(source_path)
    cache = Path(cache_dir) if cache_dir is not None else None

    # Fast path: check if full cached WESAD subjects exist (15 standard WESAD subjects)
    if use_cache and cache is not None and cache.exists():
        cached_npz = sorted(cache.glob("wesad_S*.npz"), key=lambda p: _sort_subject_key(p.stem))
        if len(cached_npz) >= 15:
            records = []
            for npz_p in cached_npz:
                meta_p = cache / f"{npz_p.stem}_meta.json"
                if meta_p.exists():
                    records.append(_load_cached_subject(npz_p, meta_p))
            if len(records) == len(cached_npz):
                return records

    records: list[SubjectRecord] = []

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            pkl_entries = [n for n in zf.namelist() if n.endswith(".pkl") and "/S" in n]
            pkl_entries.sort(key=lambda n: _sort_subject_key(Path(n).stem))
            for entry in pkl_entries:
                subj_code = Path(entry).stem
                if use_cache and cache is not None:
                    npz_p = cache / f"wesad_{subj_code}.npz"
                    meta_p = cache / f"wesad_{subj_code}_meta.json"
                    if npz_p.exists() and meta_p.exists():
                        records.append(_load_cached_subject(npz_p, meta_p))
                        continue

                readme_entry = entry.replace(f"{subj_code}.pkl", f"{subj_code}_readme.txt")
                meta: dict[str, Any] = {}
                if readme_entry in zf.namelist():
                    meta = _parse_wesad_readme(
                        zf.read(readme_entry).decode("utf-8", errors="replace")
                    )

                with zf.open(entry, "r") as f:
                    data = pickle.load(f, encoding="latin1")
                rec = _subject_from_pickle_dict(data, subj_code, meta=meta)
                del data
                gc.collect()
                if use_cache and cache is not None:
                    _save_cached_subject(rec, cache)
                records.append(rec)
    elif source.is_dir():
        pkl_paths = sorted(
            source.rglob("S*.pkl"), key=lambda p: _sort_subject_key(p.stem)
        )
        for pkl_path in pkl_paths:
            subj_code = pkl_path.stem
            if use_cache and cache is not None:
                npz_p = cache / f"wesad_{subj_code}.npz"
                meta_p = cache / f"wesad_{subj_code}_meta.json"
                if npz_p.exists() and meta_p.exists():
                    records.append(_load_cached_subject(npz_p, meta_p))
                    continue

            readme_path = pkl_path.with_name(f"{subj_code}_readme.txt")
            meta = {}
            if readme_path.exists():
                meta = _parse_wesad_readme(readme_path.read_text(encoding="utf-8", errors="replace"))
            with open(pkl_path, "rb") as f:
                data = pickle.load(f, encoding="latin1")
            rec = _subject_from_pickle_dict(data, subj_code, meta=meta)
            del data
            gc.collect()
            if use_cache and cache is not None:
                _save_cached_subject(rec, cache)
            records.append(rec)
    else:
        raise FileNotFoundError(f"WESAD dataset not found at: {source}")

    return records
