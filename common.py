"""Shared deterministic data loading, metrics and result handling."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
SEED = 2026
HASHES = {
    "cifar-train.parquet": "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    "cifar-test.parquet": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    "svhn-test.parquet": "d192ecc88ace148c87b907b11c7372647d09f3552ecf937021d8336be2efdbde",
}


def checked_path(name: str) -> Path:
    path = DATA / name
    expected = HASHES[name]
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def sample_indices(labels: np.ndarray, count: int, seed: int = SEED) -> np.ndarray:
    if not 0 < count <= len(labels):
        raise ValueError(f"Invalid sample size {count} of {len(labels)}")
    if count == len(labels):
        return np.arange(count)
    _, selected = train_test_split(np.arange(len(labels)), test_size=count, stratify=labels, random_state=seed)
    return np.sort(selected)


def images(name: str, column: str, count: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_parquet(checked_path(name))
    labels = frame["label"].to_numpy(dtype=np.int64)
    indices = sample_indices(labels, count, seed)
    arrays = []
    for cell in frame[column].iloc[indices]:
        with Image.open(io.BytesIO(cell["bytes"])) as image:
            arrays.append(np.asarray(image, dtype=np.uint8))
    return np.stack(arrays), labels[indices]


def ece_binary(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y)
    p = np.asarray(p)
    if (y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p) or bins < 1
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid binary observations")
    bin_id = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(np.mean(bin_id == i) * abs(np.mean(p[bin_id == i]) - np.mean(y[bin_id == i]))
                     for i in range(bins) if np.any(bin_id == i)))


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "nll": float(log_loss(y, np.column_stack((1 - p, p)), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece_10": ece_binary(y, p),
    }


def har() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = checked_path("har.zip")
    with zipfile.ZipFile(path) as outer, zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as archive:
        def array(split: str, name: str) -> np.ndarray:
            member = f"UCI HAR Dataset/{split}/{name}_{split}.txt"
            with archive.open(member) as handle:
                return np.loadtxt(handle)

        return (array("train", "X"), array("train", "y").astype(int) - 1,
                array("train", "subject").astype(int), array("test", "X"),
                array("test", "y").astype(int) - 1, array("test", "subject").astype(int))


def save_result(name: str, result: dict, root: Path = RESULTS) -> Path:
    folder = root / name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Result directory is not empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return folder
