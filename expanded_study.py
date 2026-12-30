"""Multi-seed, fixed-split extension of the CIFAR-10 OOD pilot."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import HASHES, SEED, images
from study import CifarNet, infer, score_ood, tensor_images

METHODS = ("max_softmax", "negative_energy")
SEEDS = (11, 23, 37, 53, 71)


def confidence(logits: np.ndarray, method: str) -> np.ndarray:
    values = torch.from_numpy(logits)
    if method == "max_softmax":
        return values.softmax(-1).max(-1).values.numpy()
    if method == "negative_energy":
        return values.logsumexp(-1).numpy()
    raise ValueError(f"Unknown method: {method}")


def bootstrap_difference(id_a: np.ndarray, ood_a: np.ndarray, id_b: np.ndarray,
                         ood_b: np.ndarray, iterations: int = 1000,
                         seed: int = 2026) -> list[float]:
    """Paired, stratified test-example bootstrap for AUROC(A)-AUROC(B)."""
    if iterations < 1 or len(id_a) == 0 or len(ood_a) == 0:
        raise ValueError("Bootstrap requires nonempty samples and positive iterations")
    if len(id_a) != len(id_b) or len(ood_a) != len(ood_b):
        raise ValueError("Paired scores must have matching lengths")
    rng = np.random.default_rng(seed)
    labels = np.r_[np.ones(len(id_a)), np.zeros(len(ood_a))]
    differences = []
    for _ in range(iterations):
        i = rng.integers(0, len(id_a), len(id_a))
        j = rng.integers(0, len(ood_a), len(ood_a))
        differences.append(roc_auc_score(labels, np.r_[id_a[i], ood_a[j]]) -
                           roc_auc_score(labels, np.r_[id_b[i], ood_b[j]]))
    return [float(v) for v in np.percentile(differences, [2.5, 97.5])]


def train(x: torch.Tensor, y: np.ndarray, seed: int, epochs: int) -> CifarNet:
    torch.manual_seed(seed)
    model = CifarNet()
    loader = DataLoader(TensorDataset(x, torch.from_numpy(y)), batch_size=128,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        print(f"seed={seed} epoch={epoch + 1}/{epochs}", flush=True)
    return model.eval()


def plot_results(runs: list[dict], arrays: dict[str, np.ndarray], folder: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, dataset in enumerate(("svhn", "uniform_noise")):
        ax = axes[0, col]
        for method in METHODS:
            for idx, run in enumerate(runs):
                seed = run["seed"]
                id_scores = arrays[f"{seed}_test_{method}"]
                ood_scores = arrays[f"{seed}_{dataset}_{method}"]
                fpr, tpr, _ = roc_curve(np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))],
                                         np.r_[id_scores, ood_scores])
                ax.plot(fpr, tpr, color=("C0" if method == METHODS[0] else "C1"),
                        alpha=0.35, label=method if idx == 0 else None)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set(title=dataset.replace("_", " "), xlabel="OOD false acceptance rate",
               ylabel="ID true acceptance rate", xlim=(0, 1), ylim=(0, 1))
        ax.legend()
        ax = axes[1, col]
        for index, method in enumerate(METHODS):
            ys = [run["ood"][dataset][method]["test_ood_accept_rate"] for run in runs]
            ax.scatter(np.full(len(ys), index), ys, alpha=0.8)
            ax.plot([index - 0.15, index + 0.15], [np.mean(ys)] * 2, color="black")
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=10)
        ax.set(title="OOD acceptance at ID validation 5% threshold",
               ylabel="OOD acceptance rate", ylim=(0, 1))
    fig.suptitle("Fixed test sets; each line / point is one independently trained model")
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/expanded"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.threads <= 3 or args.bootstrap < 1:
        parser.error("epochs and bootstrap must be positive; threads must be between 1 and 3")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        x, y = images("cifar-train.parquet", "img", 4000)
        x_test, y_test = images("cifar-test.parquet", "img", 800)
        x_train, x_val, y_train, _ = train_test_split(
            x, y, test_size=600, stratify=y, random_state=SEED)
        x_svhn, _ = images("svhn-test.parquet", "image", 800)
        x_noise = np.random.default_rng(SEED).integers(
            0, 256, size=x_test.shape, dtype=np.uint8)
        tensors = {"val": tensor_images(x_val), "test": tensor_images(x_test),
                   "svhn": tensor_images(x_svhn), "uniform_noise": tensor_images(x_noise)}
        train_tensor = tensor_images(x_train)
        arrays = {"test_labels": y_test}
        runs = []
        for seed in SEEDS:
            model = train(train_tensor, y_train, seed, args.epochs)
            logits = {name: infer(model, tensor)[0] for name, tensor in tensors.items()}
            arrays[f"{seed}_test_predictions"] = logits["test"].argmax(axis=1)
            for name, values in logits.items():
                for method in METHODS:
                    arrays[f"{seed}_{name}_{method}"] = confidence(values, method)
            run = {"seed": seed, "test_accuracy": float(
                np.mean(arrays[f"{seed}_test_predictions"] == y_test)), "ood": {}}
            for dataset in ("svhn", "uniform_noise"):
                result = {method: score_ood(arrays[f"{seed}_val_{method}"],
                                             arrays[f"{seed}_test_{method}"],
                                             arrays[f"{seed}_{dataset}_{method}"])
                          for method in METHODS}
                result["paired_auroc_difference_energy_minus_softmax"] = (
                    result["negative_energy"]["auroc"] - result["max_softmax"]["auroc"])
                result["paired_bootstrap_95pct_ci"] = bootstrap_difference(
                    arrays[f"{seed}_test_negative_energy"], arrays[f"{seed}_{dataset}_negative_energy"],
                    arrays[f"{seed}_test_max_softmax"], arrays[f"{seed}_{dataset}_max_softmax"],
                    args.bootstrap, SEED)
                run["ood"][dataset] = result
            runs.append(run)
        metadata = {
            "protocol": {"split_seed": SEED, "model_seeds": list(SEEDS), "train": len(x_train),
                         "validation_id": len(x_val), "test_id": len(x_test),
                         "test_ood_per_dataset": len(x_svhn), "epochs": args.epochs,
                         "batch_size": 128, "optimizer": "Adam", "learning_rate": 0.001,
                         "threads": args.threads, "bootstrap_iterations": args.bootstrap,
                         "bootstrap_seed": SEED, "noise": "independent discrete uniform RGB pixels 0..255",
                         "threshold": "5th percentile of ID validation scores; accept >= threshold",
                         "positive_class": "ID; higher score means more ID-like",
                         "input_sha256": HASHES},
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "torch": torch.__version__, "numpy": np.__version__,
                            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                            "matplotlib": matplotlib.__version__},
            "runs": runs}
        np.savez_compressed(args.output / "scores.npz", **arrays)
        (args.output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        plot_results(runs, arrays, args.output)


if __name__ == "__main__":
    main()
