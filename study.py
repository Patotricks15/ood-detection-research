"""Out-of-Distribution Detection on CIFAR-10 and SVHN: reproducible research pilot."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import RESULTS, SEED, images, save_result


class CifarNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


def tensor_images(images_array: np.ndarray) -> torch.Tensor:
    if images_array.ndim != 4 or images_array.shape[-1] != 3:
        raise ValueError(f"Expected NHWC RGB images, got {images_array.shape}")
    return torch.from_numpy(images_array.copy()).permute(0, 3, 1, 2).float() / 255


def rotate_batch(batch: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    radians = angles * (torch.pi / 180)
    cos = radians.cos()
    sin = radians.sin()
    theta = torch.zeros((len(batch), 2, 3), dtype=batch.dtype, device=batch.device)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def train_model(x: torch.Tensor, y: np.ndarray, augmented: bool, epochs: int) -> CifarNet:
    torch.manual_seed(SEED)
    model = CifarNet()
    loader = DataLoader(TensorDataset(x, torch.from_numpy(y)), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            if augmented:
                angles = (torch.rand(len(xb)) * 40) - 20
                xb = rotate_batch(xb, angles)
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        print(f"augmented={augmented} epoch={epoch + 1}/{epochs}", flush=True)
    return model.eval()


def infer(model: CifarNet, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    logits, features = [], []
    with torch.inference_mode():
        for batch in x.split(128):
            latent = model.encoder(batch)
            logits.append(model.classifier(latent).numpy())
            features.append(latent.numpy())
    return np.concatenate(logits), np.concatenate(features)


def score_ood(id_val: np.ndarray, id_test: np.ndarray, ood: np.ndarray) -> dict:
    labels = np.r_[np.ones(len(id_test)), np.zeros(len(ood))]
    scores = np.r_[id_test, ood]
    threshold = float(np.quantile(id_val, 0.05))
    return {"auroc": float(roc_auc_score(labels, scores)),
            "aupr_id": float(average_precision_score(labels, scores)),
            "threshold_validation_5pct": threshold,
            "test_id_accept_rate": float(np.mean(id_test >= threshold)),
            "test_ood_accept_rate": float(np.mean(ood >= threshold))}


def run_ood(model: CifarNet, x_val: np.ndarray, x_test: np.ndarray, svhn: np.ndarray, output: Path) -> None:
    val, _ = infer(model, tensor_images(x_val))
    test, _ = infer(model, tensor_images(x_test))
    ood, _ = infer(model, tensor_images(svhn))
    def scores(logits: np.ndarray, mode: str) -> np.ndarray:
        values = torch.from_numpy(logits)
        if mode == "max_softmax":
            return values.softmax(-1).max(-1).values.numpy()
        if mode == "negative_energy":
            return values.logsumexp(-1).numpy()
        raise ValueError(f"Unknown score: {mode}")
    results = {mode: score_ood(scores(val, mode), scores(test, mode), scores(ood, mode))
               for mode in ("max_softmax", "negative_energy")}
    folder = save_result("24-ood-detection", {"in_distribution": "CIFAR-10",
        "out_of_distribution": "SVHN cropped digits", "validation_id": len(val), "test_id": len(test),
        "test_ood": len(ood), "scores": results,
        "notes": "Threshold set only from ID validation; ID and OOD are sampled equally for AUPR."}, output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mode in zip(axes, ("max_softmax", "negative_energy"), strict=True):
        ax.hist(scores(test, mode), bins=30, density=True, alpha=0.6, label="CIFAR-10 test")
        ax.hist(scores(ood, mode), bins=30, density=True, alpha=0.6, label="SVHN test")
        ax.axvline(results[mode]["threshold_validation_5pct"], color="black", linestyle="--",
                   label="ID validation 5% threshold")
        ax.set(xlabel="ID confidence score", ylabel="Density",
               title=f"{mode}, AUROC={results[mode]['auroc']:.3f}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-Distribution Detection on CIFAR-10 and SVHN")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    folder = args.output / "24-ood-detection"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):

        x, y = images("cifar-train.parquet", "img", 4000)
        x_test, y_test = images("cifar-test.parquet", "img", 800)
        x_train, x_val, y_train, _ = train_test_split(x, y, test_size=600, stratify=y, random_state=SEED)
        train_tensor = tensor_images(x_train)

        x_ood, _ = images("svhn-test.parquet", "image", 800)
        model = train_model(train_tensor, y_train, False, args.epochs)
        run_ood(model, x_val, x_test, x_ood, args.output)


if __name__ == "__main__":
    main()
