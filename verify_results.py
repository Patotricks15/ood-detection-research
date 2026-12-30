"""Recompute published point estimates from saved per-example scores."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def verify(folder: Path) -> None:
    summary = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "scores.npz", allow_pickle=False) as scores:
        for run in summary["runs"]:
            seed = run["seed"]
            accuracy = np.mean(scores[f"{seed}_test_predictions"] == scores["test_labels"])
            np.testing.assert_allclose(accuracy, run["test_accuracy"], rtol=0, atol=1e-12)
            for dataset, methods in run["ood"].items():
                for method in ("max_softmax", "negative_energy"):
                    val = scores[f"{seed}_val_{method}"]
                    test = scores[f"{seed}_test_{method}"]
                    ood = scores[f"{seed}_{dataset}_{method}"]
                    labels = np.r_[np.ones(len(test)), np.zeros(len(ood))]
                    values = np.r_[test, ood]
                    threshold = np.quantile(val, 0.05)
                    expected = {
                        "auroc": roc_auc_score(labels, values),
                        "aupr_id": average_precision_score(labels, values),
                        "threshold_validation_5pct": threshold,
                        "test_id_accept_rate": np.mean(test >= threshold),
                        "test_ood_accept_rate": np.mean(ood >= threshold),
                    }
                    for key, value in expected.items():
                        np.testing.assert_allclose(value, methods[method][key], rtol=0, atol=1e-12)
                difference = methods["negative_energy"]["auroc"] - methods["max_softmax"]["auroc"]
                np.testing.assert_allclose(
                    difference, methods["paired_auroc_difference_energy_minus_softmax"],
                    rtol=0, atol=1e-12)
    print("All saved point estimates match the per-example scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
