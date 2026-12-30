import unittest

import numpy as np

from expanded_study import bootstrap_difference, confidence
from study import score_ood


class ExpandedStudyTests(unittest.TestCase):
    def test_confidence_direction_and_unknown_method(self):
        logits = np.array([[3.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        self.assertGreater(confidence(logits, "max_softmax")[0],
                           confidence(logits, "max_softmax")[1])
        self.assertGreater(confidence(logits, "negative_energy")[0],
                           confidence(logits, "negative_energy")[1])
        with self.assertRaises(ValueError):
            confidence(logits, "unknown")

    def test_paired_bootstrap_and_validation_threshold(self):
        validation = np.array([0.6, 0.8, 1.0])
        id_scores = np.array([0.7, 0.9, 0.8])
        ood_scores = np.array([0.1, 0.2, 0.3])
        result = score_ood(validation, id_scores, ood_scores)
        self.assertAlmostEqual(result["threshold_validation_5pct"], 0.62)
        self.assertEqual(result["auroc"], 1.0)
        self.assertEqual(result["test_ood_accept_rate"], 0.0)
        self.assertEqual(bootstrap_difference(id_scores, ood_scores, id_scores,
                                              ood_scores, iterations=10), [0.0, 0.0])
        with self.assertRaises(ValueError):
            bootstrap_difference(id_scores, ood_scores, id_scores[:-1], ood_scores)

    def test_paired_bootstrap_reproducible(self):
        a = np.array([0.1, 0.6, 0.9])
        b = np.array([0.2, 0.4, 0.8])
        first = bootstrap_difference(a, b, b, a, iterations=30, seed=7)
        self.assertEqual(first, bootstrap_difference(a, b, b, a, iterations=30, seed=7))
        self.assertLessEqual(first[0], first[1])


if __name__ == "__main__":
    unittest.main()
