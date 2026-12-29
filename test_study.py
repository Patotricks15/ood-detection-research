import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import score_ood


class ResearchPrimitiveTests(unittest.TestCase):
    def test_ood_threshold_uses_validation_only(self):
            result = score_ood(np.array([0.7, 0.8, 0.9]), np.array([0.8, 0.9]), np.array([0.1, 0.2]))
            self.assertEqual(result["auroc"], 1.0)
            self.assertEqual(result["test_ood_accept_rate"], 0.0)
            self.assertAlmostEqual(result["threshold_validation_5pct"], 0.71)


if __name__ == "__main__":
    unittest.main()
