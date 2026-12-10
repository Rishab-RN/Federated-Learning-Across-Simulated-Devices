import unittest

import numpy as np

from gradient_descent_study import aggregate, curvature_bound, partitions
from src.model import dual_lower_bound, hessian_vector, loss_gradient


class StudyChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(23, 4))
        self.y = np.arange(23) % 3
        self.w = rng.normal(size=(4, 3))

    def test_synchronous_update_matches_pooled_for_both_splits(self):
        for split in ["iid", "label-skew"]:
            ids = partitions(self.y, 5, split, 7)
            np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(self.y)))
            groups = [(self.x[i], self.y[i]) for i in ids]
            w = self.w.copy()
            v = w.copy()
            for _ in range(4):
                w -= .2 * aggregate(groups, w, .3)
                v -= .2 * loss_gradient(self.x, self.y, v, .3)[1]
            np.testing.assert_allclose(w, v, atol=1e-13)

    def test_curvature_bounds_and_certificate(self):
        penalty = .2
        value, grad = loss_gradient(self.x, self.y, self.w, penalty)
        dual = dual_lower_bound(self.x, self.y, self.w, penalty)
        self.assertAlmostEqual(value-dual, np.sum(grad**2)/(2*penalty), places=12)
        directions = np.eye(self.w.size).reshape((-1, *self.w.shape))
        hessian = np.stack([hessian_vector(self.x, self.w, v, penalty).ravel()
                            for v in directions], axis=1)
        eigenvalues = np.linalg.eigvalsh(hessian)
        self.assertAlmostEqual(eigenvalues[0], penalty)
        self.assertLessEqual(eigenvalues[-1], curvature_bound(self.x, penalty)+1e-12)
