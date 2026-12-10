import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.gd import train
from src.model import hessian_vector, log_probabilities, loss_gradient


class SoftmaxTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.x = np.column_stack([rng.normal(size=(48, 4)), np.ones(48)])
        self.y = np.tile(np.arange(3), 16)
        self.w = rng.normal(size=(5, 3))
        self.v = rng.normal(size=self.w.shape)
        self.penalty = 0.2

    def test_gradient_and_hessian_vector(self):
        h = 1e-5
        def evaluate(weights):
            return loss_gradient(self.x, self.y, weights, self.penalty)
        plus, g_plus = evaluate(self.w + h * self.v)
        minus, g_minus = evaluate(self.w - h * self.v)
        _, gradient = evaluate(self.w)
        self.assertAlmostEqual((plus - minus) / (2*h), np.sum(gradient * self.v), places=7)
        np.testing.assert_allclose(hessian_vector(self.x, self.w, self.v, self.penalty),
                                   (g_plus - g_minus) / (2*h), atol=1e-8)

    def test_extreme_scores(self):
        lp = log_probabilities(np.eye(2), np.array([[1000., -1000.], [-2000., 2000.]]))
        self.assertTrue(np.isfinite(lp).all())
        np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1)

    def test_independent_optimum(self):
        w, history, reason = train(self.x, self.y, 3, self.penalty, 0.5, 500, 1e-9)
        self.assertEqual(reason, "gradient_tolerance")
        self.assertAlmostEqual(history[0][1], np.log(3))
        self.assertLessEqual(max(np.diff([entry[1] for entry in history])), 1e-12)
        reference = LogisticRegression(C=1/(len(self.x)*self.penalty), fit_intercept=False,
                                       solver="lbfgs", tol=1e-12, max_iter=1000)
        reference.fit(self.x, self.y)
        np.testing.assert_allclose(w, reference.coef_.T, atol=1e-6)
        oracle_loss, _ = loss_gradient(self.x, self.y, reference.coef_.T, self.penalty)
        self.assertAlmostEqual(history[-1][1], oracle_loss, places=10)
