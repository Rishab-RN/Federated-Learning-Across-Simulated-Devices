"""Centralised full-gradient descent with a fixed step size."""

import numpy as np

from .model import loss_gradient


def train(x, labels, classes, penalty, step_size, max_steps, tolerance):
    if x.ndim != 2 or not len(x) or labels.shape != (len(x),):
        raise ValueError("Expected a nonempty feature matrix and one label per row")
    if classes < 2 or labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= classes:
        raise ValueError("Labels must be integer class indices")
    if not np.all(np.isfinite([penalty, step_size, tolerance])):
        raise ValueError("Solver settings must be finite")
    if penalty <= 0 or step_size <= 0 or tolerance < 0 or max_steps < 0:
        raise ValueError("Check penalty, step size, tolerance and step budget")

    weights = np.zeros((x.shape[1], classes), dtype=np.float64)
    history = []
    for step in range(max_steps + 1):
        objective, gradient = loss_gradient(x, labels, weights, penalty)
        norm = float(np.linalg.norm(gradient))
        if not np.isfinite(objective) or not np.isfinite(norm):
            raise FloatingPointError(f"Nonfinite objective or gradient at step {step}")
        history.append((step, objective, norm))
        if norm <= tolerance:
            return weights, history, "gradient_tolerance"
        if step < max_steps:
            weights -= step_size * gradient
    return weights, history, "step_budget"
