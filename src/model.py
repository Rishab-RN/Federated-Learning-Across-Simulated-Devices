"""Multinomial logistic regression. Rows are samples; columns of W are classes."""

import numpy as np


def log_probabilities(x, weights):
    scores = x @ weights
    shifted = scores - scores.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def loss_gradient(x, labels, weights, penalty):
    log_probs = log_probabilities(x, weights)
    rows = np.arange(len(x))
    loss = -log_probs[rows, labels].mean() + penalty * np.sum(weights**2) / 2
    errors = np.exp(log_probs)
    errors[rows, labels] -= 1
    gradient = (x.T @ errors) / len(x) + penalty * weights
    return float(loss), gradient


def hessian_vector(x, weights, direction, penalty):
    """Apply the Hessian to a weight-shaped direction without forming the Hessian."""
    probabilities = np.exp(log_probabilities(x, weights))
    score_change = x @ direction
    weighted_mean = (probabilities * score_change).sum(axis=1, keepdims=True)
    change = probabilities * (score_change - weighted_mean)
    return (x.T @ change) / len(x) + penalty * direction
