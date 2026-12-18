"""Accelerated full gradients for a common numerical reference only."""
import numpy as np
from .model import loss_gradient, dual_lower_bound
from gradient_descent_study import curvature_bound


def solve(x, y, penalty=.01, tol=1e-6, limit=1500):
    upper = curvature_bound(x, penalty)
    q = np.sqrt(penalty / upper)
    momentum = (1-q)/(1+q)
    w = z = np.zeros((x.shape[1], 10))
    for step in range(limit + 1):
        loss, g = loss_gradient(x, y, z, penalty)
        norm = np.sqrt(np.sum(g*g))
        if norm <= tol:
            return z, dict(loss=loss, dual=dual_lower_bound(x, y, z, penalty),
                           norm=norm, L=upper, steps=step, penalty=penalty)
        new = z - g/upper
        z, w = new + momentum*(new-w), new
    raise RuntimeError("Reference tolerance not reached")
