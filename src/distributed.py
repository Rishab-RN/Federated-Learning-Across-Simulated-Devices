"""One step or round. All gradients use the shared mean-loss convention."""
import numpy as np
from .model import loss_gradient
from gradient_descent_study import partitions


def partition(y, m, kind, seed):
    if not 1 <= m <= len(y):
        raise ValueError("Need at least one image per client")
    if kind in ("iid", "label-skew"):
        return partitions(y, m, kind, seed)
    rng = np.random.default_rng(seed)
    if kind == "unequal":
        sizes = 1 + rng.multinomial(len(y)-m, rng.dirichlet(np.ones(m)))
        return np.split(rng.permutation(len(y)), sizes.cumsum()[:-1])
    if not kind.startswith("dir-"):
        raise ValueError(kind)
    alpha = float(kind[4:])
    # Reserve one uniform sample per client to avoid conditioning on nonempty draws.
    order = rng.permutation(len(y))
    pieces = [[i] for i in order[:m]]
    rest = order[m:]
    for label in np.unique(y):
        ids = rest[y[rest] == label]
        sizes = rng.multinomial(len(ids), rng.dirichlet(np.full(m, alpha)))
        for p, block in zip(pieces, np.split(ids, sizes.cumsum()[:-1])):
            p.extend(block)
    return [np.asarray(p) for p in pieces]


def batches(n, b, rng, mode="replace"):
    if min(n, b) < 1 or (mode != "replace" and b > n):
        raise ValueError("Invalid batch size")
    while True:
        if mode == "shuffle":
            order = rng.permutation(n)
            for i in range(0, n, b):
                yield order[i:i+b]
        elif mode in ("replace", "subset"):
            yield rng.choice(n, b, replace=mode == "replace")
        else:
            raise ValueError(mode)


def sgd(x, y, w, penalty, eta, ids, owner=None):
    if owner is None:
        return w - eta*loss_gradient(x[ids], y[ids], w, penalty)[1], 0
    # Reduce the same global draw, including duplicate images.
    participants = owner[ids]
    active = np.unique(participants)
    g = np.zeros_like(w)
    for c in active:
        block = ids[participants == c]
        g += (len(block)/len(ids))*loss_gradient(x[block], y[block], w, penalty)[1]
    return w - eta*g, len(active)


def fedavg(x, y, w, penalty, eta, groups, rng, k=1, batch=None, active=None):
    m = len(groups)
    a = m if active is None else active
    if not 1 <= a <= m or k < 1 or (batch is not None and batch < 1):
        raise ValueError("Invalid participation, local steps or batch size")
    clients = range(m) if a == m else rng.choice(m, a, replace=False)
    delta = np.zeros_like(w)
    work = 0
    for c in clients:
        ids = groups[c]
        local = w
        if batch is None:
            xx, yy = x[ids], y[ids]
        for _ in range(k):
            if batch is not None:
                draw = rng.choice(ids, batch)
                xx, yy = x[draw], y[draw]
            local = local - eta*loss_gradient(xx, yy, local, penalty)[1]
            work += len(yy)
        # Inverse inclusion probability on deltas keeps unequal clients unbiased.
        delta += (m/a * len(ids)/len(y))*(local-w)
    return w + delta, work
