"""Rebuild the MNIST comparison from an NPZ archive."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data import features, load_mnist
from src.distributed import batches, fedavg, partition, sgd
from src.model import loss_gradient
from src.diagnostics import diagnostics
from gradient_descent_study import save_csv


def configurations():
    yield "gd", "iid", 10, 1, None, 10, 64
    for kind in ("iid", "label-skew"):
        yield "sgd", kind, 10, 1, 1200, 10, 64
        for m in (10, 25, 50, 75, 100):
            yield "fed", kind, m, 4, 30, m, 64
        for k in (1, 2, 8):
            yield "fed", kind, 10, k, 30, 10, 64
        yield "fed", kind, 10, 4, 30, 5, 64
        yield "fed", kind, 10, 4, 30, 10, 32
    for kind in ("dir-1", "dir-0.1", "unequal"):
        yield "fed", kind, 10, 4, 30, 10, 64
    for b in (30, 300):
        yield "sgd", "iid", 10, 1, b, 10, 64


def experiment(x, y, xt, yt, config, seed, rounds, hist):
    method, split, m, k, b, a, bits = config
    groups = partition(y, m, split, seed)
    owner = np.empty(len(y), dtype=int)
    tv = 0.
    population = np.bincount(y, minlength=10)/len(y)
    for c, ids in enumerate(groups):
        owner[ids] = c
        counts = np.bincount(y[ids], minlength=10)
        tv += np.abs(counts-len(ids)*population).sum()/(2*len(y))
        hist[seed, split, m, c] = dict(seed=seed, split=split, clients=m, client=c,
                                         **{f"d{i}": n for i, n in enumerate(counts)})
    rng = np.random.default_rng(seed+1000)
    draws = batches(len(y), b, rng)
    w = np.zeros((785, 10), dtype=f"float{bits}")
    train = x.astype(w.dtype, copy=False)
    work = traffic = checks = 0
    elapsed = 0.
    eta = .1
    detail = m == 10 and split in ("iid", "label-skew") and bits == 64
    for r in range(rounds+1):
        if r == rounds or (detail and (r % 5 == 0 or r == 1)):
            v = w.astype(float, copy=False)
            loss, g = loss_gradient(x, y, v, .01)
            if not np.isfinite(loss):
                raise FloatingPointError(config)
            checks += len(y)
            yield dict(method=method, split=split, clients=m, active=a, k=k, batch=b or len(y),
                       bits=bits, seed=seed, eta=eta, tv=tv, round=r, accuracy=((xt@v).argmax(1)==yt).mean(),
                       objective=loss, certificate=np.sum(g*g)/.02, work=work,
                       evaluation=checks, bytes=traffic, seconds=elapsed)
        if r == rounds:
            break
        start = perf_counter()
        if method == "sgd":
            w, participants = sgd(train, y, w, .01, eta, next(draws), owner)
            cost = b
        else:
            w, cost = fedavg(train, y, w, .01, eta, groups, rng, k, b, a)
            participants = a
        elapsed += perf_counter()-start
        work += cost
        traffic += 2*participants*w.nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("data/mnist.npz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    args = p.parse_args()
    (images, y), (test, yt) = load_mnist(args.archive)
    if len(y) < 100 or args.rounds < 1:
        p.error("Use at least 100 training images and one round")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    x, xt = features(images), features(test)
    hist, rows = {}, []
    for config in configurations():
        print(config, flush=True)
        for seed in args.seeds[:1] if config[0]=="gd" else args.seeds:
            rows.extend(experiment(x, y, xt, yt, config, seed, args.rounds, hist))
    save_csv(out/"clients.csv", list(hist.values()))
    diagnostics(x, y, out, rows)
    manifest(args, len(y), len(yt))


def manifest(args, n, test_count):
    (args.output/"run.json").write_text(json.dumps(dict(args=vars(args), numpy=np.__version__,
        platform=platform.platform(), train=n, test=test_count), default=str, indent=2))


if __name__ == "__main__":
    main()
