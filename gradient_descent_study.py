"""Centralised and synchronous gradient descent experiments. Run from the repository root; see README for examples."""

import argparse
import csv
import json
import platform
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data import features, load_mnist
from src.model import dual_lower_bound, hessian_vector, loss_gradient


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def curvature_bound(x, penalty):
    # The softmax covariance has row absolute sum 2*p*(1-p) <= 1/2.
    gram = x @ x.T if len(x) < x.shape[1] else x.T @ x
    return penalty + np.linalg.eigvalsh(gram)[-1] / (2 * len(x))


def local_curvature(x, w, penalty, seed):
    v = np.random.default_rng(seed).normal(size=w.shape)
    v /= np.linalg.norm(v)
    for _ in range(40):
        hv = hessian_vector(x, w, v, penalty)
        v = hv / np.linalg.norm(hv)
    hv = hessian_vector(x, w, v, penalty)
    estimate = float(np.sum(v * hv))
    return estimate, float(np.linalg.norm(hv - estimate * v))


def partitions(y, clients, split, seed):
    order = np.random.default_rng(seed).permutation(len(y))
    if split == "label-skew":
        order = order[np.argsort(y[order], kind="stable")]
    return np.array_split(order, clients)


def aggregate(shards, w, penalty):
    total = sum(len(y) for _, y in shards)
    gradient = np.zeros_like(w)
    for x, y in shards:
        _, local_gradient = loss_gradient(x, y, w, penalty)
        gradient += (len(y) / total) * local_gradient
    return gradient


def comparison(x, y, xt, yt, indices, args, output):
    # All clients participate, each at the same W. Keep evaluation outside update timing.
    shards = [(x[i], y[i]) for i in indices]
    w = np.zeros((x.shape[1], 10))
    rows = []
    elapsed = 0.0
    for r in range(args.rounds + 1):
        if r == 0 or r == args.rounds or r % args.every == 0:
            objective, gradient = loss_gradient(x, y, w, args.penalty)
            norm = float(np.linalg.norm(gradient))
            rows.append(dict(method="synchronous_full_gd", clients=len(indices), split=args.split,
                             seed=args.seed, round=r, accuracy=float(np.mean((xt @ w).argmax(1) == yt)),
                             train_objective=objective, gradient_norm=norm,
                             error_upper_bound=norm**2/(2*args.penalty),
                             train_example_gradients=r*len(x),
                             evaluation_example_gradients=(len(rows)+1)*len(x),
                             upload_bytes=r*len(indices)*w.nbytes, download_bytes=r*len(indices)*w.nbytes,
                             update_seconds=elapsed))
        if r < args.rounds:
            start = perf_counter()
            w -= args.step_size * aggregate(shards, w, args.penalty)
            elapsed += perf_counter() - start
            if not np.isfinite(w).all():
                raise FloatingPointError(f"Nonfinite weights after round {r+1}")
    save_csv(output / "rounds.csv", rows)
    np.save(output / "round_weights.npy", w)
    return rows


def timing(x, y, w, penalty, seed):
    rows = []
    order = np.random.default_rng(seed).permutation(len(x))
    for size in np.linspace(1, len(x), 6, dtype=int)[1:]:
        xs, ys = x[order[:size]], y[order[:size]]
        loss_gradient(xs, ys, w, penalty)
        times = []
        for _ in range(7):
            start = perf_counter()
            loss_gradient(xs, ys, w, penalty)
            times.append(perf_counter() - start)
        rows.append(dict(examples=int(size), median_seconds=float(np.median(times)),
                         q25_seconds=float(np.quantile(times, .25)), q75_seconds=float(np.quantile(times, .75))))
    return rows


def convexity_study(x, y, args, output):
    rows = []
    stress = []
    data_bound = curvature_bound(x, 0)
    for j, penalty in enumerate(dict.fromkeys([args.penalty, *args.sweep])):
        upper = data_bound + penalty
        w = np.zeros((x.shape[1], 10))
        for step in range(args.reference_steps+1):
            objective, grad = loss_gradient(x, y, w, penalty)
            norm = float(np.linalg.norm(grad))
            if norm <= args.tolerance or step == args.reference_steps:
                break
            w -= grad / upper
        estimate, residual = local_curvature(x, w, penalty, args.seed)
        dual = dual_lower_bound(x, y, w, penalty)
        np.save(output / f"reference_{j}.npy", w)
        rows.append(dict(penalty=penalty, file=f"reference_{j}.npy", updates=step,
                         converged=norm <= args.tolerance, objective=objective, grad_norm=norm,
                         error_upper_bound=norm**2/(2*penalty), dual_lower_bound=dual,
                         duality_gap=objective-dual, mu=penalty, global_L=upper,
                         condition_upper=upper/penalty, local_top_estimate=estimate,
                         eigen_residual=residual))
    save_csv(output / "regularisation.csv", rows)
    # Common class shift is invisible to softmax and has curvature exactly lambda.
    for eta in [1/(data_bound+args.penalty), 2.2/args.penalty]:
        w = np.zeros((x.shape[1], 10))
        w[-1, :] = 1
        for step in range(9):
            value, grad = loss_gradient(x, y, w, args.penalty)
            stress.append(dict(step_size=eta, step=step, mean_bias=w[-1].mean(),
                               predicted_mean_bias=(1-eta*args.penalty)**step, objective=value))
            w -= eta * grad
    save_csv(output / "step_stress.csv", stress)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--client-grid", action="store_true",
                   help="Also run 10, 25, 50, 75 and 100 clients under both split types")
    p.add_argument("--split", choices=["iid", "label-skew"], default="iid")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-size", type=int)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--step-size", type=float, default=.1)
    p.add_argument("--penalty", type=float, default=.01)
    p.add_argument("--sweep", nargs="*", type=float, default=[.1, 1.0])
    p.add_argument("--reference-steps", type=int, default=1000)
    p.add_argument("--tolerance", type=float, default=1e-5)
    args = p.parse_args()
    if min(args.every, args.rounds, args.reference_steps) < 1 or not all(
        np.isfinite(v) and v > 0 for v in [args.step_size, args.penalty, args.tolerance, *args.sweep]
    ):
        p.error("Budgets and numerical settings must be positive and finite")
    (images, y), (test_images, yt) = load_mnist(args.archive)
    count = len(y) if args.train_size is None else args.train_size
    if not 5 <= count <= len(y) or not 1 <= args.clients <= count:
        p.error("Need at least five training examples and one example per client")
    if args.client_grid and count < 100:
        p.error("The 100-client grid needs at least 100 training examples")
    selected = np.arange(len(y)) if count == len(y) else np.sort(
        np.random.default_rng(args.seed).choice(len(y), count, replace=False))
    x, y, xt = features(images[selected]), y[selected], features(test_images)
    indices = partitions(y, args.clients, args.split, args.seed)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "indices.npz", train_indices=selected,
             **{f"client_{c}": i for c, i in enumerate(indices)})
    rounds = comparison(x, y, xt, yt, indices, args, output)
    if args.client_grid:
        grid = []
        for split in ["iid", "label-skew"]:
            config = copy(args)
            config.split = split
            for clients in [10, 25, 50, 75, 100]:
                if split == args.split and clients == args.clients:
                    grid.extend(rounds)
                    continue
                folder = output / f"{split}-{clients}"
                folder.mkdir()
                parts = partitions(y, clients, split, args.seed)
                np.savez(folder / "indices.npz", train_indices=selected,
                         **{f"client_{c}": i for c, i in enumerate(parts)})
                grid.extend(comparison(x, y, xt, yt, parts, config, folder))
        save_csv(output / "client_grid.csv", grid)
    refs = convexity_study(x, y, args, output)
    timings = timing(x, y, np.zeros((x.shape[1],10)), args.penalty, args.seed)
    save_csv(output / "timing.csv", timings)
    log_n = np.log([r["examples"] for r in timings])
    log_t = np.log([r["median_seconds"] for r in timings])
    slope = np.sum((log_n-log_n.mean())*(log_t-log_t.mean())) / np.sum((log_n-log_n.mean())**2)
    from threadpoolctl import threadpool_info
    metadata = dict(config=vars(args), numpy=np.__version__, platform=platform.platform(),
                    threadpools=threadpool_info(), feature_bytes=x.nbytes,
                    model_bytes=x.shape[1]*10*x.itemsize,
                    train_count=len(y), test_count=len(yt), timing_slope=slope,
                    reference_reached_tolerance=refs[0]["converged"])
    (output/"manifest.json").write_text(json.dumps(metadata, default=str, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, xvals, yvals, xlabel, ylabel, scale in [
        ("accuracy_rounds", [r["round"] for r in rounds], [r["accuracy"] for r in rounds],
         "Simulated communication rounds", "Held-out accuracy (fraction)", "linear"),
        ("time_size", np.exp(log_n), np.exp(log_t), "Training examples", "Median gradient time (s)", "log")
    ]:
        fig, ax = plt.subplots()
        ax.plot(xvals, yvals, marker="o")
        ax.set(xlabel=xlabel, ylabel=ylabel, xscale=scale, yscale=scale,
               title=f"Full GD | {len(y)} training examples | {args.clients} clients")
        fig.tight_layout()
        fig.savefig(output/f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
