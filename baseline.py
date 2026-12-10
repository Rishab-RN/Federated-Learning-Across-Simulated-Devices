"""Run the centralised GD baseline on MNIST and save the reproducible reference inputs."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data import features, load_mnist
from src.gd import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Offline Keras-format MNIST archive")
    parser.add_argument("--train-size", type=int, help="Seeded subset; default uses all training images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--penalty", type=float, default=0.01)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve earlier runs")

    (images, labels), (test_images, test_labels) = load_mnist(args.archive)
    if len(images) != len(labels):
        parser.error("Training images and labels must have the same length")
    indices = np.arange(len(images))
    if args.train_size is not None:
        if not 1 <= args.train_size <= len(images):
            parser.error("train-size must be between 1 and the number of training images")
        indices = np.sort(np.random.default_rng(args.seed).choice(indices, args.train_size, replace=False))
    x = features(images[indices])
    y = labels[indices]
    started = perf_counter()
    weights, history, reason = train(x, y, 10, args.penalty, args.step_size,
                                     args.steps, args.tolerance)
    seconds = perf_counter() - started
    if test_labels.shape != (len(test_images),) or not len(test_labels):
        parser.error("Test split must contain one label per image")
    predictions = np.argmax(features(test_images) @ weights, axis=1)
    step, objective, norm = history[-1]
    summary = dict(method="centralised_gd", seed=args.seed, train_size=len(indices),
                   test_size=len(test_labels), step_size=args.step_size, penalty=args.penalty,
                   step_budget=args.steps, tolerance=args.tolerance, stop_reason=reason,
                   updates=step, train_objective=objective, full_gradient_norm=norm,
                   test_accuracy=float(np.mean(predictions == test_labels)),
                   training_seconds=seconds, full_gradient_passes=len(history),
                   example_gradient_evaluations=len(history)*len(indices), communication_rounds=0,
                   data_source=str(args.archive) if args.archive else "torchvision.datasets.MNIST",
                   preprocessing="uint8 / 255; appended penalised bias; float64")

    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "weights.npy", weights)
    np.save(args.output / "train_indices.npy", indices)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "train_objective", "full_gradient_norm"])
        writer.writerows(history)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
