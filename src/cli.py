"""Command-line interface for MNIST KNN predictions."""

import argparse
from collections import Counter
import os
import sys

from .config import DATA_DIR, build_paths
from .data_loader import get_idx_count, read_images, read_labels
from .knn import knn
from .preprocessing import flatten_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MNIST digit prediction using pure-Python KNN."
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"Directory containing MNIST IDX files (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=1000,
        help="Number of training samples to load (default: 1000)",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=100,
        help="Number of test samples to load for interactive mode (default: 100)",
    )
    parser.add_argument(
        "-k",
        "--k",
        type=int,
        default=3,
        help="Number of nearest neighbors (default: 3)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--index",
        type=int,
        default=None,
        help="Predict a single test image by index and exit",
    )
    mode.add_argument(
        "--count",
        type=int,
        default=None,
        help="Predict the first N test images in batch mode and exit",
    )
    return parser.parse_args()


def validate_args(args):
    if args.train_size <= 0:
        raise ValueError("--train-size must be a positive integer.")
    if args.test_size <= 0:
        raise ValueError("--test-size must be a positive integer.")
    if args.k <= 0:
        raise ValueError("--k must be a positive integer.")
    if args.k > args.train_size:
        raise ValueError("--k cannot be greater than --train-size.")
    if args.index is not None and args.index < 0:
        raise ValueError("--index must be a non-negative integer.")
    if args.count is not None and args.count <= 0:
        raise ValueError("--count must be a positive integer.")


def predict_sample(X_train, Y_train, X_test, Y_test, index, k):
    neighbors = knn(X_train, Y_train, [X_test[index]], K=k)[0]
    predicted_label = Counter(neighbors).most_common(1)[0][0]
    neighbors_str = ", ".join(str(label) for label in neighbors)
    print(
        f"Index {index} | Actual: {Y_test[index]} | "
        f"Predicted: {predicted_label} | Nearest {k}: [{neighbors_str}]"
    )


def run_interactive(X_train, Y_train, X_test, Y_test, k):
    max_index = len(X_test) - 1
    print(
        f"Ready! Loaded {len(X_train)} training samples and {len(X_test)} test samples (K={k})."
    )
    print("Type 'q' to quit.")
    while True:
        try:
            raw = input(f"Enter test image index to predict (0-{max_index}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue
        if raw.lower() in {"q", "quit", "exit"}:
            print("Exiting.")
            break

        try:
            index = int(raw)
        except ValueError:
            print(f"Invalid input '{raw}'. Please enter an integer between 0 and {max_index}.")
            continue

        if not 0 <= index <= max_index:
            print(f"Index out of range. Please enter a value between 0 and {max_index}.")
            continue

        predict_sample(X_train, Y_train, X_test, Y_test, index, k)


def main():
    args = parse_args()
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    paths = build_paths(args.data_dir)
    missing = [path for path in paths.values() if not os.path.isfile(path)]
    if missing:
        print("Error: Missing MNIST dataset file(s):", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        sys.exit(1)

    max_train = get_idx_count(paths["train_images"])
    max_test = get_idx_count(paths["test_images"])
    if args.train_size > max_train:
        print(
            f"Error: --train-size ({args.train_size}) exceeds available training images ({max_train}).",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.index is not None:
        if args.index >= max_test:
            print(
                f"Error: --index ({args.index}) out of range. Available test indices: 0-{max_test - 1}.",
                file=sys.stderr,
            )
            sys.exit(2)
        n_test = args.index + 1
    elif args.count is not None:
        if args.count > max_test:
            print(
                f"Error: --count ({args.count}) exceeds available test images ({max_test}).",
                file=sys.stderr,
            )
            sys.exit(2)
        n_test = args.count
    else:
        if args.test_size > max_test:
            print(
                f"Error: --test-size ({args.test_size}) exceeds available test images ({max_test}).",
                file=sys.stderr,
            )
            sys.exit(2)
        n_test = args.test_size

    X_train = flatten_image(read_images(paths["train_images"], args.train_size))
    Y_train = read_labels(paths["train_labels"], args.train_size)
    X_test = flatten_image(read_images(paths["test_images"], n_test))
    Y_test = read_labels(paths["test_labels"], n_test)

    if args.index is not None:
        predict_sample(X_train, Y_train, X_test, Y_test, args.index, args.k)
    elif args.count is not None:
        predictions = knn(X_train, Y_train, X_test, K=args.k)
        for i, neighbors in enumerate(predictions):
            predicted_label = Counter(neighbors).most_common(1)[0][0]
            neighbors_str = ", ".join(str(label) for label in neighbors)
            print(
                f"Index {i} | Actual: {Y_test[i]} | "
                f"Predicted: {predicted_label} | Nearest {args.k}: [{neighbors_str}]"
            )
    else:
        run_interactive(X_train, Y_train, X_test, Y_test, args.k)
