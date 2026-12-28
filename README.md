# MNIST OCR (Modular Layout)

A modular, pure-Python K-Nearest Neighbors (KNN) implementation for handwritten digit recognition on the MNIST dataset, preserving the original core logic verbatim while separating responsibilities into dedicated modules.

## Directory Layout

```text
repo_str/
├── data/                         # Place MNIST IDX binary files here
│   └── .gitkeep
├── scripts/
│   └── run_default.py            # Mirrors original main.py behavior (1000 train, 10 test, K=3)
├── src/
│   └── mnist_ocr/
│       ├── __init__.py           # Public package re-exports
│       ├── config.py             # Dataset constants and path builder
│       ├── data_loader.py        # IDX binary parsing (bite_to_int, read_images, read_labels, get_idx_count)
│       ├── preprocessing.py      # Image flattening (flatten_image)
│       ├── knn.py                # Distance & KNN classifier (dist, get_training_distance_for_test_sample, knn)
│       └── cli.py                # argparse CLI, validation, single/batch/interactive runners
├── tests/
│   └── test_knn.py               # Unit tests using stdlib unittest
├── main.py                       # Thin entry point launching mnist_ocr.cli.main()
├── pyproject.toml                # Standard src-layout package metadata (zero external deps)
├── .gitignore
├── LICENSE
└── README.md
```

## Requirements

- Python 3.11 or higher (uses `int.from_bytes()` default big-endian byte order)
- No third-party runtime dependencies

## Usage

Run from inside `repo_str/` (point `--data-dir` to your MNIST IDX directory, e.g. `../data` when reusing the parent repo's dataset):

```bash
# Interactive CLI (default)
python main.py --data-dir ../data

# Single test image prediction
python main.py --data-dir ../data --index 0 -k 3

# Batch prediction of the first 5 test images
python main.py --data-dir ../data --count 5 --train-size 1000 -k 3

# Run unit tests
python -m unittest discover -s tests
```

You can also install it in editable mode (adds the `mnist-ocr` command):

```bash
pip install -e .
mnist-ocr --data-dir ../data --index 0
```

## License

This project is licensed under the [MIT License](LICENSE).
