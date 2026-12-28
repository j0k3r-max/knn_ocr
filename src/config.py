"""Configuration constants and dataset path helpers."""

import os

DATA_DIR = "data/"
TRAIN_IMAGES_NAME = DATA_DIR + "train-images.idx3-ubyte"
TRAIN_LABESL_NAME = DATA_DIR + "train-labels.idx1-ubyte"
TEST_IMAGES_NAME = DATA_DIR + "t10k-images.idx3-ubyte"
TEST_LABELS_NAME = DATA_DIR + "t10k-labels.idx1-ubyte"


def build_paths(data_dir=DATA_DIR):
    return {
        "train_images": os.path.join(data_dir, "train-images.idx3-ubyte"),
        "train_labels": os.path.join(data_dir, "train-labels.idx1-ubyte"),
        "test_images": os.path.join(data_dir, "t10k-images.idx3-ubyte"),
        "test_labels": os.path.join(data_dir, "t10k-labels.idx1-ubyte"),
    }
