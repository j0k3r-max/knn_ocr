"""MNIST OCR pure-Python KNN package."""

from .config import (
    DATA_DIR,
    TEST_IMAGES_NAME,
    TEST_LABELS_NAME,
    TRAIN_IMAGES_NAME,
    TRAIN_LABESL_NAME,
    build_paths,
)
from .data_loader import bite_to_int, get_idx_count, read_images, read_labels
from .knn import dist, get_training_distance_for_test_sample, knn
from .preprocessing import flatten_image

__all__ = [
    "DATA_DIR",
    "TRAIN_IMAGES_NAME",
    "TRAIN_LABESL_NAME",
    "TEST_IMAGES_NAME",
    "TEST_LABELS_NAME",
    "build_paths",
    "bite_to_int",
    "get_idx_count",
    "read_images",
    "read_labels",
    "flatten_image",
    "dist",
    "get_training_distance_for_test_sample",
    "knn",
]
