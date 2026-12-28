"""Default runner matching the original main.py behavior."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from mnist_ocr import (
    TEST_IMAGES_NAME,
    TEST_LABELS_NAME,
    TRAIN_IMAGES_NAME,
    TRAIN_LABESL_NAME,
    flatten_image,
    knn,
    read_images,
    read_labels,
)


def main():
    X_train = flatten_image(read_images(TRAIN_IMAGES_NAME, 1000))
    Y_train = read_labels(TRAIN_LABESL_NAME, 1000)
    X_test = flatten_image(read_images(TEST_IMAGES_NAME, 10))
    Y_test = read_labels(TEST_LABELS_NAME, 10)
    predictions = knn(X_train, Y_train, X_test, K=3)
    for i in range(len(predictions)):
        pred1, pred2, pred3 = predictions[i]
        print(f"prdictions for {Y_test[i]} are: {pred1},{pred2},{pred3}")


if __name__ == "__main__":
    main()
