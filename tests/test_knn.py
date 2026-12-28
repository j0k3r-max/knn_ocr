import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from mnist_ocr import (
    bite_to_int,
    dist,
    flatten_image,
    get_training_distance_for_test_sample,
    knn,
)


class TestMnistOcrCore(unittest.TestCase):
    def test_bite_to_int(self):
        self.assertEqual(bite_to_int(b"\x00\x00\x08\x03"), 2051)
        self.assertEqual(bite_to_int(b"\x07"), 7)

    def test_flatten_image(self):
        images = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
        self.assertEqual(flatten_image(images), [[1, 2, 3, 4], [5, 6, 7, 8]])

    def test_dist(self):
        self.assertAlmostEqual(dist([0, 0], [3, 4]), 5.0)
        self.assertAlmostEqual(dist([1, 2, 3], [1, 2, 3]), 0.0)

    def test_get_training_distance_for_test_sample(self):
        X_train = [[0, 0], [3, 4]]
        distances = get_training_distance_for_test_sample(X_train, [0, 0])
        self.assertEqual(distances, [0.0, 5.0])

    def test_knn(self):
        X_train = [[0, 0], [1, 0], [10, 10], [11, 10]]
        Y_train = [0, 0, 1, 1]
        X_test = [[0.5, 0], [10.5, 10]]
        self.assertEqual(knn(X_train, Y_train, X_test, K=2), [[0, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
