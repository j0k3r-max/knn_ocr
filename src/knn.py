"""Pure-Python K-Nearest Neighbors (KNN) classifier."""


def dist(X, Y):
    return (sum(
        [(x - y) ** 2 for x, y in zip(X, Y)]
    )) ** 0.5


def get_training_distance_for_test_sample(X_train, test_sample):
    return [dist(train_sample, test_sample) for train_sample in X_train]


def knn(X_train, Y_train, X_test, K=3):
    training_distances = [
        get_training_distance_for_test_sample(X_train, test_sample)
        for test_sample in X_test
    ]
    sorted_distances = [
        sorted(enumerate(distances), key=lambda x: x[1])[:K]
        for distances in training_distances
    ]
    Y_preds = [[Y_train[i] for i, _ in distances] for distances in sorted_distances]
    return Y_preds
