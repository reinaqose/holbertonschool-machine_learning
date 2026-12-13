#!/usr/bin/env python3
"""Perform K-means clustering on a dataset."""

import numpy as np

initialize = __import__('0-initialize').initialize


def kmeans(X, k, iterations=1000):
    """Cluster X into k groups and return their centroids and labels."""
    if (not isinstance(iterations, (int, np.integer))
            or isinstance(iterations, (bool, np.bool_)) or iterations <= 0):
        return None, None

    C = initialize(X, k)
    if C is None:
        return None, None

    minimums = np.min(X, axis=0)
    maximums = np.max(X, axis=0)

    for _ in range(iterations):
        distances = np.sum((X[:, np.newaxis, :] - C) ** 2, axis=2)
        clss = np.argmin(distances, axis=1)
        previous_C = C.copy()

        counts = np.bincount(clss, minlength=k)
        C = np.zeros((k, X.shape[1]))
        np.add.at(C, clss, X)

        non_empty = counts > 0
        C[non_empty] /= counts[non_empty, np.newaxis]

        empty = counts == 0
        if np.any(empty):
            C[empty] = np.random.uniform(
                low=minimums,
                high=maximums,
                size=(np.count_nonzero(empty), X.shape[1])
            )

        if np.array_equal(C, previous_C):
            break

    distances = np.sum((X[:, np.newaxis, :] - C) ** 2, axis=2)
    clss = np.argmin(distances, axis=1)

    return C, clss
