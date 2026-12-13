#!/usr/bin/env python3
"""Initialize parameters for a Gaussian Mixture Model."""

import numpy as np

kmeans = __import__('1-kmeans').kmeans


def initialize(X, k):
    """Return priors, K-means means, and identity covariance matrices."""
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None, None
    if X.shape[0] == 0 or X.shape[1] == 0:
        return None, None, None
    if (not isinstance(k, (int, np.integer))
            or isinstance(k, (bool, np.bool_)) or k <= 0):
        return None, None, None

    means, _ = kmeans(X, k)
    if means is None:
        return None, None, None

    priors = np.full(k, 1 / k)
    covariances = np.tile(np.eye(X.shape[1]), (k, 1, 1))

    return priors, means, covariances
