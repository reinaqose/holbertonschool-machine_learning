#!/usr/bin/env python3
"""Initialize centroids for K-means clustering."""

import numpy as np


def initialize(X, k):
    """Return k random centroids within X's feature ranges, or None."""
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None
    if X.shape[0] == 0 or X.shape[1] == 0:
        return None
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        return None
    if not np.all(np.isfinite(X)):
        return None
    if (not isinstance(k, (int, np.integer))
            or isinstance(k, (bool, np.bool_)) or k <= 0):
        return None

    return np.random.uniform(
        low=np.min(X, axis=0),
        high=np.max(X, axis=0),
        size=(k, X.shape[1])
    )
