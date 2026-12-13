#!/usr/bin/env python3
"""Calculate the total intra-cluster variance."""

import numpy as np


def variance(X, C):
    """Return the total squared distance to the nearest centroid, or None."""
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None
    if not isinstance(C, np.ndarray) or C.ndim != 2:
        return None
    if X.shape[0] == 0 or X.shape[1] == 0 or C.shape[0] == 0:
        return None
    if X.shape[1] != C.shape[1]:
        return None
    if (not np.issubdtype(X.dtype, np.number)
            or not np.issubdtype(C.dtype, np.number)):
        return None
    if np.iscomplexobj(X) or np.iscomplexobj(C):
        return None
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(C)):
        return None

    distances = np.sum((X[:, np.newaxis, :] - C) ** 2, axis=2)
    closest = np.argmin(distances, axis=1)

    return np.sum((X - C[closest]) ** 2)
