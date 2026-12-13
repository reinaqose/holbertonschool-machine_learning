#!/usr/bin/env python3
"""Find cluster counts that reduce K-means variance."""

import numpy as np

kmeans = __import__('1-kmeans').kmeans
variance = __import__('2-variance').variance


def optimum_k(X, kmin=1, kmax=None, iterations=1000):
    """Return K-means results and variance improvements for each k."""
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None
    if X.shape[0] == 0 or X.shape[1] == 0:
        return None, None
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        return None, None
    if not np.all(np.isfinite(X)):
        return None, None
    if (not isinstance(kmin, (int, np.integer))
            or isinstance(kmin, (bool, np.bool_)) or kmin < 1):
        return None, None
    if (not isinstance(iterations, (int, np.integer))
            or isinstance(iterations, (bool, np.bool_)) or iterations < 1):
        return None, None

    if kmax is None:
        kmax = X.shape[0]
    elif (not isinstance(kmax, (int, np.integer))
          or isinstance(kmax, (bool, np.bool_))):
        return None, None

    if kmax <= kmin:
        return None, None

    results = []
    d_vars = []
    first_variance = None

    for k in range(kmin, kmax + 1):
        centroids, clss = kmeans(X, k, iterations)
        if centroids is None or clss is None:
            return None, None

        current_variance = variance(X, centroids)
        if current_variance is None:
            return None, None

        if first_variance is None:
            first_variance = current_variance

        results.append((centroids, clss))
        d_vars.append(first_variance - current_variance)

    return results, d_vars
