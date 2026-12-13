#!/usr/bin/env python3
"""Perform the maximization step for a Gaussian Mixture Model."""

import numpy as np


def maximization(X, g):
    """Return updated priors, means, and covariance matrices."""
    if (not isinstance(X, np.ndarray) or X.ndim != 2
            or not isinstance(g, np.ndarray) or g.ndim != 2):
        return None, None, None

    n, d = X.shape
    k = g.shape[0]
    if n == 0 or d == 0 or k == 0 or g.shape[1] != n:
        return None, None, None
    if (not np.issubdtype(X.dtype, np.number)
            or not np.issubdtype(g.dtype, np.number)):
        return None, None, None
    if np.iscomplexobj(X) or np.iscomplexobj(g):
        return None, None, None
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(g)):
        return None, None, None
    if np.any(g < 0) or not np.allclose(np.sum(g, axis=0), 1.0):
        return None, None, None

    cluster_weights = np.sum(g, axis=1)
    if np.any(cluster_weights <= 0):
        return None, None, None

    pi = cluster_weights / n
    m = g @ X / cluster_weights[:, np.newaxis]

    difference = X[np.newaxis, :, :] - m[:, np.newaxis, :]
    S = np.einsum('kn,kni,knj->kij', g, difference, difference)
    S = S / cluster_weights[:, np.newaxis, np.newaxis]

    return pi, m, S
