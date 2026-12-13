#!/usr/bin/env python3
"""Calculate the multivariate Gaussian probability density."""

import numpy as np


def pdf(X, m, S):
    """Return the Gaussian PDF for each row in X, or None on failure."""
    if (not isinstance(X, np.ndarray) or X.ndim != 2
            or not isinstance(m, np.ndarray) or m.ndim != 1
            or not isinstance(S, np.ndarray) or S.ndim != 2):
        return None

    n, d = X.shape
    if n == 0 or d == 0 or m.shape != (d,) or S.shape != (d, d):
        return None
    if (not np.issubdtype(X.dtype, np.number)
            or not np.issubdtype(m.dtype, np.number)
            or not np.issubdtype(S.dtype, np.number)):
        return None
    if np.iscomplexobj(X) or np.iscomplexobj(m) or np.iscomplexobj(S):
        return None
    if (not np.all(np.isfinite(X)) or not np.all(np.isfinite(m))
            or not np.all(np.isfinite(S))):
        return None
    if not np.allclose(S, S.T):
        return None

    try:
        np.linalg.cholesky(S)
        sign, log_determinant = np.linalg.slogdet(S)
        if sign <= 0:
            return None
        difference = X - m
        solved = np.linalg.solve(S, difference.T).T
    except np.linalg.LinAlgError:
        return None

    distance = np.sum(difference * solved, axis=1)
    log_pdf = -0.5 * (d * np.log(2 * np.pi) + log_determinant + distance)
    probabilities = np.exp(log_pdf)

    return np.maximum(probabilities, 1e-300)
