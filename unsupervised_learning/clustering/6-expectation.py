#!/usr/bin/env python3
"""Perform the expectation step for a Gaussian Mixture Model."""

import numpy as np

pdf = __import__('5-pdf').pdf


def expectation(X, pi, m, S):
    """Return posterior probabilities and the total log likelihood."""
    if (not isinstance(X, np.ndarray) or X.ndim != 2
            or not isinstance(pi, np.ndarray) or pi.ndim != 1
            or not isinstance(m, np.ndarray) or m.ndim != 2
            or not isinstance(S, np.ndarray) or S.ndim != 3):
        return None, None

    n, d = X.shape
    k = pi.shape[0]
    if n == 0 or d == 0 or k == 0 or m.shape != (k, d):
        return None, None
    if S.shape != (k, d, d):
        return None, None
    if (not np.issubdtype(X.dtype, np.number)
            or not np.issubdtype(pi.dtype, np.number)
            or not np.issubdtype(m.dtype, np.number)
            or not np.issubdtype(S.dtype, np.number)):
        return None, None
    if (np.iscomplexobj(X) or np.iscomplexobj(pi)
            or np.iscomplexobj(m) or np.iscomplexobj(S)):
        return None, None
    if (not np.all(np.isfinite(X)) or not np.all(np.isfinite(pi))
            or not np.all(np.isfinite(m)) or not np.all(np.isfinite(S))):
        return None, None
    if np.any(pi < 0) or not np.isclose(np.sum(pi), 1.0):
        return None, None

    weighted_pdfs = np.zeros((k, n))
    for i in range(k):
        probabilities = pdf(X, m[i], S[i])
        if probabilities is None:
            return None, None
        weighted_pdfs[i] = pi[i] * probabilities

    likelihood = np.sum(weighted_pdfs, axis=0)
    likelihood = np.maximum(likelihood, 1e-300)
    g = weighted_pdfs / likelihood
    log_likelihood = np.sum(np.log(likelihood))

    return g, log_likelihood
