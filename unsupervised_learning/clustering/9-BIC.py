#!/usr/bin/env python3
"""Select the number of Gaussian mixture clusters with BIC."""

import numpy as np

expectation_maximization = __import__('8-EM').expectation_maximization


def BIC(X, kmin=1, kmax=None, iterations=1000, tol=1e-5, verbose=False):
    """Return the lowest-BIC cluster count and its model parameters."""
    failure = (None, None, None, None)

    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return failure
    n, d = X.shape
    if n == 0 or d == 0:
        return failure
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        return failure
    if not np.all(np.isfinite(X)):
        return failure

    if (not isinstance(kmin, (int, np.integer))
            or isinstance(kmin, (bool, np.bool_)) or kmin < 1):
        return failure
    if kmax is None:
        kmax = n
    elif (not isinstance(kmax, (int, np.integer))
          or isinstance(kmax, (bool, np.bool_))):
        return failure
    if kmax < 1 or kmax <= kmin or kmax > n:
        return failure

    if (not isinstance(iterations, (int, np.integer))
            or isinstance(iterations, (bool, np.bool_)) or iterations < 1):
        return failure
    if (not isinstance(tol, (int, float, np.number))
            or isinstance(tol, (bool, np.bool_)) or tol < 0
            or not np.isfinite(tol)):
        return failure
    if not isinstance(verbose, bool):
        return failure

    num_models = kmax - kmin + 1
    log_likelihoods = np.empty(num_models)
    bics = np.empty(num_models)
    best_score = np.inf
    best_k = None
    best_result = None

    for index, k in enumerate(range(kmin, kmax + 1)):
        result = expectation_maximization(
            X, k, iterations=iterations, tol=tol, verbose=verbose
        )
        if result is None or len(result) != 5:
            return failure
        pi, m, S, g, likelihood = result
        if (pi is None or m is None or S is None or g is None
                or likelihood is None or not np.isfinite(likelihood)):
            return failure

        log_likelihoods[index] = likelihood
        parameters = (k - 1) + k * d + k * d * (d + 1) // 2
        bics[index] = parameters * np.log(n) - 2 * likelihood

        if bics[index] < best_score:
            best_score = bics[index]
            best_k = k
            best_result = (pi, m, S)

    return best_k, best_result, log_likelihoods, bics
