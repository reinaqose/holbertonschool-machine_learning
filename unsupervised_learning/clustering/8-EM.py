#!/usr/bin/env python3
"""Perform Expectation-Maximization for a Gaussian Mixture Model."""

import numpy as np

initialize = __import__('4-initialize').initialize
expectation = __import__('6-expectation').expectation
maximization = __import__('7-maximization').maximization


def expectation_maximization(X, k, iterations=1000, tol=1e-5, verbose=False):
    """Fit a GMM and return its parameters and likelihood."""
    failure = (None, None, None, None, None)

    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return failure
    if X.shape[0] == 0 or X.shape[1] == 0:
        return failure
    if (not isinstance(k, (int, np.integer))
            or isinstance(k, (bool, np.bool_)) or k <= 0):
        return failure
    if (not isinstance(iterations, (int, np.integer))
            or isinstance(iterations, (bool, np.bool_)) or iterations <= 0):
        return failure
    if (not isinstance(tol, (int, float, np.number))
            or isinstance(tol, (bool, np.bool_)) or tol < 0
            or not np.isfinite(tol)):
        return failure
    if not isinstance(verbose, bool):
        return failure

    pi, m, S = initialize(X, k)
    if pi is None:
        return failure

    g, likelihood = expectation(X, pi, m, S)
    if g is None:
        return failure

    if verbose:
        print('Log Likelihood after 0 iterations: {:.5f}'.format(likelihood))

    for i in range(1, iterations + 1):
        pi, m, S = maximization(X, g)
        if pi is None:
            return failure

        previous_likelihood = likelihood
        g, likelihood = expectation(X, pi, m, S)
        if g is None:
            return failure

        converged = abs(likelihood - previous_likelihood) <= tol
        if verbose and (i % 10 == 0 or i == iterations
                        or converged):
            print('Log Likelihood after {} iterations: {:.5f}'
                  .format(i, likelihood))

        if converged:
            break

    return pi, m, S, g, likelihood
