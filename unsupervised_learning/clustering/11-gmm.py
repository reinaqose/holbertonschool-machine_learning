#!/usr/bin/env python3
"""Fit and return a Gaussian Mixture Model using Scikit-learn."""

import sklearn.mixture


def gmm(X, k):
    """Fit a Gaussian mixture and return its parameters, labels, and BIC."""
    model = sklearn.mixture.GaussianMixture(n_components=k)
    model.fit(X)

    pi = model.weights_
    means = model.means_
    covariances = model.covariances_
    clss = model.predict(X)
    bic = model.bic(X)

    return pi, means, covariances, clss, bic
