#!/usr/bin/env python3
"""Run K-means using Scikit-learn."""

import sklearn.cluster


def kmeans(X, k):
    """Fit K-means and return its centroids and cluster labels."""
    model = sklearn.cluster.KMeans(n_clusters=k)
    model.fit(X)

    return model.cluster_centers_, model.labels_
