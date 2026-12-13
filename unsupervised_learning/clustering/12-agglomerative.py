#!/usr/bin/env python3
"""Perform Ward agglomerative clustering and display its dendrogram."""

import scipy.cluster.hierarchy
import matplotlib.pyplot as plt


def agglomerative(X, dist):
    """Display a Ward dendrogram and return clusters cut at dist."""
    linkage_matrix = scipy.cluster.hierarchy.linkage(X, method='ward')
    scipy.cluster.hierarchy.dendrogram(
        linkage_matrix, color_threshold=dist
    )
    plt.show()

    clss = scipy.cluster.hierarchy.fcluster(
        linkage_matrix, dist, criterion='distance'
    )

    return clss - 1
