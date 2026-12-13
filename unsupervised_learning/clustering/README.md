# Clustering

This folder contains solutions for clustering tasks.

## 0. Initialize K-means

The function in 0-initialize.py creates k centroids. Each coordinate is
sampled uniformly between the minimum and maximum of that feature in X.

The returned array has shape (k, d). Invalid or empty input returns None.

On Linux, make the Python file executable with:

    chmod +x 0-initialize.py

## 1. K-means

The function in 1-kmeans.py repeatedly assigns data points to the closest
centroid and updates each centroid to the mean of its assigned points.
Empty clusters receive new random centroids.

## 2. Variance

The function in 2-variance.py assigns each point to its nearest centroid and
returns the sum of squared distances from the points to those centroids.

## 3. Optimum K

3-optimum.py compares K-means variance across cluster counts. If kmax is not
provided, it checks through the number of data points.

## 4. Initialize GMM

4-initialize.py uses K-means means, equal priors, and identity covariance
matrices to initialize a Gaussian Mixture Model.

## 5. PDF

5-pdf.py calculates the multivariate Gaussian density without loops.

## 6. Expectation

6-expectation.py calculates posterior probabilities and total log likelihood.

## 7. Maximization

7-maximization.py updates the GMM priors, means, and covariance matrices.

## 8. EM

8-EM.py repeats expectation and maximization until convergence or the iteration
limit is reached.

## 9. BIC

9-BIC.py fits GMMs for each requested cluster count and chooses the model with the
lowest Bayesian Information Criterion. The parameter count includes mixture weights,
means, and symmetric covariance matrices.

## 10. Hello, sklearn!

10-kmeans.py fits Scikit-learn's KMeans model and returns its cluster centers and labels.
## 11. GMM

11-gmm.py fits Scikit-learn's GaussianMixture model and returns its weights, means, covariance matrices, predicted labels, and BIC score.
## 12. Agglomerative

12-agglomerative.py applies Ward linkage, displays the dendrogram, and returns
cluster labels based on the requested cophenetic distance.