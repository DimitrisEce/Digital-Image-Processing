import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs

from image_to_graph import image_to_graph

def spectral_clustering(W , k = 2):

    #Quick sanity checks for the given k and Affinity Matrix.
    if not isinstance(k , int) or k <= 0:
        raise ValueError("Please select k to be a positive integer.")

    dim_1 = W.shape[0]
    if W.shape != (dim_1 , dim_1) or not np.array_equal(W , W.T):
        raise ValueError("Affinity matrix must be square and symmetric. Provided entry most likely isn't an Affinity Matrix.")

    if k >= dim_1:
        print("The required number of clusters is equal or less than available nodes. Each node will be returned as its own cluster!")
        cluster_idx = np.arange(dim_1 , dtype = int)
        return cluster_idx
        
    #Computing the "connection strength" vector.
    D = W.sum(axis = 1)
    #Now we duild the diagonal matrix.
    D = np.diag(D)

    #Computing the Laplacian Matrix.
    L = D - W

    #Extraction of k smallest eigenvalues and corresponding eigenvectors.
    #Should be painfully slow for very large matrices.
    #I am trying to achieve complete reproducability of results, 
    #thus I introduced a fixed v0.
    v0 = np.ones(dim_1)
    values , eigenvectors = eigs(L , k=k , which = 'SM' , v0 = v0)

    #Small imaginary parts may appear. We discard them in any case.
    #No need for rearrangement as each column in eigenvectors is indeed an individual
    #eigenvector.
    U = np.real(eigenvectors)

    #Clustering the eigenvectors.
    cluster_idx = KMeans(n_clusters = k , init='k-means++', n_init = 10 , random_state = 1).fit_predict(U)

    return cluster_idx