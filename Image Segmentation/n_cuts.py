import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs , ArpackError

from image_to_graph import image_to_graph

####################################################################################################

def n_cuts(W , k = 2):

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
        
    #Computing the "connection strength" vector. It carries the weight of 
    #all neighbours.
    D = W.sum(axis = 1)
    #Now we build the diagonal matrix.
    D = np.diag(D)

    #Computing the Laplacian Matrix.
    L = D - W

    try: 
        #Up to now, exactly like we saw in Spectral Clustering.
        v0 = np.ones(dim_1)
    
        #The key difference lies here. We solve Lx = λDx instead of Lx = λx.
        values , eigenvectors = eigs(L , k = k , M = D , which = 'SM' , v0 = v0)
    
        #Now we proceed exactly like in Spectral Clustering.
        U = np.real(eigenvectors)

    #This addition came later to troubleshoot some problems that arised.
    #It falls back to a denser solver.
    except (ArpackError, ValueError):
        MinvL = np.linalg.solve(D, L)    # = D^{-1}L
        w, v = np.linalg.eig(MinvL)
        indices = np.argsort(w)[: k ]
        U = v[:, indices].real

    cluster_idx = KMeans(n_clusters = k , init='k-means++', n_init = 10 , random_state = 1).fit_predict(U)

    return cluster_idx

####################################################################################################

#This function calculates the normalized cost for a two way 
#split.
def calculate_n_cut_value(W , cluster_idx):

    #The usual Affinity Matrix sanity check.
    dim_1 = W.shape[0]
    if W.shape != (dim_1 , dim_1) or not np.array_equal(W , W.T):
        raise ValueError("Affinity matrix must be square and symmetric. Provided entry most likely isn't an Affinity Matrix.")

    #This method assumes that k = 2. Therefore we expect exactly two unique cluster values (0 and 1).
    #We threfore must check that the value set is the appropriate one.
    labels = np.unique(cluster_idx)
    if labels.size != 2:
        raise ValueError("A two-way clustering is expected. Mismatch in cluster labels beng passed.")

    #Here we create a boolean mask for each cluster label.
    #I used labels[0] and labels[1] in case clusters are named differently.
    mask_0 = (cluster_idx == labels[0])
    mask_1 = (cluster_idx == labels[1])

    #Now we compute the associations as the total sum of weights of nodes type X 
    #for every node in Y. Exactly as shown in the assignment.

    #For total associations, only rows in specified group , all columns.
    association_0V = W[mask_0 , :].sum()
    association_1V = W[mask_1 , :].sum()

    #Rows in 0 (or A), columns also in 0.
    association_00 = W[mask_0 , :][: , mask_0].sum()

    #Rows in 1 (or B), columns also in 1.
    association_11 = W[mask_1 , :][: , mask_1].sum()

    #Compute Nassociation.
    association_N = association_00/association_0V + association_11/association_1V

    #Plug in formula to get n_cut_value.
    n_cut_value = 2 - association_N

    return n_cut_value

####################################################################################################

def n_cuts_recursive(W , T1 = 5 , T2 = 0.2):

    #The usual Affinity Matrix sanity check.
    dim_1 = W.shape[0]
    if W.shape != (dim_1 , dim_1) or not np.array_equal(W , W.T):
        raise ValueError("Affinity matrix must be square and symmetric. Provided entry most likely isn't an Affinity Matrix.")

    #Threshold values sanity check.
    if not isinstance(T1, int) or T1 <= 0:
        raise ValueError("T1 must be a positive integer")
    if not isinstance(T2, (float, int)) or T2 < 0:
        raise ValueError("T2 must be a non‐negative float")

    #Handling the base case of nodes being less than the minimum points in a cluster.
    if dim_1 < T1:
        cluster_idx = np.zeros(dim_1 , dtype = int)
        return cluster_idx

    #Call n_cuts for a two-way partition to extract labels.
    labels = n_cuts(W , 2)

    #Calculate the cost through the corresponding function.
    cost = calculate_n_cut_value(W , labels)

    #This is our other base case. If the cut is too expensive, return label 0.
    if cost > T2:
        cluster_idx = np.zeros(dim_1 , dtype = int)
        return cluster_idx

    #If not, split into two graphs and self-call.
    #We first find the original indices belonging to each side.
    #Then we extract each sub-affinity matrix by boolean mapping.
    #Then we recurse on each sub-part.
    indices_0 = np.where(labels == 0)[0]
    indices_1 = np.where(labels == 1)[0]

    W0 = W[indices_0 , :][: , indices_0]
    W1 = W[indices_1 , :][: , indices_1]

    #This is where recursion truly occurs.
    labels0 = n_cuts_recursive(W0 , T1 , T2)
    labels1 = n_cuts_recursive(W1 , T1 , T2)

    #Now we remap to avoid merging labels togheter and assemble back to
    #a full size matrix.
    labels1 = labels1 + labels0.max() + 1

    cluster_idx = np.empty(dim_1 , int)
    cluster_idx[indices_0] = labels0
    cluster_idx[indices_1] = labels1

    return cluster_idx

####################################################################################################
