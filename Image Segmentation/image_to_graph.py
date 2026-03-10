import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs

#I will use two implementation. One with built-in calculations for Euclidean Distance
#and one with pure numpy operations.
def image_to_graph(image , manual = False):

    M , N , C = image.shape #Extracting dimensions. 

    P = M * N #As intended.

    #Each row of the flattened image is a pixel's RGB luminance vector.
    flat_image = image.reshape(P , C)

    #Determining the pairwise distances and storing them in a PxP matrix.
    #Each entry i , j is the distance between luminance channels of pixel i and j.
    d = squareform(pdist(flat_image , metric = 'euclidean'))

    if manual:
        #Calculating pairwise differences through vectorized looping.
        diff = flat_image[: , None , :] - flat_image[None , : , :]
        #Euclidean norm application.
        d = np.sqrt(np.sum(diff**2 , axis = 2))

    #Mapping the affinity matrix through the kernel 1/e^x.
    A = np.exp(-d)

    return A