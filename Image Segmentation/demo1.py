import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs

from image_to_graph import image_to_graph
from spectral_clustering import spectral_clustering


#Code for Demo 1:

data = loadmat('dip_hw_3.mat')
d1a = data['d1a']

for i in range(2 , 5):
    labels = spectral_clustering(d1a , k = i)
    print("k = ", i ,"yields the following labeling:" , labels)

#What's interesting is that ,while I safeguarded the random state of the Kmeans algorithm 
#the results change from execution to execution.