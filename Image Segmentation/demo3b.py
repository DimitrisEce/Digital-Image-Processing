import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs , ArpackError

from image_to_graph import image_to_graph
from spectral_clustering import spectral_clustering
from n_cuts import n_cuts
from n_cuts import calculate_n_cut_value
from n_cuts import n_cuts_recursive

#Code for Demo 3b.

#Loading the data from the .mat file as instructed.
data = loadmat('dip_hw_3.mat')

d2a = data['d2a']
d2b = data['d2b']

images = {'d2a' : d2a , 'd2b' : d2b}

for name , image in images.items():
    M , N , _ = image.shape

    W = image_to_graph(image)

    spectral_clusters = spectral_clustering(W , 2)
    seg_spectral = spectral_clusters.reshape(M , N)

    #I used n_cuts to simulate the recursive method for just one split.
    #The results are equivelant to calling the recurssive version with T1 > P.
    n_cut_clusters = n_cuts(W , 2)
    seg_n = n_cut_clusters.reshape(M , N)
    cost_n = calculate_n_cut_value(W , n_cut_clusters)
    print("N-cut cost is ", cost_n , ".")

    fig, axes = plt.subplots(1 , 3 , figsize=(12 , 4))
    axes[0].imshow(image)
    axes[0].set_title(f'{name} (original)')
    axes[0].axis('off')

    axes[1].imshow(seg_spectral, cmap = 'tab10')
    axes[1].set_title('Spectral k=2')
    axes[1].axis('off')

    axes[2].imshow(seg_n, cmap = 'tab10')
    axes[2].set_title(f'n-cuts k=2\n(Ncut={cost_n:.2f})')
    axes[2].axis('off')

    plt.suptitle(name, y = 1.02)
    plt.tight_layout()
    plt.show()