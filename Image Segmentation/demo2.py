import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs , ArpackError 

from image_to_graph import image_to_graph
from spectral_clustering import spectral_clustering

data = loadmat('dip_hw_3.mat')

d2a = data['d2a']
d2b = data['d2b']

images = {'d2a' : d2a , 'd2b' : d2b}

#Nothing too special going on here, just plotting the results for each case.
k_vals = [2 , 3 , 4]

fig , axes = plt.subplots(nrows = 2 , ncols = 1 + len(k_vals) , figsize = (4*(1 + len(k_vals)), 8))

for row , (name , image) in enumerate(images.items()):
    M , N , _ = image.shape

    ax = axes[row , 0] if axes.ndim == 2 else axes[row]
    ax.imshow(image)
    ax.set_title(f'{name} (original)')
    ax.axis('off')

    W = image_to_graph(image)

    for col, k in enumerate(k_vals, start=1):
        labels = spectral_clustering(W, k)
        seg = labels.reshape(M, N)

        ax = axes[row , col]
        ax.imshow(seg, cmap = 'tab10')
        ax.set_title(f'k={k}')
        ax.axis('off')

plt.tight_layout()
plt.show()

#Special case for Mario: 
#With 1600 clusters we should observe no changes in the morphology of the image.
#W_d2b = image_to_graph(d2b)
#clusters = spectral_clustering(W_d2b , 1600)
#seg_d2b = clusters.reshape(M , N)

#plt.figure()
#plt.imshow(seg_d2b , cmap = 'tab10')
#plt.title("Super Mario (d2b) with k = 1600")
#plt.show()