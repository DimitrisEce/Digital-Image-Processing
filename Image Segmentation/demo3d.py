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

#Code for Demo 3d.

data = loadmat('dip_hw_3.mat')

d2a = data['d2a']
d2b = data['d2b']

images = {'d2a' : d2a , 'd2b' : d2b}
T1 = 200
T2 = 2
fig , axes = plt.subplots(nrows = 2 , ncols = 2 , figsize = (8, 8))

for row , (name , image) in enumerate(images.items()):
    M , N , _ = image.shape

    ax = axes[row , 0] 
    ax.imshow(image)
    ax.set_title(f'{name} (original)')
    ax.axis('off')

    W = image_to_graph(image)

    labels = n_cuts_recursive(W, T1 , T2)
    seg = labels.reshape(M, N)
    k = labels.max() + 1
    cmap = plt.cm.get_cmap('nipy_spectral', k)
    ax = axes[row , 1]
    ax.imshow(seg , cmap = cmap)
    ax.set_title(f'n-cuts rec\n(T1={T1}, T2={T2})')
    ax.axis('off')

plt.tight_layout()
plt.show()