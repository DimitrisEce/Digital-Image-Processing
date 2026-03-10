import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.linalg import eigs

from image_to_graph import image_to_graph

####################################################################################################
#General checks.

#Loading the data from the .mat file as instructed.
data = loadmat('dip_hw_3.mat')

d1a = data['d1a']
d2a = data['d2a']
d2b = data['d2b']

#Getting a rough idea about what we are dealing with.
#It's-a-me Mario.
print("d1a dimensions: " , d1a.shape)
print("d2a dimensions: " , d2a.shape)
print("d2b dimensions: " , d2b.shape)

fig , axes = plt.subplots(1 , 2 , figsize = (8 , 4))

axes[0].imshow(d2a)
axes[0].set_title("Image d2a")
axes[0].axis('off')
axes[1].imshow(d2b)
axes[1].set_title('Image d2b')
axes[1].axis('off')
plt.tight_layout()
plt.show()

#Determining the unique luminace components of each image.

Md2a , Nd2a , Cd2a = d2a.shape
flat_d2a = d2a.reshape(Md2a * Nd2a , Cd2a)
unique_d2a = np.unique(flat_d2a, axis=0)
print("Striped Image (d2a) contains " , unique_d2a.shape[0] , "distinct colours.")

Md2b , Nd2b , Cd2b = d2b.shape
flat_d2b = d2b.reshape(Md2b * Nd2b , Cd2b)
unique_d2b = np.unique(flat_d2b, axis=0)
print("Super Mario Image (d2b) contains " , unique_d2b.shape[0] , "distinct colours.")

####################################################################################################
#image_to_graph validation:

A_d2a = image_to_graph(d2a)
A_d2a_m = image_to_graph(d2a , True)

#Quick equivelance test between the two methods. Exact match.
#I will inly use the default case from here onward. 
max_diff = np.max(np.abs(A_d2a - A_d2a_m))
print("Max abs diff:", max_diff)

#Quick sanity check of method success.

#Affinity Matrix must be symmetric.
assert np.array_equal(A_d2a , A_d2a.T)
#Diagonal entries must be 1.
assert np.all(np.diag(A_d2a) == 1)
#Uniform coloured images should yield an Affinity Matrix of ones.
flat_test_image = np.ones((100 , 100 , 3) , dtype = float) * 0.5
A_flat_test = image_to_graph(flat_test_image)
assert np.all(A_flat_test == 1)

#If no assertion errors appear, we are all set.