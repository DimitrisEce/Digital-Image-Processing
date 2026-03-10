import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import time

from functions_2 import fir_conv , log_edge , sobel_edge , circ_hough


###################################################################################################################################
#Loading Image:

filename = 'basketball_large.png'
image = Image.open(fp = filename)
image = image.convert('L')
image = np.array(image).astype(np.float32)
image = image / 255

plt.figure(figsize =(20 , 10))
plt.imshow(image , cmap = 'grey')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

input("Press ENTER to continue…")
###################################################################################################################################
#Convolution validation tests. 

#Since the fft method is more robust, I use it as reference for validating the "manual" one.

mask = h = np.array([[0 , 0 , -1 , 0 , 0] , [0 , -1 , -2 , -1 , 0] , [-1 , -2 , 16 , -2 , -1] , [0 , -1 , -2 , -1 , 0] , [0 , 0 , -1 , 0 , 0]] , dtype = np.float32)

conv_fourier , _ = fir_conv(image , mask , None , None , True)
conv_iter , _ = fir_conv(image , mask , None , None , False)

Hf , Wf = conv_fourier.shape
Hi , Wi = conv_iter.shape
Him , Wim = image.shape
Hm , Wm = mask.shape

#Dimensions should agree. (They do)
print("Image size = ",Him,"x",Wim)
print("Mask size = ",Hm,"x",Wm)
print("Expected Convolution Size = ",Him + Hm - 1,"x",Wim + Wm - 1)
print("Fourier Convolution size = ",Hf,"x",Wf)
print("Iterative Summation Convolution size = ",Hi,"x",Wi)

#A very good performance metric is the mean difference of the two methods.
#By running the code we indeed see minute differences. 
diff = conv_fourier - conv_iter
diff = np.abs(diff)
mean_diff = np.mean(diff)
print("Mean Difference between Fourier and Iterative pixels:" ,mean_diff)

input("Press ENTER to continue…")
###################################################################################################################################
#Sobel demonstration. The Fourier flag is set to False for all experiments.

sobel = sobel_edge(image , 0.4 , None , None , False , True)

#As a first test, the input and output dimensions must agree.
Him , Wim = image.shape
He , We = sobel.shape

print("Image size = ",Him,"x",Wim)
print("Sobel array size = ",He,"x",We)

#We now experiment with the visual result by testing multiple thresholds values and depicting the results. 
thresholds = [0.3 , 0.4 , 0.5]

fig , axes = plt.subplots(1, len(thresholds), figsize=(18, 6))
for ax , threshold in zip(axes , thresholds):
    sobel = sobel_edge(image , threshold , None , None , False , True)
    ax.imshow(sobel, cmap='gray')
    ax.set_title(f"Sobel Edges for Threshold = {threshold}")
    ax.axis('off')

plt.tight_layout()
plt.show()
#For a deeper dive into the relationship between the thresholds and the detected points we test 100 threshold values and plot the results.
thresholds_lin = np.linspace(0.001 , 1.5 , 100)
points = []
for threshold_l in thresholds_lin:
    sobel = sobel_edge(image , threshold_l , None , None , False , False)
    #With the inverted flag set to False, the sum directly shows the number of ones (aka edge points) contained within the output.
    count = np.sum(sobel)
    points.append(count)

plt.figure(figsize = (8 , 5))
plt.plot(thresholds_lin , points , marker = 'x')
plt.xlabel("Threshold")
plt.ylabel("Number of points detected")
plt.title("Edge points detected per threshold in the Sobel Method")
plt.grid(True)
plt.show()

#An interesting insight is provided by overlaying the detected edges to the original image. I selected a threshold of 0.4
#for this demonstration since I find to be the most visually appealing.
sobel = sobel_edge(image , 0.4 , None , None , False , True)
plt.figure(figsize = (8 , 5))
plt.imshow(image, cmap='gray')
plt.contour(sobel, levels=[0.5], colors='r', linewidths=0.5)
plt.axis('off')
plt.show()

input("Press ENTER to continue…")
###################################################################################################################################
#LoG Demonstration: 

#Time to validate our log_edge routine through experiments.

log_1 = log_edge(image , threshold = 0.1)
log_2 = log_edge(image , post_process_flag = True)
log_3 = log_edge(image , sigmoid_flag = True)
log_4 = log_edge(image , clamp_flag = True)

#All sizes must agree.
print("Image shape: " , image.shape , "Transform Shapes: " , log_1.shape , log_2.shape , log_3.shape , log_4.shape)

fig , axes = plt.subplots(2 , 2 , figsize = (12 , 10))

plots = [(log_1 , "LoG with threshold = 0.1") , (log_2 , "LoG with threshold = 0.1 and post-processing") , (log_3 , "LoG with threshold = 0.1 and sigmoid") , (log_4 , "LoG with threshold = 0.1 and clamping")]

for ax , (img , title) in zip (axes.flat , plots):
    ax.imshow(img , cmap = 'grey')
    ax.set_title(title)
    ax.axis('off')

plt.tight_layout()
plt.show()
    
#Now let's see if our edges correctly overlap with the original image.
log_ov = log_edge(image , threshold = 0.3 , clamp_flag = True , high = 0.8 , low = 0.4)

plt.figure(figsize = (8 , 5))
plt.imshow(image, cmap='gray')
plt.contour(log_ov, levels=[0.5], colors='r', linewidths=0.5)
plt.axis('off')
plt.show()

#For a deeper dive into the relationship between the thresholds and the detected points we test 100 threshold values and plot the results.
#we use iteration to produce a plot with each method's curve.
thresholds_lin = np.linspace(0.001 , 1.5 , 100)
methods = {
    "raw LoG":             lambda t: log_edge(image, threshold=t, invert_flag=False),
    "post-processed":      lambda t: log_edge(image, threshold=t, post_process_flag=True, invert_flag=False),
    "sigmoid preproc":     lambda t: log_edge(image, threshold=t, sigmoid_flag=True, invert_flag=False),
    "clamped preproc":     lambda t: log_edge(image, threshold=t, clamp_flag=True, invert_flag=False)
}

points = {name: [] for name in methods}
for t in thresholds_lin:
    for name, fn in methods.items():
        edge_map = fn(t)
        points[name].append(edge_map.sum())

plt.figure(figsize=(8,5))
for name, counts in points.items():
    plt.plot(thresholds_lin, counts, marker='.', label=name)

plt.xlabel("Threshold")
plt.ylabel("Number of points detected")
plt.title("Edge points detected per threshold (all four LoG variants)")
plt.legend()
plt.grid(True)
plt.show()


clamp = np.empty_like(image)
map_low = image <= 0.4
map_high = image >= 0.9
map_mid = ~(map_low | map_high)
clamp[map_low] = 0.0
clamp[map_high] = 1.0
clamp[map_mid] = 0.5

plt.figure(figsize = (8 , 5))
plt.imshow(clamp, cmap='gray')
plt.title("Result of Clamping in original image as used in circ_hough.")
plt.axis('off')
plt.show()

sigmoid = 1.0 / (1.0 + np.exp(-10*(image - 0.5)))

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(image, cmap='gray')
axes[0].set_title("Plain")
axes[0].axis('off')

axes[1].imshow(sigmoid, cmap='gray')
axes[1].set_title("Sigmoid")
axes[1].axis('off')

plt.tight_layout()
plt.show()
        


#Note that these experiments aren't exactly fair since each method may require its own threshold.

input("Press ENTER to continue…")
###################################################################################################################################
#ATTENTION. UNCOMMENT LINES FOR PLOTS TO APPEAR.

#Now we will perform a sort of grid search to determine the optimal combination of highs and lows for the clamping method
#along with different thresholds. Note that the original search contained many more values.

thresholds = [0.02 , 0.05 , 0.1 , 0.2 , 0.3]
highs = [0.8 , 0.9]
lows = [0.2 , 0.4]

for t in thresholds:
    for h in highs:
        for l in lows:
            log_grd = log_edge(image , threshold = t , clamp_flag = True , high = h , low = l)
            #plt.figure(figsize =(8 , 5))
            #plt.imshow(log_grd , cmap = 'grey')
            #plt.title(f"Log Edge Result with a threshold of {t} , high = {h} , low = {l}")
            #plt.axis('off')
            #plt.show()

#threshold = 0.02 , high = 0.9 , low = 0.4
#threshold = 0.05 , high = 0.9 , low = 0.4
#threshold = 0.1 , high = 0.8 , low = 0.4
#threshold = 0.1 , high = 0.9 , low = 0.4
#threshold = 0.2 , high = 0.8 , low = 0.4
#threshold = 0.3 , high = 0.9 , low = 0.2
#These appear promising. Hough will hopefully validate these claims.

input("Press ENTER to continue…")
###################################################################################################################################
#ATTENTION. UNCOMMENT LINES FOR PLOTS TO APPEAR.

#Now we will perform a sort of grid search to determine the optimal combination of gains and cutoffs for the sigmoid method
#along with different thresholds. Note that the original search contained many more values.

thresholds = [0.02 , 0.05]
gains = [5 , 10 , 15]
cutoffs = [0.4 , 0.6]

for t in thresholds:
    for g in gains:
        for c in cutoffs:
            log_grd_2 = log_edge(image , threshold = t , sigmoid_flag = True , gain = g , cutoff = c)
            #plt.figure(figsize =(8 , 5))
            #plt.imshow(log_grd_2 , cmap = 'grey')
            #plt.title(f"Log Edge Result with a threshold of {t} , gain = {g} , cutoff = {c}")
            #plt.axis('off')
            #plt.show()

#threshold = 0.02 , gain = 10 , cutoff = 0.4
#threshold = 0.05 , gain = 5 , cutoff = 0.4
#threshold = 0.05 , gain = 15 , cutoff = 0.6

#The post_processing routine was tested in both cases with unimpressive results, thus
#I will not discuss it further in the context of experiments.

input("Press ENTER to continue…")
###################################################################################################################################
#

H, W = image.shape
R_max = min(H, W) / 1.5      
dim   = 90                  
V_min = 60  
R_min = 200

centers, radii = circ_hough(image,R_min = R_min , R_max = R_max, dim = dim, V_min = V_min, mode = 1 , K = 10)
print("Sobel Centers: ")
print(centers)
print("Sobel radii: ")
print(radii)
fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(image, cmap='gray')
for (x0, y0), r in zip(centers, radii):
    circ = plt.Circle((x0, y0), r, edgecolor='r', facecolor='none', linewidth=2)
    ax.add_patch(circ)

ax.set_axis_off()
plt.title(f"Detected {len(centers)} circles (R_max={R_max:.1f}, V_min={V_min})")
plt.show()

centers, radii = circ_hough(image, R_min = R_min , R_max = R_max, dim = dim, V_min = V_min, mode = 2 , K = 10)
print("LoG Centers: ")
print(centers)
print("LoG radii: ")
print(radii)
fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(image, cmap='gray')
for (x0, y0), r in zip(centers, radii):
    circ = plt.Circle((x0, y0), r, edgecolor='r', facecolor='none', linewidth=2)
    ax.add_patch(circ)

ax.set_axis_off()
plt.title(f"Detected {len(centers)} circles (R_max={R_max:.1f}, V_min={V_min})")
plt.show()

input("Press ENTER to continue…")
###################################################################################################################################
#WARNING. UNCOMMENT LINES FOR CODE TO RUN. TAKES FOREVER.

V_mins = [10 , 50 , 70 , 100 , 200]

for V_min in V_mins:
    print("V_min = ",V_min)
    print("Sobel:")
    #centers, radii = circ_hough(image,R_min = R_min , R_max = R_max, dim = dim, V_min = V_min, mode = 1 , K = None)
    print("Circles Detected: " , len(centers))
    print("LoG:")
    #centers, radii = circ_hough(image,R_min = R_min , R_max = R_max, dim = dim, V_min = V_min, mode = 2 , K = None)
    print("Circles Detected: " , len(centers))