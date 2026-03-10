import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


###################################################################################################################################
#fir_conv:

#This functions implements the convolution between an image and a mask.
#It contains optinal handles for input and mask origin.
#I also included a Fourier Flag for convolution method selection.
#Upon later clarification I understand that the Fourier method is illegal.
#However I am keeping it in order to validate the summation method, since the former
#is more intuitive and robust. Thus, it makes a good reference for code performance.

#Input: image (np.array) , mask (np.array) , input_img_origin (tuple) , mask_origin (tuple) , fourier_flag (boolean)
#Output: convolution (np.array) , output_origin (tuple)

def fir_conv(input_img_array , mask , input_img_origin = None , mask_origin = None , fourier_flag = True):

    #First we extract the image and mask dimensions.
    img_height , img_width = input_img_array.shape
    mask_height , mask_width = mask.shape

    #Mask origins default to the center so that the filter is applied symmetrically
    #around each pixel.
    if mask_origin is None:
        mask_origin = np.array([mask_height // 2 , mask_width // 2] , dtype = np.int32)
    else:
        mask_origin = np.array(mask_origin , dtype = np.int32)

    #Image origins default to [0,0].
    if input_img_origin is None:
        input_img_origin = np.array([0 , 0] , dtype = np.int32)
    else:
        input_img_origin = np.array(input_img_origin , dtype = np.int32)

    #Convolution size should be (Height + Mask_Height - 1)x(Width + Mask_Width - 1) according 
    #to DIP theory.
    conv_height = img_height + mask_height - 1
    conv_width = img_width + mask_width - 1

    #The convolution's [0,0] pixel corresponds in image coordinates to 
    #the input's origin shifted my the mask's origin.
    output_origin = input_img_origin + mask_origin
    
    if fourier_flag is True:
    #The Fourier implementation is pretty straight-forward and fast.
    #The fast-Fourier-transforms of both the image and the mask are calculated. 
    #The convolution is defined as a product of the two in the frequency domain.
    #The inverse Fourier is applied to the result, thus giving us the full convolution.
    #Note how no explicit padding is required. fft2 handles it internally through the s 
    #handle. 
        img_f = np.fft.fft2(input_img_array , s = (conv_height , conv_width))
        mask_f = np.fft.fft2(mask , s = (conv_height , conv_width))

        convolution = img_f * mask_f
        convolution = np.fft.ifft2(convolution)
        #We discard the small imaginary parts since they are the result
        #of floating point arithmetic errors and not real filter outputs.
        convolution = np.real(convolution)

        return convolution , output_origin
    
    #Now for the Fourier-free version.

    #We remember how the convoltuion must be (Height + Mask_Heght - 1)x(Width + Mask_Width - 1).
    #Thus we need to zero-pad the image to the following dimensions.
    pad_vert = mask_height - 1
    pad_hor = mask_width - 1

    #np.pad does exactly that. Adds mask_height - 1 zero rows on the top and bottom of the image.
    #Also adds mask_wodth - 1 zero columns to the left and right.
    img_padded = np.pad(input_img_array , ((pad_vert , pad_vert) , (pad_hor , pad_hor)) , mode = 'constant' , constant_values = 0.0)

    #preallocating the convolution array for speed.
    convolution = np.zeros((conv_height , conv_width) , dtype = np.float64)

    #This loop is the essence of the convolution process. It is loyal to the algorithm described
    #in 1.1. 
    #The double summation is performed through the following trick:
    #for each mask element mask[i , j] (-> h(k1 , k2)) we multiply by the 
    #corresponding shifted part of the zero-padded image(-> f(n1 - k1 , n2 - k2)). Then we sum it 
    #(ΣΣ) to the output. 
    #This allows us to use a vectorized approach and avoids looping through the countless image
    #array elements. 
    for i in range(mask_height):
        for j in range (mask_width):
            convolution += mask[i , j] * img_padded[i : i + conv_height , j : j + conv_width]
            

    return convolution , output_origin   

###################################################################################################################################
#sobel_edge:

#This functions implements the Sobel edge detection algorithm as described in 2.2.
#It carries the flags of fir_conv for ease of use.
#Inputs: image (->np.array) , threshold (->float) input_img_origin/mask_origin/fourier_flag as described before , invert_flag (->boolean)
#Outputs: output (->np.array).
#I added the invert flag because the results looks better in the eye as dark lines on
#white background.
def sobel_edge(image , threshold = 0.4 , input_img_origin = None , mask_origin = None , fourier_flag = True , invert_flag = True):

    #Standard Sobel masks.
    vertical_mask = np.array([[-1 , 0 , 1] , [-2 , 0 , 2] , [-1 , 0 ,1]] , dtype = np.float32)
    horizontal_mask = np.array([[1 , 2 , 1] , [0 , 0 , 0] , [-1 , -2 , -1]] , dtype = np.float32)

    #Convolution calculation as required in 2.2.
    g1 , _ = fir_conv(image , vertical_mask , input_img_origin , mask_origin , fourier_flag)
    g2 , _ = fir_conv(image , horizontal_mask , input_img_origin , mask_origin , fourier_flag)

    #Since our fir_conv function returns the full size convolution, we need to 
    #resize to the original dimensions. 
    mask_height , mask_width = vertical_mask.shape
    img_height , img_width = image.shape
    #Taking into account the shift introduced by mask_origin for resizing.
    if mask_origin is None:
        pad_vert = mask_height // 2
        pad_hor = mask_width // 2
    else: 
        pad_vert , pad_hor = mask_origin
    #Removing padding.
    g1 = g1[pad_vert : pad_vert + img_height , pad_hor : pad_hor + img_width]
    g2 = g2[pad_vert : pad_vert + img_height , pad_hor : pad_hor + img_width]

    #Before proceeding we set the outer edges of our convolutions to copy the closest inner layer.
    #This eliminates padding artifacts.
    g1[0 , :] = g1[1 , :]   
    g1[-1 , :] = g1[ -2, :] 
    g1[: , 0] = g1[: , 1]  
    g1[: , -1] = g1[: , -2] 

    g2[0 , :] = g2[1 , :]
    g2[-1 , :] = g2[-2 , :]
    g2[: , 0] = g2[: , 1]
    g2[: , -1] = g2[: , -2]

    #Finally we faithfully implement the process shown in 2.2. Pretty straightforward.
    g1 = g1**2
    g2 = g2**2

    g = g1 + g2
    g = g**0.5

    output = (g >= threshold).astype(np.int32)

    if invert_flag is True:
        output = 1 - output
        
    return output

###################################################################################################################################
#log_kernel:

#This function creates a mask according to the Laplacian of Gaussian kernel.
#It is legacy code and will not be used, however I decided to include it to showcase
#the different approaches I tried.
#Inputs: sigma (->float) , L (->int)
def log_kernel(sigma , L : int = None):

    #The default value for L is to be set as 2*k+1. The selection of k
    #makes sure that the mask spans +-3sigma, where the Gaussian has decayed almost
    #entirely.
    if L is None:
        k = int(np.ceil(3 * sigma))
        L = 2*k + 1
    else:
    #If L is provided, k is calculated so that the kernel is centered correctly.
        k = (L - 1) // 2

    #To discretize the process we create the grid on which to sample the kernel.
    #x1 and x2 are both (2k+1)x(2k+1). x1 holds the row coordinates while x2 the column.
    #x1 looks something like this: [[-k -k -k] , [-(k-1) , -(k-1) , -(k-1)] , ... , [k , k ,k]]
    #and x2 is its transpose.
    x1 , x2 = np.mgrid[-k : k + 1 , -k : k + 1]
    #We now evaluate the LoG at every grid point.
    u = (x1**2 + x2**2) / (2*sigma**2)
    h = 1 / (np.pi * sigma**4) * (1 - u) * np.exp(-u)

    #Demeaning is crucial. We want to eliminate any DC terms in order for constant regions 
    #to have a zero output. In other words we need our filter to be zero-sum.
    h -= h.mean()
    h = h.astype(np.float32)
    
    return h    

###################################################################################################################################
#log_edge:

#This functions performs the log_edge detection algorithm as shown in 1.4, along pre and post processings.
#Processing was deemed necessary since the results weren't ideal.
def log_edge(image , threshold = 0.1 , invert_flag = True , post_process_flag = False , sigmoid_flag = False , clamp_flag = False , gain = 10 , cutoff = 0.5 , high = 0.8 , low = 0.2):
    
    #This is the pre-processing part. We have two choices.

    #A more timid approach is the S-shaped contrast boost.
    #It pushes mid tones towards the extremes while preserving a small band.
    #The high/low limits were tweaked through experimentation shown later.
    if sigmoid_flag:
        image = 1.0 / (1.0 + np.exp(-gain*(image - cutoff)))

    #This is a simple and aggressive approach. Small values are forced to black, high to white
    #and mid tones to a single gray. I would like to experiment with more ranges, but time is running out.
    if clamp_flag:
        out = np.empty_like(image)
        map_low = image <= low
        map_high = image >= high
        map_mid = ~(map_low | map_high)
        out[map_low] = 0.0
        out[map_high] = 1.0
        out[map_mid] = 0.5
        image = out
    
    
    mask = np.array([[0 , 0 , -1 , 0 , 0] , [0 , -1 , -2 , -1 , 0] , [-1 , -2 , 16 , -2 , -1] , [0 , -1 , -2 , -1 , 0] , [0 , 0 , -1 , 0 , 0]] , dtype = np.float32)

    #Convoluting with assignment mask.
    g , _ = fir_conv(image , mask , None , None , False)
    
    mask_height , mask_width = mask.shape

    #Padding is yet again removed.
    pad_vert = mask_height // 2
    pad_hor = mask_width // 2
    
    img_height , img_width = image.shape
    
    g = g[pad_vert : pad_vert + img_height , pad_hor : pad_hor + img_width]

    #We build a sign map of the convolution.
    signs = np.sign(g)
    #A magnitude map is built as well.
    magnitude = np.abs(g)
    height , width = g.shape

    #Preallocating zero crossings.
    zero_crossings = np.zeros_like(signs , dtype = bool)

    #The zero-crossings are defined as the locations where the gradient changes direction, aka changes sign.
    #To detect such places we look for negative products of neighbouring pixels.
    #vectorized operations allow us to avoid iteration resulting in very decent running times.
    zero_crossings[1 : height , :] = (signs[1 : height , :] * signs[0 : height - 1 , :]) < 0
    zero_crossings[: , 1 : width] = (signs[: , 1 : width] * signs[: , 0 : width - 1]) < 0

    #To make the algorithm more adaptive, we don't look for plain sign changes.
    #That makes noise quite prevelant.
    #We introduce a threshold for more dynamic control for zero-crossing detection.
    edge_map = zero_crossings & (magnitude >= threshold)
    output = edge_map.astype(np.int32)

    #This is an attemp to remove noise. It is a quite aggressive approach that keeps edge
    #pixels with four or more neighbours. 
    #The idea is that true edges most likely appear as continous lines, thus isolated
    #noise will be scrapped. I don't feel great about the results it yields.
    if post_process_flag:
        filter_1 = np.ones((4,4) , dtype = np.int32)
        edge_map , _ = fir_conv(edge_map , filter_1 , None , None , False)
        counts = edge_map[1 : 1 + img_height , 1 : 1 + img_width]
        output = (counts >= 4).astype(np.int32)
        
    if invert_flag:
        return 1 - output
    return output

###################################################################################################################################
#circ_hough:

#This is the Hough circle detection implementation. 
#The edge map is transformed to a vote map for possible center coordinates and radii.
#A selected number of top candidates are kept and identified as circles.
#dim is considered a scalar here. The N1 and N2 values are extracted as the shape
#of edge map (full image resolution). This implementation came as more intuitive for me.

def circ_hough(image , R_max , dim , V_min , R_min = 200 , mode = 1 , K = 5):

    #Different modes correspond to different edge maps.
    if mode == 1:
        edge_map = sobel_edge(image , threshold = 0.3 , invert_flag = False , fourier_flag = False)
    elif mode == 2:
        edge_map = log_edge(image , threshold = 0.1 , clamp_flag = True , high = 0.9 , low = 0.4 , invert_flag = False)

    #We have show in experiments that image and map dimensions agree.
    #This will be the size of the accumulator.
    map_height , map_width = edge_map.shape

    #Radii are evenly spaced between R_min and R_max
    radii = np.linspace(R_min , R_max , dim)

    #We convert 360 one-degree angles to radians for use in trigonometric functions.
    #Finer sampling than 360 was found to be ineffective and increase cost.
    #It would, perhaps make sense in very high resolution circles.
    angles = np.deg2rad(np.arange(360))

    #These correspond to unit circle offsets.
    #When we wish to examine other circles we just multiply by R.
    coss = np.cos(angles)
    sinn = np.sin(angles)

    #Preallocation of lists of tuples.
    centers = []
    radii_out = [] 
    detections = []

    #We now extract the coordinates of zeros crossings as non-zero elements (we know that
    #they are ones) of the edge_map.
    edges_y , edges_x = np.nonzero(edge_map)

    #Here we start the main loop. For every radius we defined in the linespace earlier,
    #we compute circle offsets by multiplying with said radius. 
    for radius in radii:
        #Rounding to integers was deemed necessary since we are counting pixels in essence.
        hor = np.round(radius * coss).astype(int)
        vert = np.round(radius * sinn).astype(int)
        
        #We now merge the horizontal and vertical offsets to and stack.
        #Examining for unique values is important.
        #The presence of duplicates due to rounding would disrupt
        #the "election" by inflating centers that point to duplicates.
        offsets = np.unique(np.stack((hor, vert), axis=1), axis=0)
        acc = np.zeros((map_height , map_width) , dtype = int)

        #The voting process can now begin. We iterate through every edge pixel.
        for x , y in zip(edges_x , edges_y):
            #For a circle of that particular radius (were radius is the current parent loop position)
            #passing through (x , y) , it's center must be radius units away.
            #Thus we get all possible center coordinates.
            xc = x - offsets[: , 0]
            yc = y - offsets[: , 1]

            #We only keep positions that make sense.
            valid = (xc >= 0) & (xc < map_width) & (yc >= 0) & (yc < map_height)
            #And now we accumulate votes.
            acc[yc[valid], xc[valid]] += 1
        
        #Any cell that accumulated more that the sufficient vote amount is considered
        #an acceptable candidate for current radius.
        ys_peaks, xs_peaks = np.nonzero(acc >= V_min)

        #Now each elected cell is recorded in the detections list of tuples.
        for x0, y0 in zip(xs_peaks, ys_peaks):
            detections.append((acc[y0,x0], float(x0), float(y0), float(radius)))
    #Sorting candidates based on vote count. We use the first element of the tuples, which corresponds 
    #to the votes. Note that our tuples are in the form : votes , x-coord , y-coord , radius.
    detections.sort(key=lambda t: t[0], reverse=True)
    #Only the top specified number is kept.
    topK = detections[:K]
    #Extracting the centers from the  sorted tuples to numpy array (we ignore the rest).
    centers = np.array([[x0, y0] for _, x0, y0, _ in topK], dtype=float)
    #Same here for radii.
    radii_out = np.array([r for _, _, _, r in topK], dtype=float)

    return centers , radii_out