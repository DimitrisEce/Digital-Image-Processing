#Importing the necessary libraries.
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random

def calculate_hist_of_image(image_array , normalization_flag = False):

    image_array = image_array.flatten()

    keys , counts = np.unique(image_array , return_counts = True)

    if normalization_flag:
        counts = counts / np.size(image_array)
        
    histogram = dict(zip(keys, counts))

    return histogram

    #Creation of histogram as a dictionary. 

    #unique finds and returns the unique discrete values in the flattened image array along with their counts.
    #Activation of the normalization flag divides by total pixel (value) counts to convert to frequencies.
    #The two lists are zipped to a dictionary that contains all the necessary information to be considered a histogram.

########################################################################################################################################################

#Given the old-new correspondance dictionary, the function applies necessary luminance level modification to original image to return the final transform.
def apply_histogram_modification_transform(image , modification_transform , Lg = 128):

    #Flattening of image and dictionary dissection make it more intuitive to work with.
    flattened_image = image.ravel().astype(np.float32)
    initial_levels = np.array(list(modification_transform.keys()) , dtype = np.float32)
    transformed_levels = np.array(list(modification_transform.values()) , dtype = np.float32)

    #Sorting serves as a redundancy. The dictionaries should already be sorted in ascending order. It is a strict requirement for propper interpolation.
    indices = np.argsort(initial_levels)
    initial_levels = initial_levels[indices]
    transformed_levels = transformed_levels[indices]

    #Every pixel value of input image if linearly interpolated between the closest output points. Interpolation yields a smoother curve than a 
    # closest-value-wins policy. 
    modified_image = np.interp(flattened_image , initial_levels , transformed_levels , left = transformed_levels[0] , right = transformed_levels[-1]).astype(np.float32)

    #Rescaling [0 , Lg - 1] -> [0 , 1] to comply with assignment formatting.
    modified_image /= (Lg - 1)
    #Reshaping as to resemble input image.
    modified_image = modified_image.reshape(image.shape)

    return modified_image

########################################################################################################################################################

#Loyal somewhat vectorized implementation of algorithm 1.2 in its 1.5 form. 
def scrooge(image , histogram_reference , Lg = 128):
    #Input image is flattened for histogram to be extracted.
    flattened_image = image.ravel()
    luminance_levels , num_occurances = np.unique(flattened_image , return_counts = True)
    N = flattened_image.size

    #The following block produces the PMF of luminance levels. We need it to compute the threshold as Pref(gi). 
    prob_reference = np.zeros(Lg , dtype = np.float64)

    #Every floating point luminance level is rounded and corresponded to bins 0 ... Lg - 1. These bins are our gi-s. 
    for level , count in histogram_reference.items():
        #min avoids indexing overflow.
        j = min(int(round(level * (Lg - 1))) , Lg - 1)
        #Each level count is assigned to the corresponding bin.
        prob_reference[j] = count

    #We turn counts to frequencies thus yielding the desired PMF.
    prob_reference /= prob_reference.sum()
    #By scaling the PMF by N we get a vector of thresholds for every luminance level, like described in 1.2. 
    threshold = (prob_reference * N)

    bucket = 0
    filled_counts = 0

    transform = np.empty_like(num_occurances , dtype = np.int32)
    #This loop essentially implements the greedy logic. Enumeration of num_occurances essentially iterates through fi counts of input image while
    #keeping track of the position. i -> index , k -> counts. bucket is used as a helper index. It essentially tracks which gi-s have been "dealt-with".
    #filled_counts stores how many k are currently in the bucket. When the threshold is met, the algorithm moves to the next gi and resets filled_counts.
    #transform contains the "initial luminance levels fi -> output gi levels" correspondance. The greediness lies in the fact that we constantly look for
    #the smallest i (aka the smallest fi sum) that will satisfy our threshold. 
    for i , k in enumerate(num_occurances):
        #If adding k would exced threshold, move to next bucket.
        if filled_counts + k > threshold[bucket] and bucket < Lg - 1:
            bucket += 1
            filled_counts = 0
        transform[i] = bucket
        filled_counts += k

    #modification_transform is zipped as a dictionary of luminance level bucket correspondance as required by apply_modification_trasnform.
    modification_transform = dict(zip(luminance_levels , transform))
    matched_image = apply_histogram_modification_transform(image , modification_transform , Lg)

    return matched_image

########################################################################################################################################################

#Implementation of deficiency based approach as shown in 1.3.
def non_greedy(image , histogram_reference , Lg = 128):
    #As usual. Note that calculate_hist_of_image() was kind of ditched. It can be summed up in a single line anyway. 
    flattened_image = image.ravel()
    luminance_levels , num_occurances = np.unique(flattened_image , return_counts = True)
    N = flattened_image.size

    #PMF is created the same way as before. 
    prob_reference = np.zeros(Lg , dtype = np.float64)

    for level , count in histogram_reference.items():
        j = min(int(round(level * (Lg - 1))) , Lg - 1)
        prob_reference[j] += count

    prob_reference /= prob_reference.sum()
    #The threshold vector is created the same way. 
    threshold = prob_reference * N

    bucket = 0
    filled_counts = 0

    transform = np.empty_like(num_occurances , dtype = np.int32)
    #This loop implements the algorithm as described in 1.3.
    #For every fi the if-else block checks whether the deficiency is large enough for fi to be depicted in gi. Note that the gi-s are once again stored
    #in transform. If so, fi is dumped to the current gi and the algorithm checks the next one. Once current gi is filled according to the deficiency
    #requirment, the else block is activated. The current fi is assigned to the next output bin and filled_counts is updated.
    #Please note that when I refer to fi and gi the indices i are used in a general, non-particular way.
    for i in range(len(num_occurances)):
        k = num_occurances[i]
        #This is the deficiency.
        if (threshold[bucket] - filled_counts) >= (k / 2):
            transform[i] = bucket
            filled_counts += k
        else:
            bucket += 1
            #If every available gi output level is filled, the loop breaks and all remaining fi-s are dropped in the last bin. 
            if bucket >= Lg:
                transform[i : ] = Lg - 1
                break
            transform[i] = bucket
            filled_counts = k
    #As seen earlier.
    modification_transform = dict(zip(luminance_levels, transform))
    matched_image = apply_histogram_modification_transform(image , modification_transform , Lg)

    return matched_image

########################################################################################################################################################

#Helper function that adds noise in the image. 
def add_disturbance(image , d = None):

    #Scale image back to 0 ... 255 range to make noise magnitude compliant with 8-bit range.
    image = image * 255.0

    #Since d is considered constant and without an explicit value provided, it is calculated as the average luminace difference of neighbouring pixels.
    #It is essentially an estimate of the local contrast.
    if d is None:
        flattened_image = image.ravel()
        d = np.mean(np.abs(np.diff(flattened_image)))

    #A second array of the same dimensions that contains the noise is created and then added to the image.
    noise = np.random.uniform(-d/2 , d/2 , size = image.shape)
    image = image + noise
    #Clipping ensures that the range is acceptable. Values outside of this range cannot be tolerated.
    image = np.clip(image , 0.0 , 255.0)
    #Scaling back and returning.
    image = image.astype(np.float32) / 255.0

    return image

########################################################################################################################################################

#This fuctions implements paragraph 1.4. Nothing new here...
def post_disturbance(image , histogram_reference , Lg = 128):

    image = add_disturbance(image)
    equalized_image = scrooge(image , histogram_reference , Lg)

    return equalized_image

########################################################################################################################################################

#This function is the "soul" of the whole proccess. It calls the appropriate method, depending on user input.
#The code essentially performs matching to a reference histogram. Histogram equalization is treated as a special matching case.
#The only thing that changes is that the reference histogram must be uniform. Thus, perform_histogram_modification is called in both cases
#and delivers the result.
def perform_histogram_modification(image , histogram_reference , mode , Lg = 128):

    mode = mode.lower()
    
    if mode == 'greedy':
        equalized_image = scrooge(image , histogram_reference , Lg)

    elif mode == 'non-greedy':
         equalized_image = non_greedy(image , histogram_reference , Lg)

    elif mode == 'post-disturbance':
        equalized_image = post_disturbance(image , histogram_reference , Lg)

    else:
        raise ValueError(f"Unrecognized input.")

    return equalized_image

########################################################################################################################################################

#The main functionality of this function lies in the creation of the uniform histogram. It passes it as an argument in perform_histogram_modification
#so that the resulting image has a (relatively) uniform luminance level distribution.
def perform_histogram_equalization(image , mode , Lg = 128):

    #It is created as a dictionary of Lg discrete luminance levels with equal probability.
    histogram_reference = {j/(Lg - 1): 100 for j in range(Lg)}
    equalized_image = perform_histogram_modification(image , histogram_reference , mode , Lg)

    return equalized_image

########################################################################################################################################################

#The same core logic applies. The only difference is found in the creation and passing of the reference histogram.
def perform_histogram_matching(image , image_reference ,  mode , Lg = 128):

    histogram_reference = calculate_hist_of_image(image_reference)
    equalized_image = perform_histogram_modification(image , histogram_reference , mode , Lg)

    return equalized_image


