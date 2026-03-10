#Importing the necessary libraries.
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random

from functions import *

def main():

    #Loading image as dictated in the assignment.
    filename_reference = 'ref_img.jpg'
    image_reference = Image.open(fp = filename_reference)
    image_reference = image_reference.convert('L')
    image_reference = np.array(image_reference).astype(np.float32)/255
    
    filename_input = 'input_img.jpg'
    image_input = Image.open(fp = filename_input)
    image_input = image_input.convert('L')
    image_input = np.array(image_input).astype(np.float32)/255
    
    #####################################################################################################################################
    
    #Demonstration of equalization routine.
    e_Lg = 128
    
    e_input_image = image_reference
    
    e_output_image_greedy = perform_histogram_equalization(e_input_image , 'greedy' , e_Lg)
    e_output_image_non_greedy = perform_histogram_equalization(e_input_image , 'non-greedy' , e_Lg)
    e_output_image_distrurbance = perform_histogram_equalization(e_input_image , 'post-disturbance' , e_Lg)
    
    e_input_image_hist = calculate_hist_of_image(e_input_image)
    e_output_image_greedy_hist = calculate_hist_of_image(e_output_image_greedy)
    e_output_image_non_greedy_hist = calculate_hist_of_image(e_output_image_non_greedy)
    e_output_image_distrurbance_hist = calculate_hist_of_image(e_output_image_distrurbance)
    
    plt.figure(1 , figsize = (15 , 5))
    
    plt.subplot(2 , 4 , 1)
    plt.bar(e_input_image_hist.keys() , e_input_image_hist.values() , width = 1 / 255)
    plt.title('Input')
    
    plt.subplot(2 , 4 , 2)
    plt.bar(e_output_image_greedy_hist.keys() , e_output_image_greedy_hist.values() , width = 1 / (e_Lg - 1))
    plt.title('Greedy')
    
    plt.subplot(2 , 4 , 3)
    plt.bar(e_output_image_non_greedy_hist.keys() , e_output_image_non_greedy_hist.values() , width = 1 / (e_Lg - 1))
    plt.title('Non Greedy')
    
    plt.subplot(2 , 4 , 4)
    plt.bar(e_output_image_distrurbance_hist.keys() , e_output_image_distrurbance_hist.values() , width = 1 / (e_Lg - 1))
    plt.title('Post Disturbance')
    
    plt.subplot(2 , 4 , 5)
    plt.imshow(e_input_image , cmap = 'grey')
    plt.title('Input')
    plt.axis('off')
    
    plt.subplot(2 , 4 , 6)
    plt.imshow(e_output_image_greedy , cmap = 'grey')
    plt.title('Greedy')
    plt.axis('off')
    
    plt.subplot(2 , 4 , 7)
    plt.imshow(e_output_image_non_greedy , cmap = 'grey')
    plt.title('Non Greedy')
    plt.axis('off')
    
    plt.subplot(2 , 4 , 8)
    plt.imshow(e_output_image_distrurbance , cmap = 'grey')
    plt.title('Post Disturbance')
    plt.axis('off')
    
    plt.suptitle(f'Histogram equalization for Lg = {e_Lg}' , fontsize = 22)
    plt.tight_layout()
    #plt.show()
    
    #####################################################################################################################################
    
    #Demonstration of matching routine.
    m_Lg = 256
    m_input_image = image_input
    
    m_reference_image = image_reference
    m_output_image_greedy = perform_histogram_matching(m_input_image , m_reference_image , 'greedy' , m_Lg)
    m_output_image_non_greedy = perform_histogram_matching(m_input_image , m_reference_image , 'non-greedy' , m_Lg)
    m_output_image_post_disturbance = perform_histogram_matching(m_input_image , m_reference_image , 'post-disturbance' , m_Lg)
    
    m_reference_image_hist = calculate_hist_of_image(m_reference_image , False)
    m_output_image_greedy_hist = calculate_hist_of_image(m_output_image_greedy , False)
    m_output_image_non_greedy_hist = calculate_hist_of_image(m_output_image_non_greedy , False)
    m_output_image_post_disturbance_hist = calculate_hist_of_image(m_output_image_post_disturbance , False)
    
    plt.figure(2 , figsize = (15 , 5))
    
    plt.subplot(2 , 4 , 1)
    plt.bar(m_reference_image_hist.keys() , m_reference_image_hist.values() , width = 1 / 255)
    plt.title('Reference')
    
    plt.subplot(2 , 4 , 2)
    plt.bar(m_output_image_greedy_hist.keys() , m_output_image_greedy_hist.values() , width = 1 / (m_Lg - 1))
    plt.title('Greedy')
    
    plt.subplot(2 , 4 , 3)
    plt.bar(m_output_image_non_greedy_hist.keys() , m_output_image_non_greedy_hist.values() , width = 1 / (m_Lg - 1))
    plt.title('Non Greedy')
    
    plt.subplot(2 , 4 , 4)
    plt.bar(m_output_image_post_disturbance_hist.keys() , m_output_image_post_disturbance_hist.values() , width = 1 / (m_Lg - 1))
    plt.title('Post Disturbance')
    
    plt.subplot(2 , 4 , 5)
    plt.imshow(m_reference_image , cmap = 'grey')
    plt.title('Reference')
    plt.axis('off')
    
    plt.subplot(2 , 4 , 6)
    plt.imshow(m_output_image_greedy , cmap = 'grey')
    plt.title('Greedy')
    plt.axis('off')
    
    plt.subplot(2 , 4 , 7)
    plt.imshow(m_output_image_non_greedy , cmap = 'grey')
    plt.title('Non Greedy')
    plt.axis('off')
    
    plt.subplot(2 , 4 , 8)
    plt.imshow(m_output_image_post_disturbance , cmap = 'grey')
    plt.title('Post Disturbance')
    plt.axis('off')
    
    plt.suptitle(f'Histogram Matching for Lg = {m_Lg} ' , fontsize = 22)
    plt.tight_layout()
    #plt.show()
    
    #####################################################################################################################################
    
    #Histogram calculation showcase.
    c_input_image = image_input
    
    c_input_image_hist = calculate_hist_of_image(c_input_image)
    
    plt.figure(3 , figsize = (15 , 4))
    
    plt.subplot(1 , 2 , 1)
    plt.hist(c_input_image.ravel() , bins = 256 , range = (0 , 1) , density = False)
    plt.title('Built-In')
    
    plt.subplot(1 , 2 , 2)
    plt.bar(c_input_image_hist.keys() , c_input_image_hist.values() , width = 1 / 255)
    plt.title('Mine')
    
    plt.suptitle('Comparison of histogram calculation methods.')
    plt.tight_layout()
    #plt.show()
    
    #####################################################################################################################################
    
    #Showcase of what dithering does to the image.
    
    d_input_image = image_reference
    d_output_image = add_disturbance(d_input_image)
    
    d_input_image_hist = calculate_hist_of_image(d_input_image)
    d_output_image_hist = calculate_hist_of_image(d_output_image)
    
    plt.figure(4 , figsize = (15 , 7))
    
    plt.subplot(2 , 2 , 1)
    plt.bar(d_input_image_hist.keys() , d_input_image_hist.values() , width = 1 / 511)
    plt.title('Pre Disturbance')
    
    plt.subplot(2 , 2 , 2)
    plt.hist(d_output_image.ravel() , bins = 512  , range = (0 , 1) , density = False)
    plt.title('After Disturbance')
    
    plt.subplot(2 , 2 , 3)
    plt.imshow(d_input_image , cmap = 'grey')
    plt.title('Pre Disturbance')
    plt.axis('off')
    
    plt.subplot(2 , 2 , 4)
    plt.imshow(d_output_image, cmap = 'grey')
    plt.title('After Disturbance')
    plt.axis('off')
    
    
    plt.suptitle('Pre and Post Disturbance Comparison')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()



