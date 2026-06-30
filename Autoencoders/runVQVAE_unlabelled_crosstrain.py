from astropy.io import fits
from astropy.stats import sigma_clip, sigma_clipped_stats
import gzip
import itertools
import keras
from matplotlib import animation 
from matplotlib import pyplot as plt
import numpy as np
from numpy import mean
import os
from os import listdir
import pandas as pd
import PIL
from PIL import Image
import random
from random import shuffl
import scipy.ndimage as ndimage
from scipy.ndimage.measurements import label
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.utils import shuffle
import sys
import tensorflow as tf
import tensorflow_addons as tfa
import time
import umap
import umap.plot

from keras import backend as K
from keras import regularizers
from keras.callbacks import ModelCheckpoint, CSVLogger
from keras.layers import  Lambda, Reshape, Conv2D, MaxPool2D, MaxPooling2D, UpSampling2D, ZeroPadding2D, Input, Dense, Conv2DTranspose, Flatten, BatchNormalization, Dropout
from keras.losses import binary_crossentropy
from keras.models import Sequential, Model

from sourcestamp_utils import *
from vq_vae_modified import *
from metrics_utils import *



no_epochs         = 50 # Number of epochs to train each run
latent_dimensions = 6
sigma_coeff = -1. # Sigma for clipping, -1 for no clipping

# Images for testing and training
unlabelled_images_dir = "fits_cutouts/unclassified"
test_images_typ_dir   = "fits_cutouts/typical"
test_images_exo_dir   = "fits_cutouts/exotic"

output_dir = "Output_VQVAE" # Directory to store output
output_name = 'vqvae_CT_' # Output filenames begin with

fraction_test_threshold = 0.5 # Fraction of the labelled sources to use for finding thresholds 
fraction_train = 1. # Fraction of sources to train with, 1.0 for all sources

inv = False

###############################
img_width, img_height = 128, 128
batch_size = 256
validation_split = 0.3
verbosity = 10
latent_dim = latent_dimensions
num_channels = 1

imdim = 128
input_shape = (img_height, img_width, num_channels)
###############################


do_sigma_clipping = True
if sigma_coeff < 0:
    do_sigma_clipping = False


# Model
#######################################################

def getTrainedVQVAE(training_data, latent_d):
    print("Training VQ-VAE...")
    get_vqvae().summary()
    data_variance = np.var(training_data)
    vqvae_trainer = VQVAETrainer(data_variance, latent_dim=latent_d, num_embeddings=128)
    #
    vqvae_trainer.compile(optimizer=keras.optimizers.legacy.Adam())
    vqvae_trainer.fit(training_data, epochs=no_epochs, batch_size=128)
    #
    trained_vqvae_model = vqvae_trainer.vqvae
    #
    return trained_vqvae_model, vqvae_trainer



#========================================================#

# Load in data
##############

print("Loading data...")

# Filenames only used when not loading from cache
fn_set  = [listdir(unlabelled_images_dir), listdir(test_images_typ_dir), listdir(test_images_exo_dir)] 
dir_set = [unlabelled_images_dir, test_images_typ_dir, test_images_exo_dir]
alldata, fnames = loadMultiImageArrays(
    fn_set, dir_set, dim = 128, do_shuffle = True, 
    sigma_clip = do_sigma_clipping, sigma_coeff = sigma_coeff)


training_data = np.array(alldata[0])
training_data_fn = fnames[0]
exo_test = alldata[2]
exo_test_fn = fnames[2]
num_test_sources = len(alldata[2]) # The number of exotic test sources

# An array of typical testing sets
typ_test_sets = []
typ_test_fn_sets = []
for i in range(int( len(alldata[1])/num_test_sources )):
    typ_test_sets.append(
        alldata[1][ int(i*num_test_sources):int((i+1)*num_test_sources) ] )
    typ_test_fn_sets.append(fnames[1][ int(i*num_test_sources):int((i+1)*num_test_sources) ])

    
typ_test_sets = np.array(typ_test_sets)
typ_test_fn_sets = np.array(typ_test_fn_sets)

for ind_test_set in range(len(typ_test_sets)):
    
    typ_test = typ_test_sets[ind_test_set] 
    typ_test_fn = typ_test_fn_sets[ind_test_set] 
    
    alldata = [training_data, typ_test, exo_test]
    fnames = [training_data_fn, typ_test_fn, exo_test_fn]

    output_fn = output_name + '_' + str(ind_test_set)
    
    # Train the model
    #################
    print("Training Model...")
    autoencoder, vqvae_trainer = getTrainedVQVAE( training_data, latent_dimensions)
    
    # Get layers from the model
    encoder = vqvae_trainer.get_layer('vq_vae').get_layer('encoder')
    decoder = vqvae_trainer.get_layer('vq_vae').get_layer('decoder')
    
    # Get the reconstructed images
    reconstructed_images = []
    for d in alldata:
        im = autoencoder.predict(d)
        reconstructed_images.append(im)
        
    # Latent Space Endcodings
    encoded_unl = encoder.predict(alldata[0])
    encoded_typ = encoder.predict(alldata[1])
    encoded_exo = encoder.predict(alldata[2])
    
    flat_encoded_unl = np.array([a.flatten() for a in encoded_unl])
    flat_encoded_exo = np.array([a.flatten() for a in encoded_exo])
    flat_encoded_typ = np.array([a.flatten() for a in encoded_typ])

    # UMAP
    reducer = umap.UMAP()
    
    combined_encoded = np.concatenate((flat_encoded_typ, flat_encoded_exo))
    embedding = reducer.fit_transform(combined_encoded)

    umap_typ = embedding[:len(encoded_typ)]
    umap_exo = embedding[len(encoded_typ):]
    
    print(str(len(umap_typ)) + ' typical sources')
    print(str(len(umap_exo)) + ' exotic sources')
    
    plt.clf() # UMAP plot
    plt.scatter(umap_typ[:, 0], umap_typ[:, 1], color='navy',  label='Typical Sources'  )
    plt.scatter(umap_exo[:, 0], umap_exo[:, 1], color='red',   label='Exotic Sources'   )
    
    plt.xlabel("p1")
    plt.ylabel("p2")
    plt.title("UMAP of the encoded forms")
    plt.legend()
    
    fn = output_dir + output_fn + '_UMAP_' + str(ind_test_set) + '.png'
    plt.savefig(fn)

    # Get the scores
    ################
    print('Calculating NCC scores...')
    
    scores = []
    for i in range(len(reconstructed_images)):
        s = []
        l = len(reconstructed_images[i])
        for j in range(l):
            s.append( score_NCC(reconstructed_images[i][j][:,:,0], alldata[i][j][:,:,0]) )
        scores.append(s)
        
    print('Done.')

    
    # Get and save metric results
    #############################
    typ = np.array(scores[1])
    exo = np.array(scores[2])
    get_metrics(output_fn, typ, exo, outfol = output_dir)
    
    # Save the score arrays for future processing
    out_str = 'Typ, Exo\n\n'
    out_str += ', '.join([str(s) for s in typ]) + '\n\n\n'
    out_str += ', '.join([str(s) for s in exo])
    
    f = open(
        output_dir + output_fn + '_' 
        + str(ind_test_set) + '.scores.txt', 'w')
    f.write(out_str)
    f.close()

    
    
    

    


