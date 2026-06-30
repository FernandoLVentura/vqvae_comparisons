import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from astropy.io import fits
import glob
import gzip
import numpy as np
import os
from os import listdir
import PIL
from PIL import Image
import re
import sys


num_points = 55

outputdir = 'ROCs'
filename = 'overlaid_ALL_ROC'

datadir = 'Output_AE'

typ_trained  = 'vqvae_supervised_CT_[0-9]{1,2}_AUC_arr.txt'
unl_trained  = 'vqvae_unsupervised_CT_[0-9]{1,2}_AUC_arr.txt'
fully_tested = 'vqvae_unsupervised_fullset_CT_[0-9]{1,2}_AUC_arr.txt'

A_o = [f for f in glob.glob(datadir + '/*.txt') if re.search(datadir + '/' + typ_trained, f)]
B_o = [f for f in glob.glob(datadir + '/*.txt') if re.search(datadir + '/' + unl_trained, f)]
C_o = [f for f in glob.glob(datadir + '/*.txt') if re.search(datadir + '/' + fully_tested, f)]

def get_roc_vals(filenames):
    auc = []
    x_roc = []
    y_roc = []
    for fn in filenames:
        with open(fn) as txt:
            auc.append(float( txt.readline().strip().split(' ')[0] ))
            
            s = txt.readline().strip().split(' ')
            x_roc.append([float(e) for e in s])
            
            s = txt.readline().strip().split(' ')
            y_roc.append([float(e) for e in s])
    return auc, x_roc, y_roc




def get_y_vals(x_roc, y_roc):
    out_arr = [[] for a in range(num_points)]
    for i in range(len(y_roc)):
        ya = y_roc[i]
        xa = x_roc[i]
        for j in range(len(ya)):
            x = xa[j]
            y = ya[j]
            
            ind = x/stepsize
            ind = np.min([ind, num_points-1.])
            ind = np.max([ind, 0.])
            ind = int(ind)
            
            out_arr[ind].append(y)
    
    return out_arr



def get_mean_curves(arr):
    val_arr = np.array([np.mean(a) for a in arr])
    std_arr = np.array([np.std(a)  for a in arr])
    min_arr = np.array([np.min(a)  for a in arr])
    max_arr = np.array([np.max(a)  for a in arr])
    stdmin_arr = val_arr - std_arr
    stdmax_arr = val_arr + std_arr
    return val_arr, std_arr, min_arr, max_arr, stdmin_arr, stdmax_arr



# Read in ROC points from the files
A_auc, A_x_roc, A_y_roc = get_roc_vals(A_o)
B_auc, B_x_roc, B_y_roc = get_roc_vals(B_o)
C_auc, C_x_roc, C_y_roc = get_roc_vals(C_o)


# Blocks to average over
stepsize = 1./num_points
x_val = np.arange(0., 1., stepsize)


# Get the array of y values for each block
A_arr = get_y_vals(A_x_roc, A_y_roc)
B_arr = get_y_vals(B_x_roc, B_y_roc)
C_arr = get_y_vals(C_x_roc, C_y_roc)


# Mean value, std and minmax curves
A_val, A_std, A_min, A_max, A_stdmin, A_stdmax = get_mean_curves(A_arr)
B_val, B_std, B_min, B_max, B_stdmin, B_stdmax = get_mean_curves(B_arr)
C_val, C_std, C_min, C_max, C_stdmin, C_stdmax = get_mean_curves(C_arr)

# Plot overlaid ROCs
A_lb = "A: Avg. AUC = " + str(np.round(np.mean(A_auc),4))
B_lb = "B: Avg. AUC = " + str(np.round(np.mean(B_auc),4))
C_lb = "C: Avg. AUC = " + str(np.round(np.mean(C_auc),4))

plt.clf()

plt.plot(x_val, A_val, color="blue", label=A_lb)
plt.plot(x_val, B_val, color="darkorange", label=B_lb)
plt.plot(x_val, C_val, color="darkgreen", label=C_lb)

plt.plot([0,1],[0,1], color="navy", linestyle="dotted")

plt.fill_between(x_val, A_stdmin, A_stdmax, alpha=0.1, color="blue")
plt.fill_between(x_val, B_stdmin, B_stdmax, alpha=0.1, color="orange")
plt.fill_between(x_val, C_stdmin, C_stdmax, alpha=0.1, color="green")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.savefig(outputdir + '/' + filename + '_ROC_ABC.png')
