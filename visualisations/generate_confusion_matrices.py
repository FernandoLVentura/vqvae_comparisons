import matplotlib
matplotlib.use('Agg')
import glob
import numpy as np
from matplotlib import pyplot as plt
from os import listdir
import numpy as np
from astropy.io import fits
import PIL
from PIL import Image
import gzip
import os
import sys
import textwrap

from read_results import read_results

#auc, f1, f1t, f1_cm, f2, f2t, f2_cm


# This script is just a sample of how to generate the confusion matrices and box and whisker diamgrams


fully_tested = read_results(outputdir = 'Output_VQVAE', pattern = 'vqvae_CT_[0-9]{1,2}.txt')


outfol = 'Output_VQVAE' # Save results here
fe = 'VQVAE' # Filenames start with
names = ['Vector Quantised Variational Autoencoder']
# TP-TN-FP-FN


def wraplabel(ax, width):
    labels = []
    for label in ax.get_xticklabels():
        text = label.get_text()
        labels.append(textwrap.fill(text, width=width, break_long_words=False))
    ax.set_xticklabels(labels, rotation=0)

def save_cm(mat, fn):
    plt.clf()
    axes = plt.axes()
    axes.set_xticks([0,1])
    axes.set_xticklabels(['True Exotic', 'True Typical'], fontsize=20, wrap=True)
    axes.set_yticks([0,1])
    axes.set_yticklabels(['Predicted Exotic', 'Predicted Typical'], fontsize=20, wrap=True)
    plt.imshow(mat, cmap = 'Blues')
    plt.text(0, 0, 'TP: ' + str(np.round(mat[0][0],2)) + ' %', 
             va = 'center', ha = 'center', fontsize=20, bbox=dict(facecolor='white'))
    plt.text(1, 0, 'FN: ' + str(np.round(mat[0][1],2)) + ' %', 
             va = 'center', ha = 'center', fontsize=20, bbox=dict(facecolor='white'))
    plt.text(0, 1, 'FP: ' + str(np.round(mat[1][0],2)) + ' %', 
             va = 'center', ha = 'center', fontsize=20, bbox=dict(facecolor='white'))
    plt.text(1, 1, 'TN: ' + str(np.round(mat[1][1],2)) + ' %', 
             va = 'center', ha = 'center', fontsize=20, bbox=dict(facecolor='white'))
    plt.savefig(fn)



# Unlabelled trained, full testing set
cm = fully_tested[3]
full_cm = [np.mean(cm[:,0]), np.mean(cm[:,1]), 
           np.mean(cm[:,2]), np.mean(cm[:,3])]
full_cm_sd = [np.std(cm[:,0]), np.std(cm[:,1]), 
              np.std(cm[:,2]), np.std(cm[:,3])]

cm_total = np.sum(full_cm)
full_cm_pc = [100.*full_cm[0]/cm_total, 100.*full_cm[1]/cm_total, 
             100.*full_cm[2]/cm_total, 100.*full_cm[3]/cm_total]
full_sd_pc = [100.*full_cm_sd[0]/cm_total, 100.*full_cm_sd[1]/cm_total, 
             100.*full_cm_sd[2]/cm_total, 100.*full_cm_sd[3]/cm_total]

mat = [[full_cm_pc[0], full_cm_pc[3] ],[ full_cm_pc[2], full_cm_pc[1]]]
fn = outfol + '/'+fe+'_CM.png'
save_cm(mat, fn)


# Box and Whisker

# F1 / F2
labels = ['F1', 'F2']

plt.clf()
fig, ax = plt.subplots()
ax.set_ylabel('Score')
ax.boxplot([fully_tested[1],fully_tested[4]])
ax.set_xticklabels(labels)
wraplabel(ax, 20)

plt.savefig(outfol+'/'+fe+'_F1F2.png')

print('Mean F1: ' + str(np.mean(fully_tested[1])) )
print('Mean F2: ' + str(np.mean(fully_tested[4])) )


# AUC

labels = names

plt.clf()
fig, ax = plt.subplots()
ax.set_ylabel('AUC')
ax.boxplot([fully_tested[0]])
ax.set_xticklabels(labels, wrap=True)
wraplabel(ax, 20)

plt.savefig(outfol+'/'+fe+'_AUC.png')
