import glob
import numpy as np
import re

# Return all AUC, F1, F1 threshold, F1 confusion matrix values, F2, F2 threshold, F2 confusion matrix values for all output files matching a given pattern.
def read_results(outputdir = 'Output_AE', pattern = '*.txt'):
    outputfiles = [f for f in glob.glob(outputdir + '/*.txt') if re.search(outputdir + '/' + pattern,f)]
    o = outputfiles 
    dim = []
    
    auc = []
    f1 = []
    f1t = []
    f2 = []
    f2t = []
    
    f1_cm = []
    f2_cm = []
    
    for fn in o:
        
        with open(fn) as txt:
            auc.append( float( txt.readline().strip().split(' ')[1] ))
            
            txt.readline()
            a = txt.readline().strip().split(' ')
            s = []
            for e in a:
                l = re.sub(r'[^a-zA-Z0-9.]', '', e)
                if l != '':
                    s.append(l)
            
            f1.append(float(s[1]))
            f1t.append(float(s[3]))
            cm  = [float(s[6]), float(s[7]), float(s[8]), float(s[9])]
            f1_cm.append(cm)
            
            txt.readline()
            a = txt.readline().strip().split(' ')
            s = []
            for e in a:
                l = re.sub(r'[^a-zA-Z0-9.]', '', e)
                if l != '':
                    s.append(l)
            
            f2.append(float(s[1]))
            f2t.append(float(s[3]))
            cm  = [float(s[6]), float(s[7]), float(s[8]), float(s[9])]
            f2_cm.append(cm)

    
    return np.array(auc), np.array(f1), np.array(f1t), np.array(f1_cm), np.array(f2), np.array(f2t), np.array(f2_cm)
