import numpy as np
from scipy.stats import entropy

def rolling_variance(signal, window=5):
    return np.array([
        np.var(signal[i:i+window])
        for i in range(len(signal)-window)
    ])

def rolling_entropy(signal, window=5):
    ent = []
    for i in range(len(signal)-window):
        hist, _ = np.histogram(signal[i:i+window], bins=5, density=True)
        ent.append(entropy(hist + 1e-6))
    return np.array(ent)
