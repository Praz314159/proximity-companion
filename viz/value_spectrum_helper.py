"""Helper: full |S(chi)| magnitude array for the shell A-map at a
good prime (recomputed, ~1s), for distribution figures."""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'landscape'))
sys.path.insert(0, os.path.join(HERE, '..'))


def full_mags(p):
    from value_spectrum import fiber_histogram, primitive_root
    N, dom = fiber_histogram(p)
    g = primitive_root(p)
    idx = np.empty(p - 1, dtype=np.int64)
    x = 1
    for i in range(p - 1):
        idx[i] = x
        x = x * g % p
    f = N[idx].astype(np.float64)
    S = np.fft.fft(f)
    mags = np.abs(S)
    mags[0] = 0
    return mags
