"""
Experiment 10 (revised): granularity strata of large-list words vs DEFICIT.

Testbed: fully enumerable C = RS[F_17, L=F_17^*, k=4], n=16 (smooth, closed under
negation), all 17^4 = 83521 codewords enumerated. Capacity delta_min = 12/16, Johnson
= 8/16. We SWEEP the radius delta over {8..12}/16 (deficit Delta = (12-delta_err)/16
from Johnson down to capacity), and at each:
  - hill-climb (several restarts) for a word with a large list Lambda(f, delta);
  - measure the granularity stratum of each list-codeword = # FRI folds it stays
    delta-close to the folded f (stratum 0 = finest = dies on first fold).

Question for the folding-induction program (S6): is the finest stratum (stratum 0)
suppressed as the deficit grows (which would let the induction reduce the problem), or
does it stay the bulk (telescoping obstruction is real)? Report the finest-fraction and
full stratum histogram as a function of deficit.
"""

import numpy as np

p, n, k = 17, 16, 4
L = np.array([pow(3, i, p) for i in range(n)], dtype=np.int64)
inv2 = pow(2, p - 2, p)

V = np.stack([(L ** j) % p for j in range(k)], axis=1)
coeffs = np.array(np.meshgrid(*[range(p)] * k, indexing="ij")).reshape(k, -1).T
CW = np.unique((coeffs @ V.T) % p, axis=0)
print(f"RS[F_{p}, n={n}, k={k}]: {CW.shape[0]} codewords; "
      f"capacity={ (n-k)/n:.3f} (12/16), Johnson={1-(k/n)**0.5:.3f} (8/16)\n")

rng = np.random.default_rng(0)


def list_mask(f, derr):
    return (CW != f[None, :]).sum(axis=1) <= derr


def list_size(f, derr):
    return int(list_mask(f, derr).sum())


def hill_climb(f0, derr, iters=30):
    f = f0.copy()
    best = list_size(f, derr)
    for _ in range(iters):
        improved = False
        for i in rng.permutation(n):
            cur = f[i]
            for val in range(p):
                if val == cur:
                    continue
                f[i] = val
                s = list_size(f, derr)
                if s > best:
                    best, cur, improved = s, val, True
                else:
                    f[i] = cur
        if not improved:
            break
    return f, best


def fold_vec(word, dom, gamma):
    idx = {int(x): i for i, x in enumerate(dom.tolist())}
    seen, d2, w2 = set(), [], []
    for x in dom.tolist():
        if x in seen:
            continue
        xm = (p - x) % p
        seen.update((x, xm))
        ge, go = int(word[idx[x]]), int(word[idx[xm]])
        even = (ge + go) * inv2 % p
        odd = (ge - go) * inv2 % p * pow(x, p - 2, p) % p
        d2.append(x * x % p)
        w2.append((even + gamma * odd) % p)
    return np.array(w2, dtype=np.int64), np.array(d2, dtype=np.int64)


def granularity(cw, f, derr, gammas):
    dom, cf, cc, g = L.copy(), f.copy(), cw.copy(), 0
    for gamma in gammas:
        cf, dom2 = fold_vec(cf, dom, gamma)
        cc, _ = fold_vec(cc, dom, gamma)
        dom = dom2
        thr = derr * len(dom) // n
        if int((cc != cf).sum()) <= thr:
            g += 1
        else:
            break
    return g


gammas = [int(x) for x in rng.integers(1, p, size=4)]
print(f"{'delta':>7} {'Delta':>6} {'maxlist':>8} {'finest%':>8}  stratum histogram "
      f"(g:count)")
for derr in (12, 11, 10, 9, 8):     # delta = derr/16 ; capacity 12, Johnson 8
    Delta = (n - k - derr) / n      # capacity(=12/16) - delta
    best_f, best_sz = None, -1
    for t in range(16):
        start = (CW[rng.integers(CW.shape[0])].copy() if t % 2
                 else rng.integers(p, size=n))
        f, sz = hill_climb(start, derr)
        if sz > best_sz:
            best_f, best_sz = f, sz
    idxs = np.nonzero(list_mask(best_f, derr))[0]
    hist = {}
    for i in idxs:
        ggr = granularity(CW[i], best_f, derr, gammas)
        hist[ggr] = hist.get(ggr, 0) + 1
    finest = hist.get(0, 0) / len(idxs) if len(idxs) else 0
    hs = " ".join(f"{g}:{hist[g]}" for g in sorted(hist))
    print(f"{derr:>4}/16 {Delta:>6.3f} {best_sz:>8} {finest:>7.1%}  {hs}")
