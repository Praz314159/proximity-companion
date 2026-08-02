"""Rung 4: N(2L) for the unit equation (L/4)(1+prod y) = prod(1-y)
over (L/2)-subsets of mu_L minus {1}, L = 32 (gate: must output
26,084) or L = 64 (the 128->64 rung).

MITM: halves H1 = {1..L/2-1}, H2 = {L/2..L-1}. Join per
(j1, sigma1) x (j2, sigma2) bucket pair on the packed key
(Q mod p1)*p2 + (Q mod p2), third-prime verification on matches.
Accidental-collision probability ~ C(63,31)/(p1 p2 2^31) ~ 1e-10.

Usage: python3 rung4_pod.py 32|64
"""
import sys
import time

import numpy as np
import cupy as cp

L = int(sys.argv[1])
CONST = (2 * L) // 8
P1, P2, P3 = 2013265921, 2130706433, 2113929217
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.0f}s] {msg}", flush=True)


def gen_mu(p, n):
    a = 2
    while True:
        if all(pow(a, (p - 1) // q, p) != 1
               for q in (2, 3, 5, 7, 127, 63, 31, 15)
               if (p - 1) % q == 0):
            break
        a += 1
    g = pow(a, (p - 1) // n, p)
    assert pow(g, n // 2, p) == p - 1
    return g


def build_half(hexp, inverse):
    """Half tables for all three primes (uint32) + j, sigma."""
    n = len(hexp)
    out = []
    for p in (P1, P2, P3):
        g = gen_mu(p, L)
        q = np.empty(1 << n, dtype=np.uint64)
        q[0] = 1
        for k, e in enumerate(hexp):
            v = (1 - pow(g, e, p)) % p
            if inverse:
                v = pow(v, p - 2, p)
            lo = 1 << k
            np.multiply(q[:lo], np.uint64(v), out=q[lo:2 * lo])
            q[lo:2 * lo] %= np.uint64(p)
        out.append(q.astype(np.uint32))
        del q
    j = np.zeros(1 << n, dtype=np.uint8)
    s_ = np.zeros(1 << n, dtype=np.uint8)
    for k, e in enumerate(hexp):
        lo = 1 << k
        j[lo:2 * lo] = j[:lo] + 1
        s_[lo:2 * lo] = (s_[:lo].astype(np.uint16) + e) % L
    return out, j, s_


def bucket_sort(cols, j, s_, keyed):
    """Group rows by bucket b = j*L + sigma; within each bucket
    sort by the packed key (cols[0]*P2 + cols[1]) if keyed.
    Returns (packedkey or cols reordered, q3, offsets)."""
    b = j.astype(np.uint32) * L + s_
    nb = int(b.max()) + 1
    perm = np.argsort(b, kind='stable')
    cnt = np.bincount(b, minlength=nb)
    off = np.concatenate(([0], np.cumsum(cnt))).astype(np.int64)
    del b
    n = len(perm)
    packed = np.empty(n, dtype=np.uint64)
    q3 = np.empty(n, dtype=np.uint32)
    CH = 1 << 27
    for lo in range(0, n, CH):
        pr = perm[lo:lo + CH]
        packed[lo:lo + CH] = cols[0][pr].astype(np.uint64) * \
            np.uint64(P2) + cols[1][pr]
        q3[lo:lo + CH] = cols[2][pr]
    del perm
    if keyed:
        for i in range(nb):
            a, bnd = off[i], off[i + 1]
            if bnd - a > 1:
                o = np.argsort(packed[a:bnd], kind='stable')
                packed[a:bnd] = packed[a:bnd][o]
                q3[a:bnd] = q3[a:bnd][o]
    return packed, q3, off


log(f"L = {L}, const = {CONST}: building H1 (inverse tables)...")
c1, j1, s1 = build_half(list(range(1, L // 2)), True)
log("building H2 (forward tables)...")
c2, j2, s2 = build_half(list(range(L // 2, L)), False)
log("bucketing H1...")
k1, q31, off1 = bucket_sort(c1, j1, s1, keyed=False)
del c1, j1, s1
log("bucketing + key-sorting H2...")
k2, q32, off2 = bucket_sort(c2, j2, s2, keyed=True)
del c2, j2, s2
log("tables ready; starting GPU join...")

# targets per class
g1m, g2m, g3m = gen_mu(P1, L), gen_mu(P2, L), gen_mu(P3, L)
T1 = [(CONST * (1 + pow(g1m, c, P1))) % P1 for c in range(L)]
T2 = [(CONST * (1 + pow(g2m, c, P2))) % P2 for c in range(L)]
T3 = [(CONST * (1 + pow(g3m, c, P3))) % P3 for c in range(L)]

# H1 to GPU (packed key parts must be recomputable: we stored the
# PACKED key for H1 too -- unpack: i1 = k1 // P2, i2 = k1 % P2)
k1g = cp.asarray(k1)
q31g = cp.asarray(q31)
del k1, q31
i1g = (k1g // cp.uint64(P2)).astype(cp.uint64)
i2g = (k1g % cp.uint64(P2)).astype(cp.uint64)
del k1g
q31g = q31g.astype(cp.uint64)

total = 0
mism = 0
NB1 = int(len(off1)) - 1
for bidx in range(len(off2) - 1):
    a2, b2e = int(off2[bidx]), int(off2[bidx + 1])
    if b2e == a2:
        continue
    jb, sb = divmod(bidx, L)
    j1need = L // 2 - jb
    if j1need < 0 or j1need > L // 2 - 1:
        continue
    kg = cp.asarray(k2[a2:b2e])
    qg = cp.asarray(q32[a2:b2e]).astype(cp.uint64)
    for s1v in range(L):
        c = (s1v + sb) % L
        if c == L // 2:
            continue
        b1 = j1need * L + s1v
        if b1 >= NB1:
            continue
        a1, b1e = int(off1[b1]), int(off1[b1 + 1])
        if b1e == a1:
            continue
        i1 = i1g[a1:b1e]
        i2 = i2g[a1:b1e]
        i3 = q31g[a1:b1e]
        need = ((cp.uint64(T1[c]) * i1) % cp.uint64(P1)) * \
            cp.uint64(P2) + (cp.uint64(T2[c]) * i2) % cp.uint64(P2)
        lo = cp.searchsorted(kg, need, side='left')
        hi = cp.searchsorted(kg, need, side='right')
        cnt = hi - lo
        has = cnt > 0
        if not bool(has.any()):
            continue
        need3 = (cp.uint64(T3[c]) * i3[has]) % cp.uint64(P3)
        rep = qg[lo[has]]
        ok3 = rep == need3
        total += int(cnt[has][ok3].sum())
        mism += int((~ok3).sum())
log(f"JOIN DONE: N({2*L}) = {total}   (third-prime mismatches "
    f"discarded: {mism})")
print(f"RESULT N({2*L}) = {total}")
