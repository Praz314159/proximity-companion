#!/usr/bin/env python3
"""
s13: the ideal-structure test (s12) at s = 64, using the w<=12 bad set to
select multi-orbit primes. Extends tonight's exhaustive s=32 result (5/5
one-primitive) to the next scale, on a sample of the 207M-prime landscape.

Ring: Z[zeta_64], degree phi(64) = 32; box vectors on the 32-element
half-basis; negacyclic ring Z[x]/(x^32 + 1). For each multi-orbit prime we
recover its box accidents (s09.find_vecs), form the Z-lattice
I_p = sum_i (u_i), and test the SHARP one-primitive criterion

    N(I_p) == min_i N(u_i)

<=> the minimal-norm accident generates an ideal containing all the others
<=> every accident is an O-multiple of ONE primitive alpha_P.

Counts file is memory-mapped and scanned in chunks (never 21.5 GB in RAM).
"""
import sys, importlib.util, random
from pathlib import Path
import numpy as np
import sympy
from sympy.matrices.normalforms import hermite_normal_form

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s09", HERE / "s09_mechanism.py")
s09 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s09)
DATA = HERE.parent.parent / "data"
import sys as _sys; _sys.path.insert(0, str(HERE.parent))
from _lib import ensure
HALF = 32                          # deg Q(zeta_64) = phi(64) = 32
CROSS = 3_048_883_595
NCOL = 13


def negacyclic_matrix(v):
    """Rows = the 32 negacyclic shifts x^k * v in Z[x]/(x^32+1); its row-span
    is the ideal (v) as a Z-lattice, |det| = the algebraic norm N(v)."""
    M = np.zeros((HALF, HALF), dtype=object)
    cur = [int(c) for c in v]
    for k in range(HALF):
        M[k] = cur
        cur = [-cur[HALF - 1]] + cur[:HALF - 1]     # x * (.) mod x^32+1
    return M


def lattice_index(vectors):
    rows = np.vstack([negacyclic_matrix(v) for v in vectors])
    M = sympy.Matrix(rows.tolist()).T               # dims-as-rows, full rank 32
    hnf = hermite_normal_form(M)
    idx = 1
    for i in range(hnf.shape[0]):
        idx *= int(hnf[i, i])
    return abs(idx)


def recover(p):
    reps = {}
    for v in s09.find_vecs(p, wcap=8):
        reps.setdefault(s09.orbit_rep(v), np.array(v, dtype=object))
    return list(reps.values())


def select_multi_orbit(primes, path, n_per_band):
    """Multi-orbit (K>=2), weight<=8 (so find_vecs recovers all), above
    crossover, sampled across height bands. Chunked memmap scan."""
    counts = np.memmap(path, dtype="<u8", mode="r", shape=(len(primes), NCOL))
    bands = [(CROSS, 1e11), (1e11, 1e12), (1e12, 1e14)]
    picks = {b: [] for b in bands}
    CH = 4_000_000
    rng = random.Random(13)
    for lo in range(0, len(primes), CH):
        hi = min(lo + CH, len(primes))
        c = np.asarray(counts[lo:hi])               # 4M x 13 x 8 = 416 MB chunk
        K = c.sum(axis=1) // 64
        w9 = c[:, 9:].sum(axis=1)
        pr = primes[lo:hi]
        ok = (K >= 2) & (w9 == 0)
        for b in bands:
            m = ok & (pr > b[0]) & (pr <= b[1])
            for i in np.where(m)[0]:
                if len(picks[b]) < n_per_band * 40:
                    picks[b].append(int(pr[i]))
        if all(len(picks[b]) >= n_per_band * 40 for b in bands):
            break
    out = []
    for b in bands:
        out += rng.sample(picks[b], min(n_per_band, len(picks[b])))
    return sorted(out)


def main():
    primes = np.fromfile(ensure("badset_s64_w12.primes.bin"), dtype="<u8")
    print(f"bad set: {len(primes):,} primes; selecting multi-orbit sample...")
    sample = select_multi_orbit(primes, ensure("badset_s64_w12.counts.bin"), n_per_band=12)
    print(f"selected {len(sample)} multi-orbit primes (weight<=8) across 3 height bands\n")

    one_primitive = 0
    total = 0
    for p in sample:
        vs = recover(p)
        if len(vs) < 2:
            print(f"  p={p:>13}: only {len(vs)} orbit(s) recovered, skip")
            continue
        total += 1
        norms = [lattice_index([v]) for v in vs]
        NI = lattice_index(vs)
        nmin = min(norms)
        is_one = (NI == nmin)
        one_primitive += is_one
        print(f"  p={p:>13}: orbits={len(vs)}  N(u_i)/p={sorted(n // p for n in norms)}"
              f"  N(I_p)/p={NI // p}  min/p={nmin // p}"
              f"  {'ONE primitive' if is_one else 'MULTIPLE'}")
    print(f"\nONE-PRIMITIVE (N(I_p)==min N(u_i)): {one_primitive}/{total}")
    print("PASS" if one_primitive == total else "PARTIAL -- exceptional prime(s) found")
    return 0 if one_primitive == total else 1


if __name__ == "__main__":
    sys.exit(main())
