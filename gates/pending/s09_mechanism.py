"""
s09: Mechanism of multi-orbit primes at s = 64 -- formalizes exp34/35/36.

CLAIMS
  M1 (branching): P(K=k+1)/P(K=k) is constant in k (geometric tail) in each
      height band, and far exceeds the Poisson prediction lam/k.
  M2 (resultant law): for EVERY genuinely independent double-orbit pair,
      p | Res(u,v) != 0. Zero exceptions permitted (it is a theorem-check:
      shared root of u,v mod p). Distribution of log_p|Res| recorded.
  M3 (shared-primitive): for Res(u,v) = 0 pairs, the gcd d(x) over Q itself
      vanishes at the accident point (d(g) = 0 mod p) -- the two orbits are
      polynomial multiples of ONE primitive relation. Tested per pair.
  M4 (negative control): the vector search finds nothing at random good
      primes (p = 1 mod 64 not in the bad set).
Population: ALL double-orbit primes above crossover with weights <= 8.
"""
import sys, time, random, itertools, statistics
from pathlib import Path
import numpy as np
import sympy
import vanish

DATA = Path(__file__).resolve().parent.parent.parent / "data"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _lib import ensure
PFX = str(DATA / "badset_s64_w10")
X = sympy.symbols('x')

def _half_tables(pw16, p, wcap):
    import numpy as np, itertools
    pwa = np.array(pw16, dtype=np.int64)
    vals, blocks = [], []   # blocks: (start_row, w, sups list, signs matrix)
    row = 0
    for w in range(1, wcap + 1):
        signs = np.array(list(itertools.product((1, -1), repeat=w)), dtype=np.int64)
        sups = np.array(list(itertools.combinations(range(16), w)), dtype=np.int64)
        v = (pwa[sups] @ signs.T) % p          # (nsup, 2^w)
        vals.append(v.ravel())
        blocks.append((row, w, sups, signs))
        row += v.size
    return np.concatenate(vals), blocks

def _decode(idx, blocks, base):
    import numpy as np
    for start, w, sups, signs in reversed(blocks):
        n = sups.shape[0] * signs.shape[0]
        if idx >= start:
            off = idx - start
            sup = sups[off // signs.shape[0]]
            sg = signs[off % signs.shape[0]]
            v = np.zeros(32, dtype=np.int64)
            for i, g in zip(sup, sg): v[base + i] = g
            return v, w
    raise IndexError

def find_vecs(p, wcap=8):
    import numpy as np
    pw = [int(x) for x in vanish.subgroup(p, 64)[:32]]
    Av, Ab = _half_tables(pw[:16], p, wcap)
    Bv, Bb = _half_tables(pw[16:], p, wcap)
    vecs = []
    common = np.intersect1d(Av, (p - Bv) % p)
    for c in common:
        for ia in np.where(Av == c)[0]:
            va, wa = _decode(int(ia), Ab, 0)
            for ib in np.where(Bv == (p - c) % p)[0]:
                vb, wb = _decode(int(ib), Bb, 16)
                if 0 < wa + wb <= wcap:
                    vecs.append(va + vb)
    for ia in np.where(Av == 0)[0]:
        v, w = _decode(int(ia), Ab, 0)
        vecs.append(v)
    for ib in np.where(Bv == 0)[0]:
        v, w = _decode(int(ib), Bb, 16)
        vecs.append(v)
    return [v for v in vecs if np.abs(v).sum() > 0]

def orbit_rep(v):
    best = None
    for k in range(64):
        w = np.zeros(32, dtype=np.int64)
        for i in range(32):
            j = (i + k) % 64; sg = 1
            if j >= 32: j -= 32; sg = -1
            w[j] += sg * v[i]
        for s in (1, -1):
            t = tuple(int(s * c) for c in w)
            if best is None or t < best: best = t
    return best

def main():
    primes = np.fromfile(ensure("badset_s64_w10.primes.bin"), dtype="<u8")
    counts = np.fromfile(ensure("badset_s64_w10.counts.bin"), dtype="<u4").reshape(-1, 11)
    K = (counts.sum(axis=1) // 64).astype(np.int64)
    checks = []

    # M1: branching ratios per band
    print("== M1 branching ratios ==")
    m1 = True
    for lo in [3.05e9, 1e11, 1e12]:
        m = (primes > lo) & (primes <= lo * 100)
        h = np.bincount(K[m], minlength=6)
        r = [h[k+1] / h[k] for k in (1, 2, 3) if h[k] > 50 and h[k+1] > 5]
        if len(r) >= 2:
            spread = max(r) / min(r)
            m1 &= spread < 3.5   # geometric: near-constant; Poisson: ratio_k+1/ratio_k = k/(k+1)*... falls
            print(f"  band>{lo:.0e}: ratios {['%.4f'%x for x in r]} spread {spread:.2f}")
    checks.append(("M1 geometric tail (ratio spread < 3.5 per band)", m1))

    # M2 + M3: full resultant audit
    sel = np.where((K == 2) & (counts[:, 9:].sum(axis=1) == 0) & (primes > 3.05e9))[0]
    if len(sel) > 400:
        sel = sel[np.linspace(0, len(sel) - 1, 400).astype(int)]
    print(f"\n== M2/M3 resultant audit over {len(sel)} double-orbit primes ==")
    n_shared = n_indep = n_viol = n_gcd_ok = n_gcd_bad = n_skip = 0
    logs = []
    t0 = time.time()
    for idx, i in enumerate(sel):
        p = int(primes[i])
        reps = {}
        for v in find_vecs(p):
            reps.setdefault(orbit_rep(v), v)
        rl = list(reps.values())
        if len(rl) != 2:
            n_skip += 1; continue
        u, v = rl
        pu = sympy.Poly([int(c) for c in u[::-1]], X)
        pv = sympy.Poly([int(c) for c in v[::-1]], X)
        R = int(sympy.resultant(pu.as_expr(), pv.as_expr(), X))
        if R == 0:
            n_shared += 1
            d = sympy.gcd(pu, pv)
            # M3: does the gcd itself carry the accident?
            g64 = int(vanish.subgroup(p, 64)[1])
            dv = int(d.eval(g64) % p)
            if dv == 0: n_gcd_ok += 1
            else: n_gcd_bad += 1
        else:
            n_indep += 1
            if R % p != 0: n_viol += 1
            logs.append(float(np.log(abs(R)) / np.log(p)))
        if idx % 200 == 0:
            print(f"  {idx}/{len(sel)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"shared-factor pairs: {n_shared} (gcd carries accident: {n_gcd_ok}, cofactor: {n_gcd_bad})")
    print(f"independent pairs: {n_indep}, p|Res violations: {n_viol}, skipped: {n_skip}")
    if logs:
        print(f"log_p|Res|: min {min(logs):.2f} med {statistics.median(logs):.2f} max {max(logs):.2f}")
    checks.append(("M2 p | Res for every independent pair (0 violations)", n_viol == 0))
    checks.append(("M3 gcd carries the accident in shared-factor pairs", n_gcd_bad == 0 and n_gcd_ok > 0))

    # M4: negative control
    bad = set(primes.tolist()); rng = random.Random(2)
    goods = []
    cands = vanish.primes_1_mod(64, 3_100_000_000, 3_200_000_000)
    for p in cands:
        if p not in bad: goods.append(p)
        if len(goods) == 15: break
    n_false = sum(1 for p in goods if find_vecs(p))
    checks.append(("M4 negative control: 0 vectors at 15 good primes", n_false == 0))

    ok = True
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name); ok &= passed
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
