"""
s10: s = 32 replication of the mechanism dissection (s09) on the CLOSED
landscape -- every multi-orbit prime above the crossover, ground truth,
no weight truncation below 8. Claims R1=M2, R2=M3, R3=one-primitive at k>=3.
"""
import sys, json, time, itertools, statistics
from pathlib import Path
import numpy as np, sympy, vanish

DATA = Path(__file__).resolve().parent.parent.parent / "data"
import sys as _sys; _sys.path.insert(0, str((__import__("pathlib").Path(__file__)).resolve().parent.parent))
from _lib import ensure
X = sympy.symbols('x')
CROSS = 46704

def find_vecs(p, wcap=8):
    pw = [int(x) for x in vanish.subgroup(p, 32)[:16]]
    def enum(base):
        out = {}
        for w in range(0, wcap + 1):
            for sup in itertools.combinations(range(8), w if w <= 8 else 8):
                if len(sup) != w: continue
                for signs in itertools.product((1, -1), repeat=w):
                    s = 0
                    for i, sg in zip(sup, signs): s = (s + sg * pw[base + i]) % p
                    out.setdefault(s, []).append((sup, signs, w))
        return out
    A, B = enum(0), enum(8)
    vecs = []
    for s, la in A.items():
        lb = B.get((p - s) % p)
        if lb:
            for (s1, g1, w1) in la:
                for (s2, g2, w2) in lb:
                    if 0 < w1 + w2 <= wcap:
                        v = np.zeros(16, dtype=np.int64)
                        for i, sg in zip(s1, g1): v[i] = sg
                        for i, sg in zip(s2, g2): v[8 + i] = sg
                        vecs.append(v)
    return vecs

def orbit_rep(v):
    best = None
    for k in range(32):
        w = np.zeros(16, dtype=np.int64)
        for i in range(16):
            j = (i + k) % 32; sg = 1
            if j >= 16: j -= 16; sg = -1
            w[j] += sg * v[i]
        for s in (1, -1):
            t = tuple(int(s * c) for c in w)
            if best is None or t < best: best = t
    return best

def main():
    js = json.load(open(ensure("badset_s32.json")))["primes"]
    rows = []
    for ps, cw in js.items():
        p = int(ps)
        if p <= CROSS: continue
        tot = sum(int(c) for c in cw.values())
        wmax = max(int(w) for w, c in cw.items() if int(c) > 0)
        if tot // 32 >= 2 and wmax <= 8:
            rows.append((p, tot // 32))
    print(f"population: {len(rows)} multi-orbit primes above crossover, w<=8")
    n_shared = n_indep = n_viol = n_gcd_ok = n_gcd_bad = n_multi_prim = n_skip = 0
    logs = []
    t0 = time.time()
    for idx, (p, k) in enumerate(rows):
        reps = {}
        for v in find_vecs(p):
            reps.setdefault(orbit_rep(v), v)
        rl = list(reps.values())
        if len(rl) < 2: n_skip += 1; continue
        polys = [sympy.Poly([int(c) for c in v[::-1]], X) for v in rl]
        g32 = int(vanish.subgroup(p, 32)[1])
        gcds = []
        for a in range(len(polys)):
            for b in range(a + 1, len(polys)):
                R = int(sympy.resultant(polys[a].as_expr(), polys[b].as_expr(), X))
                if R == 0:
                    n_shared += 1
                    d = sympy.gcd(polys[a], polys[b])
                    gcds.append(d)
                    if int(d.eval(g32) % p) == 0: n_gcd_ok += 1
                    else: n_gcd_bad += 1
                else:
                    n_indep += 1
                    if R % p != 0: n_viol += 1
                    logs.append(float(np.log(abs(R)) / np.log(p)))
        if len(gcds) > 1:
            base = gcds[0]
            if any(sympy.gcd(base, d).degree() == 0 for d in gcds[1:]):
                n_multi_prim += 1
        if idx % 100 == 0: print(f"  {idx}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"shared pairs: {n_shared} (gcd carries: {n_gcd_ok}, cofactor: {n_gcd_bad})")
    print(f"indep pairs: {n_indep}, p|Res violations: {n_viol}, skipped: {n_skip}")
    print(f"primes with >1 unrelated primitive among shared pairs: {n_multi_prim}")
    if logs: print(f"log_p|Res|: min {min(logs):.2f} med {statistics.median(logs):.2f} max {max(logs):.2f}")
    checks = [("R1 p|Res for every independent pair", n_viol == 0),
              ("R2 gcd carries accident in shared pairs", n_gcd_bad == 0),
              ("R3 one primitive per prime (shared pairs)", n_multi_prim == 0)]
    ok = True
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name); ok &= passed
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
