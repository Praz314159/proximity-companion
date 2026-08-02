"""
s12: does the STRUCTURE claim hold in Z[zeta] (the ring the review says is
its natural home)? Tests the ingredient conj:stack needs, on existing data.

The polynomial structure theorem was vacuous: a top-degree accident v and
its shift x*v are Q[x]-COPRIME (gcd | x^{s/2}+1, irreducible), so the
resultant tax exiled every accident prime. But in Z[zeta] = Z[x]/(x^{s/2}+1),
x is a UNIT, so (v) = (x*v): v and its shift generate the SAME IDEAL. The
claim to restore: at a prime p above crossover, all box accidents lie in one
rank-1 ideal -- they share a common ideal factor alpha_P beyond the forced
prime P. Test statistic per multi-orbit prime:

    N(I_p) = index of  I_p = sum_i (u_i)   (Z-lattice in Z[zeta], deg s/2)

Both u_i in P => P subset I_p => p | N(I_p). Two outcomes:
  N(I_p) = p        : I_p = P, accidents ideal-INDEPENDENT  (bad: p exceptional)
  N(I_p) = p * big  : accidents share alpha_P of norm N(I_p)  (GOOD: one primitive)

conj:stack needs the GOOD case at all but finitely many primes. s=32 uses the
exhaustive closed bad set, so this is ground truth, not a sample.
Also: the crisp demonstration that ideal-gcd sees through a shift where the
polynomial resultant did not.
"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
import sympy
from sympy.matrices.normalforms import hermite_normal_form

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s10", HERE / "s10_mechanism_s32.py")
s10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s10)
DATA = HERE.parent.parent / "data"
import sys as _sys; _sys.path.insert(0, str((__import__("pathlib").Path(__file__)).resolve().parent.parent))
from _lib import ensure
HALF = 16                      # deg Q(zeta_32) = phi(32) = 16
CROSS = 46704

def negacyclic_matrix(v):
    """Rows = the 16 negacyclic shifts x^k * v in Z[x]/(x^16+1).
    Its determinant (abs) is the algebraic norm N(v); its row-span is the
    ideal (v) as a Z-lattice."""
    M = np.zeros((HALF, HALF), dtype=object)
    cur = [int(c) for c in v]
    for k in range(HALF):
        M[k] = cur
        # multiply by x: x^16 = -1  =>  shift right, negate wrap
        cur = [-cur[HALF - 1]] + cur[:HALF - 1]
    return M

def lattice_index(vectors):
    """N(I) for I = sum (u_i): index of the row-span of stacked negacyclic
    circulants. Full-rank 16-lattice => |det of any Z-basis| via HNF."""
    rows = np.vstack([negacyclic_matrix(v) for v in vectors])
    # dimensions as rows (16 x 16k), full row rank 16; HNF is 16 x 16,
    # index of the generated lattice = |product of its diagonal|
    M = sympy.Matrix(rows.tolist()).T
    hnf = hermite_normal_form(M)
    idx = 1
    for i in range(hnf.shape[0]):
        idx *= int(hnf[i, i])
    return abs(idx)

def recover(p):
    reps = {}
    for v in s10.find_vecs(p, wcap=8):
        reps.setdefault(s10.orbit_rep(v), np.array(v, dtype=object))
    return list(reps.values())

def main():
    js = json.load(open(ensure("badset_s32.json")))["primes"]
    multi = []
    for ps, cw in js.items():
        p = int(ps)
        if p <= CROSS:
            continue
        tot = sum(int(c) for c in cw.values())
        wmax = max((int(w) for w, c in cw.items() if int(c) > 0), default=0)
        if tot // 32 >= 2 and wmax <= 8:
            multi.append(p)
    print(f"multi-orbit primes above crossover (exhaustive, w<=8): {len(multi)}")

    # (1) the crisp fix demonstration: u vs its shift
    p0 = multi[0]
    vs = recover(p0)
    u = vs[0]
    xu = np.array([-int(u[HALF - 1])] + [int(c) for c in u[:HALF - 1]], dtype=object)
    Ru = int(sympy.resultant(
        sympy.Poly(list(u[::-1]), sympy.symbols('x')).as_expr(),
        sympy.Poly(list(xu[::-1]), sympy.symbols('x')).as_expr(),
        sympy.symbols('x')))
    Nu = lattice_index([u])
    Nuxu = lattice_index([u, xu])
    print(f"\n[fix demo] at p={p0}:  poly Res(u, x*u) = {Ru}  (coprime => old tax exiled p)")
    print(f"           ideal N((u)) = {Nu},  N((u)+(x*u)) = {Nuxu}  (equal => same ideal)")
    assert Nuxu == Nu, "shift must generate the same ideal"
    print("           => ideal-gcd sees through the shift; the Q[x] hole is closed.")

    # (2) the structure test across all multi-orbit primes
    print(f"\n[structure] N(I_p)/p for every multi-orbit prime:")
    one_primitive = 0; total = 0
    for p in multi:
        vs = recover(p)
        if len(vs) < 2:
            continue
        total += 1
        norms = [lattice_index([v]) for v in vs]
        NI = lattice_index(vs)
        nmin = min(norms)
        is_one = (NI == nmin)
        one_primitive += is_one
        print(f"  p={p:>7}: orbits={len(vs)}  N(u_i)/p={sorted(n//p for n in norms)}"
              f"  N(I_p)/p={NI//p}  min/p={nmin//p}"
              f"  {'ONE primitive' if is_one else 'MULTIPLE primitives'}")
    checks = [("F fix: shift generates same ideal", Nuxu == Nu),
              ("S structure: N(I_p) == min N(u_i) at every multi-orbit prime",
               one_primitive == total)]
    ok = True
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name); ok &= passed
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
