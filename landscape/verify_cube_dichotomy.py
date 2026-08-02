"""Stage 51 — the cube dichotomy proven and audited
(thm:cube-dichotomy, notes sec:sbc-surgery; replaces lem:halving).

  1. Theorem audit on the form itself (p = 2130706433, h = 6):
     random coefficient vectors with distinct-square twists never
     vanish on more than half the cube (200 trials); geometric
     vectors vanish on EXACTLY half, and their zero set is the
     predicted half-cube; dropping the distinct-square hypothesis
     admits the (1+e1)(1+e2) counterexample at 3/4 — the
     hypothesis is necessary.
  2. Sign-flip battery at (16,8) with section VALUES: every
     configuration's zero count lies in [0, 2^(h-1)] u {2^h}
     (the trichotomy); 70 configs at exactly half, 20 full.
  3. Factor-through-D' (lem:sign-multilinear, semantic check):
     fullness is a property of the COMPLEMENT full-fiber set D'
     alone. J_F = {3: 2, 4: 13}; sum_F J_F * C(8-F, F) = 33 = all
     fully-degenerate configs (20 at h >= 1 plus 13 singletons).
  4. The half-attainer coset law: every exactly-half zero set is a
     character coset {chi_T = c}; |T|-dist = {2: 56, 4: 13, 6: 1};
     the 56 quadratic supports are EXACTLY the fiber pairs whose
     level-s/2 images are 4th-root-torsion related (index distance
     2/4/6 mod 8, never odd), and every |T| >= 4 coset is the
     full-support parity character — the shell's product
     constraint appearing as an equality case. Nothing geometric.
"""
import itertools
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433


def form_zeros(phi, xs, p):
    """Zero sections of P(eps) = sum_j phi_j e_j(eps*x)."""
    h = len(xs)
    zeros = []
    for mask in range(1 << h):
        z = [(xs[i] if (mask >> i) & 1 == 0 else p - xs[i]) % p
             for i in range(h)]
        e = [1] + [0] * h
        for zi in z:
            for j in range(h, 0, -1):
                e[j] = (e[j] + zi * e[j - 1]) % p
        val = sum(phi[j] * e[j] for j in range(h + 1)) % p
        if val == 0:
            zeros.append(mask)
    return zeros


def theorem_audit(rng):
    h = 6
    # distinct-square twists: distinct x with x_i != +-x_j
    while True:
        xs = rng.sample(range(2, 10**6), h)
        if len({min(x, P - x) for x in xs}) == h:
            break
    ok = True
    for _ in range(200):
        phi = [rng.randrange(P) for _ in range(h + 1)]
        if all(v == 0 for v in phi):
            continue
        ok &= len(form_zeros(phi, xs, P)) <= 1 << (h - 1)
    # geometric: phi_j = (-1/x_k)^j, zero set = {eps_k = +1}
    for k in range(h):
        t = (P - pow(xs[k], P - 2, P)) % P
        phi = [pow(t, j, P) for j in range(h + 1)]
        zs = form_zeros(phi, xs, P)
        ok &= len(zs) == 1 << (h - 1)
        ok &= all((m >> k) & 1 == 0 for m in zs)  # eps_k = +1 half
    # necessity: equal twists admit > half
    xeq = [xs[0], xs[0]]
    ix = pow(xs[0], P - 2, P)
    phi_bad = [1, ix, ix * ix % P]
    zbad = form_zeros(phi_bad, xeq, P)
    ok &= len(zbad) == 3  # 3/4 of the cube
    return ok


def signflip_battery():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    w = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]
    w[0] = (w[0] - 4) % P
    w[8] = (w[8] + 4) % P

    per = {}
    for sub in itertools.combinations(range(16), 8):
        xs = [D16[j] for j in sub]
        c7 = 0
        for j in range(8):
            d = 1
            for j2 in range(8):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            c7 = (c7 + w[sub[j]] * pow(d, P - 2, P)) % P
        infib = tuple(j for j in range(8)
                      if j in sub and j + 8 in sub)
        halffib = tuple(j for j in range(8)
                        if (j in sub) != (j + 8 in sub))
        # section: which side each half fiber took
        sect = tuple(int(j + 8 in sub) for j in halffib)
        per.setdefault((infib, halffib), {})[sect] = c7
    return per


def main():
    rng = random.Random(51)
    ok1 = theorem_audit(rng)

    per = signflip_battery()
    trichotomy = True
    at_half, full_h1, full_h0 = [], [], []
    for (infib, halffib), sections in per.items():
        h = len(halffib)
        nz = sum(1 for v in sections.values() if v == 0)
        if nz == 1 << h:
            (full_h1 if h >= 1 else full_h0).append((infib, halffib))
        elif h >= 1 and nz == 1 << (h - 1):
            at_half.append((infib, halffib, sections))
        elif h >= 1 and nz > 1 << (h - 1):
            trichotomy = False
    ok2 = trichotomy and len(at_half) == 70 \
        and len(full_h1) == 20 and len(full_h0) == 13

    # factor-through-D': the lemma's D' is the COMPLEMENT's
    # full-fiber set (the untouched fibers); fullness must depend
    # on it alone.
    byD = {}
    for (infib, halffib), sections in per.items():
        h = len(halffib)
        out = frozenset(range(8)) - set(infib) - set(halffib)
        isfull = sum(1 for v in sections.values() if v == 0) == 1 << h
        byD.setdefault((len(out), out), []).append(isfull)
    consistent = all(all(v) or not any(v) for v in byD.values())
    jf = Counter()
    for (F, out), v in byD.items():
        if all(v):
            jf[F] += 1
    from math import comb
    total = sum(jf[F] * comb(8 - F, F) for F in jf)
    nfull = len(full_h1) + len(full_h0)
    ok3 = consistent and total == nfull == 33

    # half-attainers: zero set is a character coset {chi_T = c},
    # and the coset LAW: |T| = 2 supports are exactly fiber pairs
    # whose level-s/2 images are 4th-root-torsion related (index
    # distance in {2, 4, 6}, never odd), while every |T| >= 4 coset
    # is the FULL-support parity character (the shell's product
    # constraint appearing as an equality case).
    tdist = Counter()
    affine = law2 = law_parity = True
    for (infib, halffib, sections) in at_half:
        h = len(halffib)
        zs = {sum(b << i for i, b in enumerate(sect))
              for sect, v in sections.items() if v == 0}
        found = None
        for T in range(1, 1 << h):
            for c in (0, 1):
                if all((bin(m & T).count('1') & 1) == c for m in zs) \
                        and len(zs) == 1 << (h - 1):
                    found = T
                    break
            if found:
                break
        if found is None:
            affine = False
            continue
        k = bin(found).count('1')
        tdist[k] += 1
        fibs = [halffib[i] for i in range(h) if (found >> i) & 1]
        if k == 2:
            law2 &= (fibs[1] - fibs[0]) % 8 in (2, 4, 6)
        else:
            law_parity &= k == h
    ok4 = affine and law2 and law_parity

    checks = [
        ("theorem audit: random <= half (200x), geometric = half on "
         "the predicted half-cube, equal-twist counterexample at "
         "3/4", ok1),
        (f"sign-flip trichotomy: all configs in [0, half] u {{full}}; "
         f"{len(at_half)} at exactly half, {len(full_h1)} full "
         f"(h >= 1) + {len(full_h0)} firing singletons (h = 0)",
         ok2),
        (f"fullness factors through the complement fiber set D'; "
         f"J_F = {dict(sorted(jf.items()))}, "
         f"sum J_F*C(8-F,F) = {total} = 33", ok3),
        (f"half-attainer coset LAW: |T|-dist = "
         f"{dict(sorted(tdist.items()))}; quadratic supports all "
         f"4th-root-torsion pairs (dist 2/4/6, never odd); every "
         f"|T| >= 4 is the full-support parity coset", ok4),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
