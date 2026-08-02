"""Stage 33 — the counting theorem's base case at (8, 3, 5).

Audits thm:base-case of the streamlined notes (sec:counting-basecase):
for every p = 1 mod 8 tested (including 17, the SMALLEST good prime —
the empty-bad-set claim) and every class gamma in mu_8:

  L <= 2 for all weights (proven classically: three-member
  inclusion-exclusion 3*5 - 3*2 = 9 > 8), and L = 2 is achieved by the
  explicit closed-form witnesses:

  - ord(gamma) in {1, 2, 8}: two distinct pairs P != Q of the
    involution iota(x) = gamma^-1 x^-1 on the non-real points N;
    lambda = (-Phi_{S1}(1), Phi_{S2}(-1)) with S_i the complements,
    members q_S = e1 x^2 - e2 x + e3 (elementary symmetric functions
    of S; Phi_S = prod (x - r), prod_S r = gamma forced).
  - ord(gamma) = 4: single pair — the mixed A+B witness, equal
    weights: for gamma = i, q_B = -(1+i)x, q_2 = -2 + (1+i)x - 2ix^2,
    lambda_a = lambda_b = -2(1+i); conjugate cell by omega -> -omega
    ... realized here by using ii = gamma directly in the formulas.

Checks per (p, class): both members' agreement counts are exactly 5;
agreement sets share exactly 2 points and cover mu_8 (the tight
partition); exhaustive decode over C(8,5) subsets returns L = 2 with
fingerprints equal to the predicted members.
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

PRIMES = [17, 41, 2130706433]


def esym(vals, p):
    """Elementary symmetric functions e1..e_n of vals mod p."""
    e = [1]
    for v in vals:
        e = [(e[j] + (v * e[j - 1] if j else 0)) % p
             for j in range(len(e))] + [e[-1] * v % p]
    return e[1:]


def phi_at(sub, x, p):
    v = 1
    for r in sub:
        v = v * ((x - r) % p) % p
    return v


def decode(w, dom, p):
    """Exhaustive list at t = 5: distinct codeword fingerprints."""
    fps = set()
    for sub in itertools.combinations(range(8), 5):
        xs = [dom[j] for j in sub]
        sig1 = sum(xs) % p
        dinvs = []
        for j in range(5):
            d = 1
            for j2 in range(5):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % p) % p
            dinvs.append(pow(d, p - 2, p))
        c4 = c3 = 0
        for j, idx in enumerate(sub):
            c4 = (c4 + w[idx] * dinvs[j]) % p
            c3 = (c3 - w[idx] * (sig1 - xs[j]) % p * dinvs[j]) % p
        if c4 or c3 % p:
            continue
        vals = []
        for m in range(8):
            x = dom[m]
            acc = 0
            for j, idx in enumerate(sub):
                num, den = 1, 1
                for j2 in range(5):
                    if j2 != j:
                        num = num * ((x - xs[j2]) % p) % p
                        den = den * ((xs[j] - xs[j2]) % p) % p
                acc = (acc + w[idx] * num % p * pow(den, p - 2, p)) % p
            vals.append(acc)
        fps.add(tuple(vals))
    return fps


def witness(p, c, dom):
    """-> (lambda_a, lambda_b, member1_evals, member2_evals)."""
    gamma = dom[c]
    ginv = pow(gamma, p - 2, p)
    N = [dom[j] for j in (1, 2, 3, 5, 6, 7)]
    ordg = 1
    acc = gamma
    while acc != 1:
        acc = acc * gamma % p
        ordg += 1
    if ordg == 4:
        ii = gamma  # i for c = 2, -i for c = 6 (Galois conjugate)
        opi = (1 + ii) % p
        la = lb = (p - 2 * opi) % p
        m1 = [(p - opi) * x % p for x in dom]
        m2 = [((p - 2) + opi * x + (p - 2) * ii % p
               * x % p * x) % p for x in dom]
        return la, lb, m1, m2
    pairs, seen = [], set()
    for r in N:
        rp = ginv * pow(r, p - 2, p) % p
        if rp in N and rp != r and (rp, r) not in seen:
            pairs.append((r, rp))
            seen.add((r, rp))
    assert len(pairs) >= 2, f"class {c}: expected >= 2 pairs"
    S1 = [r for r in N if r not in pairs[0]]
    S2 = [r for r in N if r not in pairs[1]]
    la = (p - phi_at(S1, 1, p)) % p
    lb = phi_at(S2, p - 1, p)
    members = []
    for S in (S1, S2):
        e1, e2, e3, e4 = esym(S, p)
        assert e4 == gamma, "product constraint violated"
        members.append([(e1 * x % p * x + (p - e2) * x + e3) % p
                        for x in dom])
    return la, lb, members[0], members[1]


def main():
    fails = 0
    for p in PRIMES:
        vs = vanish.VsSpace(p, 8, 3)
        dom = vs.domain()
        for c in range(8):
            gamma = dom[c]
            la, lb, m1, m2 = witness(p, c, dom)
            tv = [(pow(x, 3, p) + gamma * pow(x, 7, p)) % p
                  for x in dom]
            w = tv[:]
            w[0] = (w[0] + la) % p
            w[4] = (w[4] + lb) % p
            a1 = [j for j in range(8) if m1[j] == w[j]]
            a2 = [j for j in range(8) if m2[j] == w[j]]
            inter = len(set(a1) & set(a2))
            union = len(set(a1) | set(a2))
            fps = decode(w, dom, p)
            ok = (len(a1) == 5 and len(a2) == 5 and inter == 2
                  and union == 8 and len(fps) == 2
                  and tuple(m1) in fps and tuple(m2) in fps)
            if not ok:
                print(f"[FAIL] p={p} c={c}: |A1|={len(a1)} "
                      f"|A2|={len(a2)} inter={inter} union={union} "
                      f"L={len(fps)}")
                fails += 1
        print(f"p={p}: all 8 classes PASS" if fails == 0
              else f"p={p}: failures above")
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
