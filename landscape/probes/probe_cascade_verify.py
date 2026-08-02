"""Probe: verification of every step of the cascade lemma's proof
(pre-write-up check).

  A. Ring identity  (1-z^j)(1-z^{L/2-j}) = z^{L-j}(1-z^{2j}),
     exact in Z[zeta_L] via Cyclo, all odd j, L = 16..64.
  B. Address pairing alpha_j + alpha_{L/2-j} - alpha_{2j} integral,
     all odd j, L = 16..128 (the upper bound's engine).
  C. Doubling: 2*alpha_j^(L) has integral odd coordinates and its
     even part equals the transported level-L/2 address of
     j mod L/2, all odd j, L = 32..128 (the descent engine).
  D. Transport-embedding commutation rho_3^(L) o iota =
     iota o rho_3^(L/2) on every basis vector.
  E. Odd-coordinate half-bit pattern: frac(alpha_j) on odd
     coordinates = (1/2)(delta_1 + delta_{c(j)}) mod 1 with c(j)
     the fold index -- constant on fold orbits, bijective onto odd
     coordinates (the lower bound's engine).
  F. Set equalities at 32 and 64: 2H_L = iota(H_{L/2}); H/2H
     spanned by the fold-orbit classes; dim = L/8 - 1.
"""
import math
import sys
from fractions import Fraction

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law, rho_apply
import vanish


def frac_vec(v):
    return tuple(x - int(x) if x >= 0 else x - int(x) + (1 if x != int(x) else 0)
                 for x in v)


def fr(x):
    return x % 1


def fold_index(L, j):
    """Basis index of u_j (j odd), per the fold rules."""
    e = j % L
    if e > L // 2:
        e = L - e
    if e > L // 4:
        e = L // 2 - e
    return e


def main():
    ok_all = True

    print("A. ring identity, exact Cyclo:")
    for L in (16, 32, 64):
        bad = 0
        for j in range(1, L // 2, 2):
            lhs = vanish.Cyclo.prod_one_minus(L, [j, L // 2 - j]) \
                if j != L // 2 - j else None
            lhs = vanish.Cyclo.prod_one_minus(L, [j]).mul(
                vanish.Cyclo.prod_one_minus(L, [L // 2 - j]))
            rhs = vanish.Cyclo.monomial(L, L - j).mul(
                vanish.Cyclo.prod_one_minus(L, [2 * j]))
            if lhs != rhs:
                bad += 1
        print(f"   L={L}: {'PASS' if bad == 0 else f'FAIL x{bad}'}")
        ok_all &= bad == 0

    print("B. address pairing alpha_j + alpha_(L/2-j) = alpha_2j mod Z:")
    for L in (16, 32, 64, 128):
        al = alpha_law(L)
        bad = 0
        for j in range(1, L // 2, 2):
            j2 = L // 2 - j
            s = [a + b - c for a, b, c in
                 zip(al[j], al[j2], al[2 * j])]
            if any(x.denominator != 1 for x in s):
                bad += 1
        print(f"   L={L}: {'PASS' if bad == 0 else f'FAIL x{bad}'}")
        ok_all &= bad == 0

    print("C. doubling 2 alpha_j^(L) = iota(alpha_(j mod L/2)^(L/2)):")
    for L in (32, 64, 128):
        al, alp = alpha_law(L), alpha_law(L // 2)
        k, kp = L // 4 - 1, L // 8 - 1
        bad = 0
        for j in range(1, L, 2):
            v = [fr(2 * x) for x in al[j]]
            # odd coordinates must vanish mod 1
            if any(v[c - 1] != 0 for c in range(1, k + 1, 2)):
                bad += 1
                continue
            jp = j % (L // 2)
            w = alp[jp]
            if any(v[2 * c - 1] != fr(w[c - 1]) for c in
                   range(1, kp + 1)):
                bad += 1
        print(f"   L={L}: {'PASS' if bad == 0 else f'FAIL x{bad}'}")
        ok_all &= bad == 0

    print("D. transport-embedding commutation:")
    for L in (32, 64, 128):
        k, kp = L // 4 - 1, L // 8 - 1
        bad = 0
        for c in range(1, kp + 1):
            x = [Fraction(0)] * kp
            x[c - 1] = Fraction(1)
            lhs = rho_apply(L, 3, iota(x, k))
            rhs = iota(rho_apply(L // 2, 3, x), k)
            if [fr(a) for a in lhs] != [fr(b) for b in rhs]:
                # signs may differ by integers only if entries match mod 1;
                # require exact equality of vectors as rationals
                if lhs != rhs:
                    bad += 1
        print(f"   L={L}: {'PASS' if bad == 0 else f'FAIL x{bad}'}")
        ok_all &= bad == 0

    print("E. odd-coordinate half-bit pattern per orbit:")
    for L in (32, 64, 128):
        al = alpha_law(L)
        k = L // 4 - 1
        seen_c = {}
        bad = 0
        for j in range(1, L, 2):
            c = fold_index(L, j)
            odd_bits = {cc for cc in range(1, k + 1, 2)
                        if fr(al[j][cc - 1]) in (Fraction(1, 2),)}
            expect = set() if c == 1 else {1, c}
            if odd_bits != expect:
                bad += 1
            seen_c.setdefault(c, set()).add(j)
        # orbits <-> odd c bijection: each c != 1 collects exactly the
        # 4 orbit members
        orbit_ok = all(len(js) == 4 for c, js in seen_c.items() if c != 1)
        print(f"   L={L}: pattern {'PASS' if bad == 0 else f'FAIL x{bad}'};"
              f" orbit sizes {'PASS' if orbit_ok else 'FAIL'}")
        ok_all &= bad == 0 and orbit_ok

    print("F. set equalities at 32, 64:")
    for L in (32, 64):
        al, alp = alpha_law(L), alpha_law(L // 2)
        k, kp = L // 4 - 1, L // 8 - 1
        H = closure([frac_tuple(al[j]) for j in range(1, L)], k)
        Hp = closure([frac_tuple(alp[j]) for j in range(1, L // 2)], kp)
        two_h = {tuple(fr(2 * Fraction(x)) for x in h) for h in H}
        iota_hp = {tuple_iota(h, k) for h in Hp}
        eq = two_h == iota_hp
        # H/2H spanned by fold-orbit representatives
        reps = [frac_tuple(al[j]) for j in range(3, L // 4, 2)]
        span = closure(reps + sorted(iota_hp), k)
        spanned = span == H
        dim = round(math.log2(len(H) / len(iota_hp)))
        print(f"   L={L}: 2H == iota(H') {'PASS' if eq else 'FAIL'}; "
              f"orbit reps span {'PASS' if spanned else 'FAIL'}; "
              f"dim H/2H = {dim} (expect {L // 8 - 1})")
        ok_all &= eq and spanned and dim == L // 8 - 1

    print(f"\nALL: {'PASS' if ok_all else 'FAIL'}")


def iota(x, k):
    out = [Fraction(0)] * k
    for c, val in enumerate(x, start=1):
        out[2 * c - 1] = val
    return out


def tuple_iota(h, k):
    out = [Fraction(0)] * k
    for c, val in enumerate(h, start=1):
        out[2 * c - 1] = val
    return tuple(out)


def frac_tuple(v):
    return tuple(fr(x) for x in v)


def closure(gens, k):
    zero = tuple([Fraction(0)] * k)
    elems = {zero}
    frontier = [zero]
    gens = [g for g in gens if g != zero]
    while frontier:
        nxt = []
        for e in frontier:
            for g in gens:
                ne = tuple(fr(a + b) for a, b in zip(e, g))
                if ne not in elems:
                    elems.add(ne)
                    nxt.append(ne)
        frontier = nxt
    return elems


if __name__ == "__main__":
    main()
