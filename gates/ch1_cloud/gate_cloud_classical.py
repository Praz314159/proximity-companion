#!/usr/bin/env python3
r"""Gate: the classical bounds, recovered (streamlined notes v2,
ch. 1 sec 1.6: cloud:corradi, cloud:johnson, and the certified Elias
floor of fig:cloud-ladder). Hardened standard.

  J1 (cloud:johnson, the degeneration evaluated): at cells past the
      threshold t^2 > s(k-1), the Johnson bound
      s(t-k+1)/(t^2 - s(k-1)) holds against measured lists (exact
      decode of the maximal-class top word and random words); the
      pole sits exactly between t = 9 and t = 10 at (16, 7) -- the
      blindness boundary the section states (the beyond-Johnson cell
      (16, 7, 9) is measured at L = 18 with the formula inapplicable).
  J2 (cloud:corradi via dict:ownership, the two routes): the sighted
      shower bound |Z(b)| / C(t, r) holds at both cells, INCLUDING
      t = 9 where Johnson is blind (810/9 = 90 >= 18): the same
      identity, fed by knowledge of the cut.
  E1 (the Elias arm; fig:cloud-ladder's wall point): the certified
      floor regenerates from the library -- elias_row over the
      KoalaBear sextic stack reproduces z* = 981,106 at s = 1
      (delta* = 0.46783, the wall), 490,554 at s = 2, 245,279 at
      s = 4, every crossing pinned to a single z. This is the
      regeneration path for the constant sec 1.6 and the knowledge-
      ladder figure cite.
  M  (mutation): the Johnson formula guard rejects a below-threshold
      cell; an unreachable soundness target makes elias_row raise.

Requires a vanish wheel built with the certified feature (the gate is
the certification anchor; absence is a failure, not a skip).
"""

GATE = {
    "labels": ["cloud:corradi", "cloud:johnson"],
    "notes": "v2 ch.1 sec 1.6 (the classical bounds, recovered; "
             "the certified Elias floor of fig:cloud-ladder)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.list_decode", "vanish.top_word",
                    "vanish.VsSpace", "vanish.elias_row (certified feature)"],
    "supersedes": [],
    "regenerate": "python3 gates/ch1_cloud/gate_cloud_classical.py",
}

import sys

import vanish

S, K, P = 16, 7, 65537
R = K + 1


def johnson(s, k, t):
    assert t * t > s * (k - 1), "below the Johnson threshold"
    return s * (t - k + 1) / (t * t - s * (k - 1))


def main():
    assert hasattr(vanish, "elias_row"), \
        "vanish built without the certified feature -- rebuild with it"
    dom = list(vanish.subgroup(P, S))
    top = list(map(int, vanish.top_word(P, S, R, 12)))
    vs = vanish.VsSpace(P, S, K)
    cut = sum(vs.strata_counts(vs.syndrome(top)))
    assert cut == 810, f"work counter: top-word cut {cut}"

    # the sign-flip extremizer: the top word with the (-4, +4) spikes at
    # the real pair -- the tower-coherent global max, L = 18 at (16,7,9)
    flip = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in dom]
    flip[0] = (flip[0] - 4) % P
    flip[8] = (flip[8] + 4) % P

    # J1: the pole location and the bound past it
    assert 9 * 9 < S * (K - 1) < 10 * 10, "pole not between t = 9 and 10"
    l10 = vanish.list_decode(P, dom, K, top, 10).shape[0]
    l9 = vanish.list_decode(P, dom, K, flip, 9).shape[0]
    assert l9 == 18, f"J1: the beyond-Johnson tier at (16,7,9) is {l9}"
    jb = johnson(S, K, 10)
    assert jb == 16.0 and l10 <= jb, f"J1: {l10} vs Johnson {jb}"
    n_words = 1
    import random
    random.seed(16)
    for _ in range(4):
        w = [random.randrange(P) for _ in range(S)]
        lw = vanish.list_decode(P, dom, K, w, 10).shape[0]
        assert lw <= jb, f"J1: random word {lw} > {jb}"
        n_words += 1
    assert n_words == 5, "work counter: J1 words"
    print(f"  J1: pole between t=9,10 at (16,7); Johnson bound 16 holds "
          f"on {n_words} words at t=10 (top: {l10}); blind cell t=9 "
          f"measured L = {l9} (the sign-flip extremizer)")

    # J2: the sighted route where Johnson is blind -- the shower bound
    # from the sign-flip word's OWN cut (the sign-flip strata
    # {16, 88, 152, 192, 13}, total 461)
    from math import comb
    flip_cut = sum(vs.strata_counts(vs.syndrome(flip)))
    assert flip_cut == 461, f"work counter: sign-flip cut {flip_cut}"
    shower9 = flip_cut / comb(9, R)
    shower10 = cut / comb(10, R)
    assert l9 <= shower9, "J2 at t=9"
    assert l10 <= shower10, "J2 at t=10"
    print(f"  J2: shower bound holds at both cells -- 461/9 = "
          f"{shower9:.1f} >= {l9} at the Johnson-blind t=9; "
          f"810/45 = 18 >= {l10} at t=10")

    # E1: the certified wall floor regenerates
    expect = [(1, 981_106), (2, 490_554), (4, 245_279)]
    for s_int, z_star in expect:
        z, n, delta, lo, hi, pinned = vanish.elias_row(
            s_int, 1 << 21, vanish.KOALABEAR, 6, -128.0)
        assert z == z_star and pinned, f"E1: row s={s_int}: {z} vs {z_star}"
        assert lo <= hi < -128.0 + 1e-9 or lo >= -128.0, "E1: bracket order"
    z, n, delta, lo, hi, pinned = vanish.elias_row(
        1, 1 << 21, vanish.KOALABEAR, 6, -128.0)
    assert round(delta, 5) == 0.46783, f"E1: wall delta {delta}"
    print(f"  E1: the wall floor regenerates -- z* = {z:,}, "
          f"delta* = {delta:.6f} (0.46783), crossing pinned; "
          f"rows s = 2, 4 pinned")

    # M: mutation controls
    try:
        johnson(S, K, 9)
        raise AssertionError("M: below-threshold cell not rejected")
    except AssertionError as e:
        if "not rejected" in str(e):
            raise
    try:
        vanish.elias_row(1, 1 << 21, vanish.KOALABEAR, 6, 10_000.0)
        raise AssertionError("M: unreachable target not rejected")
    except AssertionError as e:
        if "not rejected" in str(e):
            raise
    except Exception:
        pass
    print("  M: mutation controls live (below-threshold cell and "
          "unreachable soundness target both rejected)")
    print("gate_cloud_classical: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
