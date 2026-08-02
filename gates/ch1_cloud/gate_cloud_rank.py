#!/usr/bin/env python3
r"""Gate: free rank of the fold units, certified (streamlined notes v2,
ch. 1, cloud:rank).

The fact: modulo the two identities and the roots of unity, the fold
units u_1 .. u_{s/4-1} are multiplicatively independent -- rank
s/4 - 1, the full unit rank of Q(zeta_s). At any fixed level this is a
finite statement, and this gate IS its certification at the working
levels: vanish.foldunit_rank_certificate computes the determinant of
the log-embedding matrix in interval arithmetic with outward rounding;
the returned interval must exclude zero. The chapter's status sentence
("certified for every working level s <= 128") is exactly this run.

  M (mutation): a sign-flipped interval endpoint (an interval that
     straddles zero) is rejected by the gate's own exclusion
     predicate. Hardened standard.
"""

GATE = {
    "labels": ["cloud:rank"],
    "notes": "v2 ch.1 (fold units -- free rank)",
    "status": "CERTIFIED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.foldunit_rank_certificate"],
    "supersedes": [],
    "regenerate": "python3 gates/ch1_cloud/gate_cloud_rank.py",
}

import sys

import vanish


def main():
    n_lvl = 0
    for s in (16, 32, 64, 128):
        lo, hi, ok = vanish.foldunit_rank_certificate(s)
        assert ok, f"s={s}: certificate reports dependence"
        assert lo * hi > 0, f"s={s}: det interval [{lo}, {hi}] contains 0"
        print(f"  s={s}: log-embedding det in [{lo:.6g}, {hi:.6g}], "
              f"excludes 0 -- independent")
        n_lvl += 1
    assert n_lvl == 4, "work counter: levels"

    # M: mutation controls -- corrupt the last certified interval so it
    # straddles zero; the gate's own exclusion predicate must reject it
    hi_bad = -hi
    assert not (lo * hi_bad > 0), "M: zero-straddling interval not caught"
    lo_bad, hi_bad2 = -abs(lo), abs(hi)      # outward past zero
    assert not (lo_bad * hi_bad2 > 0), "M: widened interval not caught"
    print("  M: mutation controls live (zero-straddling det intervals "
          "rejected)")
    print("gate_cloud_rank: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
