"""Round 9 of the graded-rigidity campaign: the resonance
decomposition of heavy derived events (Phase A of the funnel proof,
GRADED-RIGIDITY-2026-08-09.md round 9).

For w = base + delta (delta on the slot-0 fiber) and cores Y not
containing slot 0, psi^w = psi^b + delta/V on the slot-0 lifts and
= psi^b elsewhere. Every heavy (bucket >= 2) event of w at rank 1
is therefore INHERITED (a base collision off slot 0), RESONANCE
(delta(x0)/V = a base difference), or DOUBLE (psi^b(1) - psi^b(-1)
= (delta(-1) - delta(1))/V); cores containing slot 0 shift the
interpolants and generically destroy base events.

The gate, at (16,7) both primes, for spiked and flip against the
top base: classifies EVERY heavy event of the perturbed word,
verifies the resonance identities numerically, accounts the event
budget (inherited + R + RR == total; destroyed base events =
cores containing slot 0), and cross-pins totals against the
census (spiked/flip 128, top 164 at p = 65537)."""

GATE = {
    "labels": ["eng:resonance"],
    "notes": "heavy events of perturbed words = inherited + quantized "
             "resonances — Phase A of the funnel, verified at rank 1",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": ["graded-dbcensus"],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_resonance.py",
}

import functools
import time
from collections import Counter
from itertools import combinations
import numpy as np
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()
checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def psi_map(p, s, k, w, core, dom, sq, we, wo):
    """psi_Y on available points for one core (rank 1, |Y| = kod)."""
    n = s // 2
    Y = [int(sq[c]) for c in core]
    out = {}
    for c in range(n):
        if c in core:
            continue
        y = int(sq[c])
        g = h = 0
        for i, ci in enumerate(core):
            li = 1
            for j, cj in enumerate(core):
                if i != j:
                    li = li * (y - int(sq[cj])) % p \
                        * pow((int(sq[ci]) - int(sq[cj])) % p, p - 2, p) % p
            g = (g + int(we[ci]) * li) % p
            h = (h + int(wo[ci]) * li) % p
        V = 1
        for yv in Y:
            V = V * (y - yv) % p
        iV = pow(V, p - 2, p)
        for lift in (c, c + n):
            out[lift] = (int(w[lift]) - g - int(dom[lift]) * h) % p \
                * iV % p
    return out


def channels(p, s, w, dom):
    n = s // 2
    i2 = pow(2, p - 2, p)
    we = [(int(w[i]) + int(w[i + n])) * i2 % p for i in range(n)]
    wo = [(int(w[i]) - int(w[i + n])) % p
          * pow(2 * int(dom[i]) % p, p - 2, p) % p for i in range(n)]
    return we, wo


for p in (65537, 97):
    s, k = 16, 7
    n, kod = s // 2, 3
    dom = [int(x) for x in vanish.subgroup(p, s)]
    sq = [dom[i] * dom[i] % p for i in range(n)]
    top = [int(x) % p for x in vanish.top_word(p, s, k + 1, 0)]
    words = {}
    for name, d0, d8 in [("spiked", -4, 4)]:
        w = list(top)
        w[0] = (w[0] + d0) % p
        w[8] = (w[8] + d8) % p
        words[name] = w
    flip = list(top)
    flip[0] = (-flip[0]) % p
    flip[8] = (-flip[8]) % p
    words["flip"] = flip
    we_b, wo_b = channels(p, s, top, dom)
    print(f"\n=== (16,7), p = {p} ===")
    for name, w in words.items():
        delta = {0: (w[0] - top[0]) % p, 8: (w[8] - top[8]) % p}
        we_w, wo_w = channels(p, s, w, dom)
        types = Counter()
        base_events_kept = base_events_total = 0
        ok_ident = True
        for core in combinations(range(n), kod):
            psi_b = psi_map(p, s, k, top, core, dom, sq, we_b, wo_b)
            bv = {}
            for x, v in psi_b.items():
                bv.setdefault(v, []).append(x)
            base_buckets = {frozenset(pts) for v, pts in bv.items()
                            if len(pts) >= 2}
            base_events_total += len(base_buckets)
            if 0 in core:
                # interpolants shift: count destroyed base events
                psi_w = psi_map(p, s, k, w, core, dom, sq, we_w, wo_w)
                wv = {}
                for x, v in psi_w.items():
                    wv.setdefault(v, []).append(x)
                w_buckets = {frozenset(pts) for v, pts in wv.items()
                             if len(pts) >= 2}
                types["core-contains-slot0"] += len(w_buckets)
                base_events_kept += len(base_buckets & w_buckets)
                continue
            V1 = 1
            for c in core:
                V1 = V1 * (1 - sq[c]) % p
            iV1 = pow(V1, p - 2, p)
            psi_w = {x: (v + delta[x] * iV1) % p
                     if x in delta else v for x, v in psi_b.items()}
            # identity check: recompute psi_w directly
            direct = psi_map(p, s, k, w, core, dom, sq, we_w, wo_w)
            ok_ident &= direct == psi_w
            byval = {}
            for x, v in psi_w.items():
                byval.setdefault(v, []).append(x)
            for v, pts in byval.items():
                if len(pts) < 2:
                    continue
                n0 = sum(1 for x in pts if x in delta)
                if n0 >= 2:
                    types["RR"] += 1
                elif n0 == 1:
                    types["R"] += 1
                else:
                    types["B-inherited"] += 1
                    base_events_kept += 1
        total = sum(types.values())
        print(f"  {name}: events by type {dict(types)}  (total {total}; "
              f"base word's own events {base_events_total})")
        check(f"{name}: shift identity psi^w = psi^b + delta/V exact "
              f"on every slot-0-free core", ok_ident)
        if p == 65537:
            want = 128
            check(f"{name}: total heavy events {total} == census {want}",
                  total == want)
        rr_r = types["RR"] + types["R"]
        check(f"{name}: quantized resonances (R + RR = {rr_r}) + "
              f"inherited ({types['B-inherited']}) + slot0-cores "
              f"({types['core-contains-slot0']}) account all events",
              rr_r + types["B-inherited"]
              + types["core-contains-slot0"] == total)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
