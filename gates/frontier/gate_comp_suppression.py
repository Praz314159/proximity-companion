"""Gate: comp-density suppression on derived fibers — the
eng:alignment' discharge lemma (2026-08-09).

LEMMA (comp-density suppression; deterministic). Fix a cell (s, k)
with k = 2*k_od + 1, folded domain mu_{s/2} under pi(x) = x^2, a
core Y (a k_od-subset of mu_{s/2}), and any subset beta of the
available points with |beta| = a — in particular any psi_Y-level
set, i.e. the derived-heavy event at surplus a. Let A =
pi^{-1}(Y) u beta (the EXACT agreement set of the pencil member
at parameter alpha = the level value) and B = mu_s \\ A. Then

  (i)   the single-ended slots of B are EXACTLY the slots meeting
        beta in one point; in particular h(B) <= a;
  (ii)  the complementary (inversion) half-pairs {c, -c} among
        the single-ended slots number at most floor(a/2);
  (iii) hence aligned pairs a_al <= floor(a/2) and the alignment
        inflation obeys 3^{a_al} <= (sqrt 3)^{a}.

The comp availability of a derived fiber is capped by the BUCKET
SURPLUS, not by the domain size — the solver ensemble's h ~ s/2
worst case (which exceeded the slack 1-theta' = 0.071 by
1.5-2.8x) cannot occur on derived fibers.

PROOF. Slots (fibers of pi) partition mu_s. A slot over c in Y
lies entirely in A: V_Y(sq c) = 0, so the pencil member agrees
with w at both lifts; the slot is empty in B. A slot over c not
in Y meets A exactly in beta: at an available point x the member
agrees with w iff psi_Y(x) = alpha, and the level set is exact —
there is no accidental agreement. Hence a slot is single-ended in
B iff beta meets it in exactly one point, which is (i) as an
equality; h(B) <= |beta| = a because slots are disjoint. A
comp-pair consumes two DISTINCT single-ended slots c != -c (the
self-paired slots over y = +-1 are excluded by the pairing), so
their number is <= floor(h(B)/2) <= floor(a/2): (ii). Aligned
pairs are the comp-pairs with equal side bits, a subset: (iii).

COROLLARY (eng:alignment', aggregate form). Over any ensemble of
derived-heavy events, E[3^{a_al}] <= E[(sqrt 3)^{a_b}] — the
surplus moment generating function. Under bucket decay
D_b(a+1)/D_b(a) <= delta with delta * sqrt(3) < 1 this is a
constant multiple of the D_b(2) charge the chain already
consumes; the windowed engine prices each unit of surplus at a
polynomially-small factor, far below 1/sqrt(3) ~ 0.577, so no
new hypothesis enters at scale.

The gate verifies (i) as an equality and (ii)-(iii) exhaustively —
every core, every level set of size >= 2 — for a word battery at
(16,7) [two primes] and (32,15), prints the aggregate MGF numbers
and the measured D_b decay ratios against 1/sqrt(3), and runs a
mutation control: a fiber point of Y injected into B creates a
single-ended slot the bucket never touched, and (i) must fail.
"""

GATE = {
    "labels": ["eng:compsupp"],
    "notes": "derived-fiber comp availability <= bucket surplus; "
             "eng:alignment' reduces to the chain's own D_b decay",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_comp_suppression.py",
}

import itertools
import random
import time
from collections import Counter, defaultdict
from math import comb
import vanish

t0 = time.time()
checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def lag(xs, ys, x, P):
    tot = 0
    for i, xi in enumerate(xs):
        c = ys[i]
        for j, xj in enumerate(xs):
            if j != i:
                c = c * (x - xj) % P * pow((xi - xj) % P, P - 2, P) % P
        tot = (tot + c) % P
    return tot


def events(P, s, k, w):
    """Yield (Yi, level-set points, skeleton data) for every core and
    every psi_Y-level set of size >= 2, checking lemma (i)/(ii) on
    each; return per-word aggregates."""
    half = s // 2
    kod = (k - 1) // 2
    dom = [int(x) for x in vanish.subgroup(P, s)]
    sq = [dom[i] * dom[i] % P for i in range(half)]
    selfp = {0, half // 2}                       # slots over y = +-1
    i2 = pow(2, P - 2, P)
    we = [(w[i] + w[i + half]) * i2 % P for i in range(half)]
    wo = [(w[i] - w[i + half]) * pow(2 * dom[i] % P, P - 2, P) % P
          for i in range(half)]
    n_events = 0
    Nsurplus = Counter()
    n_comp = 0
    n_al = 0
    infl = 0.0
    bound = 0.0
    ok_i = ok_ii = True
    first_event = None
    n_cores = 0
    for Yi in itertools.combinations(range(half), kod):
        n_cores += 1
        Yv = [sq[c] for c in Yi]
        buckets = defaultdict(list)
        for c in range(half):
            if c in Yi:
                continue
            y = sq[c]
            gY = lag(Yv, [we[i] for i in Yi], y, P)
            hY = lag(Yv, [wo[i] for i in Yi], y, P)
            VY = 1
            for yv in Yv:
                VY = VY * (y - yv) % P
            iV = pow(VY, P - 2, P)
            for xi in (c, c + half):
                psi = (w[xi] - gY - dom[xi] * hY) % P * iV % P
                buckets[psi].append(xi)
        for pts in buckets.values():
            a = len(pts)
            if a < 2:
                continue
            n_events += 1
            Nsurplus[a] += 1
            ptset = set(pts)
            # skeleton of B = mu_s \ (fibers(Y) u beta)
            sides = {}
            for c in range(half):
                if c in Yi:
                    continue
                ends = [e for e in (c, c + half) if e not in ptset]
                if len(ends) == 1:
                    sides[c] = 1 if ends[0] >= half else 0
            hit_once = {c for c, h in Counter(x % half for x in pts).items()
                        if h == 1}
            ok_i &= set(sides) == hit_once
            pairs = [(c, (half - c) % half) for c in sides
                     if c not in selfp and c < (half - c) % half
                     and (half - c) % half in sides]
            ok_ii &= len(pairs) <= a // 2
            al = sum(1 for c, d in pairs if sides[c] == sides[d])
            n_comp += len(pairs)
            n_al += al
            infl += 3.0 ** al
            bound += 3.0 ** (a // 2)
            if first_event is None:
                first_event = (Yi, tuple(pts))
    assert n_cores == comb(half, kod), "work counter: cores"
    return dict(events=n_events, Ns=Nsurplus, comp=n_comp, al=n_al,
                infl=infl, bound=bound, ok_i=ok_i, ok_ii=ok_ii,
                first=first_event, half=half)


def battery(P, s, k):
    t = k + 1
    top = [int(x) % P for x in vanish.top_word(P, s, t, 0)]
    flip = list(top)
    flip[0] = (-flip[0]) % P
    flip[s // 2] = (-flip[s // 2]) % P
    spiked = list(top)
    spiked[0] = (spiked[0] - 4) % P
    spiked[s // 2] = (spiked[s // 2] + 4) % P
    rng = random.Random(11)
    rand = [rng.randrange(P) for _ in range(s)]
    return [("top", top), ("flip", flip), ("spiked", spiked),
            ("rand", rand)]


for (P, s, k) in [(65537, 16, 7), (2130706433, 16, 7), (65537, 32, 15)]:
    print(f"\n=== cell (s,k) = ({s},{k}), p = {P} ===")
    for name, w in battery(P, s, k):
        r = events(P, s, k, w)
        check(f"{name}: lemma (i) single-ended = bucket-hit-once "
              f"(equality, {r['events']} events)", r["ok_i"])
        check(f"{name}: lemma (ii) comp-pairs <= floor(a/2)", r["ok_ii"])
        Ns = r["Ns"]
        amax = max(Ns) if Ns else 1
        Db = {u: sum(v for a, v in Ns.items() if a >= u)
              for u in range(2, amax + 1)}
        ratios = {u: (Db[u + 1] / Db[u] if Db.get(u + 1) is not None
                      and Db[u] else 0.0) for u in range(2, amax)}
        ok_decay = all(rr < 3 ** -0.5 for rr in ratios.values())
        ev = r["events"]
        mgf = r["infl"] / ev if ev else 1.0
        mgfb = r["bound"] / ev if ev else 1.0
        print(f"        surplus {dict(sorted(Ns.items()))}  D_b {Db}  "
              f"decay {({u: round(v, 3) for u, v in ratios.items()})} "
              f"{'< 1/sqrt(3) OK' if ok_decay else '>= 1/sqrt(3) !!'}")
        print(f"        comp {r['comp']}  aligned {r['al']}  "
              f"E[3^a_al] = {mgf:.4f}  <=  E[3^(a/2)] = {mgfb:.4f}")
        if Db:
            check(f"{name}: corollary E[3^a_al] <= E[3^(a/2)]",
                  r["infl"] <= r["bound"] + 1e-9)

    # mutation control: corrupt A by dropping one fiber point of Y
    # into B — the new single-ended slot was never touched by the
    # bucket, so the (i) equality must FAIL.
    half = s // 2
    kod = (k - 1) // 2
    _, w = battery(P, s, k)[1]                     # flip word
    r = events(P, s, k, w)
    Yi, pts = r["first"]
    ptset = set(pts)
    dropped = Yi[0]                                # fiber point index c
    sides_mut = {}
    for c in range(half):
        in_Y = c in Yi
        ends = []
        for e in (c, c + half):
            in_A = (in_Y and not (c == dropped and e == c)) or (e in ptset)
            if not in_A:
                ends.append(e)
        if len(ends) == 1:
            sides_mut[c] = 1
    hit_once = {c for c, h in Counter(x % half for x in pts).items()
                if h == 1}
    check("mutation: fiber point of Y dropped into B breaks (i)",
          set(sides_mut) != hit_once)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
