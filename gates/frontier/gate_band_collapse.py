"""Gate: THE REFUTATION of the band-collapse charge (SPLICE round
17b) — the standing record of why the retracted M1 box certificate
(vanish c2afa19, delta = 1/3) was unsound, kept green by asserting
the counterexamples REPRODUCE.

THE REFUTED INEQUALITY. Cell (s, k), s = 2n, channels (kev, kod),
l* = ceil((n + k - 1)/3). Claimed: for every word w and threshold
t with 3 (t + 1 - l*) >= n + k - 1,

    #{codewords g : agreement(g, w) >= t, pairs(g, w) < l*}
        <=  2 max(|Lam_e(F0)|, |Lam_o(F0)|),   F0 = t - l* + 1,

with Lam_ch(F) the PLAIN channel list. FALSE: planted sub-l*
members violate it at every audited cell and both primes (rhs = 0
against a planted member; the flip word gives 16 > 4 at (16,7),
t = 9). THE ERROR: thm:tc-ft2's joint list J_F (07_topcut.tex)
takes channel pairs (g, h) with a COMMON F-fiber witness of PLAIN
agreement in both channels; an unfolded member's plain
both-channel agreement is exactly its PAIR count l, so the only
valid instantiation is F = l — the deep charge's, sound only at
l >= l*. Single-fiber (marked) agreement never enters J_F; the
fiber count t' - l is not a J_F index. The sub-l* strata remain
priced by genuine mid-band data (the deep-capacity program).

Legs: violations reproduce at (16,7)/65537 (battery incl. the
flip word and planted members at every sub-l* stratum),
(16,5)/65537, and (16,7)/97; calibration: the flip word has
exactly 8 members at agreement 9 with 3 pairs (the pure pair-free
surplus-2 level sets of the deep-capacity census). All member
enumeration exhaustive (k-subset interpolation).
"""

GATE = {
    "labels": ["splice:m1retraction", "splice:bandcollapse",
               "splice:ft2"],
    "notes": "REFUTATION record: the band-collapse inequality is "
             "false (planted counterexamples at (16,7)/(16,5), "
             "p = 65537/97; flip word 16 > 4); tc-ft2's J_F needs "
             "a common plain-agreement witness => F = pair count; "
             "the retracted delta = 1/3 box certificate rested on "
             "the false form",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish envelope band_collapse (commit c2afa19)"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_band_collapse.py",
}

from itertools import combinations
import random

def _factor(m):
    fs, d = [], 2
    while m > 1:
        while m % d == 0: fs.append(d); m //= d
        d += 1
    return fs

def subgroup(p, m):
    for c in range(2, p):
        x = pow(c, (p-1)//m, p)
        if all(pow(x, m//q, p) != 1 for q in set(_factor(m))):
            return [pow(x, i, p) for i in range(m)]

checks = []
def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)


class Cellkit:
    """Enumeration machinery for one (s, k, p)."""

    def __init__(self, p, s, k):
        self.p, self.s, self.k = p, s, k
        self.n = s // 2
        self.kev, self.kod = (k + 2) // 2, k // 2  # channel dims
        self.r = k + 1
        self.lstar = -(-(self.n + k - 1) // 3)
        self.dom = subgroup(p, s)
        self.dom_h = subgroup(p, self.n)
        self.inv = lambda x: pow(x, p - 2, p)
        self.roots = {y: [x for x in self.dom
                          if x * x % p == y] for y in self.dom_h}

    def interp_eval(self, xs, ys, pts):
        """Values at pts of the interpolant through (xs, ys)."""
        p = self.p
        wts = []
        for i, xi in enumerate(xs):
            den = 1
            for j, xj in enumerate(xs):
                if j != i:
                    den = den * (xi - xj) % p
            wts.append(self.inv(den))
        out = []
        for x in pts:
            if x in xs:
                out.append(ys[xs.index(x)])
                continue
            num = 1
            for xj in xs:
                num = num * (x - xj) % p
            tot = 0
            for i, xi in enumerate(xs):
                tot = (tot + ys[i] * wts[i] * self.inv(x - xi)) % p
            out.append(tot * num % p)
        return out

    def members(self, w, tmin):
        """All codewords with agreement >= max(tmin, k) as
        (values tuple, agreement, pairs) — exhaustive via r-subset
        interpolation (any member at agreement >= r contains an
        r-subset of its agreement set; deg <= k - 1 interpolants of
        r = k + 1 points exist exactly for consistent subsets, so
        k-subsets suffice and are what we enumerate)."""
        p, dom = self.p, self.dom
        vals = [w[x] for x in dom]
        seen = {}
        for S in combinations(range(self.s), self.k):
            xs = [dom[i] for i in S]
            ys = [vals[i] for i in S]
            gv = tuple(self.interp_eval(xs, ys, dom))
            if gv in seen:
                continue
            agree_pts = [x for x, gx, wx in
                         zip(dom, gv, vals) if gx == wx]
            t = len(agree_pts)
            if t < tmin:
                seen[gv] = None
                continue
            fibs = {}
            for x in agree_pts:
                fibs[x * x % p] = fibs.get(x * x % p, 0) + 1
            pairs = sum(1 for v in fibs.values() if v == 2)
            seen[gv] = (t, pairs)
        return [v for v in seen.values() if v]

    def channels(self, w):
        p = self.p
        half = self.inv(2)
        ev, od = {}, {}
        for y in self.dom_h:
            x = self.roots[y][0]
            xm = (-x) % p
            ev[y] = (w[x] + w[xm]) * half % p
            od[y] = (w[x] - w[xm]) * half % p * self.inv(x) % p
        return ev, od

    def channel_list(self, wch, kch, F):
        """|Lam_ch(F)|: channel codewords (deg < kch on the fiber
        domain) at plain fiber agreement >= F, exhaustive via
        kch-subset interpolation (valid for F >= kch)."""
        assert F >= kch, "channel enumeration needs F >= kch"
        p = self.p
        fib = self.dom_h
        vals = [wch[y] for y in fib]
        seen = set()
        count = 0
        for S in combinations(range(self.n), kch):
            xs = [fib[i] for i in S]
            ys = [vals[i] for i in S]
            hv = tuple(self.interp_eval(xs, ys, fib))
            if hv in seen:
                continue
            seen.add(hv)
            agree = sum(1 for a, b in zip(hv, vals) if a == b)
            if agree >= F:
                count += 1
        return count

    def collapse_check(self, w, label):
        """The inequality at every tiling threshold; returns rows
        (t, lhs, rhs) and worst slack."""
        rows = []
        ok = True
        tmin_tile = None
        for t in range(self.r, self.s + 1):
            if 3 * (t + 1 - self.lstar) >= self.n + self.k - 1:
                tmin_tile = t
                break
        mem = self.members(w, tmin_tile)
        ev, od = self.channels(w)
        for t in range(tmin_tile, self.s + 1):
            F0 = t - self.lstar + 1
            if F0 > self.n or F0 < max(self.kev, self.kod):
                continue
            lhs = sum(1 for (tt, pp) in mem
                      if tt >= t and pp < self.lstar)
            rhs = 2 * max(self.channel_list(ev, self.kev, F0),
                          self.channel_list(od, self.kod, F0))
            rows.append((t, lhs, rhs))
            if lhs > rhs:
                ok = False
                print(f"    VIOLATION {label}: t = {t}, "
                      f"lhs = {lhs} > rhs = {rhs}")
        return rows, ok, mem


def battery(kit, seed):
    """The word battery for one cell: (label, word) pairs."""
    p, dom = kit.p, kit.dom
    rng = random.Random(seed)
    words = []
    # top word x^k + x^(s-1) and its sign-flip at the real pair
    top = {x: (pow(x, kit.k, p) + pow(x, kit.s - 1, p)) % p
           for x in dom}
    words.append(("top", dict(top)))
    flip = dict(top)
    flip[1 % p] = (-flip[1 % p]) % p
    flip[p - 1] = (-flip[p - 1]) % p
    words.append(("flip", flip))
    # random codeword for planting
    def rand_code():
        g = [rng.randrange(p) for _ in range(kit.k)]
        return {x: sum(c * pow(x, j, p) for j, c in enumerate(g)) % p
                for x in dom}
    # planted single members at each sub-l* stratum, t = tile edge
    ttile = None
    for t in range(kit.r, kit.s + 1):
        if 3 * (t + 1 - kit.lstar) >= kit.n + kit.k - 1:
            ttile = t
            break
    for l in range(max(ttile - kit.n, 0), kit.lstar):
        sig = ttile - 2 * l
        if sig < 0:
            continue
        g = rand_code()
        w = {x: rng.randrange(p) for x in dom}
        fibs = list(kit.dom_h)
        rng.shuffle(fibs)
        pts = []
        for y in fibs[:l]:
            pts += kit.roots[y]
        for y in fibs[l:l + sig]:
            pts.append(kit.roots[y][0])
        for x in pts:
            w[x] = g[x]
        words.append((f"plant l={l}", w))
    # planted double: two members sharing ground
    g1, g2 = rand_code(), rand_code()
    w = {x: rng.randrange(p) for x in dom}
    fibs = list(kit.dom_h)
    l1 = min(3, kit.lstar - 1)
    for y in fibs[:l1]:
        for x in kit.roots[y]:
            w[x] = g1[x]
    for y in fibs[l1:2 * l1]:
        for x in kit.roots[y]:
            w[x] = g2[x]
    for y in fibs[2 * l1:2 * l1 + (ttile - 2 * l1)]:
        w[kit.roots[y][0]] = g1[kit.roots[y][0]]
        w[(-kit.roots[y][0]) % p] = g2[(-kit.roots[y][0]) % p]
    words.append(("plant double", w))
    # near-code
    for e in (1, 2, 3):
        g = rand_code()
        w = dict(g)
        for x in rng.sample(dom, e):
            w[x] = rng.randrange(p)
        words.append((f"near-code e={e}", w))
    # randoms
    for i in range(3):
        words.append((f"random {i}",
                      {x: rng.randrange(p) for x in dom}))
    return words


import time
t0 = time.time()

# ---- leg 1: (16, 7) at 65537, with flip-word calibration ----
kit = Cellkit(65537, 16, 7)
allok = True
worst = (0.0, None)
for label, w in battery(kit, 7):
    rows, ok, mem = kit.collapse_check(w, label)
    allok = allok and ok
    for t, lhs, rhs in rows:
        if rhs > 0 and lhs / rhs > worst[0]:
            worst = (lhs / rhs, (label, t, lhs, rhs))
    if label == "flip":
        n93 = sum(1 for (tt, pp) in mem if tt == 9 and pp == 3)
        check("calibration: flip word has exactly 8 members at "
              f"agreement 9 with 3 pairs (got {n93}) — the pure "
              "pair-free surplus-2 census", n93 == 8)
check(f"(16,7) p=65537: REFUTED — violations reproduce "
      f"(worst lhs/rhs = {worst[0]:.3f} at {worst[1]})",
      not allok and worst[0] >= 4.0)

# ---- leg 2: (16, 5) at 65537 ----
kit5 = Cellkit(65537, 16, 5)
allok5 = True
worst5 = (0.0, None)
for label, w in battery(kit5, 11):
    rows, ok, _ = kit5.collapse_check(w, label)
    allok5 = allok5 and ok
    for t, lhs, rhs in rows:
        if rhs > 0 and lhs / rhs > worst5[0]:
            worst5 = (lhs / rhs, (label, t, lhs, rhs))
check("(16,5) p=65537: REFUTED — planted violations reproduce "
      "(rhs = 0 against planted sub-l* members)", not allok5)

# ---- leg 3: (16, 7) spot at the accident prime 97 ----
kit97 = Cellkit(97, 16, 7)
allok97 = True
worst97 = (0.0, None)
for label, w in battery(kit97, 13)[:6]:
    rows, ok, _ = kit97.collapse_check(w, label)
    allok97 = allok97 and ok
    for t, lhs, rhs in rows:
        if rhs > 0 and lhs / rhs > worst97[0]:
            worst97 = (lhs / rhs, (label, t, lhs, rhs))
check(f"(16,7) p=97: REFUTED at the accident prime too "
      f"(worst lhs/rhs = {worst97[0]:.3f} at {worst97[1]})",
      not allok97)

print(("\nALL PASS" if all(checks) else "\nFAILURES")
      + f" ({len(checks)} checks, {time.time()-t0:.0f}s)")
