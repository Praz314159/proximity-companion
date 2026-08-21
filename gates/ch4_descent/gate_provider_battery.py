"""Gate: the provider falsification battery. Every shipped interface
provider, every data function, against exactly computed truths at
(16,7), with the degenerate cases (codewords, near words, the zero
word) first.

Definitions, read from the manuscript:
  d_b(a)   >= sum_Y #{f in family through Y : |A_f| >= 2kod+a}
           = sum over f with pairs(f) >= kod, |A_f| >= t of
             C(pairs(f), kod)                      [desc:interface]
  d_c(l)   >= |Z^(l)(b)|, the r-subsets on which some codeword
             agrees with w, containing exactly l antipodal pairs
                                                   [03_cuts]
  d_r(l,m) >= rho_l(2l+m), the partial cores Y of size l whose
             derived list at agreement m is nonempty
                                                   [desc:gradedcharge]
  A `None` from d_c/d_r asserts the truth is zero.

Verdict, asserted below so a regression trips the gate:
  Trivial        clean on every word including codewords.
  Shower, Star   clean on every word with nonzero syndrome; violated
                 only at b = 0 (codewords), where ch3 does not
                 define the cut ("fix a nonzero syndrome b"). This
                 is a scope condition, not unsoundness, but the
                 interface hypothesis as written quantifies over
                 every word and must exclude b = 0 (codewords are
                 trivial anyway: |Lam_t| = 1 for t > k).

Positive pin: a word at distance 1 from a codeword has d_b truth
exactly C(n-1, kod) for every a <= s-1-2kod (the codeword alone,
through its n-1 intact pairs); every provider's d_b must dominate
this near-codeword floor.
"""


GATE = {
    "labels": ["splice:battery", "splice:interface", "splice:rule9b",
               "desc:interface-scope"],
    "notes": "provider falsification battery: Trivial clean; "
             "Shower/Star clean off b = 0 (codeword scope gap); "
             "near-codeword floor C(n-1,kod) pinned and dominated",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.list_decode", "vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/ch4_descent/gate_provider_battery.py",
}

import argparse
from itertools import combinations
from math import comb
import random

import vanish

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--cell", nargs=2, type=int, default=(16, 7), metavar=("S", "K"),
                help="the cell (s, k); default (16, 7). (32, 15) is minutes.")
ap.add_argument("--p", type=int, default=65537, help="a prime = 1 mod s")
ap.add_argument("--seed", type=int, default=11)
args = ap.parse_args()
s, k = args.cell
p = args.p
assert (p - 1) % s == 0, f"p = {p} is not 1 mod s = {s}"
assert k % 2 == 1, "the battery's providers are stated at odd k"
n, kod, kev, r = s // 2, k // 2, (k + 1) // 2, k + 1
dom = vanish.subgroup(p, s)
fib = lambda x: x * x % p


def analyse(word):
    """Every codeword with |A_f| >= r, as (agreement count, pair
    fibers, singleton count) — the list at the rung, decoded exactly
    by vanish.list_decode (the same instrument the ch0/ch1 gates use)."""
    vals = [word[x] for x in dom]
    out = []
    for c in vanish.list_decode(p, dom, k, vals, r):
        ag = [dom[j] for j in range(s) if int(c[j]) == vals[j]]
        cnt = {}
        for x in ag:
            cnt[fib(x)] = cnt.get(fib(x), 0) + 1
        prs = frozenset(y for y, v in cnt.items() if v == 2)
        sing = sum(1 for v in cnt.values() if v == 1)
        out.append((len(ag), prs, sing))
    return out


def truth_db(info, a):
    t = 2*kod + a
    return sum(comb(len(prs), kod) for (ln, prs, sg) in info
               if ln >= t and len(prs) >= kod)

def truth_dc(info, l):
    """# r-subsets with exactly l pairs, over all codewords."""
    tot = 0
    for (ln, prs, sg) in info:
        P, q = len(prs), sg
        if P < l: continue
        inner = 0
        for j in range(0, min(P-l, r-2*l)+1):
            rem = r - 2*l - j
            if rem < 0 or rem > q: continue
            inner += comb(P-l, j) * (2**j) * comb(q, rem)
        tot += comb(P, l) * inner
    return tot

def truth_dr(info, l, m):
    t = 2*l + m
    ys = set()
    for (ln, prs, sg) in info:
        if ln >= t: ys |= set(combinations(sorted(prs), l))
    return len(ys)

# ---- providers: independent mirrors of vanish
# src/soundness/envelope/interface.rs (trivial_d_c / shower_d_c /
# star_d_c / TrivialInterface::d_b). The duplication is deliberate,
# this gate being the Rust's external check, but it is unpinned: a
# change to either side must be carried to the other by hand. ----
def stratum_geom(l):
    np_ = s//2
    if 2*l > r: return None
    h = r - 2*l
    lp = np_ + l - r
    if lp < 0 or lp > np_ or h > np_ - lp: return None
    return np_, h, lp

def dc_trivial(l):
    g = stratum_geom(l)
    if g is None: return None
    np_, h, lp = g
    return (2**h) * comb(np_, lp) * comb(np_-lp, h)

def dc_shower(l):
    g = stratum_geom(l)
    if g is None: return None
    np_, h, lp = g
    halves = comb(np_-lp, h)
    if lp == 0: return (2**max(h-1, 0)) * comb(np_, lp) * halves
    jbar = comb(np_-1, lp-1) if 2*lp <= h+1 else comb(np_, lp)
    return (2**(h-1)) * (comb(np_, lp)*halves + jbar*halves)

def dc_star(l):
    g = stratum_geom(l)
    if g is None: return None
    np_, h, lp = g
    if h == 0: return 1 if lp == 0 else comb(np_-1, lp-1)
    point = (2**(h-1)) * comb(np_-1, lp) * comb(np_-lp-1, h-1)
    if lp == 0: return point
    star = (2**h) * comb(np_-1, lp-1) * comb(np_-lp, h)
    return star + point

def db_trivial(a):
    per = (s - 2*kod)//max(a, 1)
    return comb(s//2, kod) * max(per, 1)

PROVIDERS = {
 "Trivial":  dict(db=db_trivial, dc=dc_trivial,
                  dr=lambda l, m: comb(s//2, l)),
 "Shower":   dict(db=db_trivial, dc=dc_shower,
                  dr=lambda l, m: comb(s//2, l)),
 "Star":     dict(db=db_trivial, dc=dc_star,
                  dr=lambda l, m: comb(s//2, l)),
}

# ---- the battery: degenerate cases first ----
random.seed(args.seed)
def rand_code():
    g = [random.randrange(p) for _ in range(k)]
    return {x: sum(c*pow(x, j, p) for j, c in enumerate(g)) % p for x in dom}
words = []
cw = rand_code()
words.append(("CODEWORD (dist 0)", dict(cw)))
for e in (1, 2, 3, 4):
    w = dict(rand_code())
    for x in random.sample(dom, e): w[x] = random.randrange(p)
    words.append((f"near, dist {e}", w))
words.append(("zero word", {x: 0 for x in dom}))
top = {x: (pow(x, k, p) + pow(x, s - 1, p)) % p for x in dom}
flip = dict(top)                      # the tower-coherent extremizer:
for x in (1, p - 1):                  # the top word negated at the real pair
    flip[x] = (-flip[x]) % p
words.append(("flip", flip))
words.append(("top", top))
for i in range(3):
    words.append((f"random {i}", {x: random.randrange(p) for x in dom}))

iscode = {}
viol = {nm: [] for nm in PROVIDERS}
viol_noncode = {nm: [] for nm in PROVIDERS}
for wname, w in words:
    info = analyse(w)
    codeword = bool(info) and max(x[0] for x in info) == s
    for pname, P in PROVIDERS.items():
        for a in range(1, 11):
            tr = truth_db(info, a)
            bd = P['db'](a)
            if tr > bd:
                viol[pname].append(f"d_b(a={a}) on {wname}: truth {tr} > bound {bd}")
                if not codeword: viol_noncode[pname].append(wname)
        for l in range(0, kod):
            tr = truth_dc(info, l)
            bd = P['dc'](l)
            if bd is None:
                if tr > 0:
                    viol[pname].append(f"d_c(l={l}) on {wname}: claimed empty, truth {tr}")
                    if not codeword: viol_noncode[pname].append(wname)
            elif tr > bd:
                viol[pname].append(f"d_c(l={l}) on {wname}: truth {tr} > bound {bd}")
                if not codeword: viol_noncode[pname].append(wname)
        for l in range(0, kod):
            for m in range(k-2*l, s-2*l+1):
                tr = truth_dr(info, l, m)
                bd = P['dr'](l, m)
                if bd is None:
                    if tr > 0:
                        viol[pname].append(f"d_r(l={l},m={m}) on {wname}: claimed zero, truth {tr}")
                        if not codeword: viol_noncode[pname].append(wname)
                elif tr > bd:
                    viol[pname].append(f"d_r(l={l},m={m}) on {wname}: truth {tr} > bound {bd}")
                    if not codeword: viol_noncode[pname].append(wname)

print(f"battery: {len(words)} words x {len(PROVIDERS)} providers, "
      f"({s},{k}) p={p}\n")
checks = []
def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)

for pname in PROVIDERS:
    v, vn = viol[pname], viol_noncode[pname]
    print(f"  {pname:<14} {len(v):3d} violations total, "
          f"{len(set(vn)):2d} distinct non-codeword words")
check("Trivial is clean on every word, codewords included",
      not viol["Trivial"])
check("Shower is clean off b = 0 (violations only at codewords)",
      not viol_noncode["Shower"] and bool(viol["Shower"]))
check("Star is clean off b = 0 (violations only at codewords)",
      not viol_noncode["Star"] and bool(viol["Star"]))
# positive pin: the near-codeword floor
near1 = dict(words)["near, dist 1"]
info1 = analyse(near1)
floor = comb(n - 1, kod)
amax = s - 1 - 2 * kod
check(f"dist-1 near word: d_b truth == C(n-1,kod) = {floor} for every "
      f"a <= {amax}",
      all(truth_db(info1, a) == floor for a in range(1, amax + 1)))
for pname, P in PROVIDERS.items():
    check(f"{pname}: d_b(a) >= near-codeword floor {floor} for every "
          f"a <= {amax}",
          all(P['db'](a) >= floor for a in range(1, amax + 1)))
print(("\nALL PASS" if all(checks) else "\nFAILURES")
      + f" ({len(checks)} checks)")
