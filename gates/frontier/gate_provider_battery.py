"""Gate: THE PROVIDER FALSIFICATION BATTERY (rule 9b, round 20c).
Every shipped interface provider, every data function, against
exactly-computed truths at (16,7), with the DEGENERATE cases first
— the discipline that the false cap hypotheses evaded for a month.

DEFINITIONS (read from the manuscript, not remembered):
  d_b(a)   >= sum_Y #{f in family through Y : |A_f| >= 2kod+a}
           = sum over f with pairs(f) >= kod, |A_f| >= t of
             C(pairs(f), kod)                      [desc:interface]
  d_c(l)   >= |Z^(l)(b)|, the r-subsets on which SOME codeword
             agrees with w, containing exactly l antipodal pairs
                                                   [03_cuts]
  d_r(l,m) >= rho_l(2l+m), the partial cores Y of size l whose
             derived list at agreement m is nonempty
                                                   [desc:gradedcharge]
  A `None` from d_c/d_r asserts the truth is ZERO.

VERDICT (asserted below, so a regression trips this gate):
  Trivial            CLEAN on every word including codewords.
  Shower, Star       CLEAN on every word with NONZERO syndrome;
                     violated ONLY at b = 0 (codewords), where ch3
                     explicitly does not define the cut ("fix a
                     nonzero syndrome b"). Scope condition, not
                     unsoundness — but the interface hypothesis as
                     written quantifies over every word and must
                     exclude b = 0 (codewords are trivial anyway:
                     |Lam_t| = 1 for t > k).
  Rigidity(4),       FALSE: violated by codewords AND near words
  Derived(4)         (d_b truth 56 and 35 against a claimed 1).
                     Every certificate computed under them is
                     vacuous (round 20).
"""

GATE = {
    "labels": ["splice:battery", "splice:interface", "splice:rule9b"],
    "notes": "provider falsification battery: Trivial clean; "
             "Shower/Star clean off b = 0 (codeword scope gap); "
             "Rigidity/Derived FALSE by near words and codewords",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish soundness::envelope::interface"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_provider_battery.py",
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

# ---- providers: INDEPENDENT mirrors of vanish
# src/soundness/envelope/interface.rs (trivial_d_c / shower_d_c /
# star_d_c / TrivialInterface::d_b / RigidityInterface). The
# duplication is deliberate — this gate is the Rust's external
# check — but it is unpinned: a change to either side must be
# carried to the other by hand. ----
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
    per = (s - 2*kod)//max(a, 1) if k % 2 == 1 else 1
    return comb(s//2, kod) * max(per, 1)

PROVIDERS = {
 "Trivial":  dict(db=db_trivial, dc=dc_trivial,
                  dr=lambda l, m: comb(s//2, l)),
 "Shower":   dict(db=db_trivial, dc=dc_shower,
                  dr=lambda l, m: comb(s//2, l)),
 "Star":     dict(db=db_trivial, dc=dc_star,
                  dr=lambda l, m: comb(s//2, l)),
 "Rigidity(4)": dict(db=lambda a: 0 if a > 4 else comb(s//2, kod)*(16//(2**min(a,4))),
                  dc=dc_shower,
                  dr=lambda l, m: None if (m-(k-2*l)) > 4 else comb(s//2, l)),
 "Derived(4)": dict(db=lambda a: 0 if a > 4 else comb(s//2, kod)*(16//(2**min(a,4))) + (2**(s//2-1) if a == 1 else 0),
                  dc=dc_shower,
                  dr=lambda l, m: None if (m-(k-2*l)) > 4 else comb(s//2, l)),
}

# ---- the battery: DEGENERATE CASES FIRST ----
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
            if tr > (bd if bd else 1):
                viol[pname].append(f"d_b(a={a}) on {wname}: truth {tr} > bound {bd if bd else 1}")
                if not codeword: viol_noncode[pname].append(wname)
        for l in range(0, kod):
            tr = truth_dc(info, l)
            bd = P['dc'](l)
            if bd is None:
                if tr > 0:
                    viol[pname].append(f"d_c(l={l}) on {wname}: claimed EMPTY, truth {tr}")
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
                        viol[pname].append(f"d_r(l={l},m={m}) on {wname}: claimed ZERO, truth {tr}")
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
          f"{len(set(vn)):2d} distinct NON-codeword words")
check("Trivial is clean on every word, codewords included",
      not viol["Trivial"])
check("Shower is clean off b = 0 (violations only at codewords)",
      not viol_noncode["Shower"] and bool(viol["Shower"]))
check("Star is clean off b = 0 (violations only at codewords)",
      not viol_noncode["Star"] and bool(viol["Star"]))
check("Rigidity(4) is FALSE, refuted by NON-codewords too",
      bool(viol_noncode["Rigidity(4)"]))
check("Derived(4) is FALSE, refuted by NON-codewords too",
      bool(viol_noncode["Derived(4)"]))
print(("\nALL PASS" if all(checks) else "\nFAILURES")
      + f" ({len(checks)} checks)")
