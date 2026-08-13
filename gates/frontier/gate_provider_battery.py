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

from itertools import combinations
from math import comb
import random

p, s, k = 65537, 16, 7
n, kod, kev, r = 8, 3, 4, 8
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
dom = subgroup(p, s)
fib = lambda x: x*x % p
inv = lambda x: pow(x, p-2, p)
fibs_all = sorted({fib(x) for x in dom})

def analyse(word):
    """every codeword with |A_f| >= r, as (agreement pts, pairset)."""
    vals = [word[x] for x in dom]
    seen = {}
    for S in combinations(range(s), k):
        xs = [dom[i] for i in S]; ys = [vals[i] for i in S]
        wts = []
        for i2, xi in enumerate(xs):
            den = 1
            for j2, xj in enumerate(xs):
                if j2 != i2: den = den*(xi-xj) % p
            wts.append(inv(den))
        c = []
        for j, x in enumerate(dom):
            if x in xs: c.append(ys[xs.index(x)])
            else:
                num = 1
                for xj in xs: num = num*(x-xj) % p
                tot = 0
                for i2, xi in enumerate(xs):
                    tot = (tot+ys[i2]*wts[i2]*inv(x-xi)) % p
                c.append(tot*num % p)
        key = tuple(c)
        if key in seen: continue
        ag = [dom[j] for j in range(s) if c[j] == vals[j]]
        cnt = {}
        for x in ag: cnt[fib(x)] = cnt.get(fib(x), 0) + 1
        prs = frozenset(y for y, v in cnt.items() if v == 2)
        sing = sum(1 for v in cnt.values() if v == 1)
        seen[key] = (len(ag), prs, sing)
    return [v for v in seen.values() if v[0] >= r]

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

# ---- providers (mirroring the Rust exactly) ----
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
random.seed(11)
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
flip = {x: (pow(x, 7, p)+pow(x, 15, p)) % p for x in dom}
flip[1 % p] = (-flip[1 % p]) % p; flip[p-1] = (-flip[p-1]) % p
words.append(("flip", flip))
words.append(("top", {x: (pow(x, 7, p)+pow(x, 15, p)) % p for x in dom}))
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
      f"(16,7) p={p}\n")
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
