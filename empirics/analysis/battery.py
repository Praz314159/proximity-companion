"""The standard exploration battery: run over any finite set of F_p
values (or value pairs) and report every detected regularity.

Passes: pairwise-relation miner (sums/diffs/ratios/products with
repeat detection), power-residue classes, dlog 2-adic profile,
mu_s membership, band/quantization detection on integer multisets.
"""
from collections import Counter

from .transforms import P_DEFAULT, dlog, v2


def relation_miner(values, p=P_DEFAULT, top=8):
    """All pairwise invariants; returns repeated ones (count > 1)."""
    vals = list(dict.fromkeys(values))
    out = {}
    for tag, fn in [
        ("diff", lambda a, b: (a - b) % p),
        ("sum", lambda a, b: (a + b) % p),
        ("ratio", lambda a, b: a * pow(b, p - 2, p) % p if b else None),
        ("product", lambda a, b: a * b % p),
    ]:
        c = Counter()
        for i, a in enumerate(vals):
            for b in vals[i + 1:]:
                r = fn(a, b)
                if r is not None:
                    c[r] += 1
        rep = {k: n for k, n in c.most_common(top) if n > 1}
        if rep:
            out[tag] = rep
    return out


def power_profile(values, p=P_DEFAULT):
    """2-adic power-residue class of each value (dlog 2-valuation)."""
    prof = {}
    for x in values:
        d = dlog(x, p)
        prof[x] = v2(d) if d else "identity"
    return prof


def mu_membership(values, s, p=P_DEFAULT):
    """Which values are s-th roots of unity / in which power class."""
    return {x: pow(x, s, p) == 1 for x in values}


def quantization(ints, top=8):
    """gcd structure and repeated values of an integer multiset."""
    from math import gcd
    from functools import reduce
    nz = [i for i in ints if i]
    g = reduce(gcd, nz) if nz else 0
    return {"gcd": g, "repeats": {k: n for k, n in
                                  Counter(ints).most_common(top) if n > 1}}


def report(values, p=P_DEFAULT, s=None, label="values"):
    """Run the battery, return a findings dict."""
    out = {"label": label, "n": len(values)}
    out["relations"] = relation_miner(values, p)
    out["power_profile"] = Counter(
        power_profile(values, p).values())
    if s:
        mu = mu_membership(values, s, p)
        out["mu_members"] = sum(mu.values())
    return out
