"""Word constructions for the attack battery, on the paired layout.

Every function takes (p, s) and returns (name, word) with `word` a
list indexed like the paired domain: points[i] = g^i for i < n,
points[i + n] = -points[i]. The layout comes from `paired_domain`.
"""

import vanish


def paired_domain(p, s):
    """The order-s subgroup in fiber-major antipodal layout."""
    pts = vanish.subgroup(p, s)
    n = s // 2
    return pts[:n] + [(p - x) % p for x in pts[:n]]


def top(p, s, pairs):
    k = s // 2 - 1
    return "top", [(pow(x, k, p) + pow(x, s - 1, p)) % p for x in pairs]


def flip(p, s, pairs):
    """The tower-coherent extremizer: top negated at the real pair."""
    _, w = top(p, s, pairs)
    return "flip", [((p - v) % p if x in (1, p - 1) else v) for x, v in zip(pairs, w)]


def spike_record(p, s, pairs):
    """The (32,15) record word transported: top with -4/+4 spikes at
    +-1 (identical to flip when the spike weight is the top word's
    doubled value; kept as its own row for the record)."""
    _, w = top(p, s, pairs)
    out = list(w)
    for i, x in enumerate(pairs):
        if x == 1:
            out[i] = (out[i] - 4) % p
        elif x == p - 1:
            out[i] = (out[i] + 4) % p
    return "spike4", out


def bucket(p, s, pairs, d):
    """The bucket word x^d - c, c a d-th power residue on mu_s."""
    g = pairs[1]
    c = pow(g, d, p)
    return f"bucket_d{d}", [(pow(x, d, p) - c) % p for x in pairs]


def rational(p, s, pairs, a=3, u=None):
    """The Cheng-Wan style rational word r/H with H = x^2 - u
    irreducible (u a quadratic non-residue) and r = x - a
    (ATTACK-TRANSPLANT-2026-08-26 candidate 1)."""
    if u is None:
        u = next(v for v in range(2, p) if pow(v, (p - 1) // 2, p) == p - 1)
    w = []
    for x in pairs:
        h = (x * x - u) % p
        w.append(((x - a) % p) * pow(h, p - 2, p) % p)
    return f"rational_h2_u{u}_a{a}", w


def random_word(p, s, seed):
    import random as _r

    rng = _r.Random(seed)
    return f"random_{seed}", [rng.randrange(p) for _ in range(s)]
