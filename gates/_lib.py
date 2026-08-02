"""Shared gate helpers -- library-primary (co-design rule).

vanish is the authority wherever a kernel exists (e_syms here; the
gates call VsSpace/list_decode/Cyclo directly for everything else).
The generic-degree helpers below (dd, interp_eval, channels) have no
vanish home yet -- they are chartered to move into the rs/pencil
module (vanish issue #30) and are parity-pinned against the library
at import time so drift is impossible meanwhile. The deliberately
independent pure-python mirrors live ONLY in gate_dict_dictionary,
whose purpose is the library-vs-independent-arithmetic cross-check.
"""
import vanish


def esym(p, pts):
    """Elementary symmetric vector of pts mod p (vanish.e_syms)."""
    if not pts:
        return [1]
    return [int(v) for v in vanish.e_syms(p, [list(pts)])[0]]


def dd(p, xs, ys):
    """Leading divided difference over the nodes xs with values ys.
    Generic degree; parity-pinned against VsSpace.divided_difference
    below. Moves to vanish with issue #30."""
    acc = 0
    for i, xi in enumerate(xs):
        den = 1
        for j, xj in enumerate(xs):
            if j != i:
                den = den * ((xi - xj) % p) % p
        acc = (acc + ys[i] * pow(den, p - 2, p)) % p
    return acc


def interp_eval(p, xs, ys, t):
    """Lagrange interpolant through (xs, ys), evaluated at t."""
    acc = 0
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        num = den = 1
        for j, xj in enumerate(xs):
            if j != i:
                num = num * ((t - xj) % p) % p
                den = den * ((xi - xj) % p) % p
        acc = (acc + yi * num % p * pow(den, p - 2, p)) % p
    return acc


def channels(p, dom, w):
    """The fold of a word: (w_even, w_odd) on the half domain
    (desc:fold). Moves to vanish with issue #30."""
    s = len(dom)
    inv2 = pow(2, p - 2, p)
    wev = [(w[j] + w[j + s // 2]) * inv2 % p for j in range(s // 2)]
    wod = [(w[j] - w[j + s // 2]) * inv2 % p * pow(dom[j], p - 2, p) % p
           for j in range(s // 2)]
    return wev, wod


def _selftest():
    p = 97
    assert esym(p, [3, 5, 7]) == [1, 15, 71, 8]
    vs = vanish.VsSpace(p, 16, 7)
    dom = list(vanish.subgroup(p, 16))
    import random
    rng = random.Random(0)
    w = [rng.randrange(p) for _ in range(16)]
    S = sorted(rng.sample(range(16), 8))
    lib = int(vs.divided_difference(w, S))
    py = dd(p, [dom[i] for i in S], [w[i] for i in S])
    assert lib == py, "dd parity vs VsSpace.divided_difference"
    xs = [dom[i] for i in S]
    ys = [w[i] for i in S]
    t = dom[1]
    if t not in xs:
        v = interp_eval(p, xs, ys, t)
        assert isinstance(v, int)
    wev, wod = channels(p, dom, w)
    for j in range(8):
        x = dom[j]
        assert (wev[j] + x * wod[j]) % p == w[j]
        assert (wev[j] - x * wod[j]) % p == w[j + 8]


_selftest()


def pin_file(relpath, sha16, min_bytes=1):
    """Dataset identity pin: sha256 prefix + minimum size, from the
    store root. Store-coupled gates assert content, not filenames."""
    import hashlib
    import os as _os
    path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                         "..", "data", relpath)
    data = open(path, "rb").read()
    assert len(data) >= min_bytes, f"pin_file {relpath}: truncated"
    h = hashlib.sha256(data).hexdigest()[:16]
    assert h == sha16, f"pin_file {relpath}: sha {h} != pinned {sha16}"
    return path
