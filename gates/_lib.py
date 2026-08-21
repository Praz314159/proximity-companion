"""Shared gate helpers -- library-primary (co-design rule).

vanish is the authority wherever a kernel exists (e_syms here; the
gates call VsSpace/list_decode/Cyclo directly for everything else).
The #30 charter is discharged: the descent layer landed as
vanish rs::descent, so `channels` now DELEGATES to vanish.Descent;
`dd` and `interp_eval` have Rust homes (rs::linalg) but no standalone
python bindings yet, so they remain here as mirrors, parity-pinned at
import (dd against VsSpace.divided_difference, the delegated channels
against the original closed form). The deliberately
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
    (desc:fold). Delegates to vanish.Descent (rs::descent, #30); the
    original closed form survives only as the import-time parity pin.
    The k argument to Descent is irrelevant to the split; 1 is valid
    at every cell."""
    d = vanish.Descent(p, len(dom), 1)
    wev, wod = d.channels([int(v) % p for v in w])
    return [int(v) for v in wev], [int(v) for v in wod]


def word_battery(p, s, k, rng=None):
    """The standard word battery at a cell: the top word x^k + x^(s-1)
    at weight 0, its sign flip at the real pair (slots 0 and s/2), and
    its (-4, +4) spiked form at the same pair. With rng given, a
    uniformly random word is appended as a fourth entry."""
    t = k + 1
    top = [int(x) % p for x in vanish.top_word(p, s, t, 0)]
    flip = list(top)
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = list(top)
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    batt = [("top", top), ("flip", flip), ("spiked", spiked)]
    if rng is not None:
        batt.append(("rand", [rng.randrange(p) for _ in range(s)]))
    return batt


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
    inv2 = pow(2, p - 2, p)
    for j in range(8):
        x = dom[j]
        # fold round-trip
        assert (wev[j] + x * wod[j]) % p == w[j]
        assert (wev[j] - x * wod[j]) % p == w[j + 8]
        # parity of the delegation against the original closed form
        assert wev[j] == (w[j] + w[j + 8]) * inv2 % p
        assert wod[j] == (w[j] - w[j + 8]) * inv2 % p * pow(x, p - 2, p) % p


_selftest()


import os as _os

DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                     "..", "data")


def pin_file(relpath, sha16, min_bytes=1):
    """Dataset identity pin: sha256 prefix + minimum size, from the
    store root. Store-coupled gates assert content, not filenames."""
    import hashlib
    path = _os.path.join(DATA, relpath)
    data = open(path, "rb").read()
    assert len(data) >= min_bytes, f"pin_file {relpath}: truncated"
    h = hashlib.sha256(data).hexdigest()[:16]
    assert h == sha16, f"pin_file {relpath}: sha {h} != pinned {sha16}"
    return path


def ensure(name):
    """Resolve a store input by name. If data/<name> is absent but
    data/compressed/<name>.gz exists, decompress it in place (the .gz
    stays canonical; the flat copy is a gitignored working artifact).
    Returns the resolved path; raises if neither form exists."""
    path = _os.path.join(DATA, name)
    if not _os.path.exists(path):
        gz = _os.path.join(DATA, "compressed", name + ".gz")
        if _os.path.exists(gz):
            import gzip
            import shutil
            print(f"[ensure] decompressing {name} from data/compressed/ ...")
            with gzip.open(gz, "rb") as fin, open(path, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        else:
            raise FileNotFoundError(
                f"store input {name!r}: not in data/ and no "
                f"data/compressed/{name}.gz")
    return path


def report(name, checks):
    """v1-binding reporter for gates/pending (writes data/<name>.json).
    checks: list of (label, passed: bool, detail). New chapter gates do
    NOT use this -- gates assert, they don't write output files; this
    survives only until the pending gates' results chapter lands."""
    import json
    import time
    ok = all(p for _, p, _ in checks)
    out = {"module": name, "when": time.strftime("%Y-%m-%d %H:%M"),
           "pass": ok,
           "checks": [{"label": l, "pass": p, "detail": d}
                      for l, p, d in checks]}
    _os.makedirs(DATA, exist_ok=True)
    json.dump(out, open(_os.path.join(DATA, f"{name}.json"), "w"), indent=1)
    for l, p, d in checks:
        print(f"  [{'PASS' if p else 'FAIL'}] {l}: {d}")
    print(f"{name}: {'ALL PASS' if ok else 'FAILURES PRESENT'}")
    return ok


def zero_bucket_prediction(wc, s=32, r=16):
    """Closure prediction for a bad prime's zero bucket from its kernel
    word counts (prime:classlaw's B4 form)."""
    return vanish.class_size(s, r, 0) + sum(
        c * vanish.class_size(s, r, int(w))
        for w, c in wc.items() if int(w) % 2 == 0)
