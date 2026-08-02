"""Shared helpers for the verification suite. Anything heavier than this
belongs in vanish (co-design rule 2)."""
import json, os, time
from math import comb

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

def report(name, checks):
    """checks: list of (label, passed: bool, detail). Prints PASS/FAIL lines,
    writes data/<name>.json, returns overall pass."""
    ok = all(p for _, p, _ in checks)
    out = {"module": name, "when": time.strftime("%Y-%m-%d %H:%M"),
           "pass": ok,
           "checks": [{"label": l, "pass": p, "detail": d} for l, p, d in checks]}
    os.makedirs(DATA, exist_ok=True)
    json.dump(out, open(os.path.join(DATA, f"{name}.json"), "w"), indent=1)
    for l, p, d in checks:
        print(f"  [{'PASS' if p else 'FAIL'}] {l}: {d}")
    print(f"{name}: {'ALL PASS' if ok else 'FAILURES PRESENT'}")
    return ok

def zero_bucket_prediction(wc, s=32, r=16):
    import vanish
    return vanish.class_size(s, r, 0) + sum(
        c * vanish.class_size(s, r, int(w)) for w, c in wc.items() if int(w) % 2 == 0)

def ensure(name):
    """Resolve a store input by name. If data/<name> is absent but
    data/compressed/<name>.gz exists, decompress it in place (the .gz
    stays canonical; the flat copy is a gitignored working artifact).
    Returns the resolved path; raises if neither form exists."""
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        gz = os.path.join(DATA, "compressed", name + ".gz")
        if os.path.exists(gz):
            import gzip, shutil
            print(f"[ensure] decompressing {name} from data/compressed/ ...")
            with gzip.open(gz, "rb") as fin, open(path, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        else:
            raise FileNotFoundError(
                f"store input {name!r}: not in data/ and no data/compressed/{name}.gz")
    return path
