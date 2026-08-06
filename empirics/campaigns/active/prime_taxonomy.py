"""The prime-taxonomy campaign — one driver, one canonical dataset.

Consolidates everything the program measures about primes (tier
verdicts, bad-set inversion, accident events, L^2 census transport)
into `data/prime-taxonomy/`: four jsonl tables plus a card.

    primes.jsonl     one row per (level, p, instrument): tier verdict
                     (certify vocabulary) or bad-set counts
    accidents.jsonl  one row per (prime, orbit) incidence — the
                     12-field AccidentEvent, named fields
    l2.jsonl         per-prime L^2 census rows, transported from the
                     archived census datasets (derive-don't-migrate)
    ranges.jsonl     coverage declarations: one row per (table,
                     instrument, range) actually run — the no-silent-
                     caps table every density/crossover figure reads

Stages (subcommands; each replaces its own rows, keyed by instrument,
and appends its coverage declaration):

    sweep    certify_clean tier verdicts over the configured ranges +
             named primes                                  [local/pod]
    tables   CPU norm-table inversion at s = 16/32: bad set + the
             exhaustive accident events                       [local]
    gpu      prints the pod runbook for the s = 64 dumps (validate
             gate first; exemplar-bearing binary dumps)        [pod]
    ingest   events-retaining ingest of the s = 64 dumps       [pod]
    derive   l2 transport + cross-instrument gates + card     [local]

Coverage doctrine: the config (prime_taxonomy.toml) drives, the
dataset records. Two complementary coverage axes, both declared: the
certify sweep is p-range-complete at all weights, the bad-set
inversion is p-complete (ALL primes at once) up to its weight/cmax
cap. Their overlap is a gate: a swept prime is clean iff absent from
the bad set.

Usage: python prime_taxonomy.py [--config prime_taxonomy.toml] STAGE
"""
import argparse
import json
import pathlib
import sys
import time
import tomllib

import vanish

TIERS = {0: "certified", 1: "certified_at_unit", 2: "certified_to_weight", 3: "dirty"}
EVENT_FIELDS = ("level", "p", "weight", "norm", "valuation", "cofactor",
                "orbit_rep", "orbit_size", "height", "max_coeff",
                "provenance", "source")


def load_config(path):
    cfg = tomllib.load(open(path, "rb"))
    cfg["_dir"] = (pathlib.Path(path).parent / cfg["dataset"]["dir"]).resolve()
    cfg["_dir"].mkdir(parents=True, exist_ok=True)
    return cfg


def replace_rows(dataset_dir, table, instrument, rows):
    """Overwrite `instrument`'s rows in a table, preserving the others."""
    path = dataset_dir / f"{table}.jsonl"
    keep = []
    if path.exists():
        keep = [r for line in open(path)
                if (r := json.loads(line))["instrument"] != instrument]
    with open(path, "w") as f:
        for r in keep + rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def declare_range(dataset_dir, row):
    """Append a coverage declaration (replacing an identical-key one)."""
    row["declared"] = time.strftime("%Y-%m-%d")
    key = (row["table"], row["instrument"], row.get("level"),
           row.get("p_lo"), row.get("p_hi"))
    path = dataset_dir / "ranges.jsonl"
    keep = []
    if path.exists():
        keep = [r for line in open(path)
                if (r := json.loads(line)) and
                (r["table"], r["instrument"], r.get("level"),
                 r.get("p_lo"), r.get("p_hi")) != key]
    with open(path, "w") as f:
        for r in keep + [row]:
            f.write(json.dumps(r) + "\n")


def primes_one_mod(m, lo, hi):
    p = lo + (m - (lo - 1) % m) if (lo - 1) % m else lo + 1
    p = max(p, m + 1)
    while p <= hi:
        if vanish.is_prime(p):
            yield p
        p += m


def v2(n):
    return (n & -n).bit_length() - 1


def certify_rows(p, s_top, wmax_large):
    s_top = min(s_top, 1 << v2(p - 1))
    if s_top < 8:
        return []
    out = []
    for s, tier, census in vanish.certify_clean(p, s_top, wmax_large):
        row = {"instrument": "certify", "level": s, "p": p,
               "tier": TIERS[tier], "wmax_large": wmax_large}
        if tier == 1:
            row["census2_by_weight"] = census
        elif tier == 2:
            row["wmax_checked"] = census[0]
        elif tier == 3:
            row["census1_by_weight"] = census
        out.append(row)
    return out


def event_dicts(rows):
    return [{"instrument": "events", **dict(zip(EVENT_FIELDS, r))} for r in rows]


def stage_sweep(cfg):
    sw, d = cfg["sweep"], cfg["_dir"]
    rows, t0 = [], time.time()
    for p in primes_one_mod(8, 8, sw["exhaustive_to"]):
        rows.append(certify_rows(p, sw["levels_top"], sw["wmax_large"]))
    n_exh = len(rows)
    declare_range(d, {"table": "primes", "instrument": "certify",
                      "p_lo": 8, "p_hi": sw["exhaustive_to"],
                      "coverage": "exhaustive", "levels_top": sw["levels_top"],
                      "wmax_large": sw["wmax_large"], "n_primes": n_exh})
    lo = 1 << sw["exhaustive_to"].bit_length()
    while sw["dyadic_samples"] and lo < sw["dyadic_to"]:
        hi, got = min(2 * lo, sw["dyadic_to"]), 0
        for p in primes_one_mod(8, lo, hi):
            rows.append(certify_rows(p, sw["levels_top"], sw["wmax_large"]))
            got += 1
            if got >= sw["dyadic_samples"]:
                break
        declare_range(d, {"table": "primes", "instrument": "certify",
                          "p_lo": lo, "p_hi": hi, "coverage": "dyadic-sample",
                          "levels_top": sw["levels_top"],
                          "wmax_large": sw["wmax_large"], "n_primes": got})
        lo = hi
    for name in sw["named"]:
        p = getattr(vanish, name) if isinstance(name, str) else name
        rows.append([{**r, "named": str(name)} for r in
                     certify_rows(p, sw["named_levels_top"], sw["named_wmax"])])
    declare_range(d, {"table": "primes", "instrument": "certify",
                      "coverage": "named", "primes": [str(n) for n in sw["named"]],
                      "levels_top": sw["named_levels_top"],
                      "wmax_large": sw["named_wmax"]})
    flat = [r for rs in rows for r in rs]
    n = replace_rows(d, "primes", "certify", flat)
    print(f"sweep: {n} verdict rows over {len(rows)} primes "
          f"in {time.time()-t0:.0f}s")


def stage_tables(cfg):
    tb, d = cfg["tables"], cfg["_dir"]
    prime_rows, event_rows = [], []
    for s in tb["levels"]:
        wmax, t0 = tb["wmax"][str(s)], time.time()
        for p, counts, census_fallback in vanish.norms_bad_set(s, wmax, tb["cmax"]):
            prime_rows.append({"instrument": "badset", "level": s, "p": p,
                               "counts_by_weight": counts, "wmax": wmax,
                               "cmax": tb["cmax"],
                               "census_fallback": census_fallback})
        events = event_dicts(vanish.accident_events(s, wmax, tb["cmax"]))
        event_rows += events
        declare_range(d, {"table": "primes+accidents", "instrument": "badset",
                          "level": s, "coverage": "p-complete",
                          "wmax": wmax, "cmax": tb["cmax"],
                          "note": "all primes at once, weight/cmax-capped",
                          "n_events": len(events)})
        print(f"tables s={s}: bad set + {len(events)} events "
              f"in {time.time()-t0:.1f}s")
    replace_rows(d, "primes", "badset", prime_rows)
    n = replace_rows(d, "accidents", "events", event_rows)
    print(f"tables: {len(prime_rows)} bad-set rows, {n} event rows")


def stage_gpu(cfg):
    g = cfg["gpu"]
    print("pod runbook (vanish/gpu/RUNBOOK.md has pod setup):\n"
          "  python norms_gpu.py --validate   # MUST pass first\n"
          + "\n".join(
              f"  python norms_gpu.py --s {g['s']} --w {g['wmax']} "
              f"--cmax {g['cmax']} --shard {i} --nshard {g['shards']} "
              f"--out {g['out_prefix']}.shard{i}"
              for i in range(g["shards"])))


def stage_ingest(cfg):
    """The s = 64 arm is size-aware: the bad set at ingest scale is
    expected at 10^7..10^8 primes, so the binary sidecar written by the
    binding IS the canonical payload for this level. primes.jsonl gets
    only the named-prime rows; the density statistics enter as
    per-dyadic-window aggregate rows in ranges.jsonl (vectorized over
    the bins — no per-prime Python objects are ever built)."""
    import numpy as np
    ing, g, sw, d = cfg["ingest"], cfg["gpu"], cfg["sweep"], cfg["_dir"]
    named = [getattr(vanish, n) if isinstance(n, str) else n
             for n in sw["named"]]
    prefix = d / f"badset_s{g['s']}"
    n_rows, mass, nmax, parsed, events = vanish.badset_and_events_from_gpu_bin(
        ing["paths"], g["s"], g["wmax"], g["cmax"],
        str(prefix), named, ing["event_min_p"])
    ps = np.fromfile(f"{prefix}.primes.bin", dtype=np.uint64)
    cs = np.fromfile(f"{prefix}.counts.bin",
                     dtype=np.uint64).reshape(len(ps), g["wmax"] + 1)
    fs = np.fromfile(f"{prefix}.flags.bin", dtype=np.uint8)
    prime_rows = []
    for name, p in zip(sw["named"], named):
        (idx,) = np.nonzero(ps == p)
        if len(idx):
            i = idx[0]
            prime_rows.append({"instrument": f"badset{g['s']}",
                               "level": g["s"], "p": int(p),
                               "named": str(name),
                               "counts_by_weight": cs[i].tolist(),
                               "wmax": g["wmax"], "cmax": g["cmax"],
                               "unsafe_split": bool(fs[i])})
    replace_rows(d, "primes", f"badset{g['s']}", prime_rows)
    n = replace_rows(d, "accidents", f"events{g['s']}", event_dicts(events))
    lo = 1 << (g["s"].bit_length() - 1)
    while ps.size and lo <= int(ps.max()):
        hi = 2 * lo
        m = (ps >= lo) & (ps < hi)
        if m.any():
            declare_range(d, {"table": "primes",
                              "instrument": f"badset{g['s']}-window",
                              "level": g["s"], "p_lo": lo, "p_hi": hi,
                              "coverage": "p-complete-aggregate",
                              "n_primes": int(m.sum()),
                              "n_unsafe": int(fs[m].sum()),
                              "counts_mass_by_weight":
                                  cs[m].sum(axis=0).tolist()})
        lo = hi
    declare_range(d, {"table": "primes+accidents",
                      "instrument": f"badset{g['s']}", "level": g["s"],
                      "coverage": "p-complete", "wmax": g["wmax"],
                      "cmax": g["cmax"], "event_min_p": ing["event_min_p"],
                      "event_primes": named, "entries_parsed": parsed,
                      "n_bad_primes": int(n_rows),
                      "mass_by_weight": mass, "n_max_by_weight": nmax,
                      "payload": f"{prefix.name}.primes/.counts/.flags.bin "
                                 "(canonical for this level; jsonl holds "
                                 "named rows + window aggregates only)",
                      "note": "events are exemplar-only at ingest scale"})
    print(f"ingest: {n_rows} bad-set primes (binary payload), "
          f"{len(prime_rows)} named rows, {n} event rows")


def emit_height_rows(cfg):
    """Clean-by-height certificates: for p = 1 mod s above the Parseval
    ceiling (cmax^2 * s/2)^{s/4}, no kernel vector exists at any weight
    — a theorem row, zero computation. How the >= 128-bit deployment
    fields (Stark252, the KZG curve scalars) enter the dataset."""
    h, d, rows = cfg["height"], cfg["_dir"], []
    for s in h["levels"]:
        for cmax in h["cmaxes"]:
            ceiling = (cmax * cmax * s // 2) ** (s // 4)
            declare_range(d, {"table": "primes", "instrument": "height",
                              "level": s, "cmax": cmax,
                              "p_lo": ceiling + 1, "p_hi": None,
                              "coverage": "clean-by-height",
                              "ceiling": str(ceiling),
                              "note": "every p = 1 mod s above the "
                                      "ceiling, unconditionally"})
            for name, p_str in h["primes"].items():
                p = int(p_str)
                if (p - 1) % s == 0 and p > ceiling:
                    rows.append({"instrument": "height", "level": s,
                                 "p": p, "cmax": cmax, "tier": "certified",
                                 "certificate": "height",
                                 "ceiling": str(ceiling), "named": name})
    n = replace_rows(d, "primes", "height", rows)
    print(f"height: {n} certificate rows "
          f"({len(h['primes'])} primes x levels x cmaxes, where applicable)")


def stage_derive(cfg):
    emit_height_rows(cfg)
    d = cfg["_dir"]
    l2_rows = []
    for src, level in ((s, cfg["l2"]["levels"][s]) for s in cfg["l2"]["sources"]):
        src_dir = d.parent / src
        n0 = len(l2_rows)
        for shard in sorted(src_dir.glob("*.jsonl")):
            for line in open(shard):
                r = json.loads(line)
                if "p" not in r or "h" not in r:
                    continue
                l2_rows.append({"instrument": "l2", "level": level,
                                "p": r["p"], "coords": r["h"], "source": src})
        declare_range(d, {"table": "l2", "instrument": "l2", "level": level,
                          "coverage": "transport", "source_dataset": src,
                          "n_primes": len(l2_rows) - n0})
    replace_rows(d, "l2", "l2", l2_rows)
    print(f"derive: {len(l2_rows)} l2 rows transported")
    run_gates(d)
    write_card(cfg)


def run_gates(d):
    """Cross-instrument gates; a failure poisons the derive, loudly."""
    primes = [json.loads(x) for x in open(d / "primes.jsonl")]
    events = ([json.loads(x) for x in open(d / "accidents.jsonl")]
              if (d / "accidents.jsonl").exists() else [])
    # G1: the s=16 die-out pin (PR #50's measured inventory)
    e16 = [e for e in events if e["level"] == 16]
    if e16:
        assert max(e["p"] for e in e16) == 881, "s=16 die-out pin broken"
    # G2: clean iff absent — a certify-swept prime sits in the
    # zero-class bad set exactly when its verdict at that level is
    # dirty, RESPECTING the bad set's weight cap: a clean prime must
    # always be absent; a dirty one must be present when its first
    # dirty weight is within the cap (beyond the cap the bad set is
    # honestly silent)
    bad = {(r["level"], r["p"]) for r in primes
           if r["instrument"].startswith("badset")}
    bad_wmax = {r["level"]: r["wmax"] for r in primes
                if r["instrument"].startswith("badset")}
    checked = 0
    for r in primes:
        if r["instrument"] != "certify" or r["level"] not in bad_wmax:
            continue
        in_bad = (r["level"], r["p"]) in bad
        if r["tier"] != "dirty":
            assert not in_bad, \
                f"G2: p={r['p']} level {r['level']} {r['tier']} yet in bad set"
        else:
            census = r["census1_by_weight"]
            min_w = next(w for w, c in enumerate(census) if c)
            if min_w <= bad_wmax[r["level"]]:
                assert in_bad, \
                    f"G2: p={r['p']} level {r['level']} dirty at w={min_w} " \
                    f"yet absent from the bad set"
        checked += 1
    # G3: events re-derive bad-set counts (split-safe rows)
    by_pl = {}
    for e in events:
        if e["provenance"] == 0:
            key = (e["level"], e["p"])
            by_pl.setdefault(key, [0] * 17)[e["weight"]] += \
                e["valuation"] * e["orbit_size"]
    g3 = 0
    for r in primes:
        if r["instrument"] == "badset" and not r["census_fallback"]:
            derived = [v // (r["level"] // 2)
                       for v in by_pl[(r["level"], r["p"])]]
            assert derived[:len(r["counts_by_weight"])] == r["counts_by_weight"], \
                f"G3: counts mismatch at p={r['p']}"
            g3 += 1
    # G4: the height law against the measurements — a swept prime above
    # the [-2,2] ceiling must be fully certified, and no bad-set prime
    # can exceed its cmax-1 ceiling (a violation would refute Parseval)
    ceiling = lambda s, cmax: (cmax * cmax * s // 2) ** (s // 4)
    g4 = 0
    for r in primes:
        if r["instrument"] == "certify" and r["p"] > ceiling(r["level"], 2):
            assert r["tier"] == "certified", \
                f"G4: p={r['p']} above the level-{r['level']} ceiling " \
                f"yet {r['tier']}"
            g4 += 1
        if r["instrument"].startswith("badset"):
            assert r["p"] <= ceiling(r["level"], r["cmax"]), \
                f"G4: bad-set prime {r['p']} exceeds its ceiling"
    print(f"gates: G1 die-out pin, G2 clean-iff-absent x{checked}, "
          f"G3 events-rederive-badset x{g3}, G4 height law x{g4} — ALL PASS")


def write_card(cfg):
    d = cfg["_dir"]
    counts = {}
    for t in ("primes", "accidents", "l2", "ranges"):
        p = d / f"{t}.jsonl"
        counts[t] = sum(1 for _ in open(p)) if p.exists() else 0
    card = {
        "name": "prime-taxonomy",
        "description": (
            "THE canonical prime dataset: tier verdicts (certify_clean "
            "vocabulary), bad-set inversion, accident events (12-field "
            "rows, witness vectors in hand), and L2 census transport, "
            "with per-range coverage declarations. Produced by the "
            "prime_taxonomy campaign; every row names its instrument "
            "and every range its cap. Supersedes the loose badset_s32 "
            "and absorbs tower-certificates as certify rows at the "
            "named primes."),
        "campaign": "empirics/campaigns/active/prime_taxonomy.py",
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "tables": counts,
        "verification": ("derive-stage gates: die-out pin (881 at 16), "
                         "clean-iff-absent (certify x badset), "
                         "events-rederive-badset; instrument gates: "
                         "vanish PR #50 test suite, norms_gpu --validate"),
        "updated": time.strftime("%Y-%m-%d"),
    }
    json.dump(card, open(d / "card.json", "w"), indent=1)
    print(f"card written: {counts}")


STAGES = {"sweep": stage_sweep, "tables": stage_tables, "gpu": stage_gpu,
          "ingest": stage_ingest, "derive": stage_derive}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config",
                    default=str(pathlib.Path(__file__).parent
                                / "prime_taxonomy.toml"))
    a = ap.parse_args()
    STAGES[a.stage](load_config(a.config))
