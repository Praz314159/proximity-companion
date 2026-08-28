"""The s = 64 attack battery: exact beyond-Johnson lists by the
core-residual decoder, written to the data store.

Runs the word battery of ATTACK-2026-08-21.md sec 3 at the decodable
cells (64, 31, 43) and (64, 31, 42), one word per invocation (a full
sweep is ~11 wall-hours), and merges the result into
data/attack-s64/results.json with the card updated. The controls
live in gates/frontier/gate_attack_controls.py, which must be green
before any number from here is quoted.

Note (2026-08-26): the rational Cheng-Wan words' natural radius
(t = 33-34) has undecodable residuals; they are measured here at the
same cells as everything else. Their wall-radius behavior needs the
equidistribution histogram (transplant note, candidate 3), a
different instrument.

Usage: python3 attack/run_battery.py --word top --t 43 [--p 65537]
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import words as W

import vanish

STORE = pathlib.Path(__file__).resolve().parent.parent / "data" / "attack-s64"


def build(name, p, s, pairs):
    builders = {
        "top": lambda: W.top(p, s, pairs),
        "flip": lambda: W.flip(p, s, pairs),
        "spike4": lambda: W.spike_record(p, s, pairs),
        "bucket2": lambda: W.bucket(p, s, pairs, 2),
        "bucket4": lambda: W.bucket(p, s, pairs, 4),
        "bucket8": lambda: W.bucket(p, s, pairs, 8),
        "rational": lambda: W.rational(p, s, pairs),
    }
    if name.startswith("random"):
        return W.random_word(p, s, int(name.split("_")[1]))
    return builders[name]()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--word", required=True,
                    help="top|flip|spike4|bucket2|bucket4|bucket8|rational|random_<seed>")
    ap.add_argument("--t", type=int, default=43,
                    help="agreement threshold; the decoder refuses undecodable "
                         "cells (at s = 64 the beyond-Johnson ones are 42, 43)")
    ap.add_argument("--p", type=int, default=65537)
    ap.add_argument("--s", type=int, default=64)
    ap.add_argument("--shards", type=int, default=256,
                    help="split the core range into this many resumable chunks")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop cleanly after this many minutes (0 = run all "
                         "remaining shards); rerun to resume")
    args = ap.parse_args()
    p, s, t = args.p, args.s, args.t
    k = s // 2 - 1
    pairs = W.paired_domain(p, s)
    name, w = build(args.word, p, s, pairs)
    total = vanish.paired_core_count(p, pairs, k, t)
    key = f"{name}@{s},{k},{t}@{p}"

    # shard state: which chunks are done, and the members found so far
    STORE.mkdir(parents=True, exist_ok=True)
    state_file = STORE / f"shards_{key.replace(',', '_').replace('@', '__')}.json"
    state = (json.loads(state_file.read_text()) if state_file.exists()
             else {"shards": args.shards, "done": [], "members": []})
    if state["shards"] != args.shards:
        raise SystemExit(f"{state_file} was built with --shards {state['shards']}; "
                         "finish or delete it before changing the split")
    members = {tuple(m) for m in state["members"]}
    bounds = [total * i // args.shards for i in range(args.shards + 1)]
    t0 = time.time()
    for i in range(args.shards):
        if i in state["done"]:
            continue
        found = vanish.list_decode_paired_range(p, pairs, k, w, t, bounds[i], bounds[i + 1])
        members.update(tuple(int(v) for v in row) for row in found)
        state["done"].append(i)
        state["members"] = sorted(members)
        state_file.write_text(json.dumps(state) + "\n")
        el = time.time() - t0
        print(f"shard {i + 1}/{args.shards} done ({len(state['done'])} total, "
              f"{len(members)} members, {el:.0f}s)", flush=True)
        if args.max_minutes and el > args.max_minutes * 60:
            print(f"pausing after {len(state['done'])}/{args.shards} shards; rerun to resume")
            return
    wall = time.time() - t0
    row = {
        "word": name,
        "cell": [s, k, t],
        "p": p,
        "list_size": len(members),
        "wall_seconds": round(wall, 1),
        "instrument": "vanish.list_decode_paired_range (core-residual + GS, "
                      f"{args.shards} shards)",
        "date": time.strftime("%Y-%m-%d"),
    }
    rf = STORE / "results.json"
    rows = json.loads(rf.read_text()) if rf.exists() else []
    rows = [r for r in rows if not (r["word"] == name and r["cell"] == row["cell"] and r["p"] == p)]
    rows.append(row)
    rf.write_text(json.dumps(rows, indent=1) + "\n")
    state_file.unlink()  # the sweep is complete; the row is the record
    card = {
        "name": "attack-s64",
        "description": "Exact beyond-Johnson list sizes at (64,31,43) and "
        "(64,31,42) (Johnson agreement 43.82) for the battery words of "
        "ATTACK-2026-08-21.md, by the core-residual + Guruswami-Sudan "
        "decoder. Controls: gates/frontier/gate_attack_controls.py "
        "(equality with the exact engine at (32,15,21) and planted "
        "words) must be green before quoting.",
        "created": "2026-08-26",
        "instrument": "attack/run_battery.py -> vanish.list_decode_paired",
        "schema": "results.json: [{word, cell [s,k,t], p, list_size, wall_seconds, instrument, date}]",
        "verification": "gate_attack_controls.py; every list re-verified pointwise inside the decoder",
        "files": "results.json",
    }
    (STORE / "card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(f"{name} at ({s},{k},{t}) p={p}: |list| = {row['list_size']} "
          f"({wall:.0f}s) -> {rf}")


if __name__ == "__main__":
    main()
