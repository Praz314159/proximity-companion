"""Stage 42 — the tier law at (16,7,9) (thm:tier-law-s16 /
lem:iso-cells, notes sec:iso-lemma).

Dataset-gated verifier (chapter-7 style) over the exhaustively
measured per-cell spectra (resonance-spectrum-sweep/s16_analog.json:
all 16 cells, every vote candidate decoded):

  1. The 16 cells partition into the five ord-classes
     {1: [0], 2: [8], 4: [4,12], 8: [2,6,10,14],
      16: [1,3,5,7,9,11,13,15]}.
  2. Within every class the full tier histograms are IDENTICAL
     (the measured face of the isomorphism lemma).
  3. The per-class maxima are 18, 13, 13, 13, 12 for
     ord = 1, 2, 4, 8, 16, and the ord-1 histogram equals the one
     derived and closed by stage 41.
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = json.load(open(os.path.join(
        HERE, "..", "data", "resonance-spectrum-sweep",
        "s16_analog.json")))
    byord = defaultdict(dict)
    for k, cell in d.items():
        byord[cell["ord"]][k] = tuple(sorted(
            (int(t), n) for t, n in cell["tier_hist"].items()))
    expect_classes = {1: ["0"], 2: ["8"], 4: ["4", "12"],
                      8: ["2", "6", "10", "14"],
                      16: ["1", "3", "5", "7", "9", "11", "13",
                           "15"]}
    ok1 = {o: sorted(cells) for o, cells in
           ((o, list(v)) for o, v in byord.items())} == \
          {o: sorted(v) for o, v in expect_classes.items()}
    ok2 = all(len(set(v.values())) == 1 for v in byord.values())
    maxima = {o: max(t for t, n in next(iter(v.values())))
              for o, v in byord.items()}
    ok3 = maxima == {1: 18, 2: 13, 4: 13, 8: 13, 16: 12}
    derived_ord1 = {18: 1, 12: 1, 11: 4, 10: 28, 8: 22, 7: 8,
                    6: 60, 5: 14, 4: 230, 3: 48, 2: 492, 1: 25}
    ok4 = dict(next(iter(byord[1].values()))) == derived_ord1

    checks = [("five ord-classes as expected", ok1),
              ("tier histograms IDENTICAL within every class", ok2),
              ("per-class maxima 18/13/13/13/12", ok3),
              ("ord-1 histogram == stage-41 derived/closed one",
               ok4)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
