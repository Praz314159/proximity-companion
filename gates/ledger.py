"""The analytic ledger: notes labels with no gate, each with its reason.

The generator merges these rows into GATES.md so that every labeled
statement of the streamlined notes v2 appears exactly once, with an
honest status. Vocabulary:

  DEFINITION          -- names an object; nothing to assert
  PROVEN (analytic)   -- proven in the notes; no finite computational
                         content to gate
  PROVEN, GATE-DEFERRED -- proven; a gate exists in principle but is
                         deliberately not built (reason given)

Rows: (label, kind, status, reason/pointer).
"""

LEDGER = {
    "ch0_dictionary": [
        ("dict:good", "definition", "DEFINITION", "good primes"),
        ("dict:domain", "definition", "DEFINITION", "the smooth domain"),
        ("dict:code", "definition", "DEFINITION", "the code"),
        ("dict:agreement", "definition", "DEFINITION", "words and agreement"),
        ("dict:cell", "definition", "DEFINITION", "cells, the rung, the excess"),
        ("dict:spectral", "definition", "DEFINITION", "spectral coordinates"),
        ("dict:syndrome", "definition", "DEFINITION", "syndrome; the VS space"),
        ("dict:pairing", "definition", "DEFINITION", "the pairing; dual code"),
        ("dict:dd", "definition", "DEFINITION", "the cut functional"),
        ("dict:cloud", "definition", "DEFINITION", "moment vector; the cloud"),
        ("dict:bucket", "definition", "DEFINITION", "buckets; vanishing family"),
        ("dict:clique", "definition", "DEFINITION", "cliques of the cut"),
    ],
    "ch1_cloud": [
        ("cloud:valuemap", "definition", "DEFINITION", "ensembles; value maps"),
        ("cloud:profile", "definition", "DEFINITION", "bucket profile; largest bucket"),
        ("cloud:amap", "definition", "DEFINITION", "the alternating map"),
        ("cloud:shell", "definition", "DEFINITION", "the shell"),
        ("cloud:units", "definition", "DEFINITION", "fold units"),
    ],
    "ch4_descent": [
        ("desc:fold", "definition", "DEFINITION",
         "the fold of a word; channel words"),
        ("desc:profile", "definition", "DEFINITION",
         "the list profile"),
        ("desc:envelope", "definition", "DEFINITION",
         "profile envelope; the descent hypothesis (statement form)"),
        ("desc:fiber", "definition", "DEFINITION",
         "fiber set; pair count"),
        ("desc:joint", "definition", "DEFINITION",
         "witness sets; the joint list"),
        ("desc:surplus", "definition", "DEFINITION",
         "surplus"),
        ("desc:core", "definition", "DEFINITION",
         "cores"),
        ("desc:interface", "hypothesis", "HYPOTHESIS",
         "the derived interface: structural half discharged into the "
         "ch. 5 chain up to the bounded base; per-prime half = prime:l2"),
        ("desc:conditional", "corollary", "PROVEN CONDITIONAL",
         "conditional on desc:interface; the compilation arithmetic is "
         "exercised by gate_desc_master's totals"),
    ],
    "ch5_engine": [
        ("eng:skeleton", "definition", "DEFINITION",
         "the enriched tuple (P, H, [-1 in E])"),
        ("eng:solvable", "definition", "DEFINITION",
         "solvability and mass, notational"),
        ("eng:target", "definition", "DEFINITION",
         "target datum and standard equation"),
        ("eng:atoms", "definition", "DEFINITION",
         "atoms and unitized atoms"),
        ("eng:lattice", "definition", "DEFINITION",
         "well-definedness of addresses rests on cloud:rank -- the ch. 1 "
         "certification row (vanish rank_certificate)"),
        ("eng:torsiondetect", "lemma", "PROVEN (analytic)",
         "Kronecker's theorem; no finite content beyond what "
         "gate_eng_solvability exercises"),
        ("eng:coords", "lemma", "PROVEN (analytic)",
         "repackaging of eng:budget + eng:lattice + eng:torsiondetect"),
        ("eng:family", "definition", "DEFINITION",
         "the unit-equation family; instantiation gates land with the "
         "sec 5.5 fill"),
        ("eng:shelllaw", "definition", "DEFINITION",
         "off-mainline (red tail of sec 5.4)"),
        ("eng:enslave", "theorem", "PROVEN, GATE-DEFERRED",
         "off-mainline (sharpness/census layer); the historical "
         "verification instrument (349,571 same-address differences at "
         "L=32) is not in the current tree; gate returns if the layer "
         "is promoted"),
    ],
}
