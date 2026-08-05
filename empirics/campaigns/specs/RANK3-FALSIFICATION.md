# Campaign spec: the rank-3 falsification probe

*Spec'd 2026-08-04 for the next pod session. The adversarial insurance
bought before the annihilator lemma is attempted: the one measurement
that could redraw the rigidity target.*

## Objective

Falsify (or adversarially support) tail rigidity as stated: **heavy ⟹
impulse rank ≤ 2**. Search the impulse-rank-3 syndrome stratum for
words whose list size materially exceeds their cell's rank-2 tier.

## Design

- **Strata (the mixed corners of rank 3)**: impulse rank counts Prony
  components of the dual sequence, so a spike is either a coefficient
  spike (a monomial) or a pole (a value-space delta). Four strata,
  each with its own pool and its own line in the card:
  1. three coefficient spikes — positions (j1, j2, j3), weights
     (l1, l2, l3), via `word_from_syndrome`; dilation fixes j1 = 0,
     Galois folds the position orbit;
  2. top word + one NON-antipodal delta pair (the classified family's
     nearest neighbor);
  3. top word + a single delta;
  4. one coefficient spike + one antipodal delta pair (the classified
     composition with its base degraded).
  Per-stratum reporting: best L and the gap vs the rank-2 tier — the
  run states exactly which corners were searched, to what saturation.
- **Cells**: (16, 7, 9) exhaustive on CPU; (32, 15, 17) via GPU pools
  (vanish #16 fitness engine + #17 constrained search + #15 batched
  decode verification; specs on those issues).
- **Pools**: random stratum draws + seeded perturbations of the known
  rank-2 extremizers (spiked family ± a third spike).
- **Saturation**: loop-until-dry over seeds (K consecutive rounds with
  no new candidate above threshold).

## Pre-registered predictions (sealed before the run)

1. No rank-3 word exceeds its cell's rank-2 tier (2423/2674-class at
   (32, 15, 17); 18 at (16, 7, 9)).
2. The measured gap between the best rank-3 word and the rank-2 tier
   is strictly positive — the gap-theorem form of rigidity.

Either failure is a FINDING: it redraws the rigidity statement before
lemma work begins.

## Outputs

Canonical dataset per the data doctrine: card + payload
(`rank3-falsification`), family-keyed (the spiked family's stratum
neighbors), feeding the ch2/results-chapter tier-gap figures. Exact
verification of every reported hit via batched decode before the card
is written. Pod checklist: `empirics/campaigns/specs/POD.md`.
