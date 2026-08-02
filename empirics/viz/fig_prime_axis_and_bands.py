"""Two figures proposed by the data inventory (2026-07-26).

fig_prime_axis.png (-> l2-census-s32): the prime-axis census
panorama: per-prime max-fiber EXCESS over the structural floor
(orbit units) vs p, s=16 and s=32 overlaid — showing accident
spikes, quantized floors (excess = 0 line), the s=16 die-out at
P_max = 4993, and the s=32 density horizon.

fig_resonance_bands.png (-> resonance-spectrum-c16a13): the
lambda(S)-vote spectrum of cell (c=16, a=13) in distribution:
(A) multiplicity histogram (log-log) with the discrete bands and
decode-confirmed tiers annotated; (B) the product coordinate
lam_a * lam_b mod p: mass concentrates on a handful of hyperbola
constants — the claimed geometry, drawn.
"""
import json
import math
import os
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data')
P = 2130706433


def census_rows(*paths):
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def excess_series(dirname, exact_name, shards, s):
    exact = json.load(open(os.path.join(D, dirname, exact_name)))
    floors = {int(j): v['M_inf'] for j, v in exact.items()}
    xs, ys = [], []
    for rec in census_rows(*[os.path.join(D, dirname, f)
                             for f in shards]):
        p = rec['p']
        exc = 0
        for j_str, (dcount, amax, top) in rec['h'].items():
            j = int(j_str)
            if j in floors:
                exc = max(exc, amax - floors[j])
        xs.append(p)
        ys.append(exc / s)
    return np.array(xs), np.array(ys)


def main():
    # ---------- prime axis ----------
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x16, y16 = excess_series(
        'l2-census-s16', 'l2census_s16_exact.json',
        ['l2census_s16_shard0.jsonl', 'l2census_s16_shard1.jsonl'],
        16)
    x32, y32 = excess_series(
        'l2-census-s32', 'l2census_s32_exact.json',
        ['l2census_s32_shard0.jsonl', 'l2census_s32_shard1.jsonl'],
        32)
    x32d, y32d = excess_series(
        'l2-census-s32-deep', '../l2-census-s32/l2census_s32_exact.json',
        ['l2census_s32_deep_shard0.jsonl',
         'l2census_s32_deep_shard1.jsonl',
         'l2census_s32_deepv2_shard0.jsonl',
         'l2census_s32_deepv2_shard1.jsonl'], 32)
    ax.scatter(x16, y16 + 0.5, s=7, color='tab:blue', alpha=0.6,
               label='s = 16 (worst coordinate excess, +0.5 offset)')
    ax.scatter(x32, y32 + 0.5, s=7, color='tab:red', alpha=0.6,
               label='s = 32')
    ax.scatter(x32d, y32d + 0.5, s=16, color='tab:red',
               marker='^', label='s = 32 deep probes')
    ax.axvline(4993, color='tab:blue', lw=1, ls='--')
    ax.annotate('s = 16 die-out\n$P_{max} = 4993$ (proven closure)',
                (4993, 2e2), fontsize=8, color='tab:blue',
                ha='left')
    ax.axvline(189812897, color='tab:red', lw=1, ls='--')
    ax.annotate('s = 32 density horizon\n(open beyond)',
                (189812897, 2e2), fontsize=8, color='tab:red',
                ha='right')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('prime $p$')
    ax.set_ylabel('max coordinate excess over floor '
                  '(orbit units, +0.5)')
    ax.set_title('The prime-axis census panorama: accidents, '
                 'quantized floors (bottom line = exactly zero '
                 'excess), die-out vs horizon', fontsize=10)
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    f1 = os.path.join(D, 'l2-census-s32', 'fig_prime_axis.png')
    fig.savefig(f1, dpi=110)
    print(f"wrote {f1} ({os.path.getsize(f1)/1024:.0f} KB)")

    # ---------- resonance bands ----------
    rows = json.load(open(os.path.join(
        D, 'resonance-spectrum-c16a13',
        'spectrum_heavy_c16_a13.json')))
    la = np.array([r[0] for r in rows], dtype=np.uint64)
    lb = np.array([r[1] for r in rows], dtype=np.uint64)
    mult = np.array([r[2] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.hist(mult, bins=np.geomspace(100, mult.max() * 1.1, 120),
            log=True, color='tab:blue', alpha=0.85)
    ax.set_xscale('log')
    for v, lab in ((136, 'C(17,15) = 136 band\n(agreement-19 '
                    'singles)'),
                   (1280, '1240–1320 band'),
                   (4596, '4560–4632 band\n(the resonant tiers)')):
        ax.axvline(v, color='k', lw=0.7, ls=':')
        ax.annotate(lab, (v, 3e3), fontsize=7, ha='center')
    ax.set_xlabel('vote multiplicity')
    ax.set_ylabel('# weight points')
    ax.set_title('A. the vote spectrum in distribution\n'
                 'discrete bands, not a continuum', fontsize=9)

    ax = axes[1]
    prod = (la * lb) % np.uint64(P)
    w = Counter()
    for pr, m in zip(prod, mult):
        w[int(pr)] += int(m)
    top = sorted(w.items(), key=lambda kv: -kv[1])[:40]
    tot = sum(w.values())
    ys = [v / tot for _, v in top]
    ax.bar(range(len(top)), ys, color='tab:purple')
    ax.set_yscale('log')
    ax.set_xlabel(r'rank of product value $\lambda_a\lambda_b$ '
                  '(top 40 of '
                  f'{len(w):,})')
    ax.set_ylabel('fraction of total vote mass')
    ax.set_title('B. the hyperbola concentration\n'
                 r'vote mass vs the product coordinate: a few '
                 r'$\lambda_a\lambda_b$ values dominate',
                 fontsize=9)
    fig.suptitle('The resonance spectrum of cell (c=16, a=13) '
                 '(262,376 heavy weight points)', fontsize=11)
    fig.tight_layout()
    f2 = os.path.join(D, 'resonance-spectrum-c16a13',
                      'fig_resonance_bands.png')
    fig.savefig(f2, dpi=110)
    print(f"wrote {f2} ({os.path.getsize(f2)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
