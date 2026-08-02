"""The remaining inventory figures P4-P8 (2026-07-26).
fig_accident_decay.png   (s32-accident-probe)      P4
fig_norm_dieout.png      (accident-identity-cards) P5
fig_cell_geography.png   (family-map)              P6
fig_certificate_slack.png (certificate-shootout)   P7
fig_lambda_impulse.png   (family-resonance-sweeps) P8
"""
import itertools
import json
import math
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data')
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish  # noqa: E402


def save(fig, dataset, name):
    out = os.path.join(D, dataset, name)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out} ({os.path.getsize(out)/1024:.0f} KB)")


# ---------------- P4: accident-excess decay ----------------
def p4():
    d = json.load(open(os.path.join(D, 's32-accident-probe',
                                    'probe.json')))
    pts = [(int(p), L - 2674) for p, L in d['decodes'].items()
           if L > 2674]
    pts.sort()
    ps = np.array([p for p, _ in pts], dtype=float)
    es = np.array([e for _, e in pts], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(ps, es, s=45, color='tab:red', zorder=3,
               label='s = 32 sign-flip: $E(p) = L(p) - 2674$')
    grid = np.geomspace(200, 1e5, 50)
    ax.plot(grid, math.comb(32, 17) / grid**2, 'k--', lw=1,
            label=r'$\binom{32}{17}/p^{2}$ (random firing)')
    ax.plot(grid, 7e6 / grid, 'k:', lw=1,
            label=r'$\sim 7{\times}10^{6}/p$ (near-list promotion)')
    # s16 accident magnitudes
    v16 = json.load(open(os.path.join(
        D, 'l2-census-s16', 'l2census_s16_valcollisions.json')))
    p16 = [r['p'] for r in v16]
    m16 = [max(v for k, v in r.items() if k != 'p') for r in v16]
    ax.scatter(p16, m16, s=18, color='tab:blue', alpha=0.7,
               label='s = 16 accident magnitude (25 primes, '
                     'dies at 4993)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('prime $p$')
    ax.set_ylabel('excess')
    ax.set_title('The accident-excess decay law: a dense '
                 'two-component $E(p)$ profile,\nnot a sparse bad '
                 'set (s=32) — vs the s=16 die-out', fontsize=10)
    ax.legend(fontsize=8)
    save(fig, 's32-accident-probe', 'fig_accident_decay.png')


# ---------------- P5: realized norms / die-out ----------------
def p5():
    HALF = 8

    def negamul(u, v):
        out = [0] * HALF
        for i, ui in enumerate(u):
            if ui:
                for j, vj in enumerate(v):
                    if vj:
                        k = i + j
                        if k < HALF:
                            out[k] += ui * vj
                        else:
                            out[k - HALF] -= ui * vj
        return out

    Z = [complex(math.cos(2*math.pi*k/16), math.sin(2*math.pi*k/16))
         for k in range(16)]
    vals = set()
    for sub in itertools.combinations(range(16), 8):
        e = [[0]*HALF for _ in range(9)]
        e[0] = [1] + [0]*(HALF-1)
        for i in sub:
            z = [0]*HALF
            if i < HALF:
                z[i] = 1
            else:
                z[i - HALF] = -1
            for c in range(8, 0, -1):
                if any(e[c-1]):
                    e[c] = [a + b for a, b in
                            zip(e[c], negamul(e[c-1], z))]
        for c in range(1, 9):
            if any(e[c]):
                vals.add(tuple(e[c]))
    norms = []
    for v in vals:
        prod = 1.0
        for m in (1, 3, 5, 7, 9, 11, 13, 15):
            x = sum(v[i] * Z[(m*i) % 16] for i in range(HALF))
            prod *= abs(x)**2
        n = int(round(math.sqrt(prod)))
        if n > 1:
            norms.append(n)
    pmax, cof = [], []
    for n in norms:
        fs = vanish.factor(n)
        good = [f for f in fs if f > 16 and (f-1) % 16 == 0]
        if good:
            pm = max(good)
            pmax.append(pm)
            cof.append(n // pm)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    ax.hist(pmax, bins=np.geomspace(17, 6000, 40), log=True,
            color='tab:blue', alpha=0.85)
    ax.axvline(4993, color='k', ls='--', lw=1)
    ax.annotate('$P_{max}(16,8) = 4993$\n(the die-out, proven)',
                (4993, 10), fontsize=8, ha='right')
    ax.set_xscale('log')
    ax.set_xlabel('largest good-prime factor of realized norm')
    ax.set_ylabel('# values')
    ax.set_title('A. the die-out predictor\n'
                 f'({len(norms):,} nonunit realized norms at '
                 '(16,8))', fontsize=9)
    ax = axes[1]
    ax.hist(np.log2(np.array(cof, dtype=float)), bins=40, log=True,
            color='tab:orange', alpha=0.85)
    ax.set_xlabel(r'$\log_2$(cofactor $N(v)/p_{max}$)')
    ax.set_ylabel('# values')
    ax.set_title('B. near-prime norms: the cofactor is small\n'
                 '(ramification dust)', fontsize=9)
    fig.suptitle('Realized-norm distribution at (16,8): why '
                 'accidents die', fontsize=11)
    save(fig, 'accident-identity-cards', 'fig_norm_dieout.png')


# ---------------- P6: cell geography ----------------
def p6():
    d = json.load(open(os.path.join(D, 'family-map',
                                    'familymap_cells.json')))
    res = d['results']
    grid = np.zeros((32, 16))
    import re
    for k, L in res.items():
        m = re.match(r'^c(\d+)\|a(\d+)\|', k)
        if not m or not isinstance(L, (int, float)):
            continue
        c, a = int(m.group(1)), int(m.group(2))
        if a < 16 and c < 32:
            grid[c, a] = max(grid[c, a], L)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    im = ax.imshow(np.log10(grid + 1), aspect='auto',
                   cmap='viridis')
    plt.colorbar(im, ax=ax, label=r'$\log_{10}$(best '
                 'transplanted L + 1)')
    for c in range(32):
        o = 32 // math.gcd(c, 32) if c else 1
        ax.plot([-0.5], [c], marker='s', ms=4,
                color={1: 'red', 2: 'orange', 4: 'green',
                       8: 'blue', 16: 'purple', 32: 'gray'}[o],
                clip_on=False)
    ax.set_xlabel('pair index $a$')
    ax.set_ylabel(r'class $c$ (row markers: ord($\gamma$) '
                  'red=1 … gray=32)')
    ax.set_title('Cell-lattice geography of transplanted L '
                 '(family-map, 512 cells):\nthe tier law as '
                 'geography', fontsize=10)
    save(fig, 'family-map', 'fig_cell_geography.png')


# ---------------- P7: certificate slack ----------------
def p7():
    d = json.load(open(os.path.join(D, 'certificate-shootout',
                                    'results.json')))
    words = {w: s for w, s in d['machine1'].items()
             if isinstance(s, dict)}
    fig, axes = plt.subplots(1, len(words), figsize=(11, 4.2),
                             sharey=True)
    for ax, (wname, strata) in zip(np.atleast_1d(axes),
                                   words.items()):
        Fs, bounds, truths = [], [], []
        for F, r in sorted(strata.items(),
                           key=lambda kv: int(kv[0])):
            if r['bound'] or r['truth']:
                Fs.append(int(F))
                bounds.append(max(r['bound'], 0.5))
                truths.append(max(r['truth'], 0.5))
        x = np.array(Fs, dtype=float)
        ax.bar(x - 0.2, bounds, 0.38, alpha=0.75,
               color='tab:blue', label='strata-quotient bound')
        ax.bar(x + 0.2, truths, 0.38, alpha=0.75,
               color='tab:red', label='truth')
        for xi, b, tr in zip(x, bounds, truths):
            if tr > 0.5 and b > tr:
                ax.text(xi, b * 1.3, f'{b/tr:.0f}×', ha='center',
                        fontsize=7)
        ax.set_yscale('log')
        ax.set_xlabel('stratum $F$')
        ax.set_title(wname, fontsize=8)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('count (log)')
    fig.suptitle('Certificate slack across strata (s = 32 '
                 'shootout): bound vs truth, slack 20–245×\n'
                 '(the s = 16 analogue is near-tight at '
                 '1.0–1.2×)', fontsize=10)
    save(fig, 'certificate-shootout', 'fig_certificate_slack.png')


# ---------------- P8: lambda impulse ----------------
def p8():
    d = json.load(open(os.path.join(
        D, 'family-resonance-sweeps', 'lambda_sweep_results.json')))
    res = d['results']
    p = d['p']
    cs, Ls = [], []
    for k, L in res.items():
        lam = int(k.split(':')[1])
        if lam > p // 2:
            c = lam - p              # negative scalings
        elif lam == (p + 1) // 2:
            c = 0.5                  # half weight
        else:
            c = lam
        cs.append(c)
        Ls.append(L)
    cs = np.array(cs, dtype=float)
    Ls = np.array(Ls, dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.stem(cs, Ls + 0.5, basefmt=' ')
    ax.set_yscale('log')
    ax.set_xlim(-2.5, 16.5)
    for c, L, lab in ((1, 2423, r'$c = 1$: the record (2423)'),
                      
                      (2, 42, r'$c = 2$: first dyadic lobe'),
                      (0.5, 1, r'$c = 1/2$: L = 1')):
        ax.annotate(lab, (c, L + 1), fontsize=8, ha='left',
                    xytext=(c + 0.8, L * 1.5))
    ax.set_xlabel(r'weight scaling $c$  (word $= T + '
                  r'c\,\lambda^{*}\cdot$ spikes)')
    ax.set_ylabel('L + 0.5 (log)')
    ax.set_title('The scaling impulse response of the 2423 record '
                 'word:\na delta at $c = \\pm 1$, one dyadic '
                 'side-lobe at $c = 2$, silence elsewhere',
                 fontsize=10)
    save(fig, 'family-resonance-sweeps', 'fig_lambda_impulse.png')


if __name__ == "__main__":
    p4(); p5(); p6(); p7(); p8()
