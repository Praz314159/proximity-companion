"""Figures: the distribution laws of the combinatorially large
spaces (stages 49/54/63 data, all regenerated from scratch).

fig_census_distributions.png
  A. Fiber-size distributions (log-log) of three cyclotomic value
     censuses: the shell A-map at level 32 (4.5M subsets -> 275k
     values), one product class of the rung ensemble at level 32
     (9.4M -> 551k), and the level-16 rung ensemble. Marked: null
     mean, the sign-flip target's fiber, the census maximum. The
     shape of the law that governs the space.
  B. The character spectrum |S(chi)| at p = 100,129 (log-y
     histogram): the bulk at sqrt scale, the rare resonant
     outliers carrying ~0.42 Z.

fig_growth_laws.png
  C. The special shell dismantled: Delta layers by stratum F,
     colored derived (F = 7, 8) vs open (F <= 6).
  D. The rung growth laws (log2 vs level): ensemble, P (census
     bin), N (unit equation), max fiber, null mean — the sqrt law
     as the max-fiber growth line.
"""
import itertools
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish  # noqa: E402

OUT = os.path.join(HERE, '..', 'data', 'value-spectrum-s32')
P = 2130706433


def fiber_counts(vals):
    vals = np.sort(vals)
    edge = np.nonzero(np.diff(vals))[0]
    starts = np.concatenate(([0], edge + 1))
    return np.diff(np.concatenate((starts, [len(vals)]))), \
        vals[starts]


def census_shell(dom):
    """A-map on the shell: 16-subsets, sum = 0 mod 32 (rust MITM
    kernel; returns (counts, uniq) like fiber_counts)."""
    values, counts = vanish.valuemap_distribution(
        P, 32, list(range(1, 16)), list(range(17, 32)), 16, 0, 1)
    return np.asarray(counts), np.asarray(values)


def census_rung_class(dom, cls):
    """Rung ensemble, one product class: 16-subsets of
    mu_32 minus {1} (rust MITM kernel)."""
    values, counts = vanish.valuemap_distribution(
        P, 32, list(range(1, 16)), list(range(16, 32)), 16, cls, 1)
    return np.asarray(counts), np.asarray(values)


def census_level16():
    dom16 = vanish.subgroup(P, 16)
    vals = []
    for D in itertools.combinations(range(1, 16), 8):
        v = 1
        for e in D:
            v = v * ((1 - dom16[e]) % P) % P
        vals.append(v)
    return fiber_counts(np.array(vals, dtype=np.uint64))


def size_hist(counts):
    c = np.bincount(counts.astype(int))
    ks = np.nonzero(c)[0]
    return ks, c[ks]


def main():
    dom = vanish.subgroup(P, 32)

    # ---------- figure 1 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ytxt = {'tab:blue': 12, 'tab:red': 40}
    for (counts, uniq), label, color, tgt in (
            (census_shell(dom),
             'shell A-map, level 32 (4.5M subsets; max = the '
             'localization fiber 1,250)', 'tab:blue', 4),
            (census_rung_class(dom, 1),
             'rung ensemble class 1, level 32 (9.4M; target 892 '
             'vs max 952)', 'tab:red', (8 * (1 + dom[1])) % P),
            (census_level16(),
             'rung ensemble, level 16 (6,435)', 'tab:green', None)):
        ks, ns = size_hist(counts)
        ax.plot(ks, ns, '.', ms=3.5, color=color, label=label)
        mean = counts.sum() / len(counts)
        ax.axvline(mean, color=color, lw=0.6, ls=':')
        if tgt is not None:
            i = np.searchsorted(uniq, tgt)
            if i < len(uniq) and uniq[i] == tgt:
                f = counts[i]
                ax.annotate('target', (f, 1.1), color=color,
                            fontsize=8, ha='center',
                            xytext=(f, ytxt[color]),
                            arrowprops=dict(arrowstyle='->',
                                            color=color, lw=0.9))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('fiber size $k$ (dotted: null mean)')
    ax.set_ylabel('# values with fiber size $k$')
    ax.set_title('A. the census in distribution\n'
                 'fiber sizes of cyclotomic value maps; the '
                 'sign-flip target sits at the tail tip',
                 fontsize=9)
    ax.legend(fontsize=7, loc='upper right')

    ax = axes[1]
    from value_spectrum_helper import full_mags
    mags = full_mags(100129)
    Z = 4544445
    ax.hist(mags / Z, bins=200, log=True, color='tab:purple',
            alpha=0.8)
    ax.axvline(math.sqrt(Z) / Z, color='k', lw=0.8, ls='--')
    ax.annotate(r'$\sqrt{\mathcal{Z}}$ (sqrt-cancellation scale)',
                (math.sqrt(Z) / Z, 3e3), fontsize=8, rotation=90,
                va='bottom')
    ax.annotate('2 resonant characters\n(0.42 Z)', (0.38, 3),
                fontsize=8)
    ax.set_xlabel(r'$|S(\chi)| / \mathcal{Z}$')
    ax.set_ylabel(r'# characters')
    ax.set_title('B. the spectrum in distribution\n'
                 r'$p = 100{,}129$: bulk at $\sqrt{\mathcal{Z}}$, '
                 'resonance rare', fontsize=9)
    fig.suptitle('Distribution laws of the value censuses '
                 '(stages 49/54/63)', fontsize=11)
    fig.tight_layout()
    f1 = os.path.join(OUT, 'fig_census_distributions.png')
    fig.savefig(f1, dpi=110)
    print(f"wrote {f1} ({os.path.getsize(f1)/1024:.0f} KB)")

    # ---------- figure 2 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    F = np.arange(1, 9)
    delta = [320, 736, 4160, 5760, 6720, 2800, 3252, 4]
    colors = ['0.7'] * 6 + ['tab:green', 'tab:green']
    ax.bar(F, delta, color=colors)
    for x, d in zip(F, delta):
        ax.text(x, d * 1.05 + 20, str(d), ha='center', fontsize=7)
    ax.set_yscale('log')
    ax.set_xlabel('fold stratum $F$')
    ax.set_ylabel(r'$\Delta_F$ (special-shell layer)')
    ax.set_title('C. the special shell dismantled\n'
                 r'$\Delta = 23{,}752$; green layers now DERIVED '
                 '(stages 60/61)', fontsize=9)

    ax = axes[1]
    lev = np.array([8, 16, 32])
    ens = np.array([math.comb(7, 4), math.comb(15, 8),
                    math.comb(31, 16)], dtype=float)
    Pcnt = np.array([5, 405, 9392085], dtype=float)
    Ncnt = np.array([8, 94, 26084], dtype=float)
    mx = np.array([2, 11, 952], dtype=float)      # class maxima
    null = np.array([1.05, 1.69, 17.06])
    for arr, lab, mk in ((ens, 'ensemble', 'o'),
                         (Pcnt, 'P (census bin)', 's'),
                         (Ncnt, 'N (unit equation)', 'D'),
                         (mx, 'max fiber (census max)', '^'),
                         (null, 'null mean fiber', 'v')):
        ax.plot(np.log2(lev), np.log2(arr), mk + '-', ms=5,
                label=lab)
    # sqrt guide through N
    ax.plot(np.log2(lev), 0.52 * np.log2(ens), 'k:', lw=1,
            label=r'ensemble$^{0.52}$ (the sqrt law)')
    ax.set_xticks(np.log2(lev), [f'level {v}' for v in lev])
    ax.set_ylabel(r'$\log_2$(count)')
    ax.set_title('D. the growth laws across the rungs\n'
                 'N tracks the census maximum at sqrt-of-ensemble '
                 'scale', fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle('The special shell and the square-root law '
                 '(stages 45/60-63)', fontsize=11)
    fig.tight_layout()
    f2 = os.path.join(OUT, 'fig_growth_laws.png')
    fig.savefig(f2, dpi=110)
    print(f"wrote {f2} ({os.path.getsize(f2)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
