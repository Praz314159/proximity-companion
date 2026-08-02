"""Figures: the s-uniform address law (the alpha-table closed form).

Data source: the CERTIFIED tables (vanish.foldunit_alpha_certificate,
levels 16/32/64/128) — every plotted number is a proven exact
rational, not a float solve.

fig_alpha_seed.png
  The seed is self-similar: alpha_3 across the tower. Signed dyadic
  profile on log2-log2 axes: the + branch (c = 2^a) and - branch
  (c = 3*2^a) each fall on a slope -1 line; the four levels coincide
  where they overlap and each level extends the profile by one
  point; the terminal +branch point sits doubled above the line (the
  tower's base). The picture of tower rigidity — why an s-uniform
  law exists.

fig_alpha_orbit.png
  The orbit walk: address height along the <3>-orbit. The cocycle
  partial sums alpha_{3^i} = (I + rho + ... + rho^{i-1}) alpha_3 as
  a closed walk (returns to 0 at the full orbit), plotted as L1
  height vs normalized orbit position, four levels overlaid. The
  walk stays low — the height profile of the cyclotomic units that
  feeds the M2 box concentration.
"""
import math
import os
from fractions import Fraction

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import vanish

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)

LEVELS = (16, 32, 64, 128)
STYLE = {16: dict(marker='o', ms=11, color='#1a6faf'),
         32: dict(marker='s', ms=9, color='#2a9d5c'),
         64: dict(marker='D', ms=7, color='#d97706'),
         128: dict(marker='v', ms=5, color='#b23a48')}


def tables():
    out = {}
    for s in LEVELS:
        d, a, t, resid, gap = vanish.foldunit_alpha_certificate(s)
        out[s] = [[Fraction(x, d) for x in row] for row in a]
    return out


def fig_seed(alpha):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for s in LEVELS:
        a3 = alpha[s][2]
        for c, v in enumerate(a3, start=1):
            if v == 0:
                continue
            x = math.log2(c)
            y = math.log2(abs(v))
            filled = v > 0
            st = STYLE[s]
            ax.plot(x, y, st['marker'], ms=st['ms'],
                    mfc=st['color'] if filled else 'white',
                    mec=st['color'], mew=1.4, zorder=2 + s / 16)
    # the two slope -1 branch lines, drawn over their domain
    xs = [0, math.log2(16)]
    ax.plot(xs, [-1 - x for x in xs], '-', color='#888888', lw=0.9,
            zorder=1)
    x3 = [math.log2(3), math.log2(24)]
    ax.plot(x3, [-1 - (x - math.log2(3)) for x in x3], '-',
            color='#888888', lw=0.9, zorder=1)
    ax.annotate(r'$+$ branch: $c = 2^{a}$, value $2^{-a-1}$',
                (0.62, -2.08), fontsize=9, rotation=-33, color='#555555')
    ax.annotate(r'$-$ branch: $c = 3\cdot 2^{a}$, value $-2^{-a-1}$',
                (2.62, -2.22), fontsize=9, rotation=-33, color='#555555')
    # terminal upticks: last +branch coordinate of each level
    for s in LEVELS:
        n = int(math.log2(s))
        c_term = s // 8
        v = 2.0 ** (-(n - 3))
        ax.annotate('', xy=(math.log2(c_term), math.log2(v)),
                    xytext=(math.log2(c_term), math.log2(v) - 0.85),
                    arrowprops=dict(arrowstyle='->', color='#b23a48',
                                    lw=0.8))
    ax.annotate('terminal coordinate $c = L/8$\n'
                'doubles: the recursion\n'
                'bottoms at $L = 8$',
                (math.log2(16) + 0.12, -4.55),
                fontsize=8, ha='left', color='#b23a48')
    # level key, direct
    for s, y in zip(LEVELS, (-3.35, -3.7, -4.05, -4.4)):
        st = STYLE[s]
        ax.plot(0.25, y, st['marker'], ms=st['ms'], mfc=st['color'],
                mec=st['color'])
        ax.annotate(f'$L = {s}$', (0.45, y - 0.07), fontsize=9)
    ax.annotate('filled $= +$, open $= -$;\nsmaller markers sit inside'
                '\nlarger where levels agree', (0.12, -5.15),
                fontsize=8, color='#555555')
    ax.set_ylim(-5.55, -0.45)
    ax.set_xlabel(r'coordinate $c$ (log$_2$ scale)')
    ax.set_ylabel(r'$\log_2 |\alpha_3[c]|$')
    ax.set_xticks([0, 1, math.log2(3), 2, math.log2(6), 3,
                   math.log2(12), 4, math.log2(24)])
    ax.set_xticklabels(['1', '2', '3', '4', '6', '8', '12', '16', '24'])
    ax.set_title('The seed is self-similar: '
                 r'$\alpha_3$ across the tower '
                 '(all values exact; levels coincide where they '
                 'overlap)', fontsize=10)
    fig.tight_layout()
    f = os.path.join(OUT, 'fig_alpha_seed.png')
    fig.savefig(f, dpi=130)
    fig.savefig(f.replace('.png', '.pdf'))
    print(f"wrote {f}")


def fig_orbit(alpha):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for s in LEVELS:
        ordm = s // 4          # ord of 3 mod 2^n
        heights = []
        j = 1
        for i in range(ordm + 1):
            a = alpha[s][(j - 1) % s]
            heights.append(float(sum(abs(x) for x in a)))
            j = (3 * j) % s
        xs = [i / ordm for i in range(ordm + 1)]
        st = STYLE[s]
        ax.plot(xs, heights, '-', color=st['color'], lw=1.1, alpha=0.85)
        ax.plot(xs, heights, st['marker'], ms=st['ms'] - 2,
                color=st['color'])
    # uniform height bound, exact from the seed formula
    ax.axhline(2.0, color='#888888', lw=0.9, ls='--', zorder=1)
    ax.annotate(r'uniform bound $2$: the maximum is exactly $2 - 8/L$'
                ' (the seed formula telescoped)',
                (0.5, 2.045), fontsize=8, ha='center', color='#555555')
    for si, y in zip(LEVELS, (0.62, 0.47, 0.32, 0.17)):
        st = STYLE[si]
        ax.plot(0.035, y, st['marker'], ms=st['ms'] - 2,
                color=st['color'])
        ax.annotate(f'$L = {si}$', (0.055, y - 0.025), fontsize=9)
    ax.annotate('the walk is closed:\n'
                r'$3^{\,\mathrm{ord}} \equiv 1$, and $\alpha_1 = 0$',
                (0.985, 0.25), fontsize=8, ha='right', color='#555555')
    ax.set_ylim(-0.06, 2.17)
    ax.set_xlabel(r'orbit position $i / \mathrm{ord}(3)$'
                  r'   (addresses $\alpha_{3^i\,\mathrm{mod}\,L}$)')
    ax.set_ylabel(r'$\|\alpha_{3^i}\|_1$')
    ax.set_title('The orbit walk: cyclotomic-unit heights along '
                 r'$\langle 3\rangle$ '
                 '(cocycle partial sums; low and closed)',
                 fontsize=10)
    fig.tight_layout()
    f = os.path.join(OUT, 'fig_alpha_orbit.png')
    fig.savefig(f, dpi=130)
    fig.savefig(f.replace('.png', '.pdf'))
    print(f"wrote {f}")


def main():
    alpha = tables()
    fig_seed(alpha)
    fig_orbit(alpha)


if __name__ == '__main__':
    main()
