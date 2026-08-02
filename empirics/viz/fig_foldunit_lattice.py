"""Figure: the fold-unit relation lattice of Q(zeta_32), three views
(stage 56; notes sec:torsion-toolkit).

A. The defining matrix: log|sigma_m(u_e)| = log|cot(pi m e / 32)|
   as a 15 x 8 heatmap. The relations are the visible symmetries:
   row 8 is identically zero (u_8 = zeta^8, torsion) and rows e,
   16-e are exact negatives (u_e u_{16-e} = -1).
B. Minkowski geometry: the 15 units projected onto the first two
   principal axes of log space — seven antipodal pairs through the
   origin (the free generators and their mirrors) plus the torsion
   point at 0.
C. The action: the exponent constellation of the 1,250-fiber —
   each contributing configuration's unique m in {-1,0,1}^7,
   projected on the same axes, sized by its solution count. The
   fiber is a finite set of torsion-coset points of the cube.

Regenerates everything from scratch (~2 s); no stored inputs.
"""
import cmath
import itertools
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'data', 'value-spectrum-s32',
                   'fig_foldunit_lattice.png')

MS = [1, 3, 5, 7, 9, 11, 13, 15]
HALF = 16


def logvec(e):
    return np.array([math.log(abs(1 - cmath.exp(2j*math.pi*m*e/32)))
                     for m in MS])


L1 = {e: logvec(e) for e in range(1, 32) if e != 16}
L1[16] = np.full(8, math.log(2.0))
LU = {e: L1[(e + 16) % 32] - L1[e] for e in range(1, 16)}
LOG4 = np.full(8, math.log(4.0))
M7 = np.stack([LU[e] for e in range(1, 8)], axis=1)
PINV = np.linalg.pinv(M7)


def val(e):
    order = 32 // math.gcd(e, 32)
    return 16 // (1 << (order.bit_length() - 2))


V = {e: val(e) for e in range(1, 32) if e != 16}
V[16] = 16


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


def one_minus(e):
    c = [0] * HALF
    c[0] = 1
    if e < HALF:
        c[e] -= 1
    else:
        c[e - HALF] += 1
    return c


def constellation():
    """Rerun the stage-56 pipeline, collecting (m, solutions)."""
    fibers = list(range(1, 16))
    out = {}
    for p in range(1, 9):
        for P in itertools.combinations(fibers, p):
            vP = sum(V[(2 * q) % 32] for q in P)
            if vP > 32:
                continue
            rest = [f for f in fibers if f not in P]
            for S in itertools.combinations(rest, 16 - 2 * p):
                if vP + sum(V[e] for e in S) != 32:
                    continue
                if (sum(S) + 2 * sum(P)) % 16 != 0:
                    continue
                logC = LOG4.copy()
                for q in P:
                    logC -= L1[(2 * q) % 32]
                for e in S:
                    logC -= L1[e]
                m = PINV @ logC
                if np.linalg.norm(M7 @ m - logC) > 1e-8:
                    continue
                mi = np.rint(m)
                if np.max(np.abs(m - mi)) > 1e-6:
                    continue
                mi = mi.astype(int)
                ok, free, forced = True, [], {}
                for e in range(1, 8):
                    a, b = e in S, (16 - e) in S
                    mm = mi[e - 1]
                    if a and b:
                        if mm == 1:
                            forced[e], forced[16 - e] = 1, 0
                        elif mm == -1:
                            forced[e], forced[16 - e] = 0, 1
                        elif mm == 0:
                            free.append(e)
                        else:
                            ok = False
                    elif a:
                        if mm in (0, 1):
                            forced[e] = mm
                        else:
                            ok = False
                    elif b:
                        if mm in (0, -1):
                            forced[16 - e] = -mm
                        else:
                            ok = False
                    elif mm != 0:
                        ok = False
                    if not ok:
                        break
                if not ok:
                    continue
                has8 = 8 in S
                nfree = len(free) + (1 if has8 else 0)
                cnt = 0
                for bits in range(1 << nfree):
                    x = dict(forced)
                    for i, e in enumerate(free):
                        x[e] = x[16 - e] = (bits >> i) & 1
                    if has8:
                        x[8] = (bits >> len(free)) & 1
                    if (2 * sum(P) + 16 * p + sum(S)
                            + 16 * sum(x.values())) % 32:
                        continue
                    acc = [1] + [0] * (HALF - 1)
                    for q in P:
                        acc = negamul(acc, one_minus((2 * q) % 32))
                    for e in S:
                        acc = negamul(acc, one_minus(e + 16 * x[e]))
                    if acc[0] == 4 and all(c == 0 for c in acc[1:]):
                        cnt += 1
                if cnt:
                    out[tuple(mi)] = out.get(tuple(mi), 0) + cnt
    return out


def main():
    # panel A data
    A = np.stack([LU[e] for e in range(1, 16)])
    # panel B/C projection: principal axes of the 7 generators
    U, sv, Vt = np.linalg.svd(M7.T, full_matrices=False)
    proj = Vt[:2]                      # 2 x 8 on log space

    const = constellation()
    total = sum(const.values())
    assert total == 1250, total

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    ax = axes[0]
    vmax = np.abs(A).max()
    im = ax.imshow(A, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                   aspect='auto')
    ax.set_yticks(range(15), [f'$u_{{{e}}}$' for e in range(1, 16)],
                  fontsize=7)
    ax.set_xticks(range(8), MS, fontsize=7)
    ax.set_xlabel(r'embedding $\sigma_m$')
    ax.set_title('A. the defining matrix\n'
                 r'$\log|\cot(\pi m e/32)|$: row 8 $\equiv$ 0, '
                 'rows $e,16{-}e$ negate', fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    for e in range(1, 8):
        a = proj @ LU[e]
        b = proj @ LU[16 - e]
        ax.plot([a[0], b[0]], [a[1], b[1]], color='0.8', lw=0.8,
                zorder=1)
        ax.scatter(*a, color='tab:blue', s=45, zorder=2)
        ax.scatter(*b, color='tab:red', s=45, zorder=2)
        ax.annotate(f'{e}', a, fontsize=8,
                    xytext=(3, 3), textcoords='offset points')
    ax.scatter(0, 0, marker='*', color='k', s=110, zorder=3)
    ax.annotate(r'$u_8=\zeta^8$', (0, 0), fontsize=8,
                xytext=(5, -10), textcoords='offset points')
    ax.annotate(r'$u_2,u_4,u_6$ (short: the level grading)',
                (0, 0), fontsize=7, color='0.4',
                xytext=(5, 12), textcoords='offset points')
    ax.set_title('B. Minkowski geometry\n'
                 r'7 antipodal pairs ($u_e u_{16-e}=-1$) + torsion',
                 fontsize=9)
    ax.set_xlabel('principal axis 1')
    ax.set_ylabel('principal axis 2')
    ax.axhline(0, color='0.9', lw=0.5)
    ax.axvline(0, color='0.9', lw=0.5)

    ax = axes[2]
    # DISCOVERY: the constellation is supported on the EVEN units
    # (m_1 = m_3 = m_5 = m_7 = 0 always) and fills the 3-cube on
    # (m_2, m_4, m_6) minus the single corner (1,1,1).
    assert all(not any(m[e - 1] for e in (1, 3, 5, 7))
               for m in const)
    grid = np.zeros((3, 3, 3))
    for m, cnt in const.items():
        grid[m[1] + 1, m[3] + 1, m[5] + 1] = cnt
    ax.axis('off')
    for sl, m6 in enumerate((-1, 0, 1)):
        for i, m2 in enumerate((-1, 0, 1)):
            for j, m4 in enumerate((-1, 0, 1)):
                cnt = grid[i, j, sl]
                xx = sl * 3.6 + j
                yy = 2 - i
                c = plt.cm.viridis(
                    math.log1p(cnt) / math.log1p(584))
                ax.add_patch(plt.Rectangle((xx - .45, yy - .45),
                                           .9, .9, color=c))
                lab = f'{int(cnt)}' if cnt else r'$\times$'
                ax.text(xx, yy, lab, ha='center', va='center',
                        fontsize=8,
                        color='w' if cnt < 90 else 'k')
        ax.text(sl * 3.6 + 1, 2.9, f'$m_6 = {m6}$', ha='center',
                fontsize=8)
    ax.text(-1.1, 1, '$m_2$', fontsize=9, rotation=90,
            va='center')
    ax.text(4.6, -1.05, '$m_4$', fontsize=9, ha='center')
    ax.set_xlim(-1.3, 9.8)
    ax.set_ylim(-1.4, 3.3)
    ax.set_aspect('equal')
    ax.set_title('C. the 1,250-fiber constellation\n'
                 r'odd units silent; cube minus corner $(1,1,1)$',
                 fontsize=9)

    fig.suptitle('The fold-unit relation lattice of '
                 r'$\mathbb{Q}(\zeta_{32})$ — stage 56',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT, dpi=110)
    kb = os.path.getsize(OUT) / 1024
    print(f"wrote {OUT} ({kb:.0f} KB); constellation: "
          f"{len(const)} distinct m, total {total}")


if __name__ == "__main__":
    main()
