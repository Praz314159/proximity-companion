"""Exploration: the budget saddle across levels.

Slot classes a = 0..n-2 with c_a = L/2^(a+2) slots of valuation
2^a; per-slot weights (1, y^2 z^(2v), y z^v); sigma = 1 sector.
Solve the saddle (occupancy = L/2 - 1, slot valuation =
(L/2)(lg-3) + 1), then report x1 = yz, delta_tilt, P_odd, and the
log-rate, gated against exact data.
"""
import math

MEAS_DELTA = {32: 0.316988, 64: 0.323311, 128: 0.333173,
              256: 0.338628}
MEAS_PODD = {32: 0.55481, 64: 0.58085, 128: 0.58487}
MEAS_LOGSKEL = {16: 7.098, 32: 17.444, 64: 40.472, 128: 87.198,
                256: 181.642}


def occ(lx):
    """(x + 2x^2)/(1 + x + x^2) with x = exp(lx), stable."""
    if lx > 40:
        return 2.0
    x = math.exp(lx)
    return (x + 2 * x * x) / (1 + x + x * x)


def lnf(lx):
    """ln(1 + x + x^2), stable."""
    if lx > 40:
        return 2 * lx
    x = math.exp(lx)
    return math.log(1 + x + x * x)


def solve(L):
    n = int(math.log2(L))
    classes = [(2 ** a, L // 2 ** (a + 2)) for a in range(n - 1)]
    U = L / 2 - 1
    V = (L / 2) * (n - 3) + 1.0

    def F(ly, lz):
        u = v = 0.0
        for va, ca in classes:
            lx = ly + va * lz
            o = occ(lx)
            u += ca * o
            v += ca * va * o
        return u - U, v - V

    ly, lz = 0.0, 0.1
    for _ in range(200):
        f1, f2 = F(ly, lz)
        h = 1e-6
        a11 = (F(ly + h, lz)[0] - f1) / h
        a12 = (F(ly, lz + h)[0] - f1) / h
        a21 = (F(ly + h, lz)[1] - f2) / h
        a22 = (F(ly, lz + h)[1] - f2) / h
        det = a11 * a22 - a12 * a21
        dy = (f1 * a22 - f2 * a12) / det
        dz = (f2 * a11 - f1 * a21) / det
        ly, lz = ly - dy, lz - dz
        if abs(dy) + abs(dz) < 1e-13:
            break
    return ly, lz, classes, U, V


def main():
    print(f"{'L':>6} {'y':>8} {'z':>8} {'x1':>8} {'d_tilt':>8} "
          f"{'d_meas':>8} {'P_odd':>7} {'Pm':>7} {'rate':>9} "
          f"{'exact':>8}")
    for L in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
              2 ** 16, 2 ** 20):
        n = int(math.log2(L))
        ly, lz, classes, U, V = solve(L)
        x1 = math.exp(ly + lz)
        d_tilt = (1 - x1 + x1 * x1) / (1 + x1 + x1 * x1)
        z = math.exp(lz)
        # P_odd: t2-class mass ~ count * z^{-v}
        num = (L / 2) / z
        den = sum((L / 2 ** (a + 1)) * z ** -(2 ** a)
                  for a in range(n - 1) if z ** -(2 ** a) > 1e-300)
        podd = num / den
        rate = sum(ca * lnf(ly + va * lz) for va, ca in classes)
        rate -= U * ly + V * lz
        rate /= math.log(2)
        dm = MEAS_DELTA.get(L)
        pm = MEAS_PODD.get(L)
        ex = MEAS_LOGSKEL.get(L)
        print(f"{L:>6} {math.exp(ly):>8.4f} {z:>8.4f} {x1:>8.4f} "
              f"{d_tilt:>8.5f} "
              f"{dm if dm else float('nan'):>8.5f} {podd:>7.4f} "
              f"{pm if pm else float('nan'):>7.4f} {rate:>9.2f} "
              f"{ex if ex else float('nan'):>8.2f}")


if __name__ == "__main__":
    main()
