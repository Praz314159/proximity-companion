"""Canonical coordinate transforms for the program's value data."""
import math

P_DEFAULT = 2130706433  # p - 1 = 2^24 * 127


def dlog(x, p=P_DEFAULT, g=3):
    """Discrete log base g via Pohlig-Hellman; requires p-1 = 2^a * q
    with q prime (holds for the program's standard prime)."""
    n = p - 1
    a = (n & -n).bit_length() - 1
    q = n >> a
    n2 = 1 << a
    # 2-power part
    g2 = pow(g, q, p)
    x2 = pow(x, q, p)
    d2 = 0
    g2inv = pow(g2, p - 2, p)
    for k in range(a):
        e = pow(x2 * pow(g2inv, d2, p) % p, n2 >> (k + 1), p)
        if e != 1:
            d2 += 1 << k
    # odd part (brute force; q = 127 for the standard prime)
    g7 = pow(g, n2, p)
    x7 = pow(x, n2, p)
    d7 = next(k for k in range(q) if pow(g7, k, p) == x7)
    inv = pow(n2 % q, q - 2, q)
    t = (d7 - d2) % q * inv % q
    return (d2 + n2 * t) % n


def power_class(x, p=P_DEFAULT):
    """Largest 2-power k such that x is a (2^k)-th power in F_p^*."""
    d = dlog(x, p)
    if d == 0:
        return (p - 1).bit_length()  # x = 1
    return min((d & -d).bit_length() - 1, (p - 1 & -(p - 1)).bit_length() - 1)


def v2(n):
    return (n & -n).bit_length() - 1 if n else None
