"""Optimal assignment (Hungarian / Kuhn-Munkres), given code.

Uses ``scipy.optimize.linear_sum_assignment`` (modified Jonker-Volgenant, Crouse 2016) when
SciPy is installed, otherwise a NumPy implementation of the O(n^3) shortest augmenting path
method with potentials. Both return the same minimum total cost (ties may pick different pairs).
"""
from __future__ import annotations

import numpy as np

__all__ = ["linear_sum_assignment", "hungarian_numpy"]


def hungarian_numpy(cost):
    """Minimum-cost one-to-one assignment for a rectangular cost matrix.

    Returns ``(rows, cols)`` sorted by row, like SciPy.
    """
    c = np.asarray(cost, dtype=float)
    if c.ndim != 2:
        raise ValueError("cost must be a 2-D array")
    n, m = c.shape
    if n == 0 or m == 0:
        return np.zeros(0, int), np.zeros(0, int)
    flip = n > m
    if flip:
        c = c.T
        n, m = m, n
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)  # p[j] = row matched to column j (1-based), 0 = free
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = c[i0 - 1, :] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    rows, cols = np.array(rows, int), np.array(cols, int)
    if flip:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order], cols[order]


try:  # pragma: no cover - depends on the environment
    from scipy.optimize import linear_sum_assignment as _scipy_lsa

    def linear_sum_assignment(cost):
        c = np.asarray(cost, dtype=float)
        if c.size == 0:
            return np.zeros(0, int), np.zeros(0, int)
        return _scipy_lsa(c)
except ImportError:  # pragma: no cover
    linear_sum_assignment = hungarian_numpy
