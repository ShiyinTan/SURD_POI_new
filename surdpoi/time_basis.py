"""Supervised calendar features. Only the prefix clock indexes the fixed basis."""

import numpy as np
import torch


# Train-only multiscale calendar splines.
def bases(a, j, key):
    t = a["t"][j] / 86400.0
    week = (t.astype(int) + 3) % 7
    for scale in [0.025, 0.125, 1.0, 6.0, 20.0, 90.0]:
        if key == "u" and scale < 1.0:
            continue
        yield t / scale, 0
    yield t * 24, 24
    yield t * 6, 6
    yield t * 4, 28
    yield (t * 8) % 8 + 10 * (week >= 5), 20
    yield (t % 1) * 5 + np.minimum(3, a["slot"][j]) * 6, 24


def expand(x, period):
    a = np.floor(x).astype("int64")
    frac = (x - a).astype("f")
    return (a % period, (a + 1) % period, frac) if period else (a, a + 1, frac)


def fit(a, excluded, vocab):
    if np.any(a["part"] != 0):
        raise ValueError("Calendar weights require Train only")
    p = a["p"]
    n = len(vocab)
    stop = np.r_[np.diff(a["trip"]) != 0, True]
    ok = ~excluded & a["valid"] & (a["slot"] > 0)
    result = {}
    for k, reverse in [
        ("p", False),
        ("u", False),
        ("p", True),
        ("u", True),
        ("all", False),
    ]:
        i = np.flatnonzero(ok & np.isin(np.roll(p, 1) if reverse else p, vocab))
        j = i if reverse else i - 1
        label = i - 1 if reverse else i
        code = (0 if k == "all" else a[k][j] * n) + np.searchsorted(vocab, p[label])
        wt = np.where(
            (a["slot"][label] == 0) if reverse else stop[i], 1.0, 0.22
        ).astype("f")
        keys, ix = np.unique(code, return_inverse=True)
        tables = []
        for x, period in bases(a, j, k):
            a0, a1, f = expand(x, period)
            # Fit a local linear smoother using weighted class frequency per knot.
            lo = int(min(a0.min(initial=0), a1.min(initial=0)))
            stride = int(max(a0.max(initial=0), a1.max(initial=0))) + 1 - lo
            idx = ix * stride - lo
            ids, order = np.unique(np.r_[idx + a0, idx + a1], return_inverse=True)
            value = np.bincount(order, np.r_[(1 - f) * wt, f * wt]).astype("f")
            tables.append((stride, lo, torch.from_numpy(ids), torch.from_numpy(value)))
        result[k, reverse] = (
            torch.from_numpy(keys),
            torch.from_numpy(np.bincount(ix, wt).astype("f")),
            tables,
        )
    return result


def predict(a, last, vocab, w, row, col):
    out = []
    for (k, _), (keys, num, tables) in w.items():
        keys, num = keys.numpy(), num.numpy()
        key = (0 if k == "all" else a[k][last][row] * len(vocab)) + col
        loc = keys.searchsorted(key)
        keep = np.flatnonzero(loc < len(keys))
        keep = keep[keys[loc[keep]] == key[keep]]
        val = np.zeros((len(row), len(tables) + 1), "f")
        val[keep, 0] = num[loc[keep]]
        for j, ((stride, off, inds, coef), (x, period)) in enumerate(
            zip(tables, bases(a, last, k), strict=True)
        ):
            inds, coef = inds.numpy(), coef.numpy()
            a0, a1, frac = expand(x, period)
            for node, f in ((a0, 1 - frac), (a1, frac)):
                mm = node[row[keep]] - off
                code = loc[keep] * stride + mm
                ix = inds.searchsorted(code)
                sel = np.flatnonzero((ix < len(inds)) & (mm >= 0) & (mm < stride))
                sel = sel[inds[ix[sel]] == code[sel]]
                val[keep[sel], j + 1] += coef[ix[sel]] * f[row[keep[sel]]]
        out.append(np.rint(26 * np.log1p(3 * val)).clip(0, 127).astype("b"))
    return np.column_stack(out)
