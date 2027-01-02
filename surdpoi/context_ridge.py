"""Time-dependent multiclass regression fitted on Train labels, without a live event index."""

import numpy as np
import torch
from scipy.linalg import solve

WIDTH = 4 * 8


# No lookup by target time. Calendar phases and the local clock are derived
# only from the observed input row. A coarse long-term trend covers both eras.
def design(a, indices):
    t = a["t"][indices].astype(np.float64) / 86400
    tod = (t % 1) * 2 * np.pi
    weekday = (np.floor(t) + 3) % 7

    def harmonic(theta):
        return [np.cos(theta), np.sin(theta)]

    clock = [col for i in [1, 2, 3] for col in harmonic(tod * i)]
    week = [col for i in (1, 2, 3) for col in harmonic(weekday * (2 * np.pi * i / 7))]
    calendar = [
        col
        for days in (365.25, 182.625, 121.75, 91.3125, 61.0, 43.0, 33.0, 25.0, 18.0)
        for col in harmonic(t * (2 * np.pi / days))
    ]
    slow = [np.tanh((t - 16600.0) / 650.0)]
    x = np.column_stack([np.ones(len(t)), *clock, *week, *calendar, *slow])
    x[:, 1:7] *= 0.52
    x[:, 7:13] *= 0.38
    x[:, 13:31] *= 0.33
    x = np.column_stack(
        (x, np.tanh(a["slot"][indices] / 2.0) * 0.6, (weekday >= 5) * 0.5)
    )
    return x.astype(np.float32)


def fit_groups(group, label, X, target, nclass, reg=1.5):
    # Each input group has a regularized least-squares model with the same
    # output vocabulary. Remove all-zero class columns after fitting.
    order = np.argsort(group, kind="stable")
    sorted_groups = group[order]
    keys = []
    coef = []
    dim = X.shape[1]
    for rows in np.split(order, np.flatnonzero(np.diff(sorted_groups)) + 1):
        if len(rows) == 0:
            continue
        A = X[rows]
        y, ix = np.unique(label[rows], return_inverse=True)
        if len(rows) < dim:
            gram = A @ A.T
            gram.ravel()[:: len(rows) + 1] += reg
            B = solve(gram, A, assume_a="pos", check_finite=False)
            C = np.zeros((len(y), dim), "f")
            np.add.at(C, ix, B * target[rows, None])
        else:
            gram = A.T @ A
            gram.ravel()[:: dim + 1] += reg
            rhs = np.zeros((len(y), dim), "f")
            np.add.at(rhs, ix, A * target[rows, None])
            C = solve(gram, rhs.T, assume_a="pos", check_finite=False).T
        keys.append(int(group[rows[0]]) * nclass + y)
        coef.append(C)
    if not keys:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dim)
    return torch.from_numpy(np.concatenate(keys).astype("int64")), torch.from_numpy(
        np.vstack(coef)
    )


def fit(a, vocab, excluded):
    if np.any(a["part"] != 0):
        raise ValueError("Train only")
    p = a["p"]
    is_last = np.r_[np.diff(a["trip"]) != 0, True]
    ok = ~excluded & a["valid"] & (a["slot"] > 0)
    result = {}
    for invert in [False, True]:
        i = np.flatnonzero(ok & np.isin(np.roll(p, 1) if invert else p, vocab))
        inputs = i if invert else i - 1
        labels = i - 1 if invert else i
        y = np.searchsorted(vocab, p[labels])
        strength = np.where(
            a["slot"][labels] == 0 if invert else is_last[i], 1.0, 0.55
        ).astype("f")
        X = design(a, inputs)
        for key in ["u", "p"]:
            result[(key, invert)] = fit_groups(
                a[key][inputs], y, X, strength, len(vocab)
            )
    return result


def predict(a, last, vocab, model, row, col):
    X = design(a, last)
    outputs = []
    for (key, _), (keys, coef) in model.items():
        query = a[key][last][row] * len(vocab) + col
        keys = keys.numpy()
        loc = np.searchsorted(keys, query)
        ok = np.flatnonzero(loc < len(keys))
        keep = ok[keys[loc[ok]] == query[ok]]
        ix = row[keep]
        C = coef.numpy()[loc[keep]]
        value = C * X[ix]
        part = [(0, 1), (1, 7), (7, 13), (13, 31), (31, 32), (32, 34)]
        values = np.column_stack(
            [value[:, s:e].sum(1) for s, e in part]
            + [value.sum(1), np.linalg.norm(C, axis=1)]
        )
        out = np.zeros((len(row), values.shape[1]), np.int8)
        out[keep] = np.rint(values * 96).clip(-127, 127).astype(np.int8)
        outputs.append(out)
    return np.column_stack(outputs)


def expand(a, last, vocab, model, idx, base, width=8):
    """Extra residual positions from fitted temporal classifiers. All classes remain eligible."""
    extra = [base]
    X = design(a, last)
    n = len(vocab)
    for (key, _), (keys, coef) in model.items():
        group = a[key][last]
        keys = keys.numpy()
        left = keys.searchsorted(group * n)
        right = keys.searchsorted((group + 1) * n)
        scores = np.repeat(base[:, 0:1], width, axis=1)
        W = coef.numpy()
        for i in idx:
            lo, hi = left[i], right[i]
            if hi <= lo:
                continue
            val = W[lo:hi] @ X[i]
            sel = np.argsort(-val, kind="stable")[:width]
            scores[i, : len(sel)] = vocab[keys[lo + sel] % n]
        extra.append(scores)
    return np.column_stack(extra)
