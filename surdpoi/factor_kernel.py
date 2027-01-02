"""Supervised low-rank preference features and a shared Kernel logit correction."""

import numpy as np
import scipy.sparse as sp
import torch
from scipy.linalg import solve
from torch import nn

from . import context_ridge, destination
from .data.events import read_events, visibility
from .data.history import build_city
from .kernel import KernelField, batches, verify_ledger

# Historical Kernel channels. See data/kernel_field.cpp.
CHANNELS = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    28,
    29,
    32,
    33,
    35,
    36,
    37,
    38,
    39,
    41,
    48,
    49,
    50,
    51,
    52,
    54,
    56,
    57,
    61,
    64,
    65,
    66,
    67,
    69,
    70,
    71,
    72,
    73,
    75,
    76,
    78,
    89,
    91,
    97,
    101,
    102,
    106,
    110,
    112,
    114,
    124,
    139,
    150,
    159,
]


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(CHANNELS) + 11 + context_ridge.WIDTH + destination.WIDTH, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        return self.net(x.float() / 16).flatten()


def inputs(city, phase, raw, cache):
    a = read_events(build_city(city, raw, cache, through=phase))
    keep, allowed, *_ = visibility(a)
    q = a["q"]
    q = q[keep[q] & (a["part"][q] == phase)]
    vocab = np.flatnonzero(allowed)
    verify_ledger(city, phase, a, q, vocab)
    return a, q, vocab


def carve(a, q, stride):
    # Match the train stride used by joint Kernel. Hold out each selected
    # trajectory in its entirety when estimating latent factors.
    idx = np.argsort(a["t"][q], kind="stable")[::stride]
    excluded = np.isin(a["trip"], a["trip"][q[idx]])
    return idx, excluded


def matrix(a, vocab, excluded, key):
    if np.any(a["part"] != 0):
        raise ValueError("Factors must be fit on an isolated Train tape")
    p = a["p"]
    terminal = np.r_[np.diff(a["trip"]) != 0, True]
    ind = np.flatnonzero(~excluded & np.isin(p, vocab) & a["valid"] & (a["slot"] > 0))
    rows = a[key][ind - 1]
    n = int(a["n_train_user" if key == "u" else "n_train_poi"])
    col = np.searchsorted(vocab, p[ind])
    w = np.where(terminal[ind], 1.0, 0.3).astype("f")
    return sp.coo_matrix((w, (rows, col)), shape=(n, len(vocab))).tocsr()


def update(X, Y, reg=0.2, missing=0.001):
    """One weighted-ridge half step, using a dual solve on short rows."""
    d = Y.shape[1]
    G = reg * np.eye(d, dtype="f") + missing * (Y.T @ Y)
    P = solve(G, Y.T, assume_a="pos", check_finite=False).T.copy()
    A = np.zeros((X.shape[0], d), "f")
    for i in np.flatnonzero(np.diff(X.indptr)):
        lo, hi = X.indptr[i : i + 2]
        j = X.indices[lo:hi]
        w = X.data[lo:hi]
        target = np.log1p(w) / 0.693
        weights = np.minimum(1, w)
        if len(j) < d:
            S = Y[j] @ P[j].T
            S.ravel()[:: 1 + len(j)] += 1 / weights
            A[i] = solve(S, target, assume_a="pos", check_finite=False) @ P[j]
        else:
            M = Y[j]
            H = M.T * weights
            A[i] = solve(G + H @ M, H @ target, assume_a="pos", check_finite=False)
    return A


def factors(a, vocab, excluded, d=192, reps=2):
    result = {}
    for key in ("u", "p"):
        X = matrix(a, vocab, excluded, key)
        Y = np.random.default_rng(0).standard_normal(
            (X.shape[1], d), dtype="f"
        ) / np.sqrt(np.float32(d))
        for _ in range(reps):
            U = update(X, Y)
            Y = update(X.T.tocsr(), U)
        result[key] = (torch.from_numpy(U), torch.from_numpy(Y))
    result["context"] = context_ridge.fit(a, vocab, excluded)
    result["profile"] = destination.fit(a, vocab, excluded)
    return result


def prepare(a, last, vocab, idx, weights, device, width=12):
    # Compute dot products against the entire dictionary. Sparse support only
    # controls where the Kernel adds a residual, never the output dictionary.
    extra = []
    pairs = []
    for k in ("u", "p"):
        u, y = weights[k]
        if len(y) != len(vocab):
            raise ValueError("Factor vocabulary mismatch")
        groups = a[k][last]
        selected = torch.cat((u, torch.zeros(1, u.shape[1])))[
            np.minimum(groups, len(u))
        ]
        pairs.append((selected.numpy(), y.numpy(), np.linalg.norm(y.numpy(), axis=1)))
        dst = y.to(device).T
        cols = np.zeros((len(last), min(width, len(vocab))), np.int64)
        for start in range(0, len(idx), 256):
            sub = idx[start : start + 256]
            z = (selected[sub].to(device) @ dst).cpu().numpy()
            # Fixed lower-ID tie break, including for cold starts.
            for j in range(cols.shape[1]):
                c = z.argmax(1)
                cols[sub, j] = vocab[c]
                z[np.arange(len(c)), c] = -np.inf
        extra.append(cols)
    return pairs, np.column_stack(extra)


def affinity(U, Y, norm, sub, row, col):
    u = U[sub]
    scores = np.empty(len(col), np.float32)
    for start in range(0, len(col), 4096):
        sl = slice(start, start + 4096)
        scores[sl] = np.einsum("ij,ij->i", u[row[sl]], Y[col[sl]])
    return scores, np.linalg.norm(u, axis=1)[row], norm[col]


def blocks(city, phase, raw, cache, device, params, days, weights, stride=1, width=12):
    a, q, vocab = inputs(city, phase, raw, cache)
    idx = np.arange(len(q)) if phase else carve(a, q, stride)[0]
    pairs, support = prepare(a, q - 1, vocab, idx, weights, device, width)
    support = context_ridge.expand(a, q - 1, vocab, weights["context"], idx, support)
    kernel = KernelField().to(device)
    kernel.load_state_dict(params)
    kernel.eval()
    stream = batches(
        city, phase, raw, cache, days=days, step=stride, joint=True, support=support
    )
    for sub, x, row, ids, mass, v, y, qi, added in stream:
        if not (np.array_equal(qi, q[sub]) and np.array_equal(v, vocab)):
            raise ValueError("Row order or dictionary mismatch")
        with torch.no_grad():
            delta = kernel(torch.from_numpy(x).to(device)).cpu().numpy()
            if phase and added.any():
                # Reproduce the original minibatch shapes for V2, even on GPU.
                delta[~added] = (
                    kernel(torch.from_numpy(x[~added]).to(device)).cpu().numpy()
                )
        col = vocab.searchsorted(ids)
        feats = [delta * 0.25, np.log(mass[ids]) * 0.25, added]
        for U, Y, norm in pairs:
            s, nu, nv = affinity(U, Y, norm, sub, row, col)
            feats.extend([s * 2, np.maximum(s - 0.45, 0) * 3, nu * 0.25, nv])
        side = np.clip(np.rint(np.column_stack(feats) * 16), -127, 127).astype(np.int8)
        # Only the final prefix row is passed as the query to the fitted models.
        last = qi - 1
        time = context_ridge.predict(a, last, vocab, weights["context"], row, col)
        profile = destination.predict(a, last, vocab, weights["profile"], row, col)
        z = np.column_stack((x[:, CHANNELS], side, time, profile))
        yield sub, z, row, col, mass, vocab, y, qi, np.where(added, 0.0, delta)


def chunks(city, raw, cache, device, params, days, weights, stride=4, width=12):
    for sub, x, row, col, mass, vocab, y, q, delta in blocks(
        city, 0, raw, cache, device, params, days, weights, stride, width
    ):
        ids = vocab[col]
        rest = mass[vocab].sum(dtype="d") - np.bincount(
            row, weights=mass[ids], minlength=len(sub)
        )
        bg = np.log(np.maximum(rest, 1e-12)).astype("f")
        label = ids == y[row]
        gold = np.log(mass[y])
        gold[row[label]] += delta[label]
        yield tuple(
            map(torch.from_numpy, (x, row, np.log(mass[ids]) + delta, label, gold, bg))
        )
