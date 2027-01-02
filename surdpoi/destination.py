"""Supervised location and time profiles of origins for each destination class."""

import numpy as np
import pandas as pd
import torch

WIDTH = 17


def calendar(t):
    x = t.astype("d") / 86400

    def harmonic(days):
        phi = x[:, None] * 2 * np.pi / np.array(days)
        return np.column_stack((np.cos(phi), np.sin(phi))).astype("f")

    return np.column_stack(
        (
            harmonic([1, 0.5, 1 / 3, 1 / 4]),
            harmonic([7, 3.5, 7 / 3]),
            harmonic(
                [
                    365.25,
                    182.625,
                    91.3125,
                    46.0,
                    32.0,
                    26.0,
                    21.0,
                    18.0,
                    14.7,
                    12.4,
                    10.3,
                    8.9,
                ]
            ),
            np.tanh((x - 16600) / 650.0),
        )
    ).astype("f")


def fit(a, vocab, excluded):
    if np.any(a["part"] != 0):
        raise ValueError("Train only")
    p = a["p"]
    terminal = np.r_[np.diff(a["trip"]) != 0, True]
    t = a["t"]
    m = len(vocab)
    targets = np.flatnonzero(
        ~excluded & a["valid"] & np.isin(p, vocab) & (a["slot"] > 0)
    )
    origins = targets - 1
    col = np.searchsorted(vocab, p[targets])
    w = np.where(terminal[targets], 1.0, 0.25)
    pop = np.bincount(col, weights=w, minlength=m)
    norm = pop + 0.1
    # Pool statistics across training prefixes. The destination is only a class ID.
    xyz = np.nan_to_num(a["xyz"][origins])
    geo = np.isfinite(a["xyz"][origins, 0])

    def avg(x, weights, denom):
        out = np.zeros((m, x.shape[1]))
        np.add.at(out, col, x * weights[:, None])
        return out / (denom[:, None] + 1e-8)

    count = np.bincount(col, weights=w * geo, minlength=m)
    center = avg(xyz, w * geo, count)
    distance = 6371 * np.linalg.norm(xyz - center[col], axis=1)
    dispersion = avg(np.log1p(distance)[:, None], w * geo, count)
    when = avg(calendar(t[origins]), w, norm)
    size = avg(np.log1p(a["slot"][origins])[:, None], w, norm)
    freq = np.zeros((m, len(a["raw_cat"])), np.float32)
    np.add.at(freq, (col, a["c"][origins]), w)
    origin = np.bincount(p[origins], weights=w, minlength=int(a["n_train_poi"]))
    users = np.bincount(a["u"][origins], weights=w, minlength=int(a["n_train_user"]))
    tensors = dict(
        center=center,
        spread=dispersion,
        when=when,
        size=size,
        freq=freq,
        pop=pop,
        origin=origin,
        users=users,
    )
    return dict(
        categories=a["raw_cat"].tolist(),
        values={k: torch.from_numpy(v) for k, v in tensors.items()},
    )


def predict(a, last, vocab, state, row, col):
    m = {k: v.numpy() for k, v in state["values"].items()}
    if len(vocab) != len(m["pop"]):
        raise ValueError("Destination dictionary mismatch")
    cat = pd.Index(state["categories"]).get_indexer(a["raw_cat"][a["c"][last]])
    origin = a["p"][last]
    users = a["u"][last]
    x = calendar(a["t"][last])
    loc = a["xyz"][last]
    count = m["pop"][col]
    geo = np.log1p(6371 * np.linalg.norm(m["center"][col] - loc[row], axis=1))
    geo[(m["center"][col, 0] == 0) | ~np.isfinite(geo)] = -1
    cq = m["freq"][col, cat[row]]
    cq[cat[row] < 0] = 0
    day = m["when"][col]
    feats = [
        np.log1p(count),
        np.log1p(np.r_[m["origin"], 0.0][np.minimum(origin, len(m["origin"]))][row]),
        np.log1p(np.r_[m["users"], 0.0][np.minimum(users, len(m["users"]))][row]),
        np.log1p(cq),
        cq / (0.1 + count),
        geo,
        m["spread"][col, 0],
        geo - m["spread"][col, 0],
        m["size"][col, 0],
    ]
    for start, end in ((0, 8), (8, 14), (14, 38), (38, 39)):
        z = day[:, start:end]
        feats.extend(
            [
                np.einsum("ij,ij->i", z, x[row, start:end]) * 4 / (end - start),
                np.linalg.norm(z, axis=1),
            ]
        )
    return np.clip(np.rint(np.column_stack(feats) * 16), -127, 127).astype(np.int8)
