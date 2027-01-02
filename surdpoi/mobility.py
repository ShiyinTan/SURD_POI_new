"""Fit terminal transition and geographic profiles on held-in Train trajectories."""

import numpy as np
import torch
from pandas import Index


def log_distance(a, b):
    z = np.linalg.norm(a - b, axis=1) * 6371.0
    return np.where(np.isfinite(z), np.log1p(z * 3), -1)


def fit(a, excluded, v):
    if np.any(a["part"] != 0):
        raise ValueError("Mobility statistics require Train only")
    valid = ~excluded & a["valid"] & (a["slot"] > 0)
    i = np.flatnonzero(valid & np.isin(a["p"], v))
    y = np.searchsorted(v, a["p"][i])
    if not len(i):
        raise ValueError("No held-in Train transitions")
    end = np.r_[np.diff(a["trip"]) != 0, True][i]
    n = len(v)
    # Location and category represent each class.
    pos = np.full(n, -1, int)
    pos[y] = i
    xyz = a["xyz"][pos].copy()
    xyz[pos < 0] = np.nan
    cat = a["c"][pos].copy()
    cat[pos < 0] = -1
    output = {"coords": xyz, "cat": cat, "cats": a["raw_cat"].tolist()}

    def sumat(k, x, w, b):
        r = np.zeros((b, x.shape[1]))
        np.add.at(r, k, x * w[:, None])
        return r

    loc = a["xyz"][i - 1]
    dest = a["xyz"][i]
    inp = a["t"][i - 1] / 86400
    good = np.isfinite(loc[:, 0])
    d = log_distance(loc, dest)
    w = np.where(end, 1.0, 0.33)
    for k, code, total in [
        ("poi", y, n),
        ("user", a["u"][i], int(a["n_train_user"]) + 1),
    ]:
        count = np.bincount(code, w, minlength=total)

        def avg(z, sel, code=code, total=total):
            count1 = np.bincount(code, w * sel, minlength=total)
            return sumat(code, np.nan_to_num(z), w * sel, total) / (
                1e-9 + count1[:, None]
            )

        def center(x):
            m = avg(x, np.isfinite(x[:, 0]))
            m[np.linalg.norm(m, axis=1) < 1e-6] = np.nan
            return m / np.linalg.norm(m, axis=1)[:, None]

        ctr = center(loc)
        to = center(dest)

        def stat(x, code=code):
            sel = x >= 0
            m = avg(x[:, None], sel)[:, 0]
            return np.column_stack(
                (m, np.sqrt(avg((x - m[code])[:, None] ** 2, sel)[:, 0]))
            )

        d0 = log_distance(loc, ctr[code])
        d1 = log_distance(dest, to[code])
        x = avg(
            np.column_stack([end, inp > 16500, a["slot"][i - 1] == 0]),
            np.ones(len(w), bool),
        )
        nterm = np.bincount(code, end, minlength=total)
        output[k] = {
            "ctr": ctr,
            "to": to,
            "stats": np.column_stack(
                [stat(d), stat(d0), stat(d1), x, np.log1p(nterm), np.log1p(count)]
            ),
        }
    for k, group in [("u", a["u"][i]), ("p", a["p"][i - 1])]:
        key = group * n + y
        keys, ix = np.unique(key, return_inverse=True)
        cnt = np.bincount(ix)
        wt = np.where(end, 1.0, 0.25)
        near = (
            sumat(ix, np.nan_to_num(loc), wt * good, len(keys))
            / (np.bincount(ix, wt * good) + 1e-10)[:, None]
        )
        near[np.linalg.norm(near, axis=1) < 0.01] = np.nan
        near /= np.linalg.norm(near, axis=1)[:, None]
        unique = np.unique(ix * int(a["n_train_user"]) + a["u"][i]) // int(
            a["n_train_user"]
        )
        size = np.bincount(unique, minlength=len(keys))
        output["pair" + k] = [
            keys,
            near,
            np.column_stack(
                (
                    np.log1p(cnt),
                    np.log1p(size),
                    np.log1p(np.bincount(ix, end)),
                    np.log1p(np.bincount(ix, a["slot"][i] == 1)),
                )
            ),
        ]
    for k, group in [("uc", a["u"][i]), ("pc", a["p"][i - 1]), ("cu", a["u"][i])]:
        keys, ix = np.unique(
            group * (len(a["raw_cat"]) + 1)
            + (a["c"][i - 1] if k == "cu" else a["c"][i]),
            return_inverse=True,
        )
        output[k] = [keys, np.log1p(np.bincount(ix, w))]
    return convert(output, torch.from_numpy)


def convert(x, fn):
    if isinstance(x, dict):
        return {k: convert(v, fn) for k, v in x.items()}
    if isinstance(x, list):
        return [convert(v, fn) for v in x]
    return fn(x) if isinstance(x, (np.ndarray, torch.Tensor)) else x


def predict(a, last, v, w, row, col):
    w = convert(w, torch.Tensor.numpy)
    xyz = a["xyz"][last]
    u = np.minimum(a["u"][last], len(w["user"]["ctr"]) - 1)
    p = a["p"][last]
    cat = Index(w["cats"]).get_indexer(a["raw_cat"][a["c"][last]])
    dest = w["coords"][col]
    dst = w["cat"][col]
    d = log_distance(xyz[row], dest)
    dist = log_distance(xyz[row], w["poi"]["ctr"][col])
    features = [
        d,
        dst == cat[row],
        dist,
        log_distance(w["poi"]["to"][col], w["poi"]["ctr"][col]),
    ]
    for name, ix in [("user", u[row]), ("poi", col)]:
        tab = w[name]
        z = tab["stats"][ix]
        d1 = log_distance(xyz[row], tab["ctr"][ix])
        d2 = log_distance(dest, tab["to"][ix])
        features.extend(
            [*z.T, d - z[:, 0], abs(d - z[:, 0]), d1, d1 - z[:, 2], d2, d2 - z[:, 4]]
        )
    for k, g in [("p", p), ("u", u)]:
        keys, near, counts = w["pair" + k]
        z = g[row] * len(v) + col
        loc = keys.searchsorted(z)
        hit = np.flatnonzero(loc < len(keys))
        hit = hit[keys[loc[hit]] == z[hit]]
        r = np.zeros((len(z), 5))
        r[hit, 0] = log_distance(xyz[row[hit]], near[loc[hit]])
        r[hit, 1:] = counts[loc[hit]]
        features.extend(r.T)
    for k, g, cat0 in [("uc", u, dst), ("pc", p, dst), ("cu", u, cat[row])]:
        keys, val = w[k]
        z = g[row] * (len(w["cats"]) + 1) + cat0
        loc = keys.searchsorted(z)
        hit = np.flatnonzero(loc < len(keys))
        hit = hit[keys[loc[hit]] == z[hit]]
        r = np.zeros(len(z))
        r[hit] = val[loc[hit]]
        features.append(r)
    return np.clip(np.rint(np.column_stack(features) * 16), -127, 127).astype("b")
