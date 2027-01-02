"""Train one local hard-negative classifier above the frozen shared correction."""

import numpy as np
import torch

from . import mobility, time_basis
from .factor_kernel import blocks, carve, factors, inputs
from .io import log, write
from .report import csv_text

WIDTH = 6


def profiles(a, excluded, vocab):
    return {
        "mobility": mobility.fit(a, excluded, vocab),
        "calendar": time_basis.fit(a, excluded, vocab),
    }


def positions(row, score, n):
    """Find up to six active alternatives per query. Do not force the label in."""
    bounds = np.searchsorted(row, np.arange(n + 1))
    size = np.diff(bounds)
    if (
        not np.isfinite(score).all()
        or size.sum() != len(score)
        or np.any(np.diff(row) < 0)
    ):
        raise ValueError("Bad sparse input")
    ranks = np.full((n, max(WIDTH, size.max(initial=0))), -np.inf, dtype=score.dtype)
    ranks[row, np.arange(len(row)) - bounds[row]] = score
    top = np.argsort(-ranks, kind="stable", axis=1)[:, :WIDTH]
    ok = top < size[:, None]
    sel = np.where(ok, top, 0) + bounds[:-1, None]
    return sel[ok], np.broadcast_to(np.arange(WIDTH), top.shape)[ok], sel


def features(a, last, vocab, model, x, row, col, base, corr):
    s = base + corr
    sel, rank, top = positions(row, s, len(last))
    r = row[sel]
    c = col[sel]
    best = s[top[r, :3]]
    cal = time_basis.predict(a, last, vocab, model["calendar"], r, c)
    geo = mobility.predict(a, last, vocab, model["mobility"], r, c)
    combined = np.column_stack([x[sel], cal, geo]).astype("f") / 16.0
    design = np.column_stack(
        (combined, rank, corr[sel], base[sel], s[sel], s[sel] - best[:, 0], best)
    )
    # Compare each alternative to the other active contenders within the query.
    cols = [
        0,
        1,
        5,
        8,
        9,
        10,
        12,
        22,
        29,
        32,
        35,
        39,
        47,
        50,
        70,
        71,
        74,
        78,
        87,
        98,
        107,
        115,
        127,
        131,
        132,
        134,
        137,
        143,
        146,
        153,
        165,
        175,
        180,
        187,
        190,
        192,
        205,
        225,
        226,
        232,
        233,
        235,
        236,
    ]
    if len(sel):
        start = np.flatnonzero(rank == 0)
        sizes = np.diff(np.r_[start, len(sel)])
        value = design[:, cols]
        mean = np.repeat(
            np.add.reduceat(value, start, axis=0) / sizes[:, None], sizes, axis=0
        )
        peak = np.repeat(np.maximum.reduceat(value, start, axis=0), sizes, axis=0)
        design = np.column_stack((design, value - mean, value - peak))
    else:
        design = np.empty((0, design.shape[1] + 2 * len(cols)), np.float64)
    if not np.isfinite(design).all():
        raise ValueError("Non-finite ranker features")
    return design, sel


def pack(model):
    """Save tensors rather than pickling the scikit-learn estimators."""
    nodes = [iteration[0].nodes for iteration in model._predictors]
    width = max(map(len, nodes))

    def table(name, dtype):
        result = np.zeros((len(nodes), width), dtype=dtype)
        for i, x in enumerate(nodes):
            result[i, : len(x)] = x[name]
        return torch.from_numpy(result)

    return dict(
        intercept=float(model._baseline_prediction.item()),
        feature=table("feature_idx", np.int64),
        threshold=table("num_threshold", np.float64),
        left=table("left", np.int64),
        right=table("right", np.int64),
        leaf=table("is_leaf", bool),
        value=table("value", np.float64),
        depth=max(int(x["depth"].max()) for x in nodes),
        width=int(model.n_features_in_),
    )


def decision(tree, x):
    if x.shape[1] != tree["width"] or not np.isfinite(x).all():
        raise ValueError("Ranker inputs inconsistent with checkpoint")
    keys = ("feature", "threshold", "left", "right", "leaf", "value")
    feat, cut, left, right, leaf, v = [tree[k].numpy() for k in keys]
    roots = (np.arange(len(feat)) * feat.shape[1])[None, :]
    feat, cut, left, right, leaf, v = [
        t.ravel() for t in (feat, cut, left, right, leaf, v)
    ]
    result = np.empty(len(x))
    for b in range(0, len(x), 1024):
        block = x[b : b + 1024]
        i = np.arange(len(block))[:, None]
        j = np.broadcast_to(roots, (len(block), roots.size))
        for _ in range(tree["depth"]):
            node = np.where(block[i, feat[j]] <= cut[j], left[j], right[j])
            j = np.where(leaf[j], j, roots + node)
        if not np.all(leaf[j]):
            raise ValueError("Invalid tree")
        result[b : b + len(block)] = tree["intercept"] + v[j].sum(1)
    return result


def boost(X, Y, iterations):
    from sklearn.ensemble import HistGradientBoostingClassifier

    if np.unique(Y).size != 2:
        raise ValueError("Not enough positive and negative examples")
    model = HistGradientBoostingClassifier(
        max_leaf_nodes=13,
        max_iter=iterations,
        max_bins=127,
        l2_regularization=1.0,
        learning_rate=0.09,
        min_samples_leaf=max(4, min(100, len(Y) // 120)),
        random_state=0,
        early_stopping=False,
    )
    model.fit(X, Y)
    bundle = pack(model)
    small = X[: min(1024, len(X))]
    np.testing.assert_allclose(
        decision(bundle, small), model.decision_function(small), rtol=0, atol=1e-10
    )
    history = [
        {
            "iteration": j,
            "train_logloss": float(
                np.logaddexp(0, np.where(Y, -z.ravel(), z.ravel())).mean()
            ),
        }
        for j, z in enumerate(model.staged_decision_function(X), 1)
    ]
    return bundle, history


def offset(x, sel, row, s, tree):
    """Adjust score gaps. Align the peaks of both inputs and leave other logits untouched."""
    d = np.zeros_like(s)
    if not len(sel):
        return d
    r = row[sel]
    starts = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
    z = decision(tree, x)
    dz = z - np.repeat(np.maximum.reduceat(z, starts), np.diff(np.r_[starts, len(z)]))
    ds = s[sel] - np.repeat(s[sel[starts]], np.diff(np.r_[starts, len(sel)]))
    d[sel] = dz - ds
    return d


@torch.inference_mode()
def local_fit(run, city, raw, cache, device, state, cfg, net):
    a, q, vocab = inputs(city, 0, raw, cache)
    stride = cfg["train_stride"]
    idx, excluded = carve(a, q, stride)
    priors = profiles(a, excluded, vocab)
    w = factors(a, vocab, excluded, cfg["rank"], cfg["iterations"])
    X, Y = [], []
    net.eval()
    seen = []
    for sub, x, row, col, mass, v, y, qi, delta in blocks(
        city, 0, raw, cache, device, state, 1, w, stride, cfg["support"]
    ):
        base = np.log(mass[v[col]]) + delta
        corr = net(torch.from_numpy(x).to(device)).cpu().numpy()
        sample, sel = features(a, qi - 1, v, priors, x, row, col, base, corr)
        X.append(sample)
        Y.append(v[col[sel]] == y[row[sel]])
        seen.extend(sub.tolist())
    if sorted(seen) != sorted(idx.tolist()):
        raise ValueError("Incomplete local Train rows")
    del priors, w
    X, Y = np.vstack(X), np.concatenate(Y)
    log(
        run,
        f"{city} | local ranker | queries {len(idx)} | examples {len(Y)} | positives {int(Y.sum())}",
    )
    tree, history = boost(X, Y, cfg["trees"])
    write(run / city / "ranker.csv", csv_text(history))
    return dict(
        tree=tree,
        history=history,
        queries=len(idx),
        examples=len(Y),
        positives=int(Y.sum()),
    )
