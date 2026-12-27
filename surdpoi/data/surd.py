"""Jointly smoothed 26-component prior, with strictly chronological releases."""

import hashlib
from itertools import combinations

import numpy as np

SINGLE_AXES = ((0,), (1,), (2,), (3,))
MULTI_AXES = tuple(a for k in (2, 3, 4) for a in combinations(range(4), k))


def hash_embed(key, dim, seed):
    digest = hashlib.sha256(f"{seed}|{key}".encode()).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], "little"))
    vector = rng.normal(size=int(dim)).astype(np.float64)
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return vector
    return vector / norm


def kmeans(points, k, n_iter, seed):
    rng = np.random.RandomState(seed)
    n, dim = points.shape
    if n == 0:
        raise ValueError("k-means needs at least one row")
    k = int(k)
    if k < 1:
        raise ValueError("n_clusters must be positive")
    centers = np.empty((k, dim), np.float64)
    take = rng.choice(n, size=min(k, n), replace=False)
    centers[: take.size] = points[take]
    if take.size < k:
        centers[take.size :] = points[rng.randint(0, n, size=k - take.size)]
    labels = np.full(n, -1, np.int64)
    for _ in range(int(n_iter)):
        distance = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        new_labels = distance.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            chosen = labels == j
            if np.any(chosen):
                centers[j] = points[chosen].mean(axis=0)
    return centers, labels


def information(y, state, support, alpha):
    """KL(r_y || m) with the unobserved cells included analytically."""
    n = len(support)
    size = int(state.max()) + 1
    key, count = np.unique(y * size + state, return_counts=True)
    p, s = np.divmod(key, size)
    prob = np.bincount(state, minlength=size) / len(y)
    freq = support / len(y)
    den = np.maximum(support + alpha, 1)
    beta = alpha / den
    m = (freq @ beta) * prob + np.bincount(s, weights=freq[p] * count / den[p], minlength=size)
    bg = beta[p] * prob[s]
    obs = bg + count / den[p]
    delta = obs * np.log2(obs / m[s])
    base = np.zeros(n)
    if alpha:
        valid = prob > 0
        base = beta * (np.log2(beta) + prob[valid] @ np.log2(prob[valid] / m[valid]))
        delta -= bg * np.log2(bg / m[s])
    result = np.maximum(0, base + np.bincount(p, weights=delta, minlength=n))
    result[support == 0] = 0
    return result


def compact_prior(y, codes, n, cfg):
    """Return 26 weighted atoms per POI and the fallback distribution."""
    support = np.bincount(y, minlength=n)
    cols = []
    for axes in SINGLE_AXES + MULTI_AXES:
        state = codes[:, axes[0]].copy()
        for axis in axes[1:]:
            state = state * cfg["n_clusters"] + codes[:, axis]
        cols.append(information(y, state, support, 1.0))
    info = np.stack(cols, 1)
    rows = np.arange(n)
    atoms = np.zeros((n, 26))
    col = np.zeros(16, dtype=int)
    for i, axes in enumerate(SINGLE_AXES + MULTI_AXES):
        col[sum(1 << j for j in axes)] = i
    live = np.full(n, 15, dtype=int)
    order = np.argsort(info[:, :4], kind="stable", axis=1)
    last = 0
    for idx in order.T:
        nxt = info[rows, idx]
        atoms[rows, col[live]] = nxt - last
        live -= 1 << idx
        last = nxt
    for lo, hi in ((4, 10), (10, 14), (14, 15)):
        for idx in np.argsort(info[:, lo:hi], kind="stable", axis=1).T + lo:
            nxt = info[rows, idx]
            atoms[rows, idx + 11] = np.maximum(0, nxt - last)
            last = np.maximum(last, nxt)
        last = info[:, lo:hi].max(1)
    total = atoms.sum(1)
    ok = (support > 0) & (info[:, -1] > 0) & (total > 0)
    avg = (support * ok) @ atoms
    avg /= max(avg.sum(), 1e-30)
    shrink = support / (support + cfg["kappa_n"])
    weight = shrink * info[:, -1] / (info[:, -1] + cfg["kappa_I"])
    raw = atoms / np.where(ok, total, 1)[:, None]
    teacher = shrink[:, None] * raw + (1 - shrink[:, None]) * avg
    weighted = (teacher * (weight * ok)[:, None]).astype(np.float32)
    return weighted, avg.astype(np.float32)


CFG = dict(n_clusters=8, kappa_n=10.0, kappa_I=0.5, surd_prior_improved=True)


def sources(a):
    # Match prefix_arrays: local time and coordinate-only step features.
    t = a["t"]
    same = a["slot"] > 0
    for raw, index, seed in [(a["raw_poi"], a["p"], 0), (a["raw_cat"][a["c"]], a["c"], 1)]:
        keys, first = np.unique(index, return_index=True)
        z = np.empty((keys.max() + 1, 8))
        for k, i in zip(keys, first):
            key = raw[i] if seed == 0 or raw[i] else "UNK"
            z[k] = hash_embed(key, 8, seed)
        yield z[index]
    hour = t % 86400 * (2 * np.pi / 86400)
    dow = (t // 86400 + 3) % 7 * (2 * np.pi / 7)
    gap = np.where(same, t - np.roll(t, 1), 0)
    yield np.column_stack(
        (np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow), np.log1p(gap / 3600), same)
    )
    xyz = a["xyz"]
    good = np.isfinite(xyz[:, 0])
    last = np.roll(xyz, 1, axis=0)
    use = same & good & np.roll(good, 1)
    d = np.linalg.norm(xyz - last, axis=1)
    km = 12742 * np.arcsin(np.clip(d / 2, 0, 1))
    east = last[:, 0] * xyz[:, 1] - last[:, 1] * xyz[:, 0]
    north = xyz[:, 2] - last[:, 2] * (last * xyz).sum(1)
    hyp = np.hypot(east, north)
    live = use & (d > 0) & (hyp > 0)
    inv = np.divide(1.0, hyp, out=np.zeros_like(hyp), where=live)
    yield np.nan_to_num(
        np.column_stack((xyz, np.where(use, np.log1p(km), 0), east * inv, north * inv, good, use))
    )


def summary(x, slot, idx, step):
    # Last, exponentially weighted mean, ordinary mean and log length.
    # idx is an ARRIVAL, so the latest allowed prefix row is idx - 1.
    count = np.minimum(slot[idx], 50)
    total = np.zeros((len(idx), x.shape[1]))
    decayed = np.zeros_like(total)
    for age in range(int(count.max())):
        j = np.flatnonzero(count > age)
        z = x[idx[j] - age - 1].copy()
        if step:
            z[count[j] == age + 1, 4 if step == 1 else 3 : 6] = 0.0
            if step == 2:
                z[count[j] == age + 1, 7] = 0.0
        total[j] += z
        decayed[j] += z * (0.5**age)
    last = x[idx - 1].copy()
    if step:
        last[count == 1, 4 if step == 1 else 3 : 6] = 0.0
        if step == 2:
            last[count == 1, 7] = 0.0
    return np.column_stack(
        (last, decayed / (2 - 2 * 0.5 ** count[:, None]), total / count[:, None], np.log1p(count))
    )


def codes_for_history(a, idx, warmup):
    result = np.empty((len(idx), 4), dtype=np.int64)
    for d, x in enumerate(sources(a)):
        z = summary(x, a["slot"], idx, max(0, d - 1))
        sample = z[:warmup]
        mu = sample.mean(0)
        std = np.maximum(sample.std(0), 1e-6)
        centers, _ = kmeans((sample - mu) / std, CFG["n_clusters"], 15, d)
        for j in range(0, len(idx), 10000):
            batch = (z[j : j + 10000] - mu) / std
            dist = ((batch[:, None, :] - centers[None, :, :]) ** 2).sum(2)
            result[j : j + len(batch), d] = dist.argmin(1)
        del z
    return result


def priors(a, start=256):
    # No use of the eventual stream size to schedule a release. Each snapshot
    # includes every earlier transition through a WHOLE timestamp bucket.
    eligible = a["valid"] & a["edge"]
    idx = np.flatnonzero(eligible)
    idx = idx[np.argsort(a["t"][idx], kind="stable")]
    t = a["t"][idx]
    if len(idx) < start:
        return
    warmup = np.searchsorted(t, t[start - 1], side="right")
    codes = codes_for_history(a, idx, warmup)
    y = a["p"][idx]
    n = int(a["n_train_poi"])
    while start <= len(t):
        end = np.searchsorted(t, t[start - 1], side="right")
        teacher, fallback = compact_prior(y[:end], codes[:end], int(y[:end].max()) + 1, CFG)
        atoms = np.zeros((n, 26), np.float32)
        atoms[: len(teacher[:n])] = teacher[:n]
        yield int(t[end - 1]), atoms, fallback
        start = (end * 3 + 1) // 2
