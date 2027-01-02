"""Full-dictionary Kernel Field with separate historical and offline protocols."""

import hashlib

import numpy as np
import torch
from torch import nn

from .config import PARTS, REFERENCE, positive
from .data.events import read_events, snapshot_ids, visibility
from .data.history import build_city
from .data.native import build
from .evaluation import mix, top_digest
from .metrics import metrics
from .model.field import objective


class KernelField(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(187, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x.float() / 16).flatten()


def closed_trips(trip, times, past, cutoff):
    # Only the last visible observation of a trail can have expired.
    seen = np.flatnonzero(past)
    ends = np.zeros(len(trip), bool)
    if seen.size:
        last = seen[np.r_[np.diff(trip[seen]) != 0, True]]
        ends[last] = times[last] + 86400 < cutoff
    return ends


def batches(
    city, phase, raw, cache, *, folds=5, step=1, days=0, joint=False, incremental=None, support=None
):
    """Produce compressed training batches or exact dense-ranking inputs.

    Only Train provides optimization targets. With days>0 the index contains
    observations before the time bucket of the last prefix visit. The
    incremental switch is for equivalence tests on short intervals. With days=0
    it is a fixed offline Train basis, cross-fitted by whole trail on Train.
    """
    if days < 0 or folds < 2 or step < 1:
        raise ValueError("Invalid snapshot interval, fold count or stride")
    build("kernel_field")
    from .data._kernel_field import Kernel

    path = build_city(city, raw, cache, through=phase)
    a = read_events(path)
    keep, allowed, _, _ = visibility(a)
    vocab = np.flatnonzero(allowed)
    q = a["q"]
    q = q[keep[q] & (a["part"][q] == phase)]
    verify_ledger(city, phase, a, q, vocab)
    if phase and step != 1:
        raise ValueError("Subsampling evaluation is forbidden")
    if joint and phase == 0:
        # Subsample by target time. Generate features by prefix time (past snapshots),
        # then reorder them back into PPT's target chronology before optimization.
        chosen = np.argsort(a["t"][q], kind="stable")[::step]
        ix = chosen[np.argsort(a["t"][q[chosen] - 1], kind="stable")]
    else:
        ix = np.argsort(a["t"][q - 1], kind="stable")[::step]
    trip = a["trip"]
    stop = np.r_[np.diff(trip) != 0, True] & (a["part"] == 0)
    train = a["part"] == 0
    # The assignment is fixed for all epochs, independent of the network seed.
    fold = np.random.default_rng(0).integers(folds, size=trip.max() + 1)[trip]
    xyz = a["xyz"]
    tape = np.column_stack([a[k] for k in ("t", "u", "p", "c", "slot")])
    atoms = np.load(path / "atoms.npy", mmap_mode="r")
    snap = snapshot_ids(np.load(path / "cut.npy"), a["t"][q - 1])

    def fit(use, ends):
        net = Kernel(tape, xyz, np.flatnonzero(use), ends, int(a["n_train_poi"]))
        mass = net.mass()
        return net, mass, mass[vocab].sum(dtype="d")

    def stream():
        if days:
            times = a["t"]
            span = 86400 * days
            dates = (times[q[ix] - 1] // span) * span
            # Preserve sparse row order in weekly training for numerical parity
            # with the pilot. Scoring gathers by venue ID and is order independent.
            fast = (days == 1 or (phase > 0 and days <= 7)) if incremental is None else incremental
            if fast:
                index = Kernel(
                    tape, xyz, np.empty(0, np.int64), np.zeros(len(tape), np.int64),
                    int(a["n_train_poi"]),
                )
            for g in np.split(np.arange(len(ix)), np.flatnonzero(np.diff(dates)) + 1):
                cutoff = dates[g[0]]
                if fast:
                    index.advance(int(cutoff))
                    mass = index.mass()
                    state = index, mass, mass[vocab].sum(dtype="d")
                else:
                    past = times < cutoff
                    ended = closed_trips(trip, times, past, cutoff)
                    state = fit(past, ended)
                for lo in range(0, len(g), 256):
                    yield ix[g[lo : lo + 256]], state
                del state
            return
        models = (
            [fit(train & (fold != k), stop) for k in range(folds)]
            if phase == 0
            else [fit(train, stop)]
        )
        for lo in range(0, len(ix), 256):
            r = ix[lo : lo + 256]
            for k, state in enumerate(models):
                sub = r[fold[q[r]] == k] if phase == 0 else r
                if len(sub):
                    yield sub, state

    for sub, (net, mass, total) in stream():
        if support is None:
            ids, counts, x = net.predict(q[sub] - 1)
        else:
            if not days or (not phase and not joint):
                raise ValueError("Expanded features require past scoring batches")
            (ids, counts, x), original = net.expanded(q[sub] - 1, support[sub])
            starts = counts.cumsum() - counts
            added = np.arange(len(ids)) >= np.repeat(starts + original, counts)
        ok = allowed[ids]
        row = np.repeat(np.arange(len(sub)), counts)[ok]
        ids = ids[ok]
        x = x[ok]
        logs = np.log(mass[ids])
        z = snap[sub[row]]
        surd = np.zeros((len(row), 26), np.float32)
        has = z >= 0
        surd[has] = np.log1p(100 * atoms[z[has], ids[has]])
        features = np.clip(np.rint(np.column_stack((x, surd, logs)) * 16), -127, 127).astype(
            np.int8
        )
        y = a["p"][q[sub]]
        if phase == 0 and not joint:
            # Exact softmax contribution from every uncorrected class.
            rest = total - np.bincount(row, weights=mass[ids], minlength=len(sub))
            bg = np.log(np.maximum(rest, 1e-12)).astype(np.float32)
            yield tuple(
                map(torch.from_numpy, (features, row, logs, ids == y[row], np.log(mass[y]), bg))
            )
        else:
            block = (sub, features, row, ids, mass, vocab, y, q[sub])
            yield block if support is None else (*block, added[ok])


def join(parts):
    offsets = np.cumsum([0] + [len(p[-1]) for p in parts])
    return tuple(
        torch.cat([p[j] + int(offsets[i]) if j == 1 else p[j] for i, p in enumerate(parts)])
        for j in range(6)
    )


def shards(city, raw, cache, step, days=0):
    parts = []
    for p in batches(city, 0, raw, cache, step=step, days=days):
        parts.append(p)
        if len(parts) == (1 if days else 5):
            yield join(parts)
            parts = []
    if parts:
        yield join(parts)


def train_epoch(net, optimizer, shards, device):
    net.train()
    avg = 0
    n = 0
    for batch in shards:
        optimizer.zero_grad(set_to_none=True)
        val = objective(net, tuple(x.to(device) for x in batch))
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        avg += float(val.detach()) * len(batch[-1])
        n += len(batch[-1])
    return avg / n


def verify_ledger(city, phase, a, q, vocab):
    ref = REFERENCE["cities"][city]
    key = hashlib.sha256(
        str(a[PARTS[phase] + "_hash"]).encode() + q.astype("<i8").tobytes()
    ).hexdigest()
    if a["part"].max() != phase or len(q) != ref[("train_count", "val_n", "n")[phase]]:
        raise ValueError(f"{city}: phase or query count mismatch")
    if top_digest(vocab) != ref["output_ids"] or (
        phase and key != ref[("", "val_key", "test_key")[phase]]
    ):
        raise ValueError(f"{city}: vocabulary or ledger mismatch")
    if phase == 2 and (top_digest(q) != ref["q"] or top_digest(a["p"][q]) != ref["y"]):
        raise ValueError(f"{city}: test fingerprint mismatch")


def dense_top(logits, vocab):
    # Each argmax prefers the smallest training ID, including at the fifth tie.
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    idx = np.arange(len(logits))
    top = []
    for _ in range(5):
        col = logits.argmax(1)
        top.append(vocab[col])
        logits[idx, col] = -np.inf
    return np.column_stack(top)


def require_alpha(alpha):
    if (
        not positive(alpha)
        or alpha < float(np.finfo(np.float32).smallest_subnormal)
        or alpha > float(np.finfo(np.float32).max)
    ):
        raise ValueError("PPT-17 alpha must be finite and strictly positive in float32")


@torch.inference_mode()
def rank_grid(model, stream, size, device="cpu", *, ppt, alphas):
    """Share a single Kernel pass and call the paper scorer for every positive alpha."""
    if not alphas or len(set(alphas)) != len(alphas):
        raise ValueError("PPT-17 requires a nonempty grid without duplicates")
    for alpha in alphas:
        require_alpha(alpha)
    if ppt is None or ppt.ndim != 2 or ppt.shape[0] != size:
        raise ValueError("Missing or misaligned PPT-17 scores")
    model.eval()
    tops = {a: np.empty((size, 5), np.int64) for a in alphas}
    gold = np.empty(size, np.int64)
    queries = np.empty_like(gold)
    seen = np.zeros(size, np.int64)
    for ix, x, row, ids, mass, vocab, y, q in stream:
        if ppt.shape[1] != len(vocab):
            raise ValueError("PPT-17 dictionary mismatch")
        p = torch.as_tensor(ppt[ix], dtype=torch.float32, device="cpu")
        base = torch.from_numpy(np.log(mass[vocab])).expand(len(ix), -1)
        delta = model(torch.from_numpy(x).to(device)).cpu()
        col = np.searchsorted(vocab, ids)
        for alpha, top in tops.items():
            logits = mix(p, base, row, col, delta, (alpha, 1.0, 0.0))
            top[ix] = dense_top(logits.numpy(), vocab)
        gold[ix] = y
        queries[ix] = q
        np.add.at(seen, ix, 1)
    if not (seen == 1).all() or not size:
        raise ValueError("Incomplete or repeated query")
    return {a: dict(top=t, y=gold, query_index=queries, output_ids=vocab) for a, t in tops.items()}


def rank(model, stream, size, device="cpu", *, ppt, alpha):
    return rank_grid(model, stream, size, device, ppt=ppt, alphas=[alpha])[alpha]


def checked_metrics(city, arrays):
    ref = REFERENCE["cities"][city]
    for key, name in (("query_index", "q"), ("y", "y"), ("output_ids", "output_ids")):
        a = arrays[key]
        if a.dtype.kind not in "iu" or a.ndim != 1 or top_digest(a) != ref[name]:
            raise ValueError(f"{city}: bad {key}")
    top = arrays["top"]
    if (
        top.shape != (ref["n"], 5)
        or top.dtype.kind not in "iu"
        or not np.isin(top, arrays["output_ids"]).all()
        or (np.diff(np.sort(top, axis=1)) == 0).any()
    ):
        raise ValueError(f"{city}: invalid predictions")
    return dict(**metrics(arrays["y"], top), top5_sha256=top_digest(top))
