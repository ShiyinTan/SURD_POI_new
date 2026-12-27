"""Shared Field network. Off-support locations retain their full background mass."""

import numpy as np
import torch
from torch import nn

from surdpoi.config import RESOURCES
from surdpoi.data.events import read_events, snapshot_ids, visibility

NAMES = (RESOURCES / "columns.txt").read_text().split()
COLUMNS = {name: i for i, name in enumerate(NAMES[:104])}


def schedule(a, q):
    t = a["t"]
    if not np.all((a["slot"][q] > 0) & (t[q - 1] < t[q])):
        raise ValueError("invalid query ledger")
    return t[q], np.argsort(t, kind="stable")


def pack(x, prior, log_mass):
    # Fixed transforms, no statistics fitted on validation or test rows.
    missing = ~np.isfinite(x)
    a = np.nan_to_num(x, nan=0.0)
    a[:, COLUMNS["distance"]] *= 5
    a[:, COLUMNS["geo_first"]] *= 5
    f = np.sign(a) * np.log1p(np.abs(a))
    f[missing] = -1
    desc = np.column_stack(
        (
            np.log1p(100 * prior),
            log_mass,
            np.cos(a[:, COLUMNS["hour"]] * (np.pi / 12)),
            np.sin(a[:, COLUMNS["hour"]] * (np.pi / 12)),
            (a[:, COLUMNS["length"]] == 1),
            (a[:, COLUMNS["u_ends_rank"]] > 0),
            (a[:, COLUMNS["u_last"]] > 0),
        )
    )
    return np.clip(np.rint(16 * np.column_stack((f, desc))), -127, 127).astype("int8")


def fields(path, phase, size=128, *, use_surd=True):
    """Yield full dense masses and exact CSR nonzeros in chronological order."""
    from surdpoi.data._global_stream import Stream

    a = read_events(path)
    if a["part"].max() != phase:
        raise ValueError("wrong split isolation")
    keep, allowed, _, _ = visibility(a)
    vocab = np.flatnonzero(allowed)
    q = a["q"][keep[a["q"]] & (a["part"][a["q"]] == phase)]
    before, order = schedule(a, q)
    tape = np.column_stack([a[k] for k in ("t", "u", "p", "c", "trip", "slot", "edge")])
    index = Stream(tape, a["xyz"], order, int(a["n_train_poi"]))
    expected = np.searchsorted(a["t"][order], before, side="left")
    perm = np.argsort(before, kind="stable")
    sid = snapshot_ids(np.load(path / "cut.npy"), before)
    atoms = np.load(path / "atoms.npy", mmap_mode="r")
    for lo in range(0, len(q), size):
        r = perm[lo : lo + size]
        ids, g, x, obs, mass = index.field_batch(q[r] - 1, before[r], vocab)
        if not np.array_equal(obs, expected[r]):
            raise ValueError("strictly earlier history mismatch")
        good = allowed[ids]
        row = np.repeat(np.arange(len(r)), g)[good]
        col = vocab.searchsorted(ids[good])
        snap = sid[r[row]]
        prior = np.zeros((len(row), 26), np.float32)
        ok = snap >= 0
        if use_surd:
            prior[ok] = atoms[snap[ok], ids[good][ok]]
        feat = pack(x[good], prior, np.log(mass[row, col]))
        target = vocab.searchsorted(a["p"][q[r]])
        yield r, mass, row, col, feat, target


def compress(mass, row, col, feat, target):
    # Exact full softmax. All unmodified logits are constant in the residual
    # parameters. Sum their exp() once, including off-support labels.
    base = np.log(mass[row, col])
    label = col == target[row]
    gold = np.log(mass[np.arange(len(mass)), target])
    mass[row, col] = 0.0
    other = mass.sum(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore"):
        bg = np.log(other).astype(np.float32)
    return tuple(map(torch.from_numpy, (feat, row, base, label, gold, bg)))


def objective(net, chunk):
    x, row, base, label, gold, bg = chunk
    z = net(x)
    scores = torch.cat((bg, z + base))
    owner = torch.cat((torch.arange(len(bg), device=row.device), row))
    peak = torch.full_like(bg, -torch.inf).scatter_reduce_(0, owner, scores.detach(), "amax")
    norm = torch.zeros_like(bg).scatter_add_(0, owner, (scores - peak[owner]).exp())
    return (torch.sum(peak + norm.log() - gold) - z[label].sum()) / len(bg)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(136, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x.float() / 16).flatten()
