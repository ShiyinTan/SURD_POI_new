"""Left-padded trajectory inputs and per-release batches."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from surdpoi.config import PARTS


@dataclass
class Batch:
    """Left-padded history. The query itself is kept outside the input."""

    poi: torch.Tensor
    category: torch.Tensor
    time: torch.Tensor
    loc: torch.Tensor
    valid: torch.Tensor
    uid: torch.Tensor


def prefix_features(a):
    """Vectorized equivalent of prefix_arrays in local civil time, before left padding."""
    t, xyz = a["t"], a["xyz"]
    hour = t % 86400 * (2 * np.pi / 86400)
    dow = (t // 86400 + 3) % 7 * (2 * np.pi / 7)
    same = a["slot"] > 0
    gap = np.where(same, t - np.roll(t, 1), 0)
    clock = np.column_stack(
        [np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow), np.log1p(gap / 3600), same]
    )
    prev = np.roll(xyz, 1, axis=0)
    good = np.isfinite(xyz).all(1)
    use = same & good & np.roll(good, 1)
    chord = np.linalg.norm(xyz - prev, axis=1)
    km = 12742 * np.arcsin(np.clip(chord / 2, 0, 1))
    east = prev[:, 0] * xyz[:, 1] - prev[:, 1] * xyz[:, 0]
    north = xyz[:, 2] - prev[:, 2] * (prev * xyz).sum(1)
    norm = np.hypot(east, north)
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=use & (norm > 0) & (chord > 0))
    loc = np.column_stack([xyz, np.where(use, np.log1p(km), 0), east * inv, north * inv, good, use])
    return np.nan_to_num(np.column_stack([clock, loc])).astype("f")


class PrefixRows:
    """Shared histories and prior tensors, independent of the output vocabulary."""

    def load_prefix(self, path, a, q, city, device, max_history, *, phase=None):

        self.city, self.device, self.max_history = city, device, max_history
        self.q = torch.as_tensor(q, device=device)
        self.part = a["part"][q]
        self.length = np.minimum(a["slot"][q], max_history)
        self.time = a["t"][q]
        self.q_np = q
        self.val = np.flatnonzero(self.part == 1)
        self.test = np.flatnonzero(self.part == 2)
        if (
            not np.any(self.part == (0 if phase is None else phase))
            or np.any(self.length < 1)
            or np.any(a["t"][q - 1] >= self.time)
        ):
            raise ValueError("empty phase or invalid history")
        self.y = torch.as_tensor(a["p"][q], device=device)
        v = int(a["n_train_poi"])
        users = int(a["n_train_user"])
        self.sizes = dict(
            n_poi_in=v + 2, n_poi=v, n_users=users + 1, n_category_in=int(a["c"].max()) + 3
        )
        # Input 0=pad, 1=unknown. Output IDs are zero-based.
        self.poi = torch.as_tensor(np.where(a["p"] < v, a["p"] + 2, 1), device=device)
        self.cat = torch.as_tensor(a["c"] + 2, device=device)
        self.uid = torch.as_tensor(
            np.where(a["u"][q - 1] < users, a["u"][q - 1] + 1, 0), device=device
        )
        self.features = torch.as_tensor(prefix_features(a), device=device)
        self.lengths = torch.as_tensor(self.length, device=device)
        self.keys = {
            p: hashlib.sha256(
                str(a[p + "_hash"]).encode() + q[self.part == k].astype("<i8").tobytes()
            ).hexdigest()
            for k, p in enumerate(PARTS)
            if k > 0
        }
        table = np.load(path / "atoms.npy", mmap_mode="r")
        self.atoms = torch.zeros((len(table) + 1, v, 26), device=device)
        self.atoms[1:].copy_(torch.from_numpy(np.array(table)))

    def batches(self, rows, size, training=False):
        # Keep Train chronological. Evaluation can bucket by length, restoring original order.

        order = np.argsort((self.time if training else self.length)[rows], kind="stable")
        for start in range(0, len(order), size):
            local = order[start : start + size]
            r = rows[local]
            width = int(self.length[r].max())
            ix = torch.as_tensor(r, device=self.device)
            age = torch.arange(width, 0, -1, device=self.device)[None, :]
            valid = age <= self.lengths[ix, None]
            idx = (self.q[ix, None] - age).masked_fill(~valid, 0)
            poi = self.poi[idx].masked_fill(~valid, 0)
            cat = self.cat[idx].masked_fill(~valid, 0)
            data = self.features[idx].masked_fill(~valid[..., None], 0)
            # Clear step features on the first retained event even after truncation.
            first = age == self.lengths[ix, None]
            data[:, :, 4:6].masked_fill_(first[..., None], 0)
            data[:, :, 9:12].masked_fill_(first[..., None], 0)
            data[:, :, 13].masked_fill_(first, 0)
            batch = Batch(
                poi,
                cat,
                data[:, :, :6],
                data[:, :, 6:],
                valid,
                self.uid[ix],
            )
            yield local, ix, batch
