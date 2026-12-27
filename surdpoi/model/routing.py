"""Per-POI information profiles. The router shares weights across both sides."""

import torch
from torch import nn

from .encoder import MULTIS, PAIRS, SOURCES, TRIPLES


def gate_vectors(x, omega, widths, user_dim):
    """Apply per-block gates to vectors, preserving the untied user coordinates."""
    if omega is None:
        return x
    hist, user = x.split((sum(widths), user_dim), dim=-1)
    if len(set(widths)) == 1:
        hist = (hist.unflatten(-1, (len(widths), widths[0])) * omega.unsqueeze(-1)).flatten(-2)
    else:
        hist = torch.cat(
            [part * omega[..., i : i + 1] for i, part in enumerate(hist.split(widths, -1))], -1
        )
    return torch.cat((hist, user), dim=-1)


def _source_pair_indices():
    """Map each MULTIS name → unordered pairs of indices into the 15 π slots (0..3 singles)."""
    source_index = {name: i for i, name in enumerate(SOURCES)}
    # π layout: 0..3 = P,C,T,L ; 4.. = MULTIS aligned but Red uses only single π_i
    out = []
    for name in MULTIS:
        idxs = [source_index[ch] for ch in name]
        pairs = []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                pairs.append((idxs[a], idxs[b]))
        order = 2 if name in PAIRS else 3 if name in TRIPLES else 4
        denom = {2: 1, 3: 3, 4: 6}[order]
        out.append((pairs, denom))
    return out


def teacher_lookup(atoms, sid, ids):
    # atoms[0] is a zero sentinel. No clamping of an unknown ID to a real teacher.
    ok = (ids >= 0) & (ids < atoms.shape[1]) & (sid[:, None] >= 0)
    data = atoms[sid[:, None] + 1, ids.masked_fill(~ok, 0)] * ok[..., None]
    reliability = data.sum(-1, keepdim=True)
    return data / reliability.clamp_min(1e-12), reliability


class SurdMoERouter(nn.Module):
    def __init__(self, hidden, temperature):
        super().__init__()
        self.temperature = temperature
        self.mlp = nn.Sequential(nn.Linear(26, hidden), nn.ReLU(), nn.Linear(hidden, 16))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def pool_history(self, teacher, poi, valid):
        ids = (poi.long() - 2).clamp(0, teacher.shape[0] - 1)
        rows = teacher.index_select(0, ids.reshape(-1)).view(*ids.shape, teacher.shape[-1])
        mask = ((poi >= 2) & valid.bool()).unsqueeze(-1).to(rows.dtype)
        return (rows * mask).sum(1) / mask.sum(1).clamp_min(1.0)

    def route(self, s):
        return torch.softmax(self.mlp(s.float()) / self.temperature, dim=-1) * 16.0


class RoutedModel(nn.Module):
    """Compute unique/synergy alignment and redundancy penalties on the output dictionary."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        pairs = torch.triu_indices(4, 4, offset=1)
        weights = torch.zeros(6, 11)
        for i, (edges, denom) in enumerate(_source_pair_indices()):
            for edge in edges:
                weights[pairs.T.tolist().index(list(edge)), i] = 1 / denom
        self.register_buffer("pairs", pairs)
        self.register_buffer("red_weights", weights)

    def regularizer(self, labels, sid, atoms, raw_labels=None):
        # Same U/S KL and Red penalty, averaged per example because sid can differ by row.
        ids = labels if raw_labels is None else raw_labels
        teacher, weight = teacher_lookup(atoms, sid, ids[:, None])
        t = teacher.squeeze(1)
        w = self.net.W[labels, : self.net.history_dim].reshape(len(labels), 16, -1)
        norms = w[:, 1:].norm(dim=2) + 1e-8
        pi = norms / norms.sum(-1, keepdim=True)
        us = torch.cat([t[:, :4], t[:, 15:]], 1)
        target = us / us.sum(-1, keepdim=True).clamp_min(1e-8)
        kl = (us * (target.clamp_min(1e-8).log() - pi.clamp_min(1e-8).log())).sum(1)
        pairs = pi[:, self.pairs[0]] * pi[:, self.pairs[1]]
        red = ((pairs @ self.red_weights) * t[:, 4:15]).sum(1)
        return ((kl + red) * weight.flatten()).mean()
