"""Full-vocabulary logits with sixteen trajectory blocks and personalized feature weights."""

import torch
from torch import nn

from surdpoi.data.dataset import DENSE, NAMES

from .encoder import InteractionBlocks, SourceEncoder, l2_normalize
from .routing import RoutedModel, SurdMoERouter, gate_vectors


def standardize(scores):
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return (scores - mean) / std


class LookupUserProvider(nn.Module):
    def __init__(self, n_users, user_dim):
        super().__init__()
        self.table = nn.Embedding(n_users, user_dim, padding_idx=0)

    def forward(self, batch):
        embedding = self.table(batch.uid)
        mask = (batch.uid != 0).to(embedding.dtype).unsqueeze(-1)
        return embedding * mask, mask


class FeatureScales(nn.Module):
    """Keep the frozen scalars so old checkpoints load with strict=True."""

    def __init__(self, cfg):
        super().__init__()
        self.repeat_decay = cfg["repeat_decay"]
        self.knn_m = cfg["knn_m"]
        self.distance_km = cfg["distance_km"]
        for name in DENSE[:7]:
            self.register_buffer("scale_" + name, torch.tensor(cfg["signal_scale_init"]))


class FrozenFusion(nn.Module):
    """Compatibility buffers for the original seven-signal head."""

    def __init__(self):
        super().__init__()
        for key in ("bal_a_raw", "bal_s_raw"):
            self.register_buffer(key, torch.tensor(0.5413248538970947))
        self.register_buffer("bal_signal_scale", torch.tensor(1.0))
        self.register_buffer("w_logits", torch.zeros(2))


class Recommender(nn.Module):
    def __init__(self, cfg, sizes):
        super().__init__()
        # Preserve the reference parameter initialization order, including the user table.
        user = LookupUserProvider(sizes["n_users"], cfg["user_dim"])
        self.user_dim = cfg["user_dim"]
        self.widths = (16,) * 16
        self.history_dim = sum(self.widths)
        self.encoder = SourceEncoder(
            sizes["n_poi_in"],
            sizes["n_category_in"],
            cfg["encoder_dim"],
            cfg["encoder_layers"],
            cfg["attention_heads"],
            cfg["ffn_dim"],
            cfg["max_history"],
        )
        self.blocks = InteractionBlocks(cfg, self.widths)
        self.user_provider = user
        self.user_gate = nn.Linear(cfg["encoder_dim"] * 4 + self.user_dim, 1)
        nn.init.zeros_(self.user_gate.weight)
        nn.init.zeros_(self.user_gate.bias)
        self.W = nn.Parameter(torch.empty(sizes["n_poi"], self.history_dim + self.user_dim))
        self.b = nn.Parameter(torch.zeros(sizes["n_poi"]))
        nn.init.normal_(self.W, std=cfg["w_init_std"])
        self.candidate_signals = FeatureScales(cfg)
        self.logit_fuse = FrozenFusion()
        self.surd_moe = SurdMoERouter(cfg["surd_moe_hidden"], cfg["surd_moe_temp"])

    def encode_query(self, batch):
        pieces, _, history = self.blocks(self.encoder(batch), batch.valid)
        trajectory = torch.cat(pieces, dim=-1)
        embedding, available = self.user_provider(batch)
        gate = 2.0 * torch.sigmoid(self.user_gate(torch.cat([history, embedding], dim=-1)))
        user = available * gate * l2_normalize(embedding)
        return torch.cat([trajectory, user], dim=-1)


class PPT17(RoutedModel):
    def __init__(self, cfg, sizes, *, dynamic):
        super().__init__(Recommender(cfg, sizes))
        self.surd_route = cfg["surd_route"]
        self.net.logit_fuse.requires_grad_(False)
        self.net.candidate_signals.requires_grad_(False)
        self.base = nn.Parameter(torch.tensor(cfg["stat_init"], dtype=torch.float32))
        if self.base.shape != (len(NAMES),):
            raise ValueError("expected 16 POI-dependent weights")
        self.log_gain = nn.Parameter(torch.tensor(float(cfg["neural_gain"])).log())
        self.register_buffer("stat_mask", torch.ones(len(NAMES)))
        self.controller = None
        if dynamic:
            hidden = cfg["controller_hidden"]
            self.controller = nn.Sequential(
                nn.Linear(self.net.history_dim + self.net.user_dim + 2, hidden),
                nn.SiLU(),
                nn.Linear(hidden, len(NAMES)),
            )
            # Start at exactly the static model.
            nn.init.zeros_(self.controller[-1].weight)
            nn.init.zeros_(self.controller[-1].bias)

    def coefficients(self, query, length):
        if self.controller is None:
            return (self.base * self.stat_mask).expand(len(length), -1)
        # query = 256 SURD-gated block coordinates plus 32 gated user coordinates.
        meta = torch.stack([length.float().log1p(), (length == 1).float()], 1)
        return (self.base + self.controller(torch.cat([query, meta], 1))) * self.stat_mask

    def forward(self, batch, data, ix, sid, width):
        a, q = self.neural_logits(batch, data, sid)
        w = self.coefficients(q, data.true_length[ix])
        if not self.training:
            batch.stat_weights = w.detach()
        z = self.log_gain.exp() * standardize(a)
        features = data.signals.features(ix, batch, width, self.net.candidate_signals)
        for name, x in features:
            j = DENSE.index(name)
            z = z + w[:, j : j + 1] * x
        s = data.signals
        same = (s.category == batch.raw_last_category) & (s.category_time < s.time[ix, None])
        z = z + w[:, 7:8] * same
        if batch.sparse_width:
            cols, bits = data.sparse.gather(batch.sparse_row, batch.sparse_width)
            x = data.sparse.decode(bits)
            extra = torch.bmm(x, w[:, len(DENSE) :, None]).squeeze(2)
            z = z.scatter_add(1, cols, extra)
        return z

    def neural_logits(self, batch, data, sid):
        net = self.net
        q = net.encode_query(batch)
        sample = None
        weights = net.W
        route = self.surd_route
        if sid >= 0:
            # At inference neither the dictionary nor its router changes within a release.
            # During fitting recompute both for every optimizer step.
            cache = (
                getattr(batch, "inference_cache", {})
                if not self.training and torch.is_inference_mode_enabled()
                else {}
            )
            key = (self, sid)
            if key in cache:
                teacher, weights = cache[key]
            else:
                weighted = data.atoms[sid + 1]
                rho = weighted.sum(1, keepdim=True)
                teacher = torch.where(rho > 0, weighted / rho.clamp_min(1e-12), data.fallback[sid])
            mean = net.surd_moe.pool_history(teacher, batch.poi, batch.valid)
            sample = net.surd_moe.route(mean)
            if key not in cache:
                if route == "both":
                    router = net.surd_moe
                    candidate = router.route(teacher.index_select(0, data.output_ids))
                    weights = gate_vectors(net.W, candidate, net.widths, net.user_dim)
                cache[key] = teacher, weights
        query = gate_vectors(q, sample, net.widths, net.user_dim)
        return torch.nn.functional.linear(query, weights, net.b), query
