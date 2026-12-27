"""P/C/T/L encoders, eleven cross-attention heads and sixteen trajectory blocks."""

import math
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

TIME_DIM, LOC_DIM = 6, 8

EPS = 1e-8
SOURCES = ("P", "C", "T", "L")


def _names(order):
    return tuple("".join(combo) for combo in combinations(SOURCES, order))


PAIRS = _names(2)
TRIPLES = _names(3)
QUADS = _names(4)
MULTIS = PAIRS + TRIPLES + QUADS
BLOCK_NAMES = ("base",) + SOURCES + MULTIS


def l2_normalize(v, eps=EPS):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def last_valid_index(valid):
    positions = torch.arange(valid.shape[1], device=valid.device).unsqueeze(0)
    masked = torch.where(valid, positions, torch.full_like(positions, -1))
    last = masked.max(dim=1).values
    if torch.any(last < 0):
        raise ValueError("every row needs at least one observed check-in")
    return last


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must divide into n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, key_padding):
        # key_padding True marks a padded step. Causal: a step cannot see later steps.
        # Padded queries are zeroed so they do not train the shared weights.
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        causal = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
        allowed = causal & ~key_padding[:, None, None, :]
        context = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        context = context.masked_fill(key_padding[:, None, :, None], 0)
        return self.out(context.transpose(1, 2).reshape(batch, length, -1))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if float(dropout) > 0.0 else None

    def forward(self, x, key_padding):
        attn = self.attn(x, key_padding)
        if self.drop is not None:
            attn = self.drop(attn)
        x = self.norm1(x + attn)
        ff = self.ff(x)
        if self.drop is not None:
            ff = self.drop(ff)
        x = self.norm2(x + ff)
        return x


class CausalEncoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)
        )

    def forward(self, x, key_padding):
        for layer in self.layers:
            x = layer(x, key_padding)
        return x


class SourceEncoder(nn.Module):
    """Encode four aligned streams. Count positions only over non-padding tokens."""

    def __init__(self, n_poi, n_category, d_model, n_layers, n_heads, d_ff, max_history):
        super().__init__()
        self.max_history = max_history
        self.poi = nn.Embedding(n_poi, d_model, padding_idx=0)
        self.category = nn.Embedding(n_category, d_model, padding_idx=0)
        self.time_proj = nn.Linear(TIME_DIM, d_model)
        self.loc_proj = nn.Linear(LOC_DIM, d_model)
        self.position = nn.Embedding(max_history, d_model)
        self.encoders = nn.ModuleDict(
            {name: CausalEncoder(d_model, n_layers, n_heads, d_ff, dropout=0.0) for name in SOURCES}
        )

    def forward(self, batch):
        if batch.poi.shape[1] > self.max_history:
            raise ValueError("history window too long")
        pos = self.position((batch.valid.long().cumsum(dim=1) - 1).clamp_min(0))
        tokens = {
            "P": self.poi(batch.poi) + pos,
            "C": self.category(batch.category) + pos,
            "T": self.time_proj(batch.time) + pos,
            "L": self.loc_proj(batch.loc) + pos,
        }

        padding = ~batch.valid
        return {s: self.encoders[s](tokens[s], padding) for s in SOURCES}


class CrossAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.xq = nn.Linear(d_model, d_model)
        self.xk = nn.Linear(d_model, d_model)
        self.xv = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.type_emb = nn.Embedding(len(SOURCES), d_model)
        nn.init.zeros_(self.type_emb.weight)

    def gated_context(self, q, k, context):
        match = (q * k).sum(-1, keepdim=True) / math.sqrt(self.head_dim)
        return context * (2 * torch.sigmoid(match))


def truncate_last_k(states: dict[str, torch.Tensor], valid: torch.Tensor, max_len: int):
    """Keep the last `max_len` positions of a right-aligned (left-padded) window.

    `collate_prefixes` left-pads so the most recent check-in is at the right end;
    a shared `[:, -k:]` crop therefore keeps recent steps and never empties a
    non-empty row.
    """
    if max_len is None or int(max_len) <= 0:
        return states, valid
    length = valid.shape[1]
    k = min(int(max_len), length)
    if k >= length:
        return states, valid
    return {name: tensor[:, -k:] for name, tensor in states.items()}, valid[:, -k:]


def packed_blocks(blocks, states, valid, packed):
    """11 temporal cross attentions as independent heads. No parameters are shared anew."""
    attn = blocks.seq_xattn
    b, t = valid.shape
    h, d = attn.n_heads, attn.head_dim
    seq = torch.stack([states[s] for s in SOURCES], 1)
    mask = valid[:, None, :, None].to(seq.dtype)
    weights = mask / mask.sum(2, keepdim=True).clamp_min(1)
    base = (seq * weights).sum(2).flatten(1)
    first = blocks.proj[0](base)
    proj = blocks.to_interaction
    low = torch.stack([proj[s](states[s]) for s in SOURCES], 1).tanh()
    typed = low + attn.type_emb.weight[None, :, None, :]
    # Apply each projection once per source, including bias, before summing sources.
    q_src = attn.xq(typed).unbind(1)
    kv_src = torch.cat([attn.xk(typed), attn.xv(typed)], -1).unbind(1)
    qs, kvs, sources = [], [], []
    for name in MULTIS:
        q_name = "P" if "P" in name else name[0]
        sources.append(SOURCES.index(q_name))
        qs.append(q_src[sources[-1]])
        rest = [kv_src[SOURCES.index(s)] for s in name if s != q_name]
        total = rest[0]
        for term in rest[1:]:
            total = total + term
        kvs.append(total)

    def heads(x):
        return x.reshape(b, len(MULTIS), t, h, d).transpose(2, 3).reshape(b, -1, t, d)

    q = heads(torch.stack(qs, 1))
    k, v = torch.stack(kvs, 1).chunk(2, -1)
    visible = torch.ones(t, t, dtype=torch.bool, device=q.device).tril() & valid[:, None, None, :]
    kh = heads(k)
    ctx = F.scaled_dot_product_attention(q, kh, heads(v), attn_mask=visible)
    ctx = attn.gated_context(q, kh, ctx)
    ctx = ctx.reshape(b, len(MULTIS), h, t, d).transpose(2, 3).flatten(3)
    # Mean pooling commutes with the last affine transform on nonempty rows.
    multi = attn.out((ctx * weights).sum(2))
    single = (low * weights).sum(2)
    multi = multi + single[:, sources]
    combined = torch.cat([single, multi], 1)
    w = torch.stack([p.weight for p in blocks.proj[1:]])
    bias = torch.stack([p.bias for p in blocks.proj[1:]])
    raw = torch.bmm(combined.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1) + bias
    raw = torch.cat([first[:, None], raw], 1)
    gate_w = torch.cat([g.weight for g in blocks.gate], 0)
    gate_b = torch.cat([g.bias for g in blocks.gate], 0)
    scale = 2 * torch.sigmoid((raw * gate_w).sum(2) + gate_b)
    pieces = l2_normalize(raw) * scale.unsqueeze(2)
    return list(pieces.unbind(1)), pieces.flatten(1), packed


class InteractionBlocks(nn.Module):
    """One base, four single-source blocks and all multi-source combinations."""

    def __init__(self, cfg, widths):
        super().__init__()
        self.widths = widths
        self.names = BLOCK_NAMES
        self.max_len = cfg["synergy_seq_max_len"]
        encoder_dim, interaction_dim = cfg["encoder_dim"], cfg["interaction_dim"]
        self.to_interaction = nn.ModuleDict(
            {name: nn.Linear(encoder_dim, interaction_dim) for name in SOURCES}
        )
        self.proj = nn.ModuleList()
        self.gate = nn.ModuleList()
        history_dim = encoder_dim * len(SOURCES)
        for name, width in zip(self.names, self.widths):
            in_dim = history_dim if name == "base" else interaction_dim
            self.proj.append(nn.Linear(in_dim, width))
            gate = nn.Linear(width, 1)
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
            self.gate.append(gate)

        self.seq_xattn = CrossAttention(interaction_dim, cfg["synergy_seq_heads"])

    def forward(self, states, valid):
        states, valid = truncate_last_k(states, valid, self.max_len)
        rows = torch.arange(valid.shape[0], device=valid.device)
        last = last_valid_index(valid)
        packed = torch.cat([states[name][rows, last] for name in SOURCES], dim=-1)
        return packed_blocks(self, states, valid, packed)
