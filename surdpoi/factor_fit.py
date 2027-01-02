"""Fit one shared correction, with no validation or test input."""

import math
from time import monotonic

import torch

from .factor_kernel import Correction, carve, chunks, factors, inputs
from .io import dump, epoch_table, log, save
from .kernel import join, train_epoch
from .training import set_seed


def calibration_blocks(city, raw, cache, device, state, cfg):
    a, q, vocab = inputs(city, 0, raw, cache)
    stride = cfg["train_stride"]
    idx, excluded = carve(a, q, stride)
    weights = factors(a, vocab, excluded, cfg["rank"], cfg["iterations"])
    segments, parts = [], []
    for block in chunks(
        city, raw, cache, device, state, 1, weights, stride, cfg["support"]
    ):
        parts.append(block)
        if sum(len(x[-1]) for x in parts) >= 192:
            segments.append(join(parts))
            parts = []
    if parts:
        segments.append(join(parts))
    if sum(len(x[-1]) for x in segments) != len(idx):
        raise ValueError("Incomplete training data")
    return segments


def train(run, cities, raw, cache, device, state, cfg):
    set_seed(0)
    model = Correction().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    data = []
    sizes = {}
    for city in cities:
        start = monotonic()
        seg = calibration_blocks(city, raw, cache, device, state, cfg)
        sizes[city] = sum(len(x[-1]) for x in seg)
        log(run, f"{city} | Train {sizes[city]} | {monotonic() - start:.1f}s")
        data.append(seg)
    ordered = [
        b
        for _, _, b in sorted(
            ((i + 0.5) / len(blocks), j, b)
            for j, blocks in enumerate(data)
            for i, b in enumerate(blocks)
        )
    ]
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        start = monotonic()
        if epoch in (6, 9):
            opt.param_groups[0]["lr"] *= 0.4
        loss = train_epoch(model, opt, ordered, device)
        if not math.isfinite(loss):
            raise ValueError("Invalid training loss")
        history.append(
            dict(
                epoch=epoch,
                n=sum(sizes.values()),
                loss=loss,
                lr=[opt.param_groups[0]["lr"]],
                seconds=monotonic() - start,
            )
        )
        dump(run / "epochs.json", dict(correction=history))
        epoch_table(run, dict(correction=history))
        log(run, f"Shared correction | epoch {epoch} | loss {loss:.6f}")
    save(
        run / "correction.pt",
        dict(state=model.state_dict(), history=history, counts=sizes),
    )
