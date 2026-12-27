"""The shared neural field and each city's chronological PPT-17 fit."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .config import profiles
from .data.dataset import stage
from .data.history import build_city
from .io import Stage, dump, load, log, save
from .metrics import predict
from .model.field import Field, compress, fields, objective
from .model.ppt17 import PPT17

HEADER = "  City        Stage      Epoch       Loss     V@1      V@5     VN@5     Time"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def reuse_field(source, spec, out):
    """Explicit reuse for tuning local models. Never pick a Field by test scores."""
    from .config import REFERENCE, recipe_digest
    from .evaluation import field_digest
    from .io import epoch_table
    from .report import read

    meta = read(source / "run.json")
    old = meta["recipe"]
    if (
        meta.get("mode") != "train"
        or meta.get("status") != "complete"
        or set(old["cities"]) != set(spec["cities"])
        or old["seed"] != spec["seed"]
        or old["field_epochs"] != spec["field_epochs"]
        or meta.get("recipe_sha256", recipe_digest(old)) != recipe_digest(old)
    ):
        raise ValueError("Incompatible source Field. Check cohort, seed, epochs and completion.")
    n = sum(REFERENCE["cities"][c]["train_count"] for c in spec["cities"])
    epochs = spec["field_epochs"]
    rel = Path("shared/checkpoints/field")
    records = read(source / rel / "history.json")
    filename = f"{epochs:03}.pt"
    final = load(source / rel / filename)
    state = load(source / "field.pt")
    identity = field_digest(state)
    if (
        [(r["epoch"], r["n"]) for r in records] != [(e, n) for e in range(1, epochs + 1)]
        or final["epoch"] != epochs
        or field_digest(final["state"]) != identity
        or meta.get("field_id", identity) != identity
        or ((out / "field.pt").exists() and field_digest(load(out / "field.pt")) != identity)
    ):
        raise ValueError("Source Field history or weights disagree")
    dump(out / rel / "history.json", records)
    save(out / rel / filename, final)
    save(out / "field.pt", state)
    epoch_table(out / "shared", {"field": records})
    log(out, f"  Reused shared Field from {source}")
    return state


def train_shared(spec, args, *, use_surd=True):
    """Only Train files enter this shared estimator. Discard each temporary shard after fitting."""
    checkpoint = args.out / ("field.pt" if use_surd else "field_no_surd.pt")
    if not use_surd and (args.out / "shared").exists():
        raise ValueError("Train the Field control in a fresh directory")
    if checkpoint.is_file():
        return load(checkpoint)
    cities = sorted(spec["cities"])
    batches = {}
    torch.set_num_threads(3)
    with TemporaryDirectory(dir=args.out) as tmp:
        for city in cities:
            path = build_city(city, args.raw, args.out / "cache", through=0)
            blocks = batches[city] = []
            for j, (_, *values) in enumerate(fields(path, 0, use_surd=use_surd)):
                p = Path(tmp) / f"{city}_{j}.pt"
                torch.save(compress(*values), p)
                blocks.append(torch.load(p, weights_only=True, mmap=True, map_location="cpu"))
            log(args.out, f"  {city:<12}  {len(blocks):>4} training batches")
        state = fit_field(
            cities, batches, args.out, spec["field_epochs"], args.device, spec["seed"]
        )
    save(checkpoint, state)
    return state


def fit_field(cities, batches, out, epochs, device, seed):
    # Interleave cities by relative progress. Within each city, never shuffle.
    import time

    torch.manual_seed(seed)
    model = Field().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    order = sorted(
        ((i + 0.5) / len(batches[c]), c, i) for c in cities for i in range(len(batches[c]))
    )
    history = Stage(out, "shared", "field", model, opt, device, epochs)
    n = sum(len(b[-1]) for c in batches.values() for b in c)
    log(out, HEADER)
    for e in history:
        t = time.monotonic()
        if e in (6, 11):
            opt.param_groups[0]["lr"] *= 0.4
        running = 0.0
        for _, c, i in order:
            opt.zero_grad(set_to_none=True)
            loss = objective(model, tuple(v.to(device) for v in batches[c][i]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            running += loss.detach()
        history.record(e, float(running) / len(order), time.monotonic() - t, n)
    return history.read(epochs)["state"]


def optimizer(model, cfg):
    decay = float(cfg.get("weight_decay", 0.0) or 0.0)
    return torch.optim.Adam(
        [
            {"params": [p for p in model.net.parameters() if p.requires_grad]},
            {"params": [model.base, model.log_gain], "lr": cfg["stat_lr"]},
            {
                "params": list(model.controller.parameters()) if model.controller else [],
                "lr": cfg["lr"],
            },
        ],
        lr=cfg["lr"],
        weight_decay=decay,
    )


def fit_epoch(model, data, opt, cfg):
    model.train()
    losses = []
    for _, ix, b, sid, width in data.batches(data.train, cfg["batch_size"], training=True):
        opt.zero_grad(set_to_none=True)
        scores = model(b, data, ix, sid, width)
        loss = F.cross_entropy(scores, data.labels[ix])
        loss = loss + cfg["lambda_surd"] * model.regularizer(
            data.labels[ix], data.sid[ix], data.atoms, data.y[ix]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach() * len(ix))
    value = torch.stack(losses).sum().item() / len(data.train)
    if not np.isfinite(value):
        raise ValueError("nonfinite training loss")
    return value


def controller_epoch(model, train, opt, cfg):
    # Gradient only for the new residual. The frozen SURD penalty is constant.
    model.train()
    model.net.eval()
    losses = []
    for _, ix, b, sid, width in train.batches(train.rows, cfg["batch_size"], training=True):
        opt.zero_grad(set_to_none=True)
        z = model(b, train, ix, sid, width)
        loss = torch.nn.functional.cross_entropy(z, train.labels[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.controller.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach() * len(ix))
    loss = torch.stack(losses).sum().item() / len(train.rows)
    if not np.isfinite(loss):
        raise ValueError("nonfinite controller loss")
    return loss


def fit_stage(city, cfg, profile, train, val, out, static=None):
    set_seed(cfg["seed"])
    kind = profile["variant"]
    model = PPT17(profile, train.sizes, dynamic=kind == "dynamic").to(train.device)
    if static is not None:
        src = model.load_state_dict(static["state"], strict=False)
        if src.unexpected_keys or set(src.missing_keys) != {
            "controller." + k for k in model.controller.state_dict()
        }:
            raise ValueError("Incompatible static checkpoint")
        model.requires_grad_(False)
        model.controller.requires_grad_(True)
        opt = torch.optim.Adam(
            model.controller.parameters(), lr=cfg["controller_lr"], weight_decay=cfg["weight_decay"]
        )
        step, name, epochs = controller_epoch, "controller", cfg["controller_epochs"]
    else:
        opt = optimizer(model, cfg)
        step, name, epochs = fit_epoch, kind, cfg["epochs"]
    train.prepare_sparse()
    val.prepare_sparse()
    history = Stage(out.parent, city, name, model, opt, cfg["device"], epochs)
    for e in history:
        t = perf_counter()
        loss = step(model, train, opt, cfg)
        v = predict(model, val, val.rows, cfg["eval_batch_size"])
        history.record(e, loss, perf_counter() - t, len(train.rows), v, profile)
    best = history.read(history.best[1])
    if not history.compact:
        save(out / (kind + ".pt"), best)
    return best, history.records


def train_local(city, cfg, out):
    ps = profiles(city, cfg)
    first = next(iter(ps.values()))
    train, val = (stage(city, cfg, first, k) for k in (0, 1))
    states, records = {}, {}
    log(out.parent, HEADER)
    for kind, profile in ps.items():
        states[kind], records[kind] = fit_stage(
            city, cfg, profile, train, val, out, states.get("static")
        )
        dump(out / "epochs.json", records)
    return assemble(city, cfg, train, val, states)


def assemble(city, cfg, train, val, models):
    """Bundle both stages and the exact training vocabulary."""
    if train.sizes != val.sizes or not torch.equal(train.output_ids, val.output_ids):
        raise ValueError("validation vocabulary differs from training")
    ck = dict(
        city=city,
        model=cfg["model"],
        history=cfg["history"],
        models=models,
        sizes=train.sizes,
        outputs=train.output_ids.cpu(),
        train_used=len(train.rows),
        train_cache=train.path.name,
        val_cache=val.path.name,
        val_key=val.keys["validation"],
    )
    return ck
