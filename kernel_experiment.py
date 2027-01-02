"""Train, freeze, replay and independently audit a cross-city Kernel Field."""

import argparse
import math
from tempfile import TemporaryFile
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from surdpoi import catalog
from surdpoi.config import (
    REFERENCE,
    ROOT,
    SOURCES,
    positive,
    profiles,
    read_yaml,
    recipe,
    settings,
)
from surdpoi.data.download import fetch_missing
from surdpoi.data.native import build
from surdpoi.evaluation import backbone, field_digest, validate_checkpoint, top_digest
from surdpoi.io import atomic, dump, epoch_table, load, log, save
from surdpoi.kernel import (
    KernelField,
    batches,
    checked_metrics,
    rank,
    rank_grid,
    require_alpha,
    shards,
    train_epoch,
)
from surdpoi.metrics import metrics
from surdpoi.provenance import snapshot
from surdpoi.report import read
from surdpoi.training import train_local


def validate(cfg):
    if set(cfg) != {
        "protocol",
        "days",
        "seed",
        "lr",
        "epochs",
        "decay_at",
        "validate_at",
        "stride",
        "ppt_grid",
    }:
        raise ValueError("Unexpected kernel config keys")
    if (
        cfg["protocol"] not in ("past", "offline")
        or type(cfg["days"]) != int
        or cfg["days"] < 0
        or (cfg["days"] == 0) != (cfg["protocol"] == "offline")
    ):
        raise ValueError("Specify positive snapshot days for past and zero for offline")
    epochs = cfg["epochs"]
    if (
        type(epochs) != int
        or epochs < 1
        or type(cfg["seed"]) != int
        or cfg["seed"] < 0
        or not positive(cfg["lr"])
    ):
        raise ValueError("Invalid optimization schedule")
    for key in ("decay_at", "validate_at"):
        a = cfg[key]
        if (
            not isinstance(a, list)
            or not all(type(k) == int and 1 <= k <= epochs for k in a)
            or sorted(set(a)) != a
        ):
            raise ValueError(f"Invalid {key}")
    if epochs not in cfg["validate_at"]:
        raise ValueError("Validate at the final epoch")
    if (
        not isinstance(cfg["stride"], dict)
        or not cfg["stride"]
        or any(c not in SOURCES or type(s) != int or s < 1 for c, s in cfg["stride"].items())
    ):
        raise ValueError("Invalid city or training stride")
    if not isinstance(cfg["ppt_grid"], dict) or set(cfg["ppt_grid"]) != set(cfg["stride"]):
        raise ValueError("Each city requires PPT-17. Recalibrate legacy runs with --recalibrate.")
    for grid in cfg["ppt_grid"].values():
        if not isinstance(grid, list) or not grid:
            raise ValueError("PPT-17 needs at least one positive alpha per city")
        for a in grid:
            require_alpha(a)
        if len(set(grid)) != len(grid):
            raise ValueError("Repeated PPT-17 alpha")
    return cfg


def quality(m):
    return m["acc1"], m["ndcg5"], m["acc5"]


def selection(history):
    return max((r for r in history if r.get("validation")), key=lambda r: quality(r["validation"]))[
        "epoch"
    ]


def score_local(city, raw, cache, device, local, phase):
    build()
    args = dict(local["parameters"], device=device, raw=str(raw), cache=str(cache))
    # A process-private, automatically removed score matrix keeps RAM bounded.
    cache.mkdir(exist_ok=True, parents=True)
    with TemporaryFile(dir=cache) as tmp:
        data, scores = backbone(city, args, local["checkpoint"], phase, score_file=tmp)
    ref = REFERENCE["cities"][city]
    if data.keys[("", "validation", "test")[phase]] != ref["val_key" if phase == 1 else "test_key"]:
        raise ValueError("PPT ledger mismatch")
    if top_digest(data.output_ids.cpu().numpy()) != ref["output_ids"]:
        raise ValueError("PPT-17 dictionary mismatch")
    return scores.numpy()


def tune(model, stream, city, device, grid, ppt):
    arrays = rank_grid(
        model, stream, REFERENCE["cities"][city]["val_n"], device, ppt=ppt, alphas=grid
    )
    return [dict(alpha=a, **metrics(z["y"], z["top"])) for a, z in arrays.items()]


def save_history(run, city, history, local=None):
    stages = {**(local or {}).get("epochs", {}), "kernel": history}
    dump(run / city / "epochs.json", stages)
    epoch_table(run / city, stages)


def fit(cfg, raw, cache, run, device):
    train, valid = {}, {}
    locals_by_city, ppt = {}, {}
    build()
    for c in cfg["stride"]:
        args = settings(recipe(), c, device, raw, run)
        args["cache"] = str(cache)
        args["seed"] = cfg["seed"]
        ck = train_local(c, args, run / c)
        local = locals_by_city[c] = dict(
            checkpoint=ck,
            epochs=read(run / c / "epochs.json"),
            parameters={k: v for k, v in args.items() if k not in ("cache", "raw", "device")},
        )
        ppt[c] = score_local(c, raw, cache, device, local, 1)
    torch.manual_seed(cfg["seed"])
    for city, step in cfg["stride"].items():
        train[city] = list(shards(city, raw, cache, step, days=cfg["days"]))
        valid[city] = list(batches(city, 1, raw, cache, days=cfg["days"]))
        log(run, f"{city}  {sum(len(b[-1]) for b in train[city])} training examples")
    ordered = [
        b
        for _, _, _, b in sorted(
            ((i + 0.5) / len(blocks), city, i, b)
            for city, blocks in train.items()
            for i, b in enumerate(blocks)
        )
    ]
    n = sum(len(b[-1]) for b in ordered)
    model = KernelField().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    history = {city: [] for city in train}
    weights = {}
    for epoch in range(1, cfg["epochs"] + 1):
        if epoch == 16:
            opt.state.clear()  # Reset Adam moments at the refinement stage.
        if epoch in cfg["decay_at"]:
            opt.param_groups[0]["lr"] *= 0.45
        start = monotonic()
        loss = train_epoch(model, opt, ordered, device)
        elapsed = monotonic() - start
        log(run, f"Epoch {epoch:2d}  shared NLL {loss:.6f}")
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        save(run / "checkpoints" / f"{epoch:03}.pt", state)
        if epoch in cfg["validate_at"]:
            weights[epoch] = state
        for city, h in history.items():
            rec = dict(epoch=epoch, loss=loss, n=n, lr=[opt.param_groups[0]["lr"]], seconds=elapsed)
            h.append(rec)
            if epoch in cfg["validate_at"]:
                rec["grid"] = tune(
                    model, valid[city], city, device, cfg["ppt_grid"][city], ppt[city]
                )
                rec["validation"] = m = max(rec["grid"], key=quality)
                rec["best_epoch"] = selection(h)
                log(run, f"  {city:15}  val Acc@1 {100 * m['acc1']:.3f}")
            elif epoch > 1:
                rec["best_epoch"] = h[-2].get("best_epoch")
            save_history(run, city, h, locals_by_city[city])
    return freeze(cfg, history, weights, locals_by_city)


def freeze(cfg, history, weights, locals_by_city):
    chosen = {c: selection(h) for c, h in history.items()}
    return dict(
        recipe=cfg,
        history=history,
        chosen=chosen,
        local=locals_by_city,
        states={e: weights[e] for e in sorted(set(chosen.values()))},
    )


def check_local(city, local):
    model = local["checkpoint"]
    params = local["parameters"]
    ref = REFERENCE["cities"][city]
    validate_checkpoint(city, params, model, profiles(city, params))
    if (
        model["val_key"] != ref["val_key"]
        or model["train_used"] != ref["train_count"]
        or top_digest(model["outputs"].cpu().numpy()) != ref["output_ids"]
        or not torch.equal(model["models"]["dynamic"]["state"]["stat_mask"], torch.ones(16))
    ):
        raise ValueError(f"{city}: incompatible PPT-17 model")


def verify_checkpoint(ck):
    cfg = validate(ck["recipe"])
    cities = set(cfg["stride"])
    if set(ck["chosen"]) != cities or set(ck["history"]) != cities:
        raise ValueError("Invalid checkpoint cohort")
    n = sum(
        math.ceil(REFERENCE["cities"][c]["train_count"] / step) for c, step in cfg["stride"].items()
    )
    if set(ck["local"]) != cities:
        raise ValueError("Missing local model")
    locked = ck.get("calibration")
    if locked is not None and (
        set(locked) != cities
        or any(
            ck["chosen"][c] != locked[c]["epoch"]
            or field_digest(ck["states"][ck["chosen"][c]]) != locked[c]["field_id"]
            for c in cities
        )
    ):
        raise ValueError("Recalibration changed the frozen field")
    for c, h in ck["history"].items():
        expected = [locked[c]["epoch"]] if locked else cfg["validate_at"]
        for r in h:
            if r.get("validation"):
                require_alpha(r["validation"]["alpha"])
                for v in r["grid"]:
                    require_alpha(v["alpha"])
                    if v["n"] != REFERENCE["cities"][c]["val_n"]:
                        raise ValueError("Validation count mismatch")
            if r.get("validation") and (
                [m["alpha"] for m in r["grid"]] != cfg["ppt_grid"][c]
                or max(r["grid"], key=quality) != r["validation"]
            ):
                raise ValueError("Invalid validation weight")
        if (
            [r["epoch"] for r in h] != list(range(1, cfg["epochs"] + 1))
            or [r["epoch"] for r in h if r.get("validation")] != expected
            or any(
                r["n"] != n
                or not math.isfinite(r["loss"])
                or (r.get("validation") and r["validation"]["n"] != REFERENCE["cities"][c]["val_n"])
                for r in h
            )
            or selection(h) != ck["chosen"][c]
        ):
            raise ValueError(f"{c}: invalid history or epoch")
    if set(ck["states"]) != set(ck["chosen"].values()):
        raise ValueError("Unexpected state keys")
    for state in ck["states"].values():
        KernelField().load_state_dict(state)
    hashes = {str(e): field_digest(state) for e, state in ck["states"].items()}
    for c, local in ck["local"].items():
        model = local["checkpoint"]
        check_local(c, local)
        hashes[c] = field_digest(model["models"]["dynamic"]["state"])
    return hashes


def evaluate(run, ck, city, raw, cache, device, *, ppt_scores=None, ppt_seconds=0.0):
    """Support comparing frozen field variants with a single shared PPT-17 pass."""
    cfg = ck["recipe"]
    key = "kernel_" + cfg["protocol"]
    epoch = ck["chosen"][city]
    ref = REFERENCE["cities"][city]
    folder = run / city
    local = ck["local"][city]
    save_history(run, city, ck["history"][city], local)
    check_local(city, local)
    val = ck["history"][city][epoch - 1]["validation"]
    alpha = val["alpha"]
    require_alpha(alpha)
    model = KernelField().to(device)
    state = ck["states"][epoch]
    model.load_state_dict(state)
    start = monotonic()
    stream = batches(city, 2, raw, cache, days=cfg["days"])
    if ppt_scores is None:
        ppt_scores = score_local(city, raw, cache, device, local, 2)
    a = rank(model, stream, ref["n"], device, ppt=ppt_scores, alpha=alpha)
    elapsed = monotonic() - start + ppt_seconds
    with atomic(folder / "predictions.npz") as tmp, tmp.open("wb") as f:
        np.savez_compressed(f, **a)
    with np.load(folder / "predictions.npz") as z:
        m = checked_metrics(city, z)
    report = dict(
        city=city,
        branch=key,
        epochs={"kernel": epoch},
        field_id=field_digest(state),
        train_count=ref["train_count"],
        used_train=math.ceil(ref["train_count"] / cfg["stride"][city]),
        dictionary=ref["dictionary"],
        val_key=ref["val_key"],
        test_key=ref["test_key"],
        validation=val,
        sthgcn=ref["sthgcn"],
        alpha=alpha,
        beta=1.0,
        ppt_epochs={k: v["epoch"] for k, v in local["checkpoint"]["models"].items()},
        ppt_id=field_digest(local["checkpoint"]["models"]["dynamic"]["state"]),
        test=m,
        eval_s=elapsed,
    )
    dump(folder / "report.json", report)
    catalog.publish(run, city, verified={"results": {key: dict(**m, params=[alpha, 1.0, 0.0])}})
    log(
        run,
        f"{city:15}  test  {m['hits1']}/{m['n']}   {m['acc1'] * 100:.3f} / {m['acc5'] * 100:.3f} / {m['ndcg5'] * 100:.3f}",
    )


def audit(run):
    ck = load(run / "kernel.pt")
    hashes = verify_checkpoint(ck)
    protocol = read(run / "protocol.json")
    if protocol["fit_only"]:
        raise ValueError("No test run in a fit-only checkpoint")
    if (
        hashes != protocol["hashes"]
        or ck["recipe"] != protocol["recipe"]
        or ck["chosen"] != protocol["chosen"]
    ):
        raise ValueError("Checkpoint mismatch")
    for c in protocol["cities"]:
        folder = run / c
        with np.load(folder / "predictions.npz") as z:
            m = checked_metrics(c, z)
        info = read(folder / "report.json")
        epoch = ck["chosen"][c]
        if (
            m != info["test"]
            or info["city"] != c
            or info["epochs"] != {"kernel": epoch}
            or hashes[str(epoch)] != info["field_id"]
            or info["sthgcn"] != REFERENCE["cities"][c]["sthgcn"]
            or info["validation"] != ck["history"][c][epoch - 1]["validation"]
            or info["alpha"] != info["validation"]["alpha"]
            or info["beta"] != 1.0
            or info["ppt_id"] != hashes[c]
            or info["ppt_epochs"]
            != {k: v["epoch"] for k, v in ck["local"][c]["checkpoint"]["models"].items()}
            or read(folder / "epochs.json")
            != {**ck["local"][c]["epochs"], "kernel": ck["history"][c]}
        ):
            raise ValueError(f"{c}: invalid scores, history or epoch")
        print(f"{c}  OK  {m['hits1']}/{m['n']}")


def previous_run(source, ppt_from):
    """Import only model weights and training histories. Never read old test rankings."""
    old = load(source / "kernel.pt")
    meta = read(source / "protocol.json")
    if old["recipe"] != meta["recipe"] or old["chosen"] != meta["chosen"]:
        raise ValueError("Source kernel metadata mismatch")
    protocol = old["recipe"]["protocol"]
    if protocol not in ("past", "offline"):
        raise ValueError("Unknown source protocol")
    cfg = validate(read_yaml(ROOT / f"configs/kernel_{protocol}.yaml"))
    if any(old["recipe"].get(k) != v for k, v in cfg.items() if k != "ppt_grid"):
        raise ValueError("Only the fusion grid may change for recalibration")
    local = {}
    locked = {}
    for city in cfg["stride"]:
        e = old["chosen"][city]
        identity = field_digest(old["states"][e])
        if (
            identity != meta["hashes"][str(e)]
            or selection(old["history"][city]) != e
            or e not in cfg["validate_at"]
        ):
            raise ValueError(f"{city}: source field mismatch")
        locked[city] = dict(epoch=e, field_id=identity)
        if city in old["local"]:
            item = old["local"][city]
            if (
                field_digest(item["checkpoint"]["models"]["dynamic"]["state"])
                != meta["hashes"][city]
            ):
                raise ValueError("Source PPT-17 mismatch")
        elif ppt_from is not None and (ppt_from / city / "best.pt").is_file():
            folder = ppt_from / city
            args = read(folder / "effective.json")["config"]
            item = dict(
                checkpoint=load(folder / "best.pt"),
                epochs=read(folder / "epochs.json"),
                parameters={k: v for k, v in args.items() if k not in ("cache", "raw", "device")},
            )
        else:
            raise ValueError(
                f"{city}: missing PPT-17. Supply --ppt-from with best.pt, effective.json and epochs.json"
            )
        check_local(city, item)
        local[city] = item
    return cfg, old, local, locked


def calibrate_city(cfg, old, city, local, raw, cache, device, *, ppt=None):
    """The old epoch is fixed. The positive grid is selected only on validation."""
    e = old["chosen"][city]
    h = [{k: r[k] for k in ("epoch", "loss", "lr", "n", "seconds")} for r in old["history"][city]]
    model = KernelField().to(device)
    model.load_state_dict(old["states"][e])
    if ppt is None:
        ppt = score_local(city, raw, cache, device, local, 1)
    stream = batches(city, 1, raw, cache, days=cfg["days"])
    grid = tune(model, stream, city, device, cfg["ppt_grid"][city], ppt)
    h[e - 1].update(grid=grid, validation=max(grid, key=quality))
    for r in h[e - 1 :]:
        r["best_epoch"] = e
    return h


def recalibrate(cfg, old, local, locked, raw, cache, run, device):
    history = {}
    for city in cfg["stride"]:
        h = calibrate_city(cfg, old, city, local[city], raw, cache, device)
        history[city] = h
        save_history(run, city, h, local[city])
        log(run, f"{city}  validation alpha {h[selection(h) - 1]['validation']['alpha']}")
    return dict(freeze(cfg, history, old["states"], local), calibration=locked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group()
    op.add_argument(
        "--recalibrate", type=Path, help="Reuse frozen Kernel epochs from a legacy run directory"
    )
    parser.add_argument(
        "--ppt-from",
        type=Path,
        help="Original training directory with missing local PPT-17 checkpoints",
    )
    op.add_argument("--checkpoint", type=Path, help="Replay selected epochs without fitting")
    op.add_argument("--audit", type=Path, help="Audit an existing _shared/run-id directory")
    op.add_argument(
        "--config", type=Path, help="Fit with the specified recipe (default kernel_past.yaml)"
    )
    parser.add_argument(
        "--cities", nargs="+", choices=list(SOURCES), help="Restrict test output only"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "replay_data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Freeze weights and validation choices without testing",
    )
    args = parser.parse_args()
    if args.ppt_from and not args.recalibrate:
        parser.error("--ppt-from requires --recalibrate")
    if args.audit:
        return audit(args.audit)
    if args.fit_only and args.checkpoint:
        parser.error("--fit-only requires a training recipe")
    torch.set_num_threads(2)
    ck = load(args.checkpoint) if args.checkpoint else None
    if ck is not None:
        verify_checkpoint(ck)
        cfg = ck["recipe"]
        local = ck["local"]
    elif args.recalibrate:
        cfg, old, local, locked = previous_run(args.recalibrate, args.ppt_from)
    else:
        local = None
        cfg = validate(read_yaml(args.config or ROOT / "configs/kernel_past.yaml"))
    cities = args.cities or list(cfg["stride"])
    if len(set(cities)) != len(cities) or not set(cities) <= set(cfg["stride"]):
        parser.error("Test cities must be unique members of the training cohort")
    targets = cities if ck else list(cfg["stride"])
    raw = args.data.resolve()
    fetch_missing(raw, targets)
    key = "kernel_" + cfg["protocol"]
    # Store the exact PPT-17 configuration, even if local YAML files change later.
    local_cfg = {
        c: local[c]["parameters"]
        if local
        else dict(catalog.local_params(recipe(), c), seed=cfg["seed"])
        for c in cfg["ppt_grid"]
    }
    calibration = locked if args.recalibrate else (ck or {}).get("calibration")
    run = catalog.start(
        args.out,
        None,
        targets,
        dict(name=key, checkpoints="selected" if local else "all"),
        key,
        field_cities=cfg["stride"],
        kernel=dict(cfg, ppt_settings=local_cfg, frozen_fields=calibration),
    )
    snapshot(run)
    if args.recalibrate:
        ck = recalibrate(cfg, old, local, locked, raw, run / "cache", run, args.device)
    elif ck is None:
        ck = fit(cfg, raw, run / "cache", run, args.device)
    hashes = verify_checkpoint(ck)
    save(run / "kernel.pt", ck)
    dump(
        run / "protocol.json",
        dict(
            recipe=cfg,
            hashes=hashes,
            chosen=ck["chosen"],
            cities=cities,
            device=args.device,
            mode=key,
            fit_only=args.fit_only,
        ),
    )
    if not args.fit_only:
        for city in cities:
            evaluate(run, ck, city, raw, run / "cache", args.device)
        audit(run)


if __name__ == "__main__":
    main()
