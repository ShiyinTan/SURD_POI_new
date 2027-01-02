"""One Kernel checkpoint, one Dynamic PPT-17 recipe, mandatory joint updates in each city."""

import fcntl
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
import yaml

from joint_kernel import finish, fit, lock_selection
from kernel_experiment import check_local, quality, score_local, tune

from . import catalog
from .cli import device as resolve_device
from .config import (
    CONFIG,
    REFERENCE,
    ROOT,
    SOURCES,
    positive,
    read_yaml,
    recipe,
    recipe_digest,
    settings,
)
from .data.download import fetch_missing
from .data.native import build
from .evaluation import field_digest
from .io import dump, epoch_table, load, log, save
from .kernel import KernelField, batches, require_alpha, shards, train_epoch
from .provenance import snapshot
from .report import read
from .training import set_seed, train_local


def validate(cfg):
    """Reject city overrides and implicit changes of protocol in the unified track."""

    def keys(x, expected):
        if not isinstance(x, dict) or set(x) != set(expected.split()):
            raise ValueError(f"Expected exactly {expected}")

    keys(
        cfg,
        "protocol past_days seed batch_size eval_batch_size lambda_surd alpha_grid kernel ppt joint",
    )
    keys(cfg["kernel"], "epochs lr decay_at stride")
    keys(cfg["ppt"], "epochs lr stat_lr")
    keys(cfg["joint"], "epochs lr stat_lr kernel_lr ppt_loss_weight stride")
    if cfg["protocol"] not in ("past", "offline"):
        raise ValueError("Choose past or offline for the entire run")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if any(
        type(k) is not int or k < 1
        for k in (
            cfg["past_days"],
            cfg["batch_size"],
            cfg["eval_batch_size"],
            cfg["kernel"]["stride"],
            cfg["joint"]["stride"],
            *(cfg[t]["epochs"] for t in ("kernel", "ppt", "joint")),
        )
    ):
        raise ValueError(
            "Epochs, days, strides and batch sizes must be positive integers"
        )
    for stage in ("kernel", "ppt", "joint"):
        for key, value in cfg[stage].items():
            if key not in ("epochs", "decay_at", "stride") and not positive(value):
                raise ValueError(f"Invalid {stage}.{key}")
    if not positive(cfg["lambda_surd"]):
        raise ValueError("Expected positive lambda_surd")
    grid = cfg["alpha_grid"]
    if not isinstance(grid, list) or not grid:
        raise ValueError("Missing positive PPT-17 grid")
    for alpha in grid:
        require_alpha(alpha)
    if len(set(grid)) != len(grid):
        raise ValueError("Duplicate alpha")
    decay = cfg["kernel"]["decay_at"]
    if (
        not isinstance(decay, list)
        or any(
            type(x) is not int or not 1 <= x <= cfg["kernel"]["epochs"] for x in decay
        )
        or sorted(set(decay)) != decay
    ):
        raise ValueError("Invalid Kernel learning-rate schedule")
    return cfg


def plan(cfg, cities=None, search=None):
    validate(cfg)
    if cities is None:
        cities = list(SOURCES)
    if (
        not cities
        or len(set(cities)) != len(cities)
        or not set(cities) <= SOURCES.keys()
    ):
        raise ValueError("Expected unique supported cities")
    cities = [c for c in SOURCES if c in cities]
    result = dict(
        cities=cities,
        recipe=cfg,
        policy="joint_only",
        architecture="ppt17_dynamic",
        days=cfg["past_days"] if cfg["protocol"] == "past" else 0,
        kernel_n=sum(
            math.ceil(REFERENCE["cities"][c]["train_count"] / cfg["kernel"]["stride"])
            for c in cities
        ),
        test_n=sum(REFERENCE["cities"][c]["n"] for c in cities),
    )
    if search is not None:
        from .tuning import validate_search

        result["search"] = validate_search(cfg, search)
    return result


def ppt_recipe(cfg):
    # Only infrastructure defaults are inherited. In particular no legacy Warm city overrides.
    spec = read_yaml(CONFIG)
    spec.pop("run")
    spec.update(
        cities={c: {} for c in SOURCES},
        seed=cfg["seed"],
        batch_size=cfg["batch_size"],
        eval_batch_size=cfg["eval_batch_size"],
        alpha_grid=cfg["alpha_grid"],
        beta_grid=[1.0],
    )
    spec["defaults"] = dict(
        cfg["ppt"], model="dynamic", surd_route="both", lambda_surd=cfg["lambda_surd"]
    )
    return recipe(spec)


def joint_config(meta):
    cfg = meta["recipe"]
    return dict(
        cfg["joint"],
        **(
            {
                k: meta[k]
                for k in (
                    "eval_grid",
                    "profile_name",
                    "min_gain_hits",
                    "max_ndcg_drop_pp",
                    "protect_top5",
                )
                if k in meta
            }
            if "eval_grid" in meta
            else {}
        ),
        unified=True,
        protocol=cfg["protocol"],
        days=meta["days"],
        seed=cfg["seed"],
        batch_size=cfg["batch_size"],
        lambda_surd=cfg["lambda_surd"],
        surd_route="both",
        beta=1.0,
        initial_epoch=cfg["kernel"]["epochs"],
        plan_id=recipe_digest(meta),
    )


def materialize_shards(meta, raw, cache, tmp):
    """Spool the original batches one at a time. Interleave cities exactly as in Kernel.fit."""
    order = []
    for city in meta["cities"]:
        step = meta["recipe"]["kernel"]["stride"]
        paths = []
        n = 0
        print(f"Preparing Kernel training shards for {city}", flush=True)
        for i, block in enumerate(shards(city, raw, cache, step, days=meta["days"])):
            path = tmp / f"{city}-{i}.pt"
            save(path, block)
            paths.append(path)
            n += len(block[-1])
        expected = math.ceil(REFERENCE["cities"][city]["train_count"] / step)
        if n != expected:
            raise ValueError(f"{city}: wrong training count")
        order.extend(
            ((i + 0.5) / len(paths), city, i, path) for i, path in enumerate(paths)
        )
    return [x[-1] for x in sorted(order)]


def shared_fit(run, meta, raw, device):
    recipe_id = recipe_digest(meta)
    cfg = meta["recipe"]["kernel"]
    set_seed(meta["recipe"]["seed"])
    net = KernelField().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.01)
    dest = run / "shared" / "kernel.pt"
    h = []
    if dest.exists():
        ck = load(dest)
        if ck["plan_id"] != recipe_id or ck["field_id"] != field_digest(ck["state"]):
            raise ValueError("Shared checkpoint mismatch")
        opt.load_state_dict(ck["optimizer"])
        net.load_state_dict(ck["state"])
        h = ck["history"]
        if [r["epoch"] for r in h] != list(range(1, len(h) + 1)) or len(h) > cfg[
            "epochs"
        ]:
            raise ValueError("Invalid shared history")
    if len(h) < cfg["epochs"]:
        with TemporaryDirectory(dir=run / "cache") as tmp:
            order = materialize_shards(meta, raw, run / "cache", Path(tmp))
            for epoch in range(len(h) + 1, cfg["epochs"] + 1):
                if epoch == 16:
                    opt.state.clear()
                if epoch in cfg["decay_at"]:
                    opt.param_groups[0]["lr"] *= 0.45
                start = monotonic()
                loss = train_epoch(net, opt, (load(p) for p in order), device)
                if not math.isfinite(loss):
                    raise ValueError("Non-finite shared loss")
                h.append(
                    dict(
                        epoch=epoch,
                        n=meta["kernel_n"],
                        loss=loss,
                        lr=[opt.param_groups[0]["lr"]],
                        seconds=monotonic() - start,
                    )
                )
                weights = net.state_dict()
                save(
                    dest,
                    dict(
                        state=weights,
                        optimizer=opt.state_dict(),
                        field_id=field_digest(weights),
                        plan_id=recipe_id,
                        history=h,
                    ),
                )
                epoch_table(dest.parent, {"kernel": h})
                log(run, f"Shared Kernel {epoch}/{cfg['epochs']} loss={loss:.6f}")
    epoch_table(dest.parent, {"kernel": h})
    return load(dest)


def optimize_city(run, meta, shared, city, raw, device, *, validation_inputs=None):
    folder = run / city
    t = monotonic()
    cfg = meta["recipe"]
    args = settings(ppt_recipe(cfg), city, device, raw, run)
    ck = train_local(city, args, folder)
    local = dict(
        checkpoint=ck,
        parameters={
            k: v for k, v in args.items() if k not in ("raw", "cache", "device")
        },
    )
    check_local(city, local)
    net = KernelField().to(device)
    net.load_state_dict(shared["state"])
    scores = score_local(city, raw, run / "cache", device, local, 1)
    stream = (
        validation_inputs(city, meta["days"])
        if validation_inputs is not None
        else batches(city, 1, raw, run / "cache", days=meta["days"])
    )
    grid = tune(net, stream, city, device, cfg["alpha_grid"], scores)
    del scores, net
    chosen = max(grid, key=quality)
    init = dict(
        initial_kernel=shared["field_id"],
        initial_ppt=field_digest(ck["models"]["dynamic"]["state"]),
        initial_validation=chosen,
        alpha=chosen["alpha"],
    )
    dump(folder / "calibration.json", dict(grid=grid, **init))
    previous = {"kernel": shared["history"], **read(folder / "epochs.json")}
    resolved = dict(joint_config(meta), **init)
    n = fit(
        run,
        city,
        resolved,
        local,
        shared["state"],
        raw,
        device,
        previous=previous,
        validation_inputs=validation_inputs,
    )
    lock_selection(run, city)
    dump(
        folder / "trained.json",
        dict(plan_id=recipe_digest(meta), n=n, train_s=monotonic() - t),
    )


def check_selection(run, meta, city, shared, *, promoted=False):
    """Bind the frozen decision to its history, training plan and initialization."""
    folder = run / city
    if "search" in meta:
        from .tuning import verify_winner

        return verify_winner(run, meta, city, shared)
    opt = read(folder / "trained.json")
    init = read(folder / "calibration.json")
    grid = init.pop("grid")
    chosen = read(folder / "selection.json")
    history = read(folder / "epochs.json")
    model = load(folder / "joint.pt")
    spec = meta["recipe"]
    h = history["joint"]
    best = max(h, key=lambda r: quality(r["validation"]))
    expected = dict(joint_config(meta), **init)
    if "eval_grid" in meta:
        from .tuning import check_grid

        check_grid(h, meta, init["alpha"], city)
        expected.update(train_alpha=init["alpha"], alpha=best["eval_alpha"])
        if (chosen["train_alpha"], chosen["alpha"], chosen["profile_name"]) != (
            init["alpha"],
            best["eval_alpha"],
            meta["profile_name"],
        ):
            raise ValueError("Deployment alpha or schedule mismatch")
    parent = meta.get("parent_id", recipe_digest(meta))
    if not (
        opt["plan_id"] == (parent if promoted else recipe_digest(meta))
        and shared["plan_id"] == parent
        and opt["n"]
        == math.ceil(REFERENCE["cities"][city]["train_count"] / spec["joint"]["stride"])
        and [g["alpha"] for g in grid] == spec["alpha_grid"]
        and all(g["n"] == REFERENCE["cities"][city]["val_n"] for g in grid)
        and max(grid, key=quality)
        == init["initial_validation"]
        == chosen["initial_validation"]
        and init["alpha"] == init["initial_validation"]["alpha"]
        and init["initial_kernel"]
        == chosen["shared_kernel_id"]
        == shared["field_id"]
        == field_digest(shared["state"])
        and model["config"] == expected
        and model["city"] == city
        and model["local"]["parameters"] == catalog.local_params(ppt_recipe(spec), city)
        and set(history) == {"kernel", "dynamic", "joint"}
        and history["kernel"] == shared["history"]
        and len(history["kernel"]) == spec["kernel"]["epochs"]
        and all(r["n"] == meta["kernel_n"] for r in history["kernel"])
        and len(history["dynamic"]) == spec["ppt"]["epochs"]
        and all(
            r["n"] == REFERENCE["cities"][city]["train_count"]
            for r in history["dynamic"]
        )
        and [r["epoch"] for r in h] == list(range(1, spec["joint"]["epochs"] + 1))
        and chosen["selected_model"] == "joint"
        and model["epoch"] == chosen["epoch"] == best["epoch"]
        and model["validation"] == chosen["validation"] == best["validation"]
        and chosen["field_id"] == field_digest(model["kernel"]) != shared["field_id"]
        and chosen["ppt_id"]
        == field_digest(model["local"]["checkpoint"]["models"]["dynamic"]["state"])
        != init["initial_ppt"]
    ):
        raise ValueError(
            f"{city}: inconsistent unified checkpoint or validation selection"
        )
    return chosen


def pipeline(run, meta, raw, device):
    from audit_joint import verify

    cities = meta["cities"]
    build()
    fetch_missing(raw, cities)
    if read(run / "runtime.json").get("reuse_shared"):
        imported = read(run / "shared_source.json")
        ck = load(run / "shared" / "kernel.pt")
        if (
            ck["field_id"] != imported["field_id"]
            or len(ck["history"]) != meta["recipe"]["kernel"]["epochs"]
        ):
            raise ValueError("Expected the complete imported Kernel")
    shared = shared_fit(run, meta, raw, device)
    frozen = {}
    for city in cities:
        if not (run / city / "trained.json").exists():
            if (run / "frozen.json").exists():
                raise ValueError("Missing training record after cohort freeze")
            log(
                run, f"{city}: Dynamic PPT-17, positive alpha, mandatory joint training"
            )
            if "search" in meta:
                from .tuning import optimize

                optimize(run, meta, shared, city, raw, device)
            else:
                optimize_city(run, meta, shared, city, raw, device)
        frozen[city] = check_selection(run, meta, city, shared)
    if "search" in meta:
        from .tuning import export_rows
        from .report import csv_text
        from .io import write

        rows = [
            r for c in cities for r in export_rows(c, read(run / c / "search.json"))
        ]
        write(run / "search.csv", csv_text(rows))
    # Validation choices for the entire cohort are immutable before any test inference.
    lock = run / "frozen.json"
    if lock.exists():
        if read(lock) != frozen:
            raise ValueError("Cannot change a frozen selection")
    else:
        dump(lock, frozen)
    for city in cities:
        folder = run / city
        if not (folder / "record.json").exists():
            info = read(folder / "trained.json")
            finish(run, city, info["train_s"], info["n"], raw, device)
        else:
            verify(folder, city)
    catalog.summarize(run.parent.parent)
    dump(
        run / "complete.json",
        dict(
            plan_id=recipe_digest(meta),
            cities=cities,
            shared_kernel_id=shared["field_id"],
        ),
    )
    log(
        run,
        f"Verified {len(cities)} joint results. See {run.parent.parent / 'summary.md'}",
    )


def execute(args):
    if args.resume:
        if (
            args.config
            or args.protocol
            or args.cities
            or args.out
            or args.search
            or args.reuse_shared
        ):
            raise ValueError(
                "Resume uses the original plan, cohort and output directory"
            )
        run = args.resume.resolve()
        meta = read(run / "unified.json")
        layout = read(run / "layout.json")
        if (
            plan(meta["recipe"], meta["cities"], meta.get("search")) != meta
            or list(layout["configs"]) != meta["cities"]
            or layout["mode"] != "kernel_unified_" + meta["recipe"]["protocol"]
        ):
            raise ValueError("Inconsistent resume manifest")
    else:
        cfg = read_yaml(args.config or ROOT / "configs/unified.yaml")
        if args.protocol:
            cfg["protocol"] = args.protocol
        if args.reuse_shared and not args.search:
            raise ValueError("--reuse-shared requires --search")
        meta = plan(cfg, args.cities, read_yaml(args.search) if args.search else None)
    if not args.resume and args.reuse_shared:
        from .tuning import read_shared

        read_shared(meta, args.reuse_shared)
    if args.plan:
        print(yaml.safe_dump(meta, sort_keys=False))
        return
    device = resolve_device(args.device)
    if args.resume and read(run / "runtime.json")["device"] != device:
        raise ValueError("Use the original device for this training run")
    torch.set_num_threads(4)
    if not args.resume:
        name = "kernel_unified_" + cfg["protocol"]
        params = dict(
            joint_config(meta),
            kernel=cfg["kernel"],
            ppt=cfg["ppt"],
            alpha_grid=cfg["alpha_grid"],
            eval_batch_size=cfg["eval_batch_size"],
        )
        run = catalog.start(
            args.out or ROOT / "results",
            None,
            meta["cities"],
            dict(
                name=name
                + (
                    "_tuned_v2"
                    if meta.get("search", {}).get("protect_top5")
                    else "_tuned"
                    if args.search
                    else ""
                ),
                checkpoints="best_last",
            ),
            name,
            field_cities=meta["cities"],
            kernel=params,
        )
        dump(run / "unified.json", meta)
        dump(
            run / "runtime.json",
            dict(
                device=device,
                threads=torch.get_num_threads(),
                reuse_shared=bool(args.reuse_shared),
            ),
        )
        snapshot(run)
        if args.reuse_shared:
            from .tuning import import_shared

            import_shared(run, meta, args.reuse_shared)
    with (run / ".unified.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is writing this run") from exc
        pipeline(run, meta, args.data.resolve(), device)
