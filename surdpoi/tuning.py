"""Validation-only, per-city hyperparameter search within the unified architecture."""

import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from kernel_experiment import quality, score_local, tune

from .config import REFERENCE, SOURCES, read_yaml, recipe_digest
from .evaluation import field_digest
from .io import atomic, dump, epoch_table, load, log, save, write
from .kernel import KernelField, batches, require_alpha
from .report import csv_text, read


def names(search, city):
    return ["base", *search["cities"].get(city, search["default"])]


def resolve(base, search, name):
    from .unified import validate

    if name == "base":
        return base
    edits = search["profiles"][name]
    if (
        not isinstance(edits, dict)
        or not edits
        or set(edits)
        - {"ppt", "joint", "lambda_surd", "alpha_grid", "batch_size", "past_days"}
    ):
        raise ValueError("Only local training hyperparameters can vary")
    if "past_days" in edits and base["protocol"] != "past":
        raise ValueError("Local snapshot cadence requires the past protocol")
    cfg = {**base, **edits}
    for stage in ("ppt", "joint"):
        changes = edits.get(stage, {})
        if not isinstance(changes, dict) or set(changes) - (
            set(base[stage]) - {"stride"}
        ):
            raise ValueError(f"Invalid {stage} schedule")
        cfg[stage] = {**base[stage], **changes}
    # Use the wider grid at initialization for new schedules only.
    cfg["alpha_grid"] = edits.get("alpha_grid", search["eval_grid"])
    return validate(cfg)


def validate_search(base, search):
    if not isinstance(search, dict) or set(search) - {"protect_top5"} != {
        "min_gain_hits",
        "max_ndcg_drop_pp",
        "eval_grid",
        "profiles",
        "default",
        "cities",
    }:
        raise ValueError("Unexpected or missing search options")
    if type(search.get("protect_top5", False)) is not bool:
        raise ValueError("protect_top5 must be a boolean")
    gain = search["min_gain_hits"]
    drop = search["max_ndcg_drop_pp"]
    if (
        type(gain) is not int
        or gain < 1
        or type(drop) not in (int, float)
        or not 0 <= drop <= 100
    ):
        raise ValueError("Invalid validation thresholds")
    grid = search["eval_grid"]
    if not isinstance(grid, list) or not grid:
        raise ValueError("Expected a nonempty deployment grid")
    for a in grid:
        require_alpha(a)
    if len(set(grid)) != len(grid):
        raise ValueError("Duplicate deployment alpha")
    profiles = search["profiles"]
    if not isinstance(profiles, dict) or any(
        not isinstance(k, str)
        or not re.fullmatch(r"[a-z][a-z0-9_-]{0,40}", k)
        or k == "base"
        for k in profiles
    ):
        raise ValueError("Expected distinct named schedules, base is implicit")
    if not isinstance(search["cities"], dict) or set(search["cities"]) - SOURCES.keys():
        raise ValueError("Unknown city override")
    for order in [search["default"], *search["cities"].values()]:
        if (
            not isinstance(order, list)
            or any(not isinstance(n, str) or n not in profiles for n in order)
            or len(set(order)) != len(order)
        ):
            raise ValueError("Expected an ordered list of unique schedule names")
    for name in ["base", *profiles]:
        cfg = resolve(base, search, name)
        if not set(cfg["alpha_grid"]) <= set(grid):
            raise ValueError("Keep every training alpha in the deployment grid")
    return search


def trial_plan(meta, name):
    search = meta["search"]
    local = resolve(meta["recipe"], search, name)
    return {
        **(
            {"protect_top5": search["protect_top5"]} if "protect_top5" in search else {}
        ),
        "days": local["past_days"] if local["protocol"] == "past" else 0,
        **{k: v for k, v in meta.items() if k not in ("search", "days")},
        "recipe": local,
        "profile_name": name,
        "parent_id": recipe_digest(meta),
        "eval_grid": search["eval_grid"],
        "min_gain_hits": search["min_gain_hits"],
        "max_ndcg_drop_pp": search["max_ndcg_drop_pp"],
    }


def read_shared(meta, source):
    """Only import the training checkpoint. Never open previous city predictions or scores."""
    from .unified import plan

    source = Path(source).resolve()
    spec = read(source / "unified.json")
    if spec != plan(meta["recipe"], meta["cities"]):
        raise ValueError(
            "Expected the same base plan, cohort and protocol for shared initialization"
        )
    ck = load(source / "shared" / "kernel.pt")
    if not (
        ck["plan_id"] == recipe_digest(spec)
        and ck["field_id"] == field_digest(ck["state"])
        and len(ck["history"]) == spec["recipe"]["kernel"]["epochs"]
        and all(
            r["n"] == spec["kernel_n"] and r["epoch"] == i and math.isfinite(r["loss"])
            for i, r in enumerate(ck["history"], 1)
        )
    ):
        raise ValueError("Invalid or incomplete shared initialization")
    return ck


def import_shared(run, meta, source):
    ck = read_shared(meta, source)
    dump(
        run / "shared_source.json",
        {
            "source": str(source),
            "source_plan": ck["plan_id"],
            "field_id": ck["field_id"],
        },
    )
    save(run / "shared" / "kernel.pt", dict(ck, plan_id=recipe_digest(meta)))


class ValidationInputs:
    """Cache only query features, never scores. One temporary store per city."""

    def __init__(self, directory, city, raw, cache):
        self.directory = Path(directory)
        self.city = city
        self.raw = raw
        self.cache = cache
        self.counts = {}

    def __call__(self, city, days):
        if city != self.city:
            raise ValueError("Cannot share validation input across cities")
        path = self.directory / f"validation-{days}.npy"
        if days in self.counts:
            with path.open("rb") as fp:
                count, width = self.counts[days]
                for _ in range(count):
                    yield tuple(np.load(fp, allow_pickle=False) for _ in range(width))
            return
        count = 0
        with path.open("wb") as fp:
            for block in batches(city, 1, self.raw, self.cache, days=days):
                for array in block:
                    np.save(fp, array, allow_pickle=False)
                count += 1
                yield block
        if not count:
            raise ValueError("No validation examples")
        self.counts[days] = (count, len(block))


def grid_scores(bundle, raw, cache, device, validation_inputs=None):
    """Run each neural branch once, then score the whole positive grid on validation."""
    cfg = bundle["config"]
    city = bundle["city"]
    net = KernelField().to(device)
    net.load_state_dict(bundle["kernel"])
    scores = score_local(city, raw, cache, device, bundle["local"], 1)
    stream = (
        validation_inputs(city, cfg["days"])
        if validation_inputs is not None
        else batches(city, 1, raw, cache, days=cfg["days"])
    )
    return tune(net, stream, city, device, cfg["eval_grid"], scores)


def improves(candidate, anchor, rule):
    return (
        candidate["hits1"] - anchor["hits1"] >= rule["min_gain_hits"]
        and (
            not rule.get("protect_top5", False) or candidate["hits5"] >= anchor["hits5"]
        )
        and 100 * (anchor["ndcg5"] - candidate["ndcg5"])
        <= rule["max_ndcg_drop_pp"] + 1e-12
    )


def best_alpha(grid, initial, rule):
    anchor = next(m for m in grid if m["alpha"] == initial)
    winner = max(
        (m for m in grid if improves(m, anchor, rule)), key=quality, default=anchor
    )
    return winner["alpha"], {k: v for k, v in winner.items() if k != "alpha"}


def check_grid(history, meta, initial, city):
    for row in history:
        grid = row["alpha_grid"]
        if (
            [m["alpha"] for m in grid] != meta["eval_grid"]
            or any(
                m["n"] != REFERENCE["cities"][city]["val_n"]
                or not (0 <= m["acc1"] <= m["ndcg5"] <= m["acc5"] <= 1)
                or not math.isclose(m["acc1"] * m["n"], m["hits1"], abs_tol=1e-8)
                or not math.isclose(m["acc5"] * m["n"], m["hits5"], abs_tol=1e-8)
                for m in grid
            )
            or best_alpha(grid, initial, meta) != (row["eval_alpha"], row["validation"])
        ):
            raise ValueError(f"{city}: inconsistent joint validation grid")


def trial_root(run, name):
    return run / "_trials" / name


def prepare(run, city, name, spec):
    root = trial_root(run, name)
    root.mkdir(parents=True, exist_ok=True)
    target = run / city / "trials" / name
    target.mkdir(parents=True, exist_ok=True)
    for path, dest in [(root / city, target), (root / "cache", run / "cache")]:
        if not path.is_symlink():
            path.symlink_to(
                Path("../..") / dest.relative_to(run), target_is_directory=True
            )
        if path.resolve() != dest.resolve():
            raise ValueError("Inconsistent trial directory")
    dump(root / "layout.json", {"checkpoints": "best_last"})
    if (target / "trial.json").exists() and read(target / "trial.json") != spec:
        raise ValueError("Cannot change a trial during resume")
    dump(target / "trial.json", spec)
    return root


def collect(run, meta, city, shared):
    from .unified import check_selection

    rows = []
    for name in names(meta["search"], city):
        root = trial_root(run, name)
        folder = root / city
        spec = trial_plan(meta, name)
        if read(folder / "trial.json") != spec:
            raise ValueError("Trial plan mismatch")
        selected = check_selection(root, spec, city, shared)
        record = read(folder / "trained.json")
        rows.append(
            dict(profile=name, **selected, train_s=record["train_s"], n=record["n"])
        )
    winner = max(
        (
            r
            for r in rows[1:]
            if improves(r["validation"], rows[0]["validation"], meta["search"])
        ),
        key=lambda r: quality(r["validation"]),
        default=rows[0],
    )
    # A paired reference on validation only, using the original grid and training alpha.
    base = trial_root(run, "base") / city
    history = read(base / "epochs.json")["joint"]
    original = max(
        (
            dict(epoch=r["epoch"], **m)
            for r in history
            for m in r["alpha_grid"]
            if m["alpha"] == rows[0]["train_alpha"]
        ),
        key=quality,
    )
    return {"winner": winner["profile"], "original": original, "trials": rows}


def selected_config(meta, result):
    from .unified import joint_config

    spec = trial_plan(meta, result["winner"])
    cfg = spec["recipe"]
    return dict(
        joint_config(spec),
        kernel=cfg["kernel"],
        ppt=cfg["ppt"],
        alpha_grid=cfg["alpha_grid"],
        eval_batch_size=cfg["eval_batch_size"],
        model="kernel_unified_" + cfg["protocol"],
    )


def export_rows(city, result):
    for r in result["trials"]:
        val = r["validation"]
        yield {
            "city": city,
            "profile": r["profile"],
            "selected": int(r["profile"] == result["winner"]),
            "joint_epoch": r["epoch"],
            "train_alpha": r["train_alpha"],
            "alpha": r["alpha"],
            "val_n": val["n"],
            "val_acc1_pct": 100 * val["acc1"],
            "val_acc5_pct": 100 * val["acc5"],
            "val_ndcg5_pct": 100 * val["ndcg5"],
            "base_val_acc1_pct": 100 * result["original"]["acc1"],
            "val_delta_hits": val["hits1"] - result["original"]["hits1"],
        }


def optimize(run, meta, shared, city, raw, device):
    from .unified import optimize_city

    folder = run / city
    with TemporaryDirectory(dir=run / "cache") as tmp:
        inputs = ValidationInputs(tmp, city, raw, run / "cache")
        for name in names(meta["search"], city):
            spec = trial_plan(meta, name)
            trial = prepare(run, city, name, spec)
            if not (trial / city / "trained.json").is_file():
                log(run, f"{city}: training {name} with validation-only calibration")
                optimize_city(
                    trial, spec, shared, city, raw, device, validation_inputs=inputs
                )
    result = collect(run, meta, city, shared)
    chosen = result["winner"]
    src = trial_root(run, chosen) / city
    cfg = read_yaml(folder / "config.yaml")
    cfg["parameters"] = selected_config(meta, result)
    write(folder / "config.yaml", yaml.safe_dump(cfg, sort_keys=False))
    for key in ("epochs.json", "calibration.json", "selection.json", "joint.pt"):
        with atomic(folder / key) as dest:
            shutil.copyfile(src / key, dest)
    epoch_table(folder, read(folder / "epochs.json"))
    dump(folder / "search.json", result)
    write(folder / "search.csv", csv_text(list(export_rows(city, result))))
    dump(
        folder / "trained.json",
        {
            "plan_id": recipe_digest(meta),
            "n": result["trials"][0]["n"],
            "train_s": sum(r["train_s"] for r in result["trials"]),
        },
    )
    log(run, f"{city}: selected {chosen} on validation")


def verify_winner(run, meta, city, shared):
    from .unified import check_selection

    result = collect(run, meta, city, shared)
    name = result["winner"]
    folder = run / city
    src = trial_root(run, name) / city
    chosen = read(folder / "selection.json")
    params = read_yaml(folder / "config.yaml")["parameters"]
    marker = read(folder / "trained.json")
    if not (
        read(folder / "search.json") == result
        and params == selected_config(meta, result)
        and marker["plan_id"] == recipe_digest(meta)
        and marker["n"] == result["trials"][0]["n"]
        and all(
            read(folder / key) == read(src / key)
            for key in ("selection.json", "epochs.json", "calibration.json")
        )
    ):
        raise ValueError(f"{city}: inconsistent schedule selection")
    # Recheck both promoted weight digests and the resolved recipe.
    check_selection(run, trial_plan(meta, name), city, shared, promoted=True)
    return chosen
