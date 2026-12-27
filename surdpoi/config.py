"""Resolve experiments with shared defaults and explicit per-city overrides."""

import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path(__file__).resolve().parent / "reference"
CONFIG = ROOT / "configs" / "base.yaml"
PARTS = ("train", "validation", "test")
SOURCES = json.loads((RESOURCES / "data.json").read_text())
REVISIONS = {c: s["revision"] for c, s in SOURCES.items()}
REFERENCE = json.loads((RESOURCES / "results.json").read_text())
PROFILES = json.loads((RESOURCES / "profile.json").read_text())
LEGACY = json.loads((RESOURCES / "legacy8.json").read_text())
OLD8 = frozenset(LEGACY["cities"])
NEW7 = frozenset(SOURCES) - OLD8
if set(SOURCES) != set(REFERENCE["cities"]) or set(SOURCES) != set(PROFILES["cities"]):
    raise ValueError("City manifests disagree")

PARAMS = {"model", "surd_route", "epochs", "lr", "lambda_surd", "stat_lr"}
KEYS = {
    "defaults",
    "cities",
    "seed",
    "batch_size",
    "eval_batch_size",
    "field_epochs",
    "controller_epochs",
    "controller_lr",
    "alpha_grid",
    "beta_grid",
}


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


LOCAL = PARAMS | {"batch_size", "eval_batch_size", "controller_epochs", "controller_lr"}
RUNTIME = {"name", "output", "data", "device", "cities", "checkpoints", "field_from"}


class UniqueKeys(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key near {node.start_mark}")
        return result


def read_yaml(path):
    try:
        obj = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueKeys)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return obj


def saved_experiment(snapshot):
    """Make an archived fifteen-city local training configuration runnable again."""
    keys = ("city", "parameters", "field_cities", "field_epochs", "alpha_grid", "beta_grid")
    if (
        any(key not in snapshot for key in keys)
        or recipe_digest({k: snapshot[k] for k in keys})[:12] != snapshot["config_id"]
    ):
        raise ValueError("Changed snapshot. Use an experiment overlay to edit parameters.")
    city = snapshot["city"]
    params = snapshot["parameters"]
    if (
        snapshot.get("mode") != "train"
        or set(snapshot["field_cities"]) != set(SOURCES)
        or not LOCAL <= params.keys()
        or "seed" not in params
    ):
        raise ValueError("Replay requires a complete fifteen-city training config.yaml")
    opts = {k: params[k] for k in sorted(LOCAL)}
    opts["model"] = opts["model"].removeprefix("ppt17_")
    return dict(
        run=dict(
            name=snapshot["experiment"],
            cities=[city],
            checkpoints=snapshot["checkpoints"],
            field_from=snapshot.get("field_from"),
        ),
        seed=params["seed"],
        field_epochs=snapshot["field_epochs"],
        alpha_grid=snapshot["alpha_grid"],
        beta_grid=snapshot["beta_grid"],
        cities={city: opts},
    )


def experiment(path=None):
    """Base settings, one city file per dataset, then an optional experiment overlay."""
    base = read_yaml(CONFIG)
    run = base.pop("run", {})
    if not isinstance(run, dict) or set(base) != KEYS - {"cities"}:
        raise ValueError("Invalid base configuration")
    cities = base["cities"] = {}
    for city in SOURCES:
        file = CONFIG.parent / "cities" / (city + ".yaml")
        opts = read_yaml(file)
        if opts.pop("city", None) != city:
            raise ValueError(f"Wrong city in {file}")
        cities[city] = opts
    if path is not None and Path(path).resolve() != CONFIG.resolve():
        extra = read_yaml(path)
        if "config_id" in extra:
            extra = saved_experiment(extra)
        if "city" in extra:
            city = extra.pop("city")
            if not isinstance(city, str) or city not in SOURCES:
                raise ValueError(f"Unknown city in {path}")
            local_run = extra.pop("run", {})
            if not isinstance(local_run, dict):
                raise ValueError("Expected a mapping for run")
            extra = {"run": {**local_run, "cities": [city]}, "cities": {city: extra}}
        if set(extra) - KEYS - {"run"}:
            raise ValueError(f"Unexpected configuration keys in {path}")
        for key, values in (("run", run), ("defaults", base["defaults"])):
            updates = extra.pop(key, {})
            if not isinstance(updates, dict):
                raise ValueError(f"Expected a mapping for {key}")
            values.update(updates)
        updates = extra.pop("cities", {})
        if not isinstance(updates, dict) or set(updates) - set(SOURCES):
            raise ValueError(f"Expected a mapping of city overrides in {path}")
        for c, changes in updates.items():
            if not isinstance(changes, dict):
                raise ValueError(f"Expected a mapping of overrides for {c}")
            cities[c].update(changes)
        base.update(extra)
    if set(run) != RUNTIME or run["checkpoints"] not in ("all", "best_last"):
        raise ValueError("Check run keys and checkpoint policy in the configuration")
    for key in ("name", "data", "output", "device"):
        if not isinstance(run[key], str) or not run[key].strip():
            raise ValueError(f"Invalid run.{key}")
    if run["field_from"] is not None and (
        not isinstance(run["field_from"], str) or not run["field_from"].strip()
    ):
        raise ValueError("run.field_from must be null or a training directory")
    selected = run["cities"]
    if selected is not None and (
        not isinstance(selected, list)
        or not selected
        or not all(isinstance(c, str) and c in SOURCES for c in selected)
        or len(selected) != len(set(selected))
    ):
        raise ValueError("run.cities must be null or a nonempty list of unique supported cities")
    return recipe(base), run


def runtime(args):
    spec, options = experiment(getattr(args, "config", None))
    args.device = args.device or options["device"]
    args.raw = (args.raw or ROOT / options["data"]).resolve()
    args.out = (args.out or ROOT / options["output"]).resolve()
    args.cities = getattr(args, "cities", None) or options["cities"]
    options["name"] = getattr(args, "name", None) or options["name"]
    return spec, options


def recipe(raw=None):
    if raw is None:
        return experiment()[0]
    cfg = raw
    if (
        not isinstance(cfg, dict)
        or set(cfg) != KEYS
        or not isinstance(cfg["defaults"], dict)
        or not isinstance(cfg["cities"], dict)
        or set(cfg["defaults"]) != PARAMS
        or (set(cfg["cities"]) != set(SOURCES) and set(cfg["cities"]) != OLD8)
    ):
        raise ValueError("Unexpected or missing recipe keys")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("Bad seed")
    for k in ["batch_size", "eval_batch_size", "field_epochs", "controller_epochs"]:
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(k)
    if not positive(cfg["controller_lr"]):
        raise ValueError("controller_lr")
    for k in ("alpha_grid", "beta_grid"):
        grid = cfg[k]
        if (
            not isinstance(grid, list)
            or not grid
            or not all(map(positive, grid))
            or len(set(grid)) != len(grid)
        ):
            raise ValueError(k)
    for name, opts in cfg["cities"].items():
        if not isinstance(opts, dict) or set(opts) - LOCAL:
            raise ValueError(f"Invalid overrides for {name}")
        p = {**cfg, **cfg["defaults"], **opts}
        if not positive(p["controller_lr"]) or any(
            type(p[k]) is not int or p[k] < 1
            for k in ("batch_size", "eval_batch_size", "controller_epochs")
        ):
            raise ValueError(f"Invalid local schedule for {name}")
        if p["model"] not in ("warm", "dynamic") or p["surd_route"] not in ("both", "sample"):
            raise ValueError(f"Unknown model or routing for {name}")
        if (
            type(p["epochs"]) is not int
            or p["epochs"] < 1
            or not all(positive(p[k]) for k in ["lr", "stat_lr"])
            or not (
                positive(p["lambda_surd"])
                or type(p["lambda_surd"]) in (float, int)
                and p["lambda_surd"] == 0
            )
        ):
            raise ValueError(f"Invalid training parameter for {name}")
    return cfg


def settings(spec, city, device, data, run):
    cfg = {
        **{
            k: spec[k]
            for k in ("seed", "batch_size", "eval_batch_size", "controller_epochs", "controller_lr")
        },
        **spec["defaults"],
        **spec["cities"][city],
    }
    cfg.update(
        model="ppt17_" + cfg["model"],
        history="train_isolated",
        protocol="sthgcn",
        remove_unseen_user_poi=True,
        fast_xattn=True,
        stat_set="all",
        weight_decay=0.0,
        device=device,
        raw=str(data),
        cache=str(run / "cache"),
    )
    return cfg


def profiles(city, cfg):
    # Preserve the original metadata shape for strict loading by existing evaluators.
    p = {**PROFILES["common"], **PROFILES["cities"][city]}
    for key in ("epochs", "batch_size", "seed", "lr", "lambda_surd", "stat_lr", "surd_route"):
        p[key] = cfg[key]
    stages = ["static", "dynamic"] if cfg["model"] == "ppt17_warm" else ["dynamic"]
    return {kind: {**p, "variant": kind} for kind in stages}


def recipe_digest(spec):
    """Track the actual recipe separately from the legacy checkpoint schema."""
    import hashlib

    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
