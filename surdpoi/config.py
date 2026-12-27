"""Single experiment recipe. Reference metadata is separate from tuning choices."""

import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path(__file__).resolve().parent / "reference"
CONFIG = ROOT / "configs" / "paper.yaml"
PARTS = ("train", "validation", "test")
SOURCES = json.loads((RESOURCES / "data.json").read_text())
REVISIONS = {c: s["revision"] for c, s in SOURCES.items()}
REFERENCE = json.loads((RESOURCES / "results.json").read_text())
PROFILES = json.loads((RESOURCES / "profile.json").read_text())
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


def recipe(raw=None):
    cfg = yaml.safe_load(CONFIG.read_text()) if raw is None else raw
    if (
        not isinstance(cfg, dict)
        or set(cfg) != KEYS
        or not isinstance(cfg["defaults"], dict)
        or not isinstance(cfg["cities"], dict)
        or set(cfg["defaults"]) != PARAMS
        or set(cfg["cities"]) != set(SOURCES)
    ):
        raise ValueError("Unexpected or missing keys in configs/paper.yaml")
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
        if not isinstance(opts, dict) or set(opts) - PARAMS:
            raise ValueError(f"Invalid overrides for {name}")
        p = {**cfg["defaults"], **opts}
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
