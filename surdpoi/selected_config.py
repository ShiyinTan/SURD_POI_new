"""Load the frozen per-city deployment settings from configs/selected."""

from pathlib import Path

from .config import ROOT, SOURCES, positive, read_yaml

SELECTED = ROOT / "configs" / "selected"
V5_KEYS = (
    "rank",
    "iterations",
    "support",
    "train_stride",
    "correction_epochs",
    "correction_lr",
    "trees",
)


def load_selected(city):
    if city not in SOURCES:
        raise ValueError(f"Unknown city {city}")
    path = SELECTED / f"{city}.yaml"
    spec = read_yaml(path)
    if spec.get("city") != city:
        raise ValueError(f"Wrong city in {path}")
    if float(spec.get("beta", 0)) != 1.0:
        raise ValueError(f"{city}: beta must be 1")
    if not positive(spec.get("alpha")):
        raise ValueError(f"{city}: alpha must be positive")
    strength = spec.get("strength")
    if type(strength) not in (int, float) or not 0 <= strength < 1:
        raise ValueError(f"{city}: strength must be in [0, 1)")
    missing = [key for key in V5_KEYS if key not in spec]
    if missing:
        raise ValueError(f"{city}: missing V5 fields {missing}")
    if any(type(spec[key]) is not int or spec[key] < 1 for key in ("rank", "iterations", "support", "train_stride", "correction_epochs", "trees")):
        raise ValueError(f"{city}: V5 counts must be positive integers")
    if not positive(spec["correction_lr"]):
        raise ValueError(f"{city}: correction_lr must be positive")
    if city == "istanbul":
        if spec.get("source") != "v5" or strength <= 0:
            raise ValueError("Istanbul must use the V5 selected strength")
    elif spec.get("source") != "v2" or strength != 0:
        raise ValueError(f"{city}: V2 cities must use the V5 control strength 0")
    spec["path"] = str(path)
    return spec


def load_cohort(cities):
    return {city: load_selected(city) for city in cities}


def v5_config(spec):
    return dict(
        rank=spec["rank"],
        iterations=spec["iterations"],
        support=spec["support"],
        train_stride=spec["train_stride"],
        epochs=spec["correction_epochs"],
        lr=spec["correction_lr"],
        trees=spec["trees"],
        strengths=[0.0, 0.6, 0.8, 0.9, 0.95, 0.98],
        alpha_scales=[1.0, 0.5, 2.0, 3.0],
    )
