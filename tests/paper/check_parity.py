"""Compare a complete original run with this implementation. No GPU or raw inputs needed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_states(a, b, name):
    if a.keys() != b.keys():
        raise ValueError(f"{name} state keys differ")
    for k, v in a.items():
        torch.testing.assert_close(v, b[k], rtol=0, atol=0, msg=f"{name}.{k} differs")
    return len(a)


def compare_runs(left, right):
    paths = (left, right)
    cities = [c for c in sorted(left.iterdir()) if (c / "report.json").is_file()]
    if not cities or {p.name for p in cities} != {
        p.name for p in right.iterdir() if (p / "report.json").is_file()
    }:
        raise ValueError("Different or empty city sets")
    fit = all((path / "refit.pt").is_file() for path in paths)
    n = epochs = grids = tensors = 0
    if fit:
        old, new = (
            torch.load(p / "refit.pt", map_location="cpu", weights_only=True) for p in paths
        )
        tensors += compare_states(old["field"], new["field"], "field")
    for folder in cities:
        city = folder.name
        a, b = (read(p / city / "report.json") for p in paths)
        for key in ("train_count", "dictionary", "epochs", "val_key", "test_key", "audit"):
            if a[key] != b[key]:
                raise ValueError(f"{city} {key} changed")
        for method in ("ppt17", "validation"):
            if a["test"][method] != b["test"][method]:
                raise ValueError(f"{city} {method} changed")
        v, w = (read(p / city / "validation.json") for p in paths)
        if v != w:
            raise ValueError(f"{city} validation search changed")
        grids += len(v["grid"])
        with (
            np.load(folder / "predictions.npz") as x,
            np.load(right / city / "predictions.npz") as y,
        ):
            for key in ["y", "ppt17", "validation"]:
                np.testing.assert_array_equal(x[key], y[key], err_msg=f"{city} {key}")
            n += len(x["y"])
        if fit:
            u, v = (read(p / city / "epochs.json") for p in paths)
            if u.keys() != v.keys():
                raise ValueError(f"{city} stages differ")
            for stage, records in u.items():
                for r, s in zip(records, v[stage], strict=True):
                    for key in ("epoch", "loss", "validation"):
                        if r[key] != s[key]:
                            raise ValueError(f"{city} {stage} epoch {r['epoch']} {key}")
                    epochs += 1
                tensors += compare_states(
                    old["cities"][city]["models"][stage]["state"],
                    new["cities"][city]["models"][stage]["state"],
                    f"{city}/{stage}",
                )
        print(f"  {city.title():<12} identical")
    print(
        f"{len(cities)} cities · {n:,} queries · {grids} validation settings · {2 * len(cities)} Top-5 arrays"
    )
    if fit:
        print(f"{tensors} identical model tensors · {epochs} identical local epochs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    compare_runs(args.before, args.after)
