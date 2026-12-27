"""Re-evaluate local best.pt files under a single 15-city Field. Source runs are read-only."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from surdpoi.catalog import publish, start
from surdpoi.cli import device
from surdpoi.config import NEW7 as NEW
from surdpoi.config import OLD8 as OLD
from surdpoi.config import PARTS, SOURCES, recipe, recipe_digest, runtime, settings
from surdpoi.config import REFERENCE as ARCHIVE
from surdpoi.data.native import build
from surdpoi.evaluation import field_digest, score_city
from surdpoi.io import dump, load
from surdpoi.model.field import Field
from surdpoi.provenance import snapshot
from surdpoi.report import METRICS as KEYS
from surdpoi.report import read, render, verify_city

REFERENCE = ARCHIVE["cities"]
ALPHA = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0)
BETA = (0.8, 1.0, 1.2)
BRANCHES = ("ppt17", "field_fixed_beta", "field_val_beta", "validation")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def find_old(root):
    candidates = []
    for file in sorted(root.glob("*/run.json")):
        try:
            m = read(file)
        except (OSError, ValueError):
            continue
        if (
            m.get("mode") == "train"
            and m.get("status") == "complete"
            and set(m.get("cities", ())) == OLD
            and set(m.get("recipe", {}).get("cities", {})) == OLD
            and all((file.parent / c / "best.pt").is_file() for c in OLD)
        ):
            candidates.append(file.parent)
    require(len(candidates) == 1, f"Pass --old8 explicitly. Candidate runs: {candidates}")
    return candidates[0]


def load_field(root, meta):
    spec = recipe(meta["recipe"])
    require(set(spec["cities"]) == set(REFERENCE), "Expected all 15 Field training cities")
    require(spec["field_epochs"] == 15, "Expected 15 Field epochs")
    if meta.get("recipe_sha256"):
        require(meta["recipe_sha256"] == recipe_digest(spec), "Recipe digest mismatch")
    require(
        tuple(spec["alpha_grid"]) == ALPHA and tuple(spec["beta_grid"]) == BETA,
        "Expected the original validation grid",
    )
    shared = root / "shared/checkpoints/field"
    history = read(shared / "history.json")
    n = sum(r["train_count"] for r in REFERENCE.values())
    require(
        [e["epoch"] for e in history] == list(range(1, 16)) and all(e["n"] == n for e in history),
        "Field epoch or query count mismatch",
    )
    state = load(root / "field.pt")
    last = load(shared / "015.pt")
    require(
        last["epoch"] == 15
        and state.keys() == last["state"].keys()
        and all(torch.equal(state[k], last["state"][k]) for k in state),
        "field.pt differs from the Field epoch 015 state",
    )
    field = Field()
    field.load_state_dict(state, strict=True)
    return spec, field.eval()


def run_city(c, original, dest, raw, spec, field, dev, field_hash):
    torch.set_num_threads(3 if c == "bandung" else 1)
    folder = dest / c
    folder.mkdir(exist_ok=folder.is_symlink())
    ck_path = original / c / "best.pt"
    ck = load(ck_path)
    cfg = settings(spec, c, dev, raw, dest)
    result = score_city(spec, c, cfg, ck, field, folder)
    test = result["test"]
    src = original / c / "report.json"
    comparisons = {}
    if src.is_file():
        prior = read(src)["test"]
        for k in ("ppt17", "validation") if c in NEW else ("ppt17",):
            comparisons[k] = prior[k]["top5_sha256"] == test[k]["top5_sha256"]
    result.update(
        field_sha256=field_hash,
        field_id=field_digest(field.state_dict()),
        local_path=str(ck_path),
        local_sha256=sha(ck_path),
        original_top5_match=comparisons,
    )
    dump(folder / "report.json", result)
    if (original / c / "epochs.json").is_file():
        dump(folder / "epochs.json", read(original / c / "epochs.json"))
    verified = verify_city(folder, strict=True)
    publish(dest, c, verified=verified)
    if False in comparisons.values():
        print(f"WARNING {c}: original Top-5 differs for {comparisons}. Inspect source and device.")
    return result


def summarize(results, out):
    rows = []
    for r in results:
        for k in BRANCHES:
            m = r["test"][k]
            a, b = m["params"][:2] if m["params"] is not None else (None, None)
            rows.append(
                dict(
                    city=r["city"],
                    branch=k,
                    n=m["n"],
                    alpha=a,
                    beta=b,
                    **{x + "_pct": 100 * m[x] for x in KEYS},
                    full_minus_branch_acc1_pp=100 * (r["test"]["validation"]["acc1"] - m["acc1"]),
                )
            )
    with (out / "metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for label, cities in [("old8", OLD), ("new7", NEW), ("all15", OLD | NEW)]:
        part = [r for r in results if r["city"] in cities]
        if len(part) != len(cities):
            continue
        base = np.array([r["sthgcn"] for r in part])
        scores = {k: np.array([[r["test"][k][m] for m in KEYS] for r in part]) for k in BRANCHES}
        groups[label] = dict(
            n=sum(r["test"]["validation"]["n"] for r in part),
            macro_pct={k: (v.mean(0) * 100).tolist() for k, v in scores.items()},
            paper_macro_pct=(base.mean(0) * 100).tolist(),
            full_wins=(scores["validation"] > base).sum(0).tolist(),
            full_minus_field_val_beta_pp=(
                (scores["validation"] - scores["field_val_beta"]).mean(0) * 100
            ).tolist(),
        )
        print(
            label,
            "full macro %",
            np.round(groups[label]["macro_pct"]["validation"], 3),
            "full minus beta-tuned Field (pp)",
            np.round(groups[label]["full_minus_field_val_beta_pp"], 3),
        )
    dump(
        out / "summary.json",
        dict(
            metrics=KEYS,
            groups=groups,
            cities=[r["city"] for r in results],
            comparison_mismatches=[
                r["city"] for r in results if False in r["original_top5_match"].values()
            ],
            missing_original_reports=[r["city"] for r in results if not r["original_top5_match"]],
        ),
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--old8", type=Path)
    p.add_argument("--extra", type=Path, default=Path("runs/gpu-extra-20261227-170219"))
    p.add_argument("--out", type=Path)
    p.add_argument("--data", type=Path, dest="raw")
    p.add_argument("--config", type=Path)
    p.add_argument("--name")
    p.add_argument("--cities", nargs="+", choices=list(REFERENCE))
    p.add_argument("--device")
    args = p.parse_args()
    explicit = args.raw is not None or args.config is not None
    _, options = runtime(args)
    extra = args.extra.resolve()
    cities = args.cities or list(REFERENCE)
    require(len(cities) == len(set(cities)), "Duplicate cities")
    old = None
    if set(cities) & OLD:
        old = (args.old8 or find_old(extra.parent)).resolve()
    meta = read(extra / "run.json")
    require(meta["mode"] == "train" and set(meta["cities"]) >= NEW, "Wrong extra run")
    spec, field = load_field(extra, meta)
    dev = device(args.device)
    field = field.to(dev)
    fh = sha(extra / "field.pt")
    raw = args.raw if explicit else Path(meta["data"]).resolve()
    build()
    for c in cities:
        root = old if c in OLD else extra
        require((root / c / "best.pt").is_file(), f"Missing {root / c / 'best.pt'}")
        for split, expected in zip(PARTS, SOURCES[c]["sha256"], strict=True):
            require(
                sha(raw / f"tab_{c}_{split}.parquet") == expected,
                f"{c}/{split}: file hash mismatch",
            )
    dest = start(args.out, spec, cities, options, "reeval")
    snapshot(dest)
    print("Evaluating in", dest, "with Field", fh, flush=True)
    dump(
        dest / "protocol.json",
        dict(
            mode="reeval",
            recipe=spec,
            field_cities=list(spec["cities"]),
            field_id=field_digest(field.state_dict()),
            field_path=str(extra / "field.pt"),
            field_sha256=fh,
            old8=str(old) if old else None,
            extra=str(extra),
            data=str(raw),
            device=dev,
            cities=cities,
            metric_order=KEYS,
            alpha=ALPHA,
            beta=BETA,
            selection="sum of metrics, then Acc@1, then grid order",
            torch=str(torch.__version__),
            script_sha256=sha(Path(__file__)),
        ),
    )
    results = []
    for c in cities:
        print("Evaluating", c, flush=True)
        results.append(run_city(c, old if c in OLD else extra, dest, raw, spec, field, dev, fh))
    summarize(results, dest)
    print(render(dest, cities))
    print("Saved", dest / "metrics.csv", "and", dest / "summary.json")


if __name__ == "__main__":
    main()
