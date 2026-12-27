"""Audit saved Top-5 predictions against the pinned Massive-STEPS splits, without training."""

import argparse
from pathlib import Path

import numpy as np

from surdpoi.config import NEW7, OLD8, SOURCES
from surdpoi.report import METRICS, check_field, read, verify_city


def check_city(folder, require_reference=False):
    row = verify_city(folder, strict=True)
    checks = row["reference"]
    if require_reference and (len(checks) != 4 or not all(checks.values())):
        raise ValueError(f"{folder.name}: expected all four rounded Field15 results")
    values = [100 * row["results"]["validation"][k] for k in METRICS]
    print(
        f"{folder.name:15} n={row['n']:>6}   "
        + " / ".join(f"{v:.3f}" for v in values)
        + f"    Field15 rounded scores {sum(checks.values())}/{len(checks)}"
    )
    pair = row["paired"]["ppt17"]
    hits = row["results"]["validation"]["hits1"]
    goal = round(row["results"]["sthgcn"]["acc1"] * 1000) * row["n"] // 1000 + 1
    print(
        f"   Full vs PPT-17   +{pair['gain']} / -{pair['loss']}    "
        f"Top-1 union {pair['top1_union_pct']:.3f}%    "
        f"extra hits to exceed displayed STHGCN {max(0, goal - hits)}"
    )
    return row


def audit(paths, scope, require_reference):
    paths = {p.resolve() for p in paths}
    wanted = {"new7": NEW7, "old8": OLD8, "all": set(SOURCES), "found": set(SOURCES)}[scope]
    rows, sources = [], {}
    for city in SOURCES:
        if city not in wanted:
            continue
        folders = {
            p if p.name == city and (p / "report.json").is_file() else p / city for p in paths
        }
        folders = {p for p in folders if (p / "report.json").is_file()}
        if not folders and scope == "found":
            continue
        if len(folders) != 1:
            raise ValueError(f"{city}: expected one result directory, found {len(folders)}")
        folder = folders.pop()
        row = check_city(folder, require_reference)
        sources.setdefault(folder.parent, []).append(row)
        rows.append(row)
    if not rows:
        raise ValueError("No completed city reports")
    for root, subset in sources.items():
        meta = next(
            (
                read(root / name)
                for name in ("run.json", "protocol.json")
                if (root / name).is_file()
            ),
            {},
        )
        check_field(subset, meta)
        if require_reference and not any(
            all(r[k] for r in subset) for k in ("field_id", "field_sha256")
        ):
            raise ValueError("Missing per-city Field identifiers for reference verification")
    if len(sources) > 1:
        print("Independent runs checked. Use a shared Field to report a combined macro.")
        if require_reference:
            raise ValueError("Supply a single shared-Field run for reference verification")
        return
    for group, cities in (("old8", OLD8), ("new7", NEW7), ("all15", set(SOURCES))):
        part = [r for r in rows if r["city"] in cities]
        if len(part) != len(cities):
            continue

        def scores(branch, part=part):
            return 100 * np.array([[r["results"][branch][k] for k in METRICS] for r in part])

        model, paper = scores("validation"), scores("sthgcn")
        print(
            group,
            "Full macro %",
            model.mean(0).round(3),
            "vs STHGCN (pp)",
            (model - paper).mean(0).round(3),
            "wins",
            (model > paper).sum(0),
        )
        if all("field_val_beta" in r["results"] for r in part):
            print(
                group,
                "Full minus tuned Field (pp)",
                (model - scores("field_val_beta")).mean(0).round(3),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "paths", nargs="+", type=Path, help="Run directories or individual city directories"
    )
    p.add_argument("--scope", choices=("new7", "old8", "all", "found"), default="new7")
    p.add_argument(
        "--require-reference", action="store_true", help="Require all four rounded scores"
    )
    args = p.parse_args()
    try:
        audit(args.paths, args.scope, args.require_reference)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))
    print("Audit passed")


if __name__ == "__main__":
    main()
