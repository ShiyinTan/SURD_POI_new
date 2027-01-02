"""Compare two *completed* runs with a matched cohort, protocol and shared initialization."""

import argparse
from pathlib import Path

import numpy as np

from audit_joint import verify

from .config import SOURCES, recipe_digest
from .io import write
from .report import METRICS, csv_text, read


def compare(original, tuned):
    original, tuned = original.resolve(), tuned.resolve()
    base, current = (read(r / "unified.json") for r in (original, tuned))
    if (
        "search" in base
        or "search" not in current
        or base != {k: v for k, v in current.items() if k != "search"}
    ):
        raise ValueError("Use matching original and tuned unified plans")
    cities = base["cities"]
    checkpoints = []
    for folder, spec in [(original, base), (tuned, current)]:
        complete = read(folder / "complete.json")
        if complete["cities"] != cities or complete["plan_id"] != recipe_digest(spec):
            raise ValueError("Inconsistent completion marker")
        checkpoints.append(complete["shared_kernel_id"])
    if checkpoints[0] != checkpoints[1]:
        raise ValueError("Cannot compare different shared initializations")
    data = []
    for city in cities:
        old, _, before = verify(original / city, city)
        new, params, after = verify(tuned / city, city)
        if (
            old["shared_kernel_id"] != checkpoints[0]
            or new["shared_kernel_id"] != checkpoints[0]
        ):
            raise ValueError("Unexpected shared Kernel")
        row = {
            "city": city,
            "snapshot_days": params.get("days", current["days"]),
            "n": len(after),
            "profile": new["profile_name"],
            "train_alpha": new["train_alpha"],
            "alpha": new["alpha"],
            "joint_epoch": new["epochs"]["joint"],
            "gained_top1": int((after & ~before).sum()),
            "lost_top1": int((before & ~after).sum()),
        }
        for k, ref in zip(METRICS, new["sthgcn"], strict=True):
            a, b = old["test"][k], new["test"][k]
            row.update(
                {
                    f"sthgcn_{k}_pct": 100 * ref,
                    f"base_{k}_pct": 100 * a,
                    f"tuned_{k}_pct": 100 * b,
                    f"vs_base_{k}_pp": 100 * (b - a),
                    f"vs_sthgcn_{k}_pp": 100 * (b - ref),
                }
            )
        data.append(row)
    macro = {
        "city": "all15" if set(cities) == set(SOURCES) else f"subset_{len(cities)}"
    }
    for k in data[0]:
        if k.endswith(("_pct", "_pp")):
            macro[k] = float(np.mean([r[k] for r in data]))
        elif k in ("n", "gained_top1", "lost_top1"):
            macro[k] = sum(r[k] for r in data)
    if macro["n"] != base["test_n"]:
        raise ValueError("Unexpected test count")
    write(tuned / "comparison.csv", csv_text([*data, macro]))
    lines = [
        "# Unified Kernel + Joint",
        "",
        f"Base run `{original.name}` · Tuned run `{tuned.name}`",
        "",
        "Acc@1 / Acc@5 / NDCG@5 in %. Gaps in percentage points. Cities receive equal weight.",
        "",
        "| City | STHGCN | Base | Tuned | Δ vs base | Δ vs STHGCN | Profile | Days | α train → test | Epoch |",
        "|:--|--:|--:|--:|--:|--:|:--|--:|--:|--:|",
    ]
    for r in [*data, macro]:
        scores = [
            " / ".join(f"{r[f'{s}_{k}_pct']:.3f}" for k in METRICS)
            for s in ("sthgcn", "base", "tuned")
        ]
        gaps = [
            " / ".join(f"{r[f'vs_{s}_{k}_pp']:+.3f}" for k in METRICS)
            for s in ("base", "sthgcn")
        ]
        params = (
            [
                r["profile"],
                str(r["snapshot_days"]),
                f"{r['train_alpha']:g} → {r['alpha']:g}",
                str(r["joint_epoch"]),
            ]
            if "alpha" in r
            else ["—"] * 4
        )
        lines.append("| " + " | ".join([r["city"], *scores, *gaps, *params]) + " |")
    lines.extend(
        [
            "",
            "| Compared with | Metric | Wins | Ties | Losses |",
            "|:--|:--|--:|--:|--:|",
        ]
    )
    for s in ("base", "sthgcn"):
        for k in METRICS:
            delta = np.array([r[f"vs_{s}_{k}_pp"] for r in data])
            lines.append(
                f"| {s} | {k} | {(delta > 0).sum()} | {(delta == 0).sum()} | {(delta < 0).sum()} |"
            )
    write(tuned / "comparison.md", "\n".join(lines) + "\n")
    return tuned / "comparison.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("tuned", type=Path)
    args = parser.parse_args()
    print(compare(args.original, args.tuned))
