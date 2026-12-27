"""Optional experiment. Refit only the shared Field with its 26 SURD features zeroed."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from surdpoi.catalog import publish, start
from surdpoi.cli import device
from surdpoi.config import NEW7, OLD8, PARTS, REFERENCE, SOURCES, runtime
from surdpoi.data.download import fetch_missing
from surdpoi.data.events import read_events, visibility
from surdpoi.data.history import build_city
from surdpoi.data.native import build
from surdpoi.evaluation import field_digest, top_digest
from surdpoi.io import atomic, dump, log, write
from surdpoi.metrics import full_ranking, metrics, quality
from surdpoi.model.field import Field, fields
from surdpoi.provenance import snapshot
from surdpoi.report import METRICS, collect, csv_text, read
from surdpoi.training import train_shared


@torch.inference_mode()
def score(city, args, field, phase, betas):
    path = build_city(city, args.raw, args.out / "cache", through=phase)
    a = read_events(path)
    keep, allowed, _, _ = visibility(a)
    vocab = np.flatnonzero(allowed)
    q = a["q"][keep[a["q"]] & (a["part"][a["q"]] == phase)]
    y = a["p"][q]
    ref = REFERENCE["cities"][city]
    key = hashlib.sha256(
        str(a[PARTS[phase] + "_hash"]).encode() + q.astype("<i8").tobytes()
    ).hexdigest()
    if (
        key != ref["val_key" if phase == 1 else "test_key"]
        or top_digest(vocab) != ref["output_ids"]
    ):
        raise ValueError(f"{city}: unexpected split or dictionary")
    if phase == 2 and (top_digest(q) != ref["q"] or top_digest(y) != ref["y"]):
        raise ValueError(f"{city}: unexpected test labels")
    tops = {b: np.empty((len(y), 5), dtype=np.int64) for b in betas}
    seen = np.zeros(len(y), dtype=bool)
    for r, mass, row, col, x, gold in fields(path, phase, use_surd=False):
        if seen[r].any() or not np.array_equal(vocab[gold], y[r]) or x[:, 104:130].any():
            raise ValueError(f"{city}: invalid query alignment or SURD mask")
        seen[r] = True
        delta = field(torch.from_numpy(x).to(args.device)).cpu()
        log_mass = torch.from_numpy(np.log(mass))
        for b in betas:
            z = log_mass * b
            z[row, col] += delta
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite score")
            top, _ = full_ranking(z, torch.from_numpy(gold).long())
            tops[b][r] = vocab[top.numpy()]
    if not seen.all():
        raise ValueError("Incomplete coverage")
    if phase == 2:
        with atomic(args.out / city / "predictions.npz") as tmp, tmp.open("wb") as f:
            np.savez_compressed(
                f, y=y, query_index=q, output_ids=vocab, field_no_surd=tops[betas[0]]
            )
    return {b: dict(beta=b, **metrics(y, t), top5_sha256=top_digest(t)) for b, t in tops.items()}


def evaluate(city, spec, args, field):
    grid = score(city, args, field, 1, spec["beta_grid"])
    beta = max(grid, key=lambda b: quality(grid[b]))
    dump(args.out / city / "validation.json", dict(winner=beta, grid=list(grid.values())))
    result = score(city, args, field, 2, [beta])[beta]
    dump(args.out / city / "field_no_surd.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", dest="raw", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--name")
    p.add_argument("--device")
    p.add_argument("--out", type=Path)
    p.add_argument("--compare", type=Path, help="Existing 15-city run with tuned Field predictions")
    args = p.parse_args()
    spec, options = runtime(args)
    if options["field_from"]:
        p.error("This control must fit a fresh Field. Set run.field_from to null.")
    args.device = device(args.device)
    cities = args.cities or list(spec["cities"])
    targets = {}
    if args.compare:
        baseline = collect(args.compare)
        if (
            set(baseline["field_cities"]) != set(SOURCES)
            or "all15" not in baseline["groups"]
            or "field_val_beta" not in baseline["methods"]
        ):
            p.error("Expected a complete fifteen-city tuned Field run")
        targets = {r["city"]: r["results"]["field_val_beta"] for r in baseline["rows"]}
    args.out = start(args.out, spec, cities, options, "field_no_surd")
    snapshot(args.out)
    dump(
        args.out / "protocol.json",
        dict(
            mode="field_no_surd",
            cities=cities,
            recipe=spec,
            device=args.device,
            masked_channels=[104, 130],
            data=args.raw.resolve(),
            compare=args.compare,
        ),
    )
    fetch_missing(args.raw, SOURCES)
    build()
    state = train_shared(spec, args, use_surd=False)
    field = Field()
    field.load_state_dict(state)
    field.to(args.device).eval()
    rows = []
    protocol = read(args.out / "protocol.json")
    protocol["field_id"] = field_digest(state)
    dump(args.out / "protocol.json", protocol)
    for city in cities:
        torch.set_num_threads(3 if city == "bandung" else 1)
        r = evaluate(city, spec, args, field)
        publish(args.out, city, control=r)
        row = dict(city=city, n=r["n"], beta=r["beta"], **{m + "_pct": 100 * r[m] for m in METRICS})
        if targets:
            row.update(
                {f"with_minus_without_{m}_pp": 100 * (targets[city][m] - r[m]) for m in METRICS}
            )
        rows.append(row)
        log(args.out, f"  {city:15} beta {r['beta']:.1f}   Acc@1 {r['acc1'] * 100:.3f}%")
    groups = {}
    for label, group in (("old8", OLD8), ("new7", NEW7), ("all15", set(SOURCES))):
        part = [r for r in rows if r["city"] in group]
        if len(part) != len(group):
            continue
        groups[label] = {
            k: float(np.mean([r[k] for r in part])) for k in rows[0] if k.endswith(("_pct", "_pp"))
        }
        log(args.out, f"  {label}   {groups[label]}")
    dump(args.out / "summary.json", dict(field_id=field_digest(state), groups=groups, rows=rows))
    write(args.out / "metrics.csv", csv_text(rows))


if __name__ == "__main__":
    main()
