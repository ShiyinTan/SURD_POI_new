"""Rebuild a paper table from saved rankings without running a model."""

import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from .config import LEGACY, NEW7, OLD8, REFERENCE, SOURCES
from .evaluation import paired, top_digest
from .io import dump, write
from .metrics import metrics, quality

METHODS = {
    "validation": "PPT-17 + Field",
    "ppt17": "PPT-17",
    "field_fixed_beta": "Field (fixed beta)",
    "field_val_beta": "Field (tuned beta)",
    "sthgcn": "STHGCN",
}
METRICS = ("acc1", "acc5", "ndcg5")
HEADINGS = ("Acc@1", "Acc@5", "NDCG@5")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def verify_selection(folder, info, ref, *, strict=False):
    main = read(folder / "validation.json")
    grid = main["grid"]
    city = folder.name
    extras = {"field_fixed_beta", "field_val_beta"}
    ablation = folder / "ablation_validation.json"
    four = bool(extras.intersection(info["test"])) or ablation.exists()
    branches = ["validation", "ppt17"]
    if four:
        if not extras.issubset(info["test"]) or not ablation.is_file():
            raise ValueError(f"{city}: missing Field control or validation file")
        branches += ["field_fixed_beta", "field_val_beta"]

    def validate(values, solo):
        if not values:
            raise ValueError(f"{city}: empty validation grid")
        unique = set()
        for record in values.values():
            params = record["params"]
            if (
                not isinstance(params, list)
                or len(params) != 3
                or not all(type(x) in (int, float) and math.isfinite(x) for x in params)
                or params[2] != 0
                or params[1] <= 0
                or not (params[0] == 0 if solo else params[0] > 0)
                or tuple(params) in unique
                or not 0 <= record["acc1"] <= record["ndcg5"] <= record["acc5"] <= 1
                or record["n"] != ref["val_n"]
            ):
                raise ValueError(f"{city}: invalid validation values")
            unique.add(tuple(params))
        return max(values, key=lambda k: quality(values[k]))

    if info["test"]["ppt17"].get("params") is not None:
        raise ValueError(f"{city}: PPT-17 should be evaluated alone")
    chosen = validate(grid, False)
    params = grid[chosen]["params"]
    if chosen != main["winner"] or params != info["test"]["validation"]["params"]:
        raise ValueError(f"{city} has inconsistent validation selection")
    if strict:
        expected = [
            (a, b, 0.0) for a in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0) for b in (0.8, 1.0, 1.2)
        ]
        if [tuple(m["params"]) for m in grid.values()] != expected:
            raise ValueError(f"{city}: expected the original 21 validation settings")
    if four:
        extra = read(ablation)
        values = extra["grid"]
        solo = validate(values, True)
        betas = list(dict.fromkeys(m["params"][1] for m in grid.values()))
        if (
            [m["params"][1] for m in values.values()] != betas
            or extra["winner"] != solo
            or values[solo]["params"] != info["test"]["field_val_beta"]["params"]
            or values[extra["fixed"]]["params"] != [0.0, params[1], 0.0]
            or info["test"]["field_fixed_beta"]["params"] != [0.0, params[1], 0.0]
        ):
            raise ValueError(f"{city}: inconsistent Field validation selection")
    return branches, params


def verify_city(folder, *, strict=False):
    """Recompute scores from predictions. Rounded published scores never drive selection."""
    city = folder.name
    ref = REFERENCE["cities"][city]
    info = read(folder / "report.json")
    if info["city"] != city:
        raise ValueError(f"{city}: wrong city in report")
    for key in ("train_count", "dictionary", "test_key", "val_key"):
        if info[key] != ref[key]:
            raise ValueError(f"{city} has an incompatible {key}")
    branches, params = verify_selection(folder, info, ref, strict=strict)
    n = ref["n"]
    if set(info["epochs"]) not in ({"dynamic"}, {"static", "dynamic"}) or not all(
        type(e) is int and e >= 1 for e in info["epochs"].values()
    ):
        raise ValueError("Invalid epoch selection")
    if strict and (folder / "epochs.json").exists():
        records = read(folder / "epochs.json")
        if set(records) != set(info["epochs"]):
            raise ValueError(f"{city}: inconsistent stages")
        for stage, history in records.items():
            if (
                not history
                or [e["epoch"] for e in history] != list(range(1, len(history) + 1))
                or any(
                    e["n"] != ref["train_count"] or e["validation"]["n"] != ref["val_n"]
                    for e in history
                )
                or max(history, key=lambda e: quality(e["validation"]))["epoch"]
                != info["epochs"][stage]
            ):
                raise ValueError(f"{city}: inconsistent {stage} epoch history")
    # Seven-city reports may have a null local baseline. Use the pinned paper values.
    baseline = info.get("sthgcn")
    if baseline is not None and (
        not isinstance(baseline, list)
        or len(baseline) != 3
        or not all(type(x) in (int, float) and 0 <= x <= 1 for x in baseline)
        or not np.allclose(baseline, ref["sthgcn"], rtol=0, atol=1e-10)
    ):
        raise ValueError(f"{city}: inconsistent STHGCN baseline")
    results = {"sthgcn": dict(zip(METRICS, ref["sthgcn"], strict=True))}
    with np.load(folder / "predictions.npz", allow_pickle=False) as a:
        y = a["y"]
        if y.shape != (n,) or y.dtype.kind not in "iu":
            raise ValueError(f"{city} label count or type mismatch")
        if strict or len(branches) == 4 or "query_index" in a:
            for name, key in (("query_index", "q"), ("output_ids", "output_ids"), ("y", "y")):
                size = ref["dictionary"] if name == "output_ids" else n
                if (
                    name not in a
                    or a[name].shape != (size,)
                    or a[name].dtype.kind not in "iu"
                    or top_digest(a[name]) != ref[key]
                ):
                    raise ValueError(f"{city}: {name} differs from the pinned split or order")
        vocab = a.get("output_ids")
        if vocab is not None and (
            vocab.shape != (info["dictionary"],)
            or np.any(np.diff(vocab) <= 0)
            or not np.isin(y, vocab).all()
        ):
            raise ValueError(f"{city} invalid output dictionary")
        if any((k in a) != (k in branches) for k in ("field_fixed_beta", "field_val_beta")):
            raise ValueError(f"{city}: unexpected or missing Field predictions")
        for branch in branches:
            top = a[branch]
            if (
                top.shape != (n, 5)
                or top.dtype.kind not in "iu"
                or (np.diff(np.sort(top, axis=1), axis=1) == 0).any()
                or (vocab is not None and not np.isin(top, vocab).all())
            ):
                raise ValueError(f"{city} malformed top five for {branch}")
            actual = metrics(y, top)
            logged = info["test"][branch]
            digest = top_digest(top)
            if digest != logged["top5_sha256"] or not all(
                math.isclose(v, logged[k], rel_tol=0, abs_tol=1e-12) for k, v in actual.items()
            ):
                raise ValueError(f"{city} saved results disagree with rankings for {branch}")
            results[branch] = dict(**actual, top5_sha256=digest, params=logged["params"])
        pairs = {k: paired(a, k) for k in branches if k != "validation"}
    matches = {
        b: all(
            abs(100 * results[b][k] - v) <= 0.00050001
            for k, v in zip(METRICS, ref["reported_pct"][b], strict=True)
        )
        for b in branches
    }
    legacy = LEGACY["cities"].get(city)
    cpu = (
        {}
        if not legacy
        else {
            b: results[b]["top5_sha256"] == legacy["test"][b]["top5_sha256"]
            for b in ("ppt17", "validation")
        }
    )
    return dict(
        city=city,
        n=n,
        epochs=info["epochs"],
        params=params,
        results=results,
        reference=matches,
        legacy_cpu=cpu,
        paired=pairs,
        field_id=info.get("field_id"),
        field_sha256=info.get("field_sha256"),
    )


def histories(run, cities):
    field = run / "shared/checkpoints/field/history.json"
    stages = []
    if field.exists():
        stages.append(("shared", "field", read(field)))
    for city in cities:
        file = run / city / "epochs.json"
        if file.exists():
            parts = read(file)
            for kind, records in parts.items():
                name = "controller" if "static" in parts and kind == "dynamic" else kind
                stages.append((city, name, records))
    for city, stage, records in stages:
        for m in records:
            v = m.get("validation") or {}
            yield dict(
                city=city,
                stage=stage,
                epoch=m["epoch"],
                loss=m["loss"],
                seconds=m["seconds"],
                saved_at=m.get("saved_at"),
                checkpoint=m.get("checkpoint"),
                train_n=m.get("n"),
                lr=" / ".join(map(str, m.get("lr", []))),
                peak_mib=m.get("peak_mib"),
                val_n=v.get("n"),
                best_epoch=m.get("best_epoch"),
                **{f"val_{k}": v.get(k) for k in METRICS},
            )


def average(rows, methods):
    return {
        b: {k: math.fsum(r["results"][b][k] for r in rows) / len(rows) for k in METRICS}
        for b in methods
    }


def check_field(rows, meta):
    """Check either stable tensor IDs or the original file digest, when recorded."""
    for key in ("field_id", "field_sha256"):
        ids = {r[key] for r in rows if r[key]}
        if meta.get(key):
            ids.add(meta[key])
        if len(ids) > 1:
            raise ValueError("Inconsistent shared Field checkpoints in this run")
    if any(r["field_id"] or r["field_sha256"] for r in rows):
        for key in ("field_id", "field_sha256"):
            if all(r[key] for r in rows):
                return
        # Legacy two-branch training runs have no per-city Field identifier.
        if all("field_val_beta" in r["results"] for r in rows):
            raise ValueError("Missing a common Field identifier across city reports")


def collect(run, cities=None):
    meta = {}
    for name in ("run.json", "protocol.json", "summary.json"):
        if (run / name).is_file():
            meta = read(run / name)
            break
    if cities is None:
        cities = meta.get(
            "cities", [c for c in REFERENCE["cities"] if (run / c / "report.json").exists()]
        )
        if isinstance(cities, dict):
            cities = list(cities)
    if not cities or len(set(cities)) != len(cities) or set(cities) - set(SOURCES):
        raise ValueError("Select a run directory containing completed city results")
    rows = [verify_city(run / city) for city in cities]
    check_field(rows, meta)
    methods = {b: label for b, label in METHODS.items() if all(b in r["results"] for r in rows)}
    field_set = meta.get("field_cities") or list(meta.get("recipe", {}).get("cities", {}))
    if not field_set and meta.get("field_path") and meta.get("field_sha256"):
        field_set = list(SOURCES)
    groups = {}
    for name, group in [("old8", OLD8), ("new7", NEW7), ("all15", set(SOURCES))]:
        part = [r for r in rows if r["city"] in group]
        if len(part) == len(group):
            groups[name] = dict(n=sum(r["n"] for r in part), macro=average(part, methods))
    flags = [v for r in rows for v in r["legacy_cpu"].values()]
    return dict(
        mode=meta.get("mode", "archive"),
        device=meta.get("device", "archived"),
        seed=meta.get("recipe", {}).get("seed"),
        started=meta.get("started"),
        field_cities=field_set,
        field_id=meta.get("field_id"),
        field_sha256=meta.get("field_sha256"),
        groups=groups,
        methods=methods,
        rows=rows,
        macro=average(rows, methods),
        n=sum(r["n"] for r in rows),
        identical=sum(flags),
        total=len(flags),
        history=list(histories(run, cities)),
    )


def all_rows(data):
    yield from data["rows"]
    yield dict(city="macro", n=data["n"], results=data["macro"])


def relative(row, key, metric):
    return 100 * (row["results"][key][metric] / row["results"]["sthgcn"][metric] - 1)


def numbers(row, key):
    return [f"{row['results'][key][k] * 100:.3f}" for k in METRICS]


def csv_text(records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def export_metrics(data):
    out = []
    for row in all_rows(data):
        for key, method in data["methods"].items():
            m = row["results"][key]
            chosen = row["city"] != "macro" and key == "validation"
            out.append(
                dict(
                    city=row["city"],
                    method=method,
                    branch=key,
                    n=row["n"],
                    hits1=m.get("hits1"),
                    hits5=m.get("hits5"),
                    **{f"{k}_pct": 100 * m[k] for k in METRICS},
                    **{f"relative_{k}_pct": relative(row, key, k) for k in METRICS},
                    selected_epochs="+".join(map(str, row["epochs"].values())) if chosen else "",
                    **dict(zip(("alpha", "beta", "gamma"), m.get("params") or [None] * 3)),
                    top5_sha256=m.get("top5_sha256"),
                )
            )
    return csv_text(out)


def print_table(data):
    rule = "─" * 72
    lines = [
        "",
        "  Test  /  PPT-17 + Field     ·     coefficients selected on validation",
        "  " + rule,
        "  City           Queries     Acc@1     Acc@5    NDCG@5     vs. STHGCN¹",
    ]

    def line(row, key, label):
        x, y, z = numbers(row, key)
        return (
            f"  {label:<13}{row['n']:>9,}{x:>10}{y:>10}{z:>10}{relative(row, key, 'acc1'):>+13.3f}%"
        )

    for row in all_rows(data):
        if row["city"] == "macro":
            lines.append("  " + rule)
        lines.append(line(row, "validation", row["city"].title()))
    lines.extend(
        [
            *[
                line(row, k, name)
                for k, name in (
                    ("ppt17", "Backbone"),
                    ("field_fixed_beta", "Field fixed"),
                    ("field_val_beta", "Field tuned"),
                )
                if k in data["methods"]
            ],
            line(row, "sthgcn", "STHGCN"),
            "  ¹ Relative Acc@1 change. Scores in %. Macro gives each city equal weight.",
        ]
    )
    if data["total"]:
        lines.append(
            f"  Legacy CPU (old 8 only)   {data['identical']}/{data['total']} identical Top-5 arrays"
        )
    for group, stats in data["groups"].items():
        lines.append(line(dict(n=stats["n"], results=stats["macro"]), "validation", group))
    flags = [flag for r in data["rows"] for flag in r["reference"].values()]
    lines.append(f"  Rounded Field15 scores   {sum(flags)}/{len(flags)} branch results match")
    for r in data["rows"]:
        diff = [METHODS.get(k, k) for k, v in r["reference"].items() if not v]
        if diff:
            lines.append(f"  {r['city'].title()} differs in {', '.join(diff)}")
    return "\n".join(lines)


def paper_tables(data):
    md = [
        "# Next-POI prediction",
        "",
        "Test scores (%) with validation-selected epochs and coefficients. Macro averages weight cities equally. STHGCN is a fixed reference.",
        "",
    ]
    tex = [
        r"% Requires booktabs. Test scores in percent. Bold marks the best displayed value.",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"City & Acc@1 & Acc@5 & NDCG@5 \\",
    ]
    for key, method in data["methods"].items():
        md.extend(
            [
                f"## {method}",
                "",
                "| City | Queries | Acc@1 | Acc@5 | NDCG@5 |",
                "|:---|---:|---:|---:|---:|",
            ]
        )
        tex.extend([r"\midrule", r"\multicolumn{4}{l}{\textit{" + method + r"}} \\"])
        for row in all_rows(data):
            label = row["city"].title()
            values = numbers(row, key)
            best = [
                v == max(float(numbers(row, k)[i]) for k in data["methods"])
                for i, v in enumerate(map(float, values))
            ]
            md.append(
                f"| {label} | {row['n']:,} | "
                + " | ".join(f"**{v}**" if b else v for v, b in zip(values, best))
                + " |"
            )
            tex.append(
                label
                + " & "
                + " & ".join(r"\textbf{" + v + "}" if b else v for v, b in zip(values, best))
                + r" \\"
            )
        md.append("")
    tex.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(md), "\n".join(tex)


def render(run, cities=None, *, destination=None):
    data = collect(run, cities)
    path = run / "report" if destination is None else destination.resolve()
    if destination is not None:
        path.mkdir(parents=True, exist_ok=False)
    md, tex = paper_tables(data)
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    write(path / "index.html", template.replace("__DATA__", payload))
    dump(path / "summary.json", data)
    write(path / "metrics.csv", export_metrics(data))
    write(path / "results.md", md)
    write(path / "results.tex", tex)
    if data["groups"]:
        write(
            path / "groups.csv",
            csv_text(
                [
                    dict(
                        group=group,
                        n=stats["n"],
                        branch=b,
                        **{k + "_pct": stats["macro"][b][k] * 100 for k in METRICS},
                        **{
                            "full_minus_" + k + "_pp": (
                                stats["macro"]["validation"][k] - stats["macro"][b][k]
                            )
                            * 100
                            for k in METRICS
                        },
                    )
                    for group, stats in data["groups"].items()
                    for b in data["methods"]
                ]
            ),
        )
    write(
        path / "paired.csv",
        csv_text(
            [
                dict(city=r["city"], reference=b, **p)
                for r in data["rows"]
                for b, p in r["paired"].items()
            ]
        ),
    )
    if data["history"]:
        write(path / "epochs.csv", csv_text(data["history"]))
    return print_table(data) + f"\n  Report         {path / 'index.html'}\n"
