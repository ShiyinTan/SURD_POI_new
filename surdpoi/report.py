"""Rebuild a paper table from saved rankings without running a model."""

import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from .config import REFERENCE
from .evaluation import top_digest
from .io import dump, write
from .metrics import metrics, quality

METHODS = {"validation": "PPT-17 + Field", "ppt17": "PPT-17", "sthgcn": "STHGCN"}
METRICS = ("acc1", "acc5", "ndcg5")
HEADINGS = ("Acc@1", "Acc@5", "NDCG@5")


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def verify_city(folder):
    """Accept the released format and the current format. Never consume oracle scores."""
    city = folder.name
    ref = REFERENCE["cities"][city]
    info = read(folder / "report.json")
    for key in ("city", "train_count", "dictionary", "test_key", "val_key"):
        if info[key] != ref[key]:
            raise ValueError(f"{city} has an incompatible {key}")
    validation = read(folder / "validation.json")
    grid = validation["grid"]
    chosen = max(grid, key=lambda k: quality(grid[k]))
    params = grid[chosen]["params"]
    if (
        not isinstance(params, list)
        or len(params) != 3
        or not all(type(x) in (int, float) and math.isfinite(x) for x in params)
    ):
        raise ValueError("Invalid coefficients")
    if chosen != validation["winner"] or params != info["test"]["validation"]["params"]:
        raise ValueError(f"{city} has inconsistent validation selection")
    n = ref["test"]["validation"]["n"]
    flags = dict(
        epochs=ref["epochs"] == info["epochs"],
        coefficients=params == ref["test"]["validation"]["params"],
    )
    if set(info["epochs"]) not in ({"dynamic"}, {"static", "dynamic"}) or not all(
        type(e) is int and e >= 1 for e in info["epochs"].values()
    ):
        raise ValueError("Invalid epoch selection")
    results = {"sthgcn": dict(zip(METRICS, ref["sthgcn"], strict=True))}
    with np.load(folder / "predictions.npz", allow_pickle=False) as a:
        y = a["y"]
        if y.shape != (n,) or y.dtype.kind not in "iu":
            raise ValueError(f"{city} label count or type mismatch")
        if "query_index" in a and (
            a["query_index"].shape != (n,) or np.unique(a["query_index"]).size != n
        ):
            raise ValueError(f"{city} query IDs are not unique")
        vocab = a.get("output_ids")
        if vocab is not None and (
            vocab.shape != (info["dictionary"],)
            or np.any(np.diff(vocab) <= 0)
            or not np.isin(y, vocab).all()
        ):
            raise ValueError(f"{city} invalid output dictionary")
        for branch in ("validation", "ppt17"):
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
            flags[branch] = digest == ref["test"][branch]["top5_sha256"]
            results[branch] = {**actual, "top5_sha256": digest}
    return dict(
        city=city, n=n, epochs=info["epochs"], params=params, results=results, reference=flags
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


def collect(run, cities=None):
    meta = read(run / "run.json") if (run / "run.json").exists() else {}
    if not meta and (run / "summary.json").exists():
        old = read(run / "summary.json")
        meta = dict(mode=old.get("mode", "archive"), device=old.get("device", "archived"))
    if cities is None:
        cities = meta.get(
            "cities", [c for c in REFERENCE["cities"] if (run / c / "report.json").exists()]
        )
    if not cities or len(set(cities)) != len(cities) or set(cities) - set(REFERENCE["cities"]):
        raise ValueError("Select a run directory containing completed city results")
    rows = [verify_city(run / city) for city in cities]
    macro = {
        key: {m: math.fsum(row["results"][key][m] for row in rows) / len(rows) for m in METRICS}
        for key in METHODS
    }
    matched = sum(r["reference"][key] for r in rows for key in ("validation", "ppt17"))
    return dict(
        mode=meta.get("mode", "archive"),
        device=meta.get("device", "archived"),
        seed=meta.get("recipe", {}).get("seed"),
        started=meta.get("started"),
        rows=rows,
        macro=macro,
        n=sum(r["n"] for r in rows),
        identical=matched,
        total=2 * len(rows),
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
        for key, method in METHODS.items():
            m = row["results"][key]
            chosen = row["city"] != "macro" and key == "validation"
            out.append(
                dict(
                    city=row["city"],
                    method=method,
                    n=row["n"],
                    hits1=m.get("hits1"),
                    hits5=m.get("hits5"),
                    **{f"{k}_pct": 100 * m[k] for k in METRICS},
                    **{f"relative_{k}_pct": relative(row, key, k) for k in METRICS},
                    selected_epochs="+".join(map(str, row["epochs"].values())) if chosen else "",
                    **dict(
                        zip(("alpha", "beta", "gamma"), row["params"] if chosen else [None] * 3)
                    ),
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
            line(row, "ppt17", "Backbone"),
            line(row, "sthgcn", "STHGCN"),
            "  ¹ Relative Acc@1 change. Scores in %. Macro gives each city equal weight.",
            f"  Published CPU checkpoint   {data['identical']}/{data['total']} identical Top-5 rankings",
        ]
    )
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
    for key, method in METHODS.items():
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
                v == max(float(numbers(row, k)[i]) for k in METHODS)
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


def render(run, cities=None):
    data = collect(run, cities)
    path = run / "report"
    md, tex = paper_tables(data)
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    write(path / "index.html", template.replace("__DATA__", payload))
    dump(path / "summary.json", data)
    write(path / "metrics.csv", export_metrics(data))
    write(path / "results.md", md)
    write(path / "results.tex", tex)
    if data["history"]:
        write(path / "epochs.csv", csv_text(data["history"]))
    return print_table(data) + f"\n  Report         {path / 'index.html'}\n"
