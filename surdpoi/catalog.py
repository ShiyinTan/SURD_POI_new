"""Dataset-first results, with a rebuildable comparison across configurations and runs."""

import csv
import fcntl
import math
import os
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import yaml

from .config import NEW7, OLD8, REFERENCE, RESOURCES, SOURCES, recipe_digest, settings
from .io import dump, epoch_table, write
from .report import METHODS, METRICS, collect, csv_text, read, verify_city

LABELS = {
    **METHODS, "field_no_surd": "Field without SURD",
    "kernel_unified_past": "Kernel + Joint (past)",
    "kernel_unified_offline": "Kernel + Joint (offline)",
    "kernel_joint_past": "Kernel Field (joint, past only)",
    "kernel_joint_offline": "Kernel Field (joint, offline Train)",
    "kernel_past": "Kernel Field (past only)",
    "kernel_offline": "Kernel Field (offline Train)",
}
GROUPS = {"all15": set(SOURCES), "old8": OLD8, "new7": NEW7}
PAPER = "https://arxiv.org/pdf/2505.11239#page=14"


def local_params(spec, city):
    effective = settings(spec, city, "cpu", Path("."), Path("."))
    return {key: value for key, value in effective.items() if key not in {"device", "cache", "raw"}}


def start(root, spec, cities, options, mode, *, original=None, field_cities=None, kernel=None):
    """Keep each city's only copy under its dataset. Relative links support existing evaluators."""
    root = Path(root).resolve()
    check_root(root)
    name = options["name"]
    if not re.fullmatch(r"[^\W_][\w.-]{0,63}", name):
        raise ValueError("Use a short experiment name with letters, numbers, dashes or underscores")
    now = datetime.now().astimezone()
    uid = now.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    shared = root / "_shared" / uid
    shared.mkdir(exist_ok=False, parents=True)
    cache = root / "_shared" / "cache"
    cache.mkdir(exist_ok=True)
    (shared / "cache").symlink_to("../cache", target_is_directory=True)
    layout = dict(
        run_id=uid,
        experiment=name,
        mode=mode,
        started=now.isoformat(),
        checkpoints=options["checkpoints"],
        configs={},
        fields=list(field_cities or (spec or {}).get("cities", {})),
    )
    if original:
        layout["original"] = str(original)
    for city in cities:
        local = local_params(spec, city) if spec else {}
        if original and (original / city / "effective.json").is_file():
            effective = read(original / city / "effective.json")["config"]
            local = {k: v for k, v in effective.items() if k not in {"cache", "raw", "device"}}
        if mode == "field_no_surd":
            local = {"use_surd": False, "seed": spec["seed"]}
        if kernel is not None:
            local = dict(kernel, model=mode, batch_size=kernel.get("batch_size", 256))
            if mode.startswith("kernel_joint_"):
                local.update(local.pop("per_city")[city])
        config = dict(
            city=city,
            parameters=local,
            field_cities=layout["fields"],
            field_epochs=spec["field_epochs"] if spec else (
                kernel["kernel"]["epochs"] if mode.startswith("kernel_unified_")
                else (kernel or {}).get("epochs")
            ),
            alpha_grid=spec["alpha_grid"] if spec and mode != "field_no_surd" else None,
            beta_grid=spec["beta_grid"] if spec else None,
        )
        cfg_id = recipe_digest(config)[:12]
        layout["configs"][city] = cfg_id
        dest = root / city / f"{name}-{cfg_id}" / uid
        dest.mkdir(exist_ok=False, parents=True)
        (shared / city).symlink_to(os.path.relpath(dest, shared), target_is_directory=True)
        write(
            dest / "config.yaml",
            yaml.safe_dump(
                dict(
                    experiment=name,
                    config_id=cfg_id,
                    run_id=uid,
                    mode=mode,
                    checkpoints=options["checkpoints"],
                    field_from=options.get("field_from") if mode == "train" else None,
                    **config,
                ),
                sort_keys=False,
                allow_unicode=True,
            ),
        )
    dump(shared / "layout.json", layout)
    print(f"  Results    {root}\n  Run        {shared}", flush=True)
    return shared


def publish(shared, city, *, verified=None, control=None, rebuild=True):
    """A commit marker is written only after successful evaluation and verification."""
    if not (shared / "layout.json").exists():
        return  # Resuming an older run uses its original format.
    layout = read(shared / "layout.json")
    folder = shared / city
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    if (folder / "epochs.json").exists():
        epoch_table(folder, read(folder / "epochs.json"))
    info = read(folder / "report.json") if control is None else control
    if control is None:
        v = verified or verify_city(folder)
        scores = {k: v["results"][k] for k in LABELS if k in v["results"] and k != "sthgcn"}
    else:
        scores = {"field_no_surd": dict(**control, params=[0.0, control["beta"], 0.0])}
    meta = next(
        (read(shared / n) for n in ("run.json", "protocol.json") if (shared / n).is_file()), {}
    )
    field = (
        info.get("field_id")
        or meta.get("field_id")
        or info.get("field_sha256")
        or meta.get("field_sha256")
    )
    epochs = info.get("epochs", {})
    params = cfg["parameters"]
    rows = []
    for key, m in scores.items():
        a, b, _ = m.get("params") or [None] * 3
        if key.startswith("kernel_") and (type(a) not in (int, float) or not math.isfinite(a) or a<=0):
            raise ValueError("Kernel results require a strictly positive PPT-17 coefficient")
        model = key in ("validation", "ppt17") or key.startswith("kernel_")
        rows.append(
            dict(
                city=city,
                source=layout["mode"],
                method=("PPT-17 + " if key.startswith("kernel_") else "") + LABELS[key],
                branch=key,
                experiment=layout["experiment"],
                config_id=cfg["config_id"],
                run_id=layout["run_id"],
                n=m["n"],
                **{k + "_pct": m[k] * 100 for k in METRICS},
                selected_epochs="+".join(map(str, epochs.values())) if model else "",
                alpha=a,
                train_alpha=info.get("train_alpha"),
                profile_name=info.get("profile_name"),
                snapshot_days=params.get("days"),
                kernel_lr=params.get("kernel_lr"),
                ppt_loss_weight=params.get("ppt_loss_weight"),
                beta=b,
                field_id=field,
                shared_kernel_id=info.get("shared_kernel_id"),
                field_city_count=len(layout["fields"]) or None,
                field_epochs=cfg["field_epochs"],
                **{
                    k: params.get(k)
                    for k in (
                        "model",
                        "epochs",
                        "lr",
                        "stat_lr",
                        "lambda_surd",
                        "surd_route",
                        "batch_size",
                        "seed",
                    )
                },
                train_s=info.get("train_s"),
                eval_s=info.get("eval_s"),
                started=layout["started"],
                path=str(folder.resolve().relative_to(shared.parent.parent)),
                reference="",
            )
        )
    write(folder / "metrics.csv", csv_text([formatted(r) for r in rows]))
    dump(folder / "record.json", rows)
    if rebuild:
        summarize(shared.parent.parent)


def baseline_rows():
    result = []
    seen = set()
    with (RESOURCES / "baselines.csv").open(encoding="utf-8") as f:
        for item in csv.DictReader(f):
            city, model = item["city"], item["method"]
            if city not in SOURCES or (city, model) in seen:
                raise ValueError("Unknown or duplicate paper baseline")
            seen.add((city, model))
            scores = {k + "_pct": float(item[k + "_pct"]) for k in METRICS}
            a, b, c = scores.values()
            if not 0 <= a <= c <= b <= 100:
                raise ValueError(f"Invalid baseline for {model}/{city}")
            if model == "STHGCN" and any(
                abs(v - 100 * r) > 1e-9
                for v, r in zip(scores.values(), REFERENCE["cities"][city]["sthgcn"], strict=True)
            ):
                raise ValueError(f"STHGCN mismatch for {city}")
            result.append(
                dict(
                    city=city,
                    source="paper",
                    method=model,
                    branch=model,
                    **scores,
                    reference=f"Massive-STEPS Table {item['table']} {PAPER}",
                )
            )
    if any((c, "STHGCN") not in seen for c in SOURCES):
        raise ValueError("Incomplete STHGCN reference")
    return result


def macro_rows(data):
    groups = defaultdict(dict)
    for row in data:
        # Final city-specific kernels differ after fine-tuning. Only this branch
        # groups by the shared starting checkpoint. Never combine separate runs.
        group_id = row.get("field_id")
        if row.get("branch", "").startswith("kernel_unified_"):
            group_id = row.get("shared_kernel_id")
            if not group_id or not row.get("run_id") or row.get("source") != row["branch"]:
                raise ValueError("Missing unified run identity")
        key = (row.get("run_id"), row["method"], group_id)
        groups[key][row["city"]] = row
    for group, required in GROUPS.items():
        for by_city in groups.values():
            if not required <= by_city.keys():
                continue
            items = [by_city[c] for c in sorted(required)]
            first = items[0]
            row = {
                k: first.get(k)
                for k in (
                    "source",
                    "method",
                    "branch",
                    "experiment",
                    "run_id",
                    "field_id",
                    "field_city_count",
                    "field_epochs",
                    "started",
                )
            }
            if first.get("branch", "").startswith("kernel_unified_"):
                row["shared_kernel_id"] = first["shared_kernel_id"]
                row["field_id"] = None
            row.update(
                city=group,
                **{
                    k + "_pct": math.fsum(v[k + "_pct"] for v in items) / len(items)
                    for k in METRICS
                },
            )
            if first["source"] == "paper":
                row["reference"] = "Massive-STEPS Tables 10 and 11 " + PAPER
            else:
                row["n"] = sum(v["n"] for v in items)
                if first["source"] == "reported":
                    row["reference"]=first["reference"]
                else:
                    row["path"] = "_shared/" + first["run_id"]
            yield row


COLUMNS = (
    "city source method branch experiment config_id run_id n acc1_pct acc5_pct ndcg5_pct "
    "acc1_delta_pp acc5_delta_pp ndcg5_delta_pp model seed epochs selected_epochs lr stat_lr "
    "lambda_surd surd_route batch_size alpha beta field_id field_city_count field_epochs "
    "train_s eval_s started path reference shared_kernel_id profile_name train_alpha kernel_lr ppt_loss_weight snapshot_days"
).split()


def formatted(row, reference=None):
    out = {k: row.get(k) for k in COLUMNS}
    if reference is None:
        reference = [100 * x for x in REFERENCE["cities"][row["city"]]["sthgcn"]]
    for k, ref in zip(METRICS, reference, strict=True):
        value = row[k + "_pct"]
        out[k + "_pct"] = f"{value:.6f}"
        out[k + "_delta_pp"] = f"{value - ref:+.6f}"
    return out


def write_tables(root, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["city"]].append(row)
    md = [
        "# Massive-STEPS · Results",
        "",
        "Test scores in percent. Δ is the difference from STHGCN in percentage points. "
        "Macro averages require a complete group within one run. City weights are equal.",
        "",
        f"[Paper baselines · Tables 10 and 11]({PAPER}) · [Metrics and settings](summary.csv)",
        "",
    ]
    data = []
    for city in [*GROUPS, *SOURCES]:
        section = groups[city]
        if not section:
            continue
        base = next(r for r in section if r["source"] == "paper" and r["method"] == "STHGCN")
        ref = [base[k + "_pct"] for k in METRICS]
        title = {
            "all15": "All 15 · Macro",
            "old8": "Original 8 · Macro",
            "new7": "New 7 · Macro",
        }.get(city, city.title())
        md.extend(
            [
                f"## {title}",
                "",
                "| Method | Source | Experiment | Run | Epoch | α / β | Acc@1 | Acc@5 | NDCG@5 | Δ1 | Δ5 | ΔN5 |",
                "|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
            ]
        )
        local = sorted(
            (r for r in section if r["source"] != "paper"), key=lambda r: r["run_id"], reverse=True
        )
        paper = sorted((r for r in section if r["source"] == "paper"), key=lambda r: -r["acc1_pct"])
        for row in local + paper:
            rec = formatted(row, ref)
            data.append(rec)
            name = rec["experiment"] or "–"
            run = "–"
            if rec["run_id"] and rec["path"]:
                link = rec["path"] + ("/config.yaml" if rec["config_id"] else "/")
                run = f"[{rec['run_id'][4:8]}-{rec['run_id'][9:15]}-{rec['run_id'][-4:]}]({link})"
                if rec["config_id"]:
                    name += f" · {rec['config_id'][:8]}"
            coeff = "–" if rec["beta"] is None else f"{rec['alpha']:g} / {rec['beta']:g}"
            vals = [f"{row[k + '_pct']:.3f}" for k in METRICS]
            diff = [f"{float(rec[k + '_delta_pp']):+.3f}" for k in METRICS]
            line = [
                rec["method"],
                rec["source"],
                name,
                run,
                rec["selected_epochs"] or "–",
                coeff,
                *vals,
                *diff,
            ]
            md.append("| " + " | ".join(line) + " |")
        md.append("")
    write(root / "summary.csv", csv_text(data))
    write(root / "summary.md", "\n".join(md))


def check_root(root):
    if any((root / n).is_file() for n in ("layout.json", "run.json", "protocol.json")):
        raise ValueError("Select the dataset results root, not an individual run")
    if not (root / ".summary.lock").exists() and any(
        (root / n).exists() for n in ("summary.md", "summary.csv")
    ):
        raise ValueError(
            "This directory already contains unrelated tables. Choose another results root."
        )


def summarize(root):
    """Serialize publishers. Rebuild from completed records, never a previous summary."""
    root = Path(root).resolve()
    check_root(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = baseline_rows()
        for city in SOURCES:
            for path in sorted((root / city).glob("*/*/record.json")):
                records = read(path)
                if not records or any(
                    r["city"] != city
                    or r["run_id"] != path.parent.name
                    or r["path"] != str(path.parent.relative_to(root))
                    for r in records
                ):
                    raise ValueError(f"Misplaced experiment record {path}")
                rows.extend(records)
        write_tables(root, [*rows, *macro_rows(rows)])
    return root / "summary.md"


def import_run(source, root, name):
    """Import verified historical predictions and logs. Never edit or move source files."""
    source, root = source.resolve(), root.resolve()
    if source == root:
        raise ValueError("Choose a separate dataset results directory")
    check_root(root)
    data = collect(source)
    original = next(
        (read(source / n) for n in ("run.json", "protocol.json") if (source / n).is_file()), {}
    )
    spec = original.get("recipe")
    # The original field15 script recorded the extra training run instead of its recipe.
    if not spec and original.get("extra"):
        manifest = Path(original["extra"]) / "run.json"
        if manifest.is_file():
            spec = read(manifest).get("recipe")
    cities = [row["city"] for row in data["rows"]]
    digest = recipe_digest(
        dict(
            source=str(source),
            name=name,
            cities={
                r["city"]: {k: m.get("top5_sha256") for k, m in r["results"].items()}
                for r in data["rows"]
            },
        )
    )
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shared = None
        for marker in (root / "_shared").glob("*/import.json"):
            if read(marker).get("digest") == digest:
                shared = marker.parent
                break
        if shared is None:
            shared = start(
                root,
                spec,
                cities,
                dict(name=name, checkpoints=None),
                "import",
                original=source,
                field_cities=data["field_cities"],
            )
            dump(shared / "import.json", dict(source=str(source), digest=digest))
        meta = dict(
            mode="import",
            cities=cities,
            field_id=data["field_id"],
            field_sha256=data["field_sha256"],
            field_cities=data["field_cities"],
            device=data["device"],
            started=data["started"],
        )
        if spec:
            meta["recipe"] = spec
        dump(shared / "protocol.json", meta)
        field_file = source / "shared/checkpoints/field/history.json"
        if not field_file.is_file() and original.get("extra") and original.get("field_sha256"):
            import hashlib

            path = Path(original["extra"])
            if (path / "field.pt").is_file():
                with (path / "field.pt").open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == original["field_sha256"]:
                        field_file = path / "shared/checkpoints/field/history.json"
        if field_file.is_file():
            history = read(field_file)
            dump(shared / "shared/checkpoints/field/history.json", history)
            epoch_table(shared / "shared", {"field": history})
        for city in cities:
            target = shared / city
            for filename in (
                "report.json",
                "validation.json",
                "ablation_validation.json",
                "predictions.npz",
                "epochs.json",
                "effective.json",
            ):
                src = source / city / filename
                if src.is_file():
                    shutil.copyfile(src, target / filename)
            publish(shared, city, rebuild=False)
        summarize(root)
    return shared
