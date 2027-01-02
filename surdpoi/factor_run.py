"""Serial V5 experiment and audit. Never write into the V2 source tree."""

import argparse
import fcntl
import hashlib
import math
import os
import re
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from audit_joint import verify

from .cli import device as resolve_device
from .config import REFERENCE, ROOT, SOURCES, positive, read_yaml, recipe_digest
from .data.download import HASHES
from .evaluation import field_digest
from .factor_fit import train
from .top_one import local_fit, profiles
from .factor_kernel import Correction, factors, inputs
from .factor_score import choose, grid, rank, validation
from .selected_config import load_cohort, v5_config
from .io import atomic, dump, load, log, save, write
from .kernel import checked_metrics
from .provenance import snapshot
from .report import METRICS, csv_text, read
from .unified import check_selection, plan


def config(path):
    cfg = read_yaml(path)
    ints = ("rank", "iterations", "support", "train_stride", "epochs", "trees")
    if set(cfg) != set(ints) | {"lr", "strengths", "alpha_scales"} or not positive(
        cfg["lr"]
    ):
        raise ValueError("Malformed V5 configuration")
    if any(type(cfg[k]) != int or cfg[k] < 1 for k in ints) or cfg["train_stride"] < 2:
        raise ValueError("Use positive counts and a calibration stride of at least two")
    for key in ("strengths", "alpha_scales"):
        items = cfg[key]
        if (
            not isinstance(items, list)
            or not items
            or any(
                not positive(v) for v in (items[1:] if key == "strengths" else items)
            )
            or len(items) != len(set(items))
        ):
            raise ValueError("Bad grid")
    if (
        cfg["strengths"][0] != 0
        or len(cfg["strengths"]) < 2
        or max(cfg["strengths"]) >= 1
        or 1 not in cfg["alpha_scales"]
    ):
        raise ValueError("Keep a paired control and positive corrections")
    return cfg


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files(raw, cities, splits):
    for c in cities:
        for split in splits:
            path = raw / f"tab_{c}_{split}.parquet"
            if digest(path) != HASHES[path.name]:
                raise ValueError(f"Unexpected input {path}")


def source_v2(src):
    spec = read(src / "unified.json")
    complete = read(src / "complete.json")
    shared = load(src / "shared" / "kernel.pt")
    if not (
        spec.get("search", {}).get("protect_top5")
        and spec == plan(spec["recipe"], search=spec["search"])
        and spec["recipe"]["protocol"] == "past"
        and complete["cities"] == spec["cities"] == list(SOURCES)
        and complete["plan_id"] == shared["plan_id"] == recipe_digest(spec)
        and complete["shared_kernel_id"]
        == shared["field_id"]
        == field_digest(shared["state"])
    ):
        raise ValueError("Supply the completed V2 15-city past run")
    frozen = read(src / "frozen.json")
    for c in spec["cities"]:
        if check_selection(src, spec, c, shared) != frozen[c]:
            raise ValueError(f"Source decision changed for {c}")
    return shared


def publish(path, content, locked):
    if locked:
        if path.read_text() != content:
            raise ValueError(f"Frozen artifact mismatch in {path}")
    else:
        write(path, content)


def prepare(run, src, raw, cfg, device, shared):
    locked = (run / "frozen.json").is_file()
    cache = run / "cache"
    cache.mkdir(exist_ok=True)
    cities = read(run / "plan.json")["cities"]
    if not (run / "correction.pt").exists():
        if (run / "frozen.json").exists():
            raise ValueError("Frozen checkpoint missing")
        train(run, list(SOURCES), raw, cache, device, shared["state"], cfg)
    state = load(run / "correction.pt")
    expected = {
        c: math.ceil(REFERENCE["cities"][c]["train_count"] / cfg["train_stride"])
        for c in SOURCES
    }
    if (
        state["counts"] != expected
        or len(state["history"]) != cfg["epochs"]
        or any(
            h["epoch"] != i
            or h["n"] != sum(expected.values())
            or not math.isfinite(h["loss"])
            for i, h in enumerate(state["history"], 1)
        )
    ):
        raise ValueError("Incomplete correction fit")
    if read(run / "epochs.json") != {"correction": state["history"]}:
        raise ValueError("Correction history mismatch")
    net = Correction().to(device)
    net.load_state_dict(state["state"])
    frozen = {
        "shared": digest(run / "correction.pt"),
        "plan": digest(run / "plan.json"),
        "cities": {},
    }
    records = []
    for c in cities:
        folder = run / c
        bundle = load(src / c / "joint.pt")
        fp = folder / "factors.pt"
        key = folder / "validation.json"
        ranker_file = folder / "ranker.pt"
        if not key.exists():
            if (run / "frozen.json").exists():
                raise ValueError("Missing frozen selection")
            fitted = local_fit(run, c, raw, cache, device, shared["state"], cfg, net)
            save(ranker_file, fitted)
            a, _, v = inputs(c, 0, raw, cache)
            w = factors(
                a, v, np.zeros(len(a["p"]), bool), cfg["rank"], cfg["iterations"]
            )
            w["profiles"] = profiles(a, np.zeros(len(a["p"]), bool), v)
            save(fp, w)
            w["tree"] = fitted["tree"]
            del a
            scores = validation(c, bundle, net, w, raw, cache, device, cfg)
            del w
            dump(
                key,
                dict(
                    scores=scores,
                    weights=digest(fp),
                    ranker=digest(ranker_file),
                    head=frozen["shared"],
                    base=digest(src / c / "joint.pt"),
                ),
            )
        info = read(key)
        scores = info["scores"]
        fitted = load(ranker_file)
        if (
            len(fitted["history"]) != cfg["trees"]
            or fitted["queries"] != expected[c]
            or not all(math.isfinite(x["train_logloss"]) for x in fitted["history"])
            or (folder / "ranker.csv").read_text() != csv_text(fitted["history"])
        ):
            raise ValueError("Invalid ranker training log")
        if (
            info["weights"] != digest(fp)
            or info["ranker"] != digest(ranker_file)
            or info["base"] != digest(src / c / "joint.pt")
            or info["head"] != frozen["shared"]
            or [(r["alpha"], r["strength"]) for r in scores]
            != grid(bundle["config"]["alpha"], cfg)
            or any(r["n"] != REFERENCE["cities"][c]["val_n"] for r in scores)
        ):
            raise ValueError(f"Stale validation input for {c}")
        choice = choose(scores)
        selected = choice["selected"]
        frozen["cities"][c] = dict(**choice, validation_hash=digest(key))
        records.extend(dict(city=c, selected=int(r == selected), **r) for r in scores)
        publish(folder / "validation.csv", csv_text(scores), locked)
        if locked:
            if read(folder / "selection.json") != choice:
                raise ValueError(f"{c}: frozen selection mismatch")
        else:
            dump(folder / "selection.json", choice)
        log(
            run,
            f"{c} | val Acc@1 {100 * scores[0]['acc1']:.3f} -> {100 * selected['acc1']:.3f} | alpha {selected['alpha']:g} | strength {selected['strength']:g} | all_metrics_preserved {choice['all_metrics_preserved']}",
        )
    publish(run / "search.csv", csv_text(records), locked)
    lock = run / "frozen.json"
    if lock.exists():
        if read(lock) != frozen:
            raise ValueError("Selection, input or checkpoint changed after freeze")
    else:
        dump(lock, frozen)
    return net, frozen


def row(city, before, after, settings, chosen, v2hits, hits):
    selected = chosen["selected"]
    r = dict(
        city=city,
        n=after["n"],
        alpha=selected["alpha"],
        beta=1.0,
        strength=selected["strength"],
        v2_profile=settings["profile_name"],
        days=settings["days"],
        v2_alpha=settings["alpha"],
        val_all_metrics_preserved=chosen["all_metrics_preserved"],
        gained_top1=int((hits & ~v2hits).sum()),
        lost_top1=int((~hits & v2hits).sum()),
    )
    for k, ref in zip(METRICS, REFERENCE["cities"][city]["sthgcn"], strict=True):
        r.update(
            {
                f"sthgcn_{k}_pct": 100 * ref,
                f"v2_{k}_pct": 100 * before[k],
                f"v5_{k}_pct": 100 * after[k],
                f"vs_v2_{k}_pp": 100 * (after[k] - before[k]),
                f"vs_sthgcn_{k}_pp": 100 * (after[k] - ref),
            }
        )
    return r


def evaluate(run, src, raw, cfg, device, net, frozen, audit):
    if (
        frozen != read(run / "frozen.json")
        or list(frozen["cities"]) != read(run / "plan.json")["cities"]
    ):
        raise ValueError("Test requires the complete frozen cohort")
    check_files(raw, frozen["cities"], ["test"])
    output = []
    for city, choice in frozen["cities"].items():
        folder = run / city
        meta, _, oldhit = verify(src / city, city)
        prev = load(src / city / "joint.pt")
        selected = choice["selected"]
        settings = [
            (prev["config"]["alpha"], 0.0),
            (selected["alpha"], selected["strength"]),
        ]
        dest = folder / "predictions.npz"
        if not dest.exists():
            if audit or (run / "complete.json").exists():
                raise ValueError("Missing test predictions")
            w = load(folder / "factors.pt")
            w["tree"] = load(folder / "ranker.pt")["tree"]
            control, new = rank(
                city,
                prev,
                net,
                w,
                raw,
                run / "cache",
                device,
                2,
                settings,
                cfg,
            )
            del w
            with np.load(src / city / "predictions.npz") as z:
                if not all(np.array_equal(control[k], z[k]) for k in control):
                    raise ValueError(f"{city}: V2 test replay mismatch")
            with atomic(dest) as tmp, tmp.open("wb") as file:
                np.savez_compressed(file, **new)
        with np.load(dest) as z:
            score = checked_metrics(city, z)
            hits = z["y"] == z["top"][:, 0]
        result = row(city, meta["test"], score, prev["config"], choice, oldhit, hits)
        report = dict(
            city=city,
            control=meta["test"],
            test=score,
            comparison=result,
            decision=choice,
            base_run=str(src),
            correction=frozen["shared"],
            predictions=digest(dest),
        )
        if (folder / "report.json").exists():
            if report != read(folder / "report.json"):
                raise ValueError(f"{city}: test audit mismatch")
        elif audit or (run / "complete.json").exists():
            raise ValueError("Missing report")
        else:
            dump(folder / "report.json", report)
        output.append(result)
        log(run, f"{city} | test Acc@1 {100 * score['acc1']:.3f} | verified")
    return output


def summaries(rows, run, src):
    macro = {"city": "all15" if len(rows) == 15 else f"subset_{len(rows)}"}
    for k in rows[0]:
        if k.endswith(("_pct", "_pp")):
            macro[k] = float(np.mean([r[k] for r in rows]))
        elif k in ("n", "gained_top1", "lost_top1"):
            macro[k] = sum(r[k] for r in rows)
    lines = [
        "# V5 | PPT-17 + Kernel Joint and Top-1 reranking",
        "",
        f"Run `{run.name}` · V2 `{src.name}` · Acc@1 / Acc@5 / NDCG@5 in % · gaps in percentage points",
        "",
        "Latent parameters use the full Train split. The dynamic history follows V2 past. Model fitting follows the published partitions, which overlap in time.",
        "",
        "Validation selection maximizes Top-1 hits. There is no Acc@5 or NDCG floor. V5 uses the shared correction at unit strength, with one local classifier calibrated on Train per city.",
        "",
        "| City | STHGCN | V2 | V5 | Δ STHGCN | Δ V2 | α | Ranker weight |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in [*rows, macro]:
        scores = [
            " / ".join(f"{r[f'{m}_{k}_pct']:.3f}" for k in METRICS)
            for m in ("sthgcn", "v2", "v5")
        ]
        gaps = [
            " / ".join(f"{r[f'vs_{m}_{k}_pp']:+.3f}" for k in METRICS)
            for m in ("sthgcn", "v2")
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    r["city"],
                    *scores,
                    *gaps,
                    str(r.get("alpha", "—")),
                    str(r.get("strength", "—")),
                ]
            )
            + " |"
        )
    for k in METRICS:
        missing = [r["city"] for r in rows if r[f"vs_sthgcn_{k}_pp"] <= 0]
        lines.extend(
            [
                "",
                f"**{k}** · {len(rows) - len(missing)}/{len(rows)} above STHGCN · remaining {', '.join(missing) or 'none'}",
            ]
        )
    lines.extend(
        [
            "",
            "All three higher in "
            + str(sum(all(r[f"vs_sthgcn_{k}_pp"] > 0 for k in METRICS) for r in rows))
            + " cities.",
        ]
    )
    return {
        "summary.csv": csv_text([*rows, macro]),
        "summary.md": "\n".join(lines) + "\n",
    }


def score_selected(args, src, raw, device):
    cohort = args.cities or list(SOURCES)
    specs = load_cohort(cohort)
    out = args.out.resolve()
    if args.out == ROOT / "results/unified15_factor_v5":
        out = ROOT / "results/selected_config_default"
    if out.is_relative_to(src.parent.parent):
        raise ValueError("Use a separate output root")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for city, spec in specs.items():
        bundle = load(src / city / "joint.pt")
        if float(bundle["config"]["beta"]) != float(spec["beta"]):
            raise ValueError(f"{city}: selected beta does not match the V2 checkpoint")
        if spec["strength"] == 0 and float(bundle["config"]["alpha"]) != float(spec["alpha"]):
            raise ValueError(f"{city}: selected alpha does not match the V2 checkpoint")
        if spec["strength"] > 0:
            run = ROOT / spec["run"]
        else:
            run = ROOT / "results/unified15_factor_v5/_shared/20270102-214450-e85c5bcc"
        state = load(run / "correction.pt")
        net = Correction().to(device)
        net.load_state_dict(state["state"])
        weights = load(run / city / "factors.pt")
        weights["tree"] = load(run / city / "ranker.pt")["tree"]
        scored = rank(
            city,
            bundle,
            net,
            weights,
            raw,
            run / "cache",
            device,
            2,
            [(float(spec["alpha"]), float(spec["strength"]))],
            v5_config(spec),
        )[0]
        reference = (
            ROOT / spec["run"] / city / "predictions.npz"
            if spec["strength"] > 0
            else src / city / "predictions.npz"
        )
        with np.load(reference) as saved:
            matched = all(np.array_equal(scored[k], saved[k]) for k in ("top", "y", "query_index"))
        dest = out / f"{city}.npz"
        with atomic(dest) as tmp, tmp.open("wb") as file:
            np.savez_compressed(file, **scored)
        row = dict(
            city=city,
            source=spec["source"],
            alpha=spec["alpha"],
            beta=spec["beta"],
            strength=spec["strength"],
            matched=matched,
            reference=str(reference),
            config=spec["path"],
        )
        rows.append(row)
        print(
            f"{city} | loaded {spec['path']} | alpha {spec['alpha']} | strength {spec['strength']} | {'MATCH' if matched else 'MISMATCH'}",
            flush=True,
        )
        if not matched:
            raise ValueError(f"{city}: loaded settings do not match the saved predictions")
    write(out / "verify.txt", "\n".join(f"{r['city']} {r['matched']} {r['reference']}" for r in rows) + "\n")
    print(f"PASS | {out}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2", type=Path)
    parser.add_argument(
        "--cities",
        nargs="+",
        choices=tuple(SOURCES),
        help="Evaluation cohort only. Shared correction training always uses all 15 cities.",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/factor_v5.yaml")
    parser.add_argument("--raw", type=Path, default=ROOT / "replay_data")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/unified15_factor_v5"
    )
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--audit", type=Path)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if (
        not args.audit
        and args.device == "cuda:0"
        and (
            not re.fullmatch(r"\d+", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            or torch.cuda.device_count() != 1
        )
    ):
        raise ValueError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    device = "cpu" if args.audit else resolve_device(args.device)
    torch.set_num_threads(3)
    src = args.v2.resolve()
    raw = args.raw.resolve()
    if not args.train and not args.resume and not args.audit:
        source_v2(src)
        score_selected(args, src, raw, device)
        return
    cfg = config(args.config)
    shared = source_v2(src)
    if args.resume or args.audit:
        if args.cities:
            raise ValueError("Resume and audit load the original evaluation cohort")
        cohort = read((args.resume or args.audit) / "plan.json")["cities"]
    else:
        cohort = args.cities or list(SOURCES)
    if not cohort or len(set(cohort)) != len(cohort) or not set(cohort) <= set(SOURCES):
        raise ValueError("Expected distinct cities")
    check_files(raw, SOURCES, ["train"])
    check_files(raw, cohort, ["validation"])
    meta = dict(
        cities=cohort,
        v2=str(src),
        v2_plan=digest(src / "unified.json"),
        shared=shared["field_id"],
        raw=str(raw),
        cfg=cfg,
        sklearn=version("scikit-learn"),
        device=device,
    )
    if args.resume or args.audit:
        run = (args.resume or args.audit).resolve()
        if run.parent.name != "_shared" or run == src:
            raise ValueError("Expected a V5 run directory")
        previous = read(run / "plan.json")
        if args.audit:
            meta["device"] = previous["device"]
        if (run / "complete.json").exists() and digest(run / "frozen.json") != read(
            run / "complete.json"
        )["frozen"]:
            raise ValueError("Frozen selection mismatch")
        if meta != previous or (args.audit and not (run / "complete.json").exists()):
            raise ValueError("Run metadata mismatch or incomplete audit input")
    else:
        name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        out = args.out.resolve()
        if args.out == ROOT / "results/unified15_factor_v5" and len(cohort) < 15:
            out = ROOT / "results" / ("factor_v5_" + "_".join(cohort))
        if out.is_relative_to(src.parent.parent):
            raise ValueError("Use a separate output root")
        run = out / "_shared" / name
        run.mkdir(parents=True)
        dump(run / "plan.json", meta)
        snapshot(run)
        for c in cohort:
            dest = out / c / "kernel_factor_v5" / name
            dest.mkdir(parents=True)
            (run / c).symlink_to(
                Path("../..") / dest.relative_to(out), target_is_directory=True
            )
    print(f"V5 run {run}", flush=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        net, frozen = prepare(run, src, raw, cfg, device, shared)
        rows = evaluate(run, src, raw, cfg, device, net, frozen, bool(args.audit))
        if sum(r["n"] for r in rows) != sum(
            REFERENCE["cities"][c]["n"] for c in cohort
        ):
            raise ValueError("Unexpected test count")
        for filename, content in summaries(rows, run, src).items():
            if args.audit:
                if (run / filename).read_text() != content:
                    raise ValueError(f"Summary mismatch in {filename}")
            else:
                for parent in (run, run.parent.parent):
                    write(parent / filename, content)
        done = dict(
            run=run.name,
            cities=cohort,
            frozen=digest(run / "frozen.json"),
            summary=digest(run / "summary.csv"),
        )
        if args.audit or (run / "complete.json").exists():
            if read(run / "complete.json") != done:
                raise ValueError("Audit marker mismatch")
        else:
            dump(run / "complete.json", done)
        write(
            run / "audit.log",
            f"PASS {len(rows)} cities | controls, ledgers, validation selection, digests and test metrics\n",
        )
        print(f"PASS | {run / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
