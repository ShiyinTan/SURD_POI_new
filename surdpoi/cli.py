"""Public commands for training, evaluation and inspecting a saved run."""

import argparse
import fcntl
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .config import REFERENCE, ROOT, SOURCES, recipe, recipe_digest, settings


def parser():
    p = argparse.ArgumentParser(
        prog="python main.py",
        allow_abbrev=False,
        description="SURD-POI  |  Full-catalog next-place prediction",
    )
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("train", "Fit the shared field once, then train city models."),
        ("eval", "Evaluate published weights or a local refit.pt."),
    ]:
        s = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        if name == "eval":
            s.add_argument("weights", type=Path, help="Checkpoint or completed run directory")
        s.add_argument(
            "--cities",
            metavar="CITY",
            nargs="+",
            choices=tuple(SOURCES),
            help="Space-separated subset. Default: all available cities.",
        )
        s.add_argument(
            "--device", default="auto", metavar="DEVICE", help="auto (default), cpu or cuda:0"
        )
        s.add_argument(
            "--data",
            dest="raw",
            type=Path,
            default=ROOT / "replay_data",
            help="Massive-STEPS parquet directory",
        )
        s.add_argument("--out", type=Path, help="New output directory (default: runs/<timestamp>)")
    for name, desc in [
        ("resume", "Continue an interrupted training run at an epoch boundary."),
        ("report", "Recompute and export metrics from saved predictions."),
    ]:
        s = commands.add_parser(name, help=desc, description=desc, allow_abbrev=False)
        s.add_argument("run", type=Path)
    return p


def device(spec):
    import torch

    if spec == "auto":
        spec = "cuda:0" if torch.cuda.is_available() else "cpu"
    if spec == "cpu":
        return spec
    if spec == "cuda":
        spec = "cuda:0"
    if (
        not spec.startswith("cuda:")
        or not spec[5:].isdigit()
        or not torch.cuda.is_available()
        or int(spec[5:]) >= torch.cuda.device_count()
    ):
        raise ValueError(f"{spec} unavailable. Check CUDA_VISIBLE_DEVICES and your PyTorch build.")
    torch.cuda.set_device(int(spec[5:]))
    return spec


def get_weights(path):
    from .io import load

    if path.is_dir():
        path = path / "refit.pt"
    pack = load(path)
    if (
        not isinstance(pack, dict)
        or pack.get("config_sha256") != REFERENCE["config_sha256"]
        or not {"field", "cities"} <= pack.keys()
        or not pack["cities"]
        or set(pack["cities"]) - set(SOURCES)
    ):
        raise ValueError("Expected the eight-city checkpoint or a compatible refit.pt")
    if "recipe_sha256" in pack and pack["recipe_sha256"] != recipe_digest(pack["recipe"]):
        raise ValueError("Checkpoint recipe checksum mismatch")
    return path, pack


def configure(a):
    import torch

    pack = None
    if a.command == "resume":
        a.out = a.run.resolve()
        meta = json.loads((a.out / "run.json").read_text())
        if meta["mode"] != "train" or meta["status"] == "complete":
            raise ValueError("Only unfinished training runs can be resumed")
        a.device = device(meta["device"])
        a.raw = Path(meta["data"])
        a.cities = meta["cities"]
        spec = recipe(meta["recipe"])
        if meta.get("recipe_sha256", recipe_digest(spec)) != recipe_digest(spec):
            raise ValueError("Saved recipe changed since training began")
    else:
        a.device = device(a.device)
        if a.command == "eval":
            a.weights, pack = get_weights(a.weights)
        spec = recipe(pack.get("recipe") if pack else None)
        available = pack["cities"] if pack else spec["cities"]
        if a.cities and (len(a.cities) != len(set(a.cities)) or set(a.cities) - set(available)):
            raise ValueError("Duplicate city or missing city in checkpoint")
        a.cities = [c for c in spec["cities"] if c in (a.cities or available)]
        a.raw = a.raw.resolve()
        a.out = (
            a.out or Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + a.command)
        ).resolve()
        a.out.mkdir(parents=True, exist_ok=False)
        meta = dict(
            mode=a.command,
            device=a.device,
            data=str(a.raw),
            cities=a.cities,
            recipe=spec,
            torch=str(torch.__version__),
            python=platform.python_version(),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(a.device) if a.device.startswith("cuda") else None,
            started=datetime.now().astimezone().isoformat(),
            invocations=[],
        )
        if pack:
            meta["weights"] = str(a.weights.resolve())
            with a.weights.open("rb") as f:
                meta["weights_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return spec, meta, pack


def launch(a):
    if a.command == "resume":
        a.out = a.run.resolve()
    else:
        spec, meta, pack = configure(a)
    with (a.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is writing this run") from exc
        if a.command == "resume":
            spec, meta, pack = configure(a)
        run(a, spec, meta, pack)


def run(a, spec, meta, pack):
    import torch

    from .data.download import fetch_missing
    from .data.native import build
    from .evaluation import score_city
    from .io import dump, load, log, save
    from .model.field import Field
    from .provenance import snapshot
    from .report import render
    from .training import train_local, train_shared

    meta.update(status="running", recipe_sha256=recipe_digest(spec))
    meta["invocations"].append(sys.argv)
    dump(a.out / "run.json", meta)
    out = a.out
    train = meta["mode"] == "train"
    try:
        log(
            out,
            f"\n  SURD-POI   /   {a.command.upper()}    ·    {a.device}    ·    {len(a.cities)} {'city' if len(a.cities) == 1 else 'cities'}    ·    seed {spec['seed']}",
        )
        log(out, f"  Output     {out}\n")
        if a.command != "resume" or not (out / "source.zip").is_file():
            snapshot(out)
        if train:
            log(out, "  Shared field   ·   all eight training splits")
            log(out, "  V@1 / V@5 / VN@5 = validation Acc@1 / Acc@5 / NDCG@5 (%)    * new best")
        fetch_missing(a.raw, spec["cities"] if train else a.cities)
        build()
        if train:
            pack = dict(
                field=train_shared(spec, a),
                cities={},
                recipe=spec,
                recipe_sha256=recipe_digest(spec),
                config_sha256=REFERENCE["config_sha256"],
            )
        field = Field()
        field.load_state_dict(pack["field"])
        field.to(a.device).eval()
        for i, city in enumerate(a.cities, 1):
            torch.set_num_threads(3 if city == "bandung" else 1)
            if a.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(a.device)
            cfg = settings(spec, city, a.device, a.raw, out)
            log(
                out,
                f"\n  [{i:02}/{len(a.cities):02}] {city.title()}   /   {cfg['model'][6:]}   ·   {cfg['surd_route']}   ·   λ {cfg['lambda_surd']:g}",
            )
            folder = out / city
            folder.mkdir(exist_ok=a.command == "resume")
            dump(folder / "effective.json", dict(config=cfg))
            ckfile = folder / "best.pt"
            completed = folder / "report.json"
            if (
                train
                and ckfile.exists()
                and completed.exists()
                and (folder / "predictions.npz").exists()
            ):
                pack["cities"][city] = load(ckfile)
                log(out, "  Completed earlier · reusing saved result")
                continue
            t = time.perf_counter()
            if train:
                ck = train_local(city, cfg, folder)
                save(ckfile, ck)
                pack["cities"][city] = ck
            else:
                ck = pack["cities"][city]
            before_eval = time.perf_counter()
            result = score_city(spec, city, cfg, ck, field, folder)
            result.update(
                train_s=before_eval - t,
                eval_s=time.perf_counter() - before_eval,
                peak_mib=torch.cuda.max_memory_allocated(a.device) / 2**20
                if a.device.startswith("cuda")
                else None,
            )
            dump(completed, result)
            m = result["test"]["validation"]
            log(
                out,
                f"  Test   Acc@1 {100 * m['acc1']:.3f}   Acc@5 {100 * m['acc5']:.3f}   NDCG@5 {100 * m['ndcg5']:.3f}    n={m['n']:,}",
            )
        if train:
            save(out / "refit.pt", pack)
        summary = render(out, a.cities)
        log(out, summary)
        if train:
            log(out, f"  Checkpoint     {out / 'refit.pt'}")
        meta.update(status="complete", finished=datetime.now().astimezone().isoformat())
    except BaseException:
        meta["status"] = "interrupted"
        log(out, traceback.format_exc())
        raise
    finally:
        dump(out / "run.json", meta)


def main():
    p = parser()
    a = p.parse_args()
    try:
        if a.command == "report":
            from .report import render

            print(render(a.run.resolve()))
        else:
            launch(a)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        p.error(str(exc))
