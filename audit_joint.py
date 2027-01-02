"""Check joint predictions, validation selection and paired changes against the frozen source."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from joint_kernel import predict
from kernel_experiment import audit as audit_source
from kernel_experiment import quality
from surdpoi.cli import device as resolve_device
from surdpoi.config import REFERENCE, ROOT, read_yaml
from surdpoi.data.download import fetch_missing
from surdpoi.evaluation import field_digest
from surdpoi.io import load, write
from surdpoi.kernel import checked_metrics, require_alpha
from surdpoi.report import METRICS, csv_text, read


def verify(folder, city, raw=None, cache=None, device="cpu"):
    model = load(folder / "joint.pt")
    cfg = model["config"]
    require_alpha(cfg["alpha"])
    meta = read(folder / "report.json")
    h = read(folder / "epochs.json")["joint"]
    ref = REFERENCE["cities"][city]
    best = max(h, key=lambda r: quality(r["validation"]))
    chosen = read(folder / "selection.json")
    params = read_yaml(folder / "config.yaml")["parameters"]
    unified = cfg.get("unified", False)
    branch = ("kernel_unified_" if unified else "kernel_joint_") + cfg["protocol"]
    preference = "improved_on_validation" if unified else "prefer_joint"
    if unified:
        from surdpoi.unified import check_selection, plan

        # The published city folder is also accessible through the shared run link.
        city_dir = folder.resolve()
        run = city_dir.parents[2] / "_shared" / city_dir.name
        spec = read(run / "unified.json")
        frozen = read(run / "frozen.json")
        shared = load(run / "shared" / "kernel.pt")
        if not (
            spec == plan(spec["recipe"], spec["cities"], spec.get("search"))
            and set(frozen) == set(spec["cities"])
            and meta["shared_kernel_id"] == shared["field_id"]
            and meta["selected_model"] == chosen["selected_model"] == "joint"
            and frozen[city] == check_selection(run, spec, city, shared)
            and params["model"] == branch
        ):
            raise ValueError(f"{city}: inconsistent unified run")
        init = read(folder / "calibration.json")
        init.pop("grid")
        params.update(init)
        if "search" in spec:
            if (meta["profile_name"], meta["train_alpha"], meta["alpha"]) != (
                chosen["profile_name"], chosen["train_alpha"], chosen["alpha"]
            ):
                raise ValueError("Mismatched published hyperparameters")
            params.update(train_alpha=init["alpha"], alpha=chosen["alpha"])
    ppt = field_digest(model["local"]["checkpoint"]["models"]["dynamic"]["state"])
    kernel = field_digest(model["kernel"])
    n = math.ceil(ref["train_count"] / cfg["stride"])
    if any(params[k] != v for k, v in cfg.items()) or not (
        meta["city"] == model["city"] == city
        and meta["branch"] == branch
        and (cfg["protocol"], cfg["days"] == 0) in {("offline", True), ("past", False)}
        and meta["alpha"] == cfg["alpha"]
        and cfg.get("train_alpha", cfg["alpha"]) == cfg["initial_validation"]["alpha"]
        and meta["beta"] == cfg["beta"] == 1.0
        and meta["val_key"] == ref["val_key"]
        and meta["test_key"] == ref["test_key"]
        and meta["sthgcn"] == ref["sthgcn"]
        and meta["used_train"] == n
        and meta["ppt_id"] == chosen["ppt_id"] == ppt != cfg["initial_ppt"]
        and meta["field_id"] == chosen["field_id"] == kernel != cfg["initial_kernel"]
        and meta["epochs"]["joint"]
        == best["epoch"]
        == model["epoch"]
        == chosen["epoch"]
        and meta["validation"]
        == model["validation"]
        == best["validation"]
        == chosen["validation"]
        and meta["initial_validation"]
        == chosen["initial_validation"]
        == cfg["initial_validation"]
        and meta[preference]
        == chosen[preference]
        == (quality(best["validation"]) > quality(cfg["initial_validation"]))
        and [r["epoch"] for r in h] == list(range(1, cfg["epochs"] + 1))
    ):
        raise ValueError(f"{city}: joint run mismatch")
    for r in h:
        loss = (
            r["fused_ce"]
            + cfg["ppt_loss_weight"] * r["ppt_ce"]
            + cfg["lambda_surd"] * r["surd"]
        )
        if (
            r["n"] != n
            or r["validation"]["n"] != ref["val_n"]
            or not math.isfinite(loss)
            or not math.isclose(r["loss"], loss, rel_tol=1e-6)
        ):
            raise ValueError(f"{city}: unexpected samples or objective")
    with np.load(folder / "predictions.npz") as z:
        if checked_metrics(city, z) != meta["test"]:
            raise ValueError(f"{city}: joint metric mismatch")
        hit = z["top"][:, 0] == z["y"]
    if raw is not None:
        fetch_missing(raw, [city])
        replay = predict(model, raw, cache, device, 2)
        if checked_metrics(city, replay) != meta["test"]:
            raise ValueError(f"{city}: replay mismatch")
    return meta, cfg, hit


def compare(folder, city, meta, cfg, hit):
    old = read(folder / "report.json")
    if not (
        old["branch"] == "kernel_" + cfg["protocol"]
        and read_yaml(folder / "config.yaml")["parameters"]["days"] == cfg["days"]
        and old["ppt_id"] == cfg["initial_ppt"]
        and old["field_id"] == cfg["initial_kernel"]
        and old["epochs"]["kernel"] == cfg["initial_epoch"]
        and old["validation"] == meta["initial_validation"]
        and old["alpha"] == meta["alpha"]
        and old["beta"] == 1.0
    ):
        raise ValueError(f"{city}: wrong initialization or baseline")
    with np.load(folder / "predictions.npz") as z:
        if checked_metrics(city, z) != old["test"]:
            raise ValueError(f"{city}: baseline metric mismatch")
        first = z["top"][:, 0] == z["y"]
    row = dict(
        city=city,
        protocol=cfg["protocol"],
        alpha=cfg["alpha"],
        train_n=meta["train_count"],
        stride=cfg["stride"],
        used_train=meta["used_train"],
        val_n=meta["validation"]["n"],
        test_n=len(hit),
        prefer_joint=meta["prefer_joint"],
        gained=int((~first & hit).sum()),
        lost=int((first & ~hit).sum()),
        net_hits=int(hit.sum() - first.sum()),
    )
    for split in ("validation", "test"):
        for k in METRICS:
            a, b = old[split][k] * 100, meta[split][k] * 100
            row[f"{split}_{k}_before_pct"] = round(a, 6)
            row[f"{split}_{k}_joint_pct"] = round(b, 6)
            row[f"{split}_{k}_delta_pp"] = round(b - a, 6)
    for k, score in zip(METRICS, meta["sthgcn"], strict=True):
        row[f"sthgcn_{k}_pct"] = round(100 * score, 6)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, help="Original kernel run directory")
    parser.add_argument("--csv", type=Path, help="Save paired results to a new file")
    parser.add_argument("--cities", nargs="+")
    parser.add_argument(
        "--replay", action="store_true", help="Also re-run joint inference from Parquet"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "replay_data")
    parser.add_argument("--device", default="cpu", help="auto, cpu or cuda:0")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    torch.set_num_threads(4)
    layout = read(args.run / "layout.json")
    roster = layout["configs"]
    if layout["mode"].startswith("kernel_unified_"):
        if args.baseline:
            parser.error("The unified run does not use a separate baseline checkpoint")
        if list(roster) != read(args.run / "unified.json")["cities"]:
            raise ValueError("Unified cohort mismatch")
    cities = args.cities or list(roster)
    if len(cities) != len(set(cities)) or not set(cities) <= roster.keys():
        parser.error("Expected a unique subset of run cities")
    if args.csv and (not args.baseline or args.csv.exists()):
        parser.error("--csv requires --baseline and an unused path")
    if args.baseline:
        audit_source(args.baseline)
    rows = []
    for city in cities:
        meta, cfg, hit = verify(
            args.run / city,
            city,
            args.data if args.replay else None,
            args.run / "cache",
            args.device,
        )
        if args.baseline:
            rows.append(compare(args.baseline / city, city, meta, cfg, hit))
        print(f"{city} {cfg['protocol']} joint OK {hit.sum()}/{len(hit)}")
    if args.csv:
        write(args.csv, csv_text(rows))


if __name__ == "__main__":
    main()
