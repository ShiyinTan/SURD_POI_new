"""Crash-safe snapshots and append-only progress for a single training process."""

import json
import os
import random
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


@contextmanager
def atomic(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        yield staged
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write(path, text):
    with atomic(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def dump(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n")


def save(path, obj):
    with atomic(path) as tmp:
        torch.save(obj, tmp)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def log(run, line):
    print(line, flush=True)
    with (run / "run.log").open("a", encoding="utf-8") as f:
        print(line, file=f)


def rng_state(device):
    name, keys, pos, flag, value = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, keys.tolist(), pos, flag, value),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
    )


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, flag, value = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype="uint32"), pos, flag, value))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


class Stage:
    """Publish an epoch only after both its model and optimizer are durable."""

    def __init__(self, run, city, name, model, opt, device, total):
        self.run, self.city, self.name = run, city, name
        self.model, self.opt, self.device, self.total = model, opt, device, total
        self.root = run / city / "checkpoints" / name
        self.records = []
        self.best = None
        self.last = self.root / "last.pt"
        if self.last.exists():
            ck = load(self.last)
            if ck.get("stage", name) != name or ck.get("city", city) != city:
                raise ValueError("Wrong checkpoint for this stage")
            self.records = ck["records"]
            self.best = ck["best"]
            self.model.load_state_dict(self.read(len(self.records))["state"])
            self.opt.load_state_dict(ck["optimizer"])
            dump(self.root / "history.json", self.records)
            restore_rng(ck["rng"], device)
            log(run, f"  Resumed {city}/{name} at epoch {len(self.records)}")

    def __iter__(self):
        return iter(range(len(self.records) + 1, self.total + 1))

    def read(self, index):
        return load(self.root / f"{index:03}.pt")

    def record(self, e, loss, seconds, n, val=None, profile=None):
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite loss in {self.city}/{self.name}")
        metrics = None if val is None else tuple(val[k] for k in ("acc1", "acc5", "ndcg5"))
        if metrics is not None and not np.isfinite(metrics).all():
            raise ValueError("Nonfinite validation metrics")
        score = (sum(metrics), metrics[0]) if metrics else None
        improved = score is not None and (self.best is None or score > self.best[0])
        if improved:
            self.best = (score, e)
        checkpoint = self.root / f"{e:03}.pt"
        item = dict(
            epoch=e,
            loss=loss,
            seconds=seconds,
            n=n,
            validation=val,
            saved_at=datetime.now().astimezone().isoformat(),
            checkpoint=str(checkpoint.relative_to(self.run)),
            lr=[g["lr"] for g in self.opt.param_groups],
            best_epoch=self.best[1] if self.best else None,
            peak_mib=torch.cuda.max_memory_allocated(self.device) / 2**20
            if self.device.startswith("cuda")
            else None,
        )
        self.records.append(item)
        save(
            checkpoint,
            dict(state=self.model.state_dict(), profile=profile, epoch=e, validation=val),
        )
        save(
            self.last,
            dict(
                city=self.city,
                stage=self.name,
                epoch=e,
                records=self.records,
                optimizer=self.opt.state_dict(),
                best=self.best,
                rng=rng_state(self.device),
            ),
        )
        dump(self.root / "history.json", self.records)
        scores = (
            "    ·        ·        ·  "
            if not metrics
            else " ".join(f"{v * 100:8.3f}" for v in metrics)
        )
        line = f"  {self.city:<11} {self.name:<10} {e:2}/{self.total:<2}   {loss:8.5f}  {scores}  {seconds:6.2f}s"
        log(self.run, line + ("  *" if improved else ""))
