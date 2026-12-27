"""Small offline checks for the public experiment."""

import json
import random

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from surdpoi.config import LEGACY, REFERENCE, ROOT, recipe, settings
from surdpoi.data.dataset import stage
from surdpoi.data.download import fetch_missing
from surdpoi.data.events import snapshot_ids
from surdpoi.data.native import build
from surdpoi.evaluation import mix, top_digest
from surdpoi.io import Stage, dump
from surdpoi.metrics import full_ranking, metrics
from surdpoi.model.field import Field, compress, objective
from surdpoi.report import render
from surdpoi.training import set_seed


def test_default_recipe(tmp_path):
    spec = recipe()
    configs = [settings(spec, c, "cpu", ROOT / "replay_data", tmp_path) for c in spec["cities"]]
    assert spec["field_epochs"] == 15
    assert (
        sum(
            c["epochs"] + (c["controller_epochs"] if c["model"] == "ppt17_warm" else 0)
            for c in configs
        )
        == 112
    )
    assert len(spec["alpha_grid"]) * len(spec["beta_grid"]) == 21
    assert sum(c["n"] for c in REFERENCE["cities"].values()) == 171568
    spec["cities"]["tokyo"]["lrr"] = 0.2
    with pytest.raises(ValueError):
        recipe(spec)


def test_offline_beijing(tmp_path):
    data = ROOT / "replay_data"
    fetch_missing(data, ["beijing"])
    cfg = settings(recipe(), "beijing", "cpu", data, tmp_path)
    for split, count in enumerate((400, 40, 75)):
        tape = stage("beijing", cfg, {"max_history": 50}, split)
        assert len(tape.rows) == count and len(tape.output_ids) == 373
        if split:
            assert (
                tape.keys[("train", "validation", "test")[split]]
                == REFERENCE["cities"]["beijing"]["val_key" if split == 1 else "test_key"]
            )
        else:
            ordered = np.concatenate(
                [tape.time[ix.numpy()] for _, ix, *_ in tape.batches(tape.rows, 128, training=True)]
            )
            assert np.all(np.diff(ordered) >= 0)
    bad = tmp_path / "tab_beijing_train.parquet"
    for split in ("train", "validation", "test"):
        (tmp_path / f"tab_beijing_{split}.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="fingerprint"):
        fetch_missing(tmp_path, ["beijing"])
    assert bad.read_bytes() == b"bad"


def test_full_ranking_and_ties():
    scores = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0]])
    top, rank = full_ranking(scores, torch.tensor([4]))
    assert top.tolist() == [[6, 0, 1, 2, 3]] and rank.item() == 6
    z = mix(scores, torch.zeros_like(scores), [0], [1], torch.tensor([0.1]), (0.2, 1.0, 0))
    assert z.argmax().item() == 6


def test_compressed_loss_and_gradients():
    rng = np.random.default_rng(8)
    torch.manual_seed(0)
    field = Field()
    mass = rng.uniform(0.03, 2.0, (3, 9)).astype("f")
    row = np.array([0, 0] + [2] * 9)
    col = np.array([2, 6] + list(range(9)))
    x = rng.integers(-16, 32, (len(row), 136), dtype=np.int8)
    y = np.array([7, 6, 1])
    fast = objective(field, compress(mass.copy(), row, col, x, y))
    expected = torch.from_numpy(mass).log()
    expected[row, col] += field(torch.from_numpy(x))
    dense = F.cross_entropy(expected, torch.from_numpy(y))
    torch.testing.assert_close(fast, dense)
    torch.testing.assert_close(
        torch.autograd.grad(fast, field.parameters()),
        torch.autograd.grad(dense, field.parameters()),
    )


def test_simultaneous_events_are_invisible():
    assert snapshot_ids(np.array([3, 6]), np.array([3, 4, 6, 7])).tolist() == [-1, 0, 0, 1]
    build()
    from surdpoi.data._global_stream import Stream

    def batch(changed):
        n = 150
        tape = np.zeros((n, 7), dtype=np.int64)
        tape[:, 0] = 1000 + np.arange(n)
        tape[:, 2] = tape[:, 4] = np.arange(n)
        tape[148:, 2] = changed
        stream = Stream(tape, np.full((n, 3), np.nan), np.arange(n), n)
        return stream.field_batch(np.array([147]), np.array([1148]), np.arange(n))

    a, b = batch(0), batch(1)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_equal(x, y)
    assert a[3][0] == 148 and a[4].shape == (1, 150)


def test_epoch_restart_restores_adam_and_rng(tmp_path):
    def train(folder, stop):
        set_seed(12)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        history = Stage(folder, "example", "dynamic", model, opt, "cpu", 4)
        for e in history:
            opt.zero_grad()
            loss = (model(torch.rand(3, 4)) + np.random.rand() + random.random()).square().mean()
            loss.backward()
            opt.step()
            history.record(e, loss.item(), 0.0, 3)
            if e == stop:
                break
        return model.state_dict(), history.records

    expected = train(tmp_path / "one", 4)
    train(tmp_path / "two", 2)
    actual = train(tmp_path / "two", 4)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    assert [v["loss"] for v in expected[1]] == [v["loss"] for v in actual[1]]


def test_report_recomputes_and_rejects_corruption(tmp_path):
    folder = tmp_path / "beijing"
    ref = json.loads(json.dumps(LEGACY["cities"]["beijing"]))
    top = np.tile(np.arange(5), (75, 1))
    y = np.arange(75)
    m = metrics(y, top)
    for k in ("ppt17", "validation"):
        ref["test"][k].update(**m, top5_sha256=top_digest(top))
    dump(folder / "report.json", ref)
    dump(
        folder / "validation.json",
        dict(winner="v", grid={"v": dict(ref["test"]["validation"], n=40)}),
    )
    np.savez(folder / "predictions.npz", y=y, ppt17=top, validation=top)
    assert "0/2 identical" in render(tmp_path)
    assert "test_tuned" not in (tmp_path / "report/metrics.csv").read_text()
    np.savez(folder / "predictions.npz", y=y, ppt17=top, validation=top[:, ::-1])
    with pytest.raises(ValueError, match="disagree"):
        render(tmp_path)
