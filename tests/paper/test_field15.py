"""Offline checks for the 15-city extension. Beijing splits are tracked in the repository."""

from argparse import Namespace

import numpy as np
import pytest
import torch

from ablate_field import evaluate as evaluate_control
from audit_surd15 import audit
from reeval_field15 import run_city
from surdpoi.cli import configure, parser
from surdpoi.config import (
    NEW7,
    OLD8,
    REFERENCE,
    ROOT,
    SOURCES,
    profiles,
    recipe,
    settings,
)
from surdpoi.data.dataset import stage
from surdpoi.data.history import build_city
from surdpoi.data.native import build
from surdpoi.evaluation import choose_branches, field_digest
from surdpoi.io import dump, save
from surdpoi.model.field import Field, fields
from surdpoi.model.ppt17 import PPT17
from surdpoi.report import read, render, verify_city
from surdpoi.training import assemble, train_shared

RAW = ROOT / "replay_data"


def test_fifteen_cities_and_legacy_recipe(tmp_path):
    spec = recipe()
    assert len(OLD8) == 8 and len(NEW7) == 7
    assert set(spec["cities"]) == set(SOURCES) == OLD8 | NEW7
    assert sum(c["train_count"] for c in REFERENCE["cities"].values()) == 665555
    assert sum(REFERENCE["cities"][c]["n"] for c in NEW7) == 154367
    assert parser().parse_args(["train", "--cities", "new-york"]).cities == ["new-york"]
    spec["cities"] = {c: v for c, v in spec["cities"].items() if c in OLD8}
    assert recipe(spec) == spec
    path = tmp_path / "legacy.pt"
    save(path, dict(config_sha256=REFERENCE["config_sha256"], cities={"beijing": {}}, field={}))
    args = parser().parse_args(
        ["eval", str(path), "--device", "cpu", "--out", str(tmp_path / "eval")]
    )
    original, _, _ = configure(args)
    assert set(original["cities"]) == OLD8 and args.cities == ["beijing"]
    del spec["cities"]["beijing"]
    with pytest.raises(ValueError):
        recipe(spec)


def test_independent_grids():
    grid = {"first": [0.1, 1.0, 0.0], "second": [0.2, 1.2, 0.0]}
    solo = {"a": [0.0, 1.0, 0.0], "b": [0.0, 1.2, 0.0]}
    scores = {
        k: dict(acc1=m, acc5=m, ndcg5=m)
        for k, m in zip([*grid, *solo], [0.2, 0.2, 0.3, 0.4], strict=True)
    }
    w, fixed, tuned, params = choose_branches(grid, solo, scores)
    assert (w, fixed, tuned) == ("first", "a", "b")
    assert params == dict(
        ppt17=None, validation=grid[w], field_fixed_beta=solo[fixed], field_val_beta=solo[tuned]
    )


def test_reeval_and_readonly_report(tmp_path):
    build()
    torch.set_num_threads(1)
    src, out, report = [tmp_path / k for k in ("train", "reeval", "report")]
    city, spec = "beijing", recipe()
    cfg = settings(spec, city, "cpu", RAW, src)
    ps = profiles(city, cfg)
    train, val = (stage(city, cfg, ps["static"], phase) for phase in (0, 1))
    states = {
        k: dict(
            profile=p, epoch=1, state=PPT17(p, train.sizes, dynamic=k == "dynamic").state_dict()
        )
        for k, p in ps.items()
    }
    save(src / city / "best.pt", assemble(city, cfg, train, val, states))
    out.mkdir()
    field = Field().eval()
    result = run_city(city, src, out, RAW, spec, field, "cpu", "example")
    assert result["field_id"] == field_digest(field.state_dict())
    assert len(result["test"]) == 4
    folder = out / city
    result["sthgcn"] = None
    dump(folder / "report.json", result)
    dump(out / "protocol.json", dict(field_path="test", field_sha256="example", cities=[city]))
    audit([out], "found", False)
    with pytest.raises(ValueError, match="rounded"):
        audit([out], "found", True)
    render(out, destination=report)
    assert not (out / "report").exists()
    assert read(folder / "report.json")["sthgcn"] is None
    summary = read(report / "summary.json")
    assert len(summary["methods"]) == 5
    assert summary["rows"][0]["results"]["sthgcn"]["acc1"] == REFERENCE["cities"][city]["sthgcn"][0]
    assert len((report / "paired.csv").read_text().splitlines()) == 4
    with pytest.raises(FileExistsError):
        render(out, destination=report)
    dump(out / "protocol.json", dict(field_sha256="mismatch", cities=[city]))
    with pytest.raises(ValueError, match="Field checkpoints"):
        render(out)
    with np.load(folder / "predictions.npz") as file:
        data = dict(file)
    data["query_index"] = data["query_index"][::-1]
    np.savez(folder / "predictions.npz", **data)
    with pytest.raises(ValueError, match="query_index"):
        verify_city(folder)


def test_field_mask_train_and_eval(tmp_path):
    build()
    spec = recipe()
    spec.update(cities={"beijing": spec["cities"]["beijing"]}, field_epochs=1)
    args = Namespace(raw=RAW, out=tmp_path, device="cpu")
    state = train_shared(spec, args, use_surd=False)
    assert (tmp_path / "field_no_surd.pt").exists() and not (tmp_path / "field.pt").exists()
    field = Field()
    field.load_state_dict(state)
    assert evaluate_control("beijing", spec, args, field.eval())["n"] == 75
    for phase in (0, 1, 2):
        path = build_city("beijing", RAW, tmp_path / "cache", through=phase)
        changed = False
        for a, b in zip(fields(path, phase), fields(path, phase, use_surd=False), strict=True):
            for i in (0, 1, 2, 3, 5):
                np.testing.assert_array_equal(a[i], b[i])
            expected = a[4].copy()
            changed |= bool(expected[:, 104:130].any())
            expected[:, 104:130] = 0
            np.testing.assert_array_equal(expected, b[4])
        assert changed
