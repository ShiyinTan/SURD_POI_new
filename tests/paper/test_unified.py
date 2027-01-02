"""Real CPU paths for the unified protocol plus cohort and selection invariants."""

import csv

import pytest
import yaml

from audit_joint import verify
from surdpoi import catalog, unified
from surdpoi.cli import parser
from surdpoi.config import ROOT, SOURCES, read_yaml, settings
from surdpoi.io import dump
from surdpoi.report import read


def config():
    return read_yaml(ROOT / "configs/unified.yaml")


def test_uniform_15_defaults_and_controls(tmp_path):
    cfg = config()
    meta = unified.plan(cfg)
    assert set(meta["cities"]) == set(SOURCES) and len(meta["cities"]) == 15
    assert meta["kernel_n"] == 665555 and meta["test_n"] == 171568
    assert meta["days"] == 42 and meta["policy"] == "joint_only"
    assert unified.plan(dict(cfg, protocol="offline"))["days"] == 0
    spec = unified.ppt_recipe(cfg)
    profiles = [settings(spec, c, "cpu", tmp_path, tmp_path) for c in SOURCES]
    assert all(x == profiles[0] and x["model"] == "ppt17_dynamic" for x in profiles)
    assert cfg["joint"]["stride"] == cfg["kernel"]["stride"] == 1
    for edit in (
        {"alpha_grid": [0, 1]},
        {"alpha_grid": [1e-100]},
        {"protocol": "auto"},
        {"cities": {"beijing": {"model": "warm"}}},
        {"joint": dict(cfg["joint"], epochs=0)},
    ):
        with pytest.raises(ValueError):
            unified.plan(dict(cfg, **edit))
    with pytest.raises(ValueError):
        unified.plan(cfg, ["beijing", "beijing"])


def test_uniform_macro_requires_one_shared_initialization():
    key = "kernel_unified_past"
    rows = [
        dict(
            city=c,
            method="Joint",
            branch=key,
            source=key,
            run_id="one",
            field_id="final-" + c,
            shared_kernel_id="initial",
            n=1,
            acc1_pct=20,
            acc5_pct=40,
            ndcg5_pct=30,
        )
        for c in SOURCES
    ]

    def all15():
        return [r for r in catalog.macro_rows(rows) if r["city"] == "all15"]

    assert len(all15()) == 1 and all15()[0]["field_id"] is None
    assert all15()[0]["shared_kernel_id"] == "initial"
    rows[-1]["shared_kernel_id"] = "unrelated"
    assert not all15()
    rows[-1].update(shared_kernel_id="initial", run_id="two")
    assert not all15()


@pytest.mark.parametrize("protocol", ["past", "offline"])
def test_joint_only_freezes_before_test_and_resumes(tmp_path, monkeypatch, protocol):
    cfg = config()
    cfg["kernel"].update(epochs=1, decay_at=[], stride=2)
    cfg["ppt"].update(epochs=1)
    cfg["joint"].update(epochs=2, stride=2)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    root = tmp_path / "results"
    args = parser().parse_args(
        [
            "unified",
            "--device",
            "cpu",
            "--config",
            str(config_path),
            "--out",
            str(root),
            "--protocol",
            protocol,
            "--cities",
            "beijing",
        ]
    )
    actual = unified.finish

    def interrupt(run, *args):
        frozen = read(run / "frozen.json")
        assert set(frozen) == {"beijing"}
        assert frozen["beijing"]["selected_model"] == "joint"
        assert not (run / "beijing" / "predictions.npz").exists()
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(unified, "finish", interrupt)
    with pytest.raises(RuntimeError, match="simulated"):
        unified.execute(args)
    run = next((root / "_shared").glob("*/unified.json")).parent
    folder = run / "beijing"
    monkeypatch.setattr(unified, "finish", actual)
    resume = parser().parse_args(["unified", "--device", "cpu", "--resume", str(run)])
    unified.execute(resume)
    meta, params, _ = verify(folder, "beijing", ROOT / "replay_data", run / "cache")
    assert meta["branch"] == "kernel_unified_" + protocol
    assert meta["selected_model"] == "joint" and "prefer_joint" not in meta
    assert params["alpha"] > 0 and params["beta"] == 1
    assert meta["used_train"] == 200 and meta["test"]["n"] == 75
    assert meta["shared_kernel_id"] != meta["field_id"]
    assert set(read(folder / "epochs.json")) == {"kernel", "dynamic", "joint"}
    with (root / "summary.csv").open() as f:
        scored = [r for r in csv.DictReader(f) if r["source"] != "paper"]
    assert len(scored) == 1 and scored[0]["branch"] == meta["branch"]
    assert scored[0]["field_epochs"] == "1"
    assert read(run / "complete.json")["cities"] == ["beijing"]
    # A completed run audits and skips inference. A changed selection is rejected.
    monkeypatch.setattr(unified, "finish", interrupt)
    unified.execute(resume)
    wrong = read(folder / "selection.json")
    wrong["selected_model"] = "pretrain"
    dump(folder / "selection.json", wrong)
    with pytest.raises(ValueError, match="inconsistent"):
        unified.execute(resume)
