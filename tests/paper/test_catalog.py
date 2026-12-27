"""Offline checks for experiment configuration, archives, restart and comparisons."""

import csv

import pytest
import torch
import yaml

from surdpoi.catalog import baseline_rows, import_run, macro_rows, start, summarize
from surdpoi.cli import configure, parser, run
from surdpoi.config import ROOT, SOURCES, experiment, recipe
from surdpoi.io import Stage, dump
from surdpoi.report import read
from surdpoi.training import reuse_field


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_base_and_city_overlays(tmp_path):
    spec = recipe()
    for city in SOURCES:
        local, options = experiment(ROOT / "configs/cities" / f"{city}.yaml")
        assert local == spec and options["cities"] == [city]
    config = tmp_path / "test.yaml"
    config.write_text(
        "run: {name: trial, cities: [tokyo]}\ndefaults: {epochs: 10}\ncities:\n  tokyo: {lr: 0.0008, batch_size: 64}\n"
    )
    changed, options = experiment(config)
    assert changed["cities"]["tokyo"] == {"lr": 0.0008, "batch_size": 64}
    assert changed["cities"]["sydney"] == spec["cities"]["sydney"]
    assert options["name"] == "trial" and spec["cities"]["tokyo"]["lr"] == 0.001
    for bad in (
        "run: {cities: []}",
        "cities: {bogus: {}}",
        "city: tokyo\nlrr: 1",
        "city: tokyo\nlr: 1\nlr: 2",
        "cities: {tokyo: {epochs: 0}}",
        "run: {city: tokyo}",
        "seed: -1",
    ):
        config.write_text(bad)
        with pytest.raises(ValueError):
            experiment(config)


def test_rerun_saved_configuration(tmp_path):
    from surdpoi.catalog import local_params

    spec, opts = experiment(ROOT / "configs/experiments/tokyo_lr.yaml")
    shared = start(tmp_path, spec, ["tokyo"], opts, "train")
    path = shared / "tokyo/config.yaml"
    replay, options = experiment(path)
    assert options["cities"] == ["tokyo"]
    assert local_params(replay, "tokyo") == local_params(spec, "tokyo")
    modified = yaml.safe_load(path.read_text())
    modified["parameters"]["lr"] *= 2
    path.write_text(yaml.safe_dump(modified))
    with pytest.raises(ValueError, match="snapshot"):
        experiment(path)


def test_baselines_and_complete_groups(tmp_path):
    assert len(baseline_rows()) == 15 * 11
    rows = list(macro_rows(baseline_rows()))
    assert len(rows) == 3 * 11
    assert next(
        r["acc1_pct"] for r in rows if r["city"] == "all15" and r["method"] == "STHGCN"
    ) == pytest.approx(23.36666666)
    assert not list(macro_rows([r for r in baseline_rows() if r["city"] == "beijing"]))
    summarize(tmp_path)
    before = (tmp_path / "summary.md").read_bytes()
    summarize(tmp_path)
    assert (tmp_path / "summary.md").read_bytes() == before


def test_dataset_first_archive_and_replay(tmp_path, monkeypatch):
    # Use the true Beijing training/evaluation code and shorten only this offline test's cohort.
    # The production CLI has no path to silently train a single-city shared Field.
    args = parser().parse_args(
        [
            "train",
            "--config",
            str(ROOT / "configs/cities/beijing.yaml"),
            "--device",
            "cpu",
            "--out",
            str(tmp_path / "results"),
        ]
    )
    from surdpoi import cli

    original = cli.runtime

    def small(a):
        spec, opts = original(a)
        spec.update(cities={"beijing": {"epochs": 2}}, field_epochs=1)
        return spec, opts

    monkeypatch.setattr(cli, "runtime", small)
    spec, meta, pack = configure(args)
    run(args, spec, meta, pack)
    city = (args.out / "beijing").resolve()
    assert city.parents[1].name == "beijing"
    assert city.parent.name.startswith("paper-")
    assert (city / "best.pt").exists() and (args.out / "refit.pt").exists()
    assert (args.out / "report/index.html").exists()
    cfg = yaml.safe_load((city / "config.yaml").read_text())
    assert cfg["parameters"]["epochs"] == 2
    assert len(records(args.out / "shared/epochs.csv")) == 1
    epochs = records(city / "epochs.csv")
    assert len(epochs) == 2 and float(epochs[0]["train_loss"]) > 0
    assert epochs[0]["stage"] == "dynamic" and epochs[0]["val_acc1_pct"]
    assert len(records(city / "metrics.csv")) == 4
    local = [r for r in records(tmp_path / "results/summary.csv") if r["source"] != "paper"]
    assert len(local) == 4 and local[0]["config_id"] == cfg["config_id"]
    assert len({r["field_id"] for r in local}) == 1
    same = reuse_field(args.out, spec, tmp_path / "reuse")
    assert same
    with pytest.raises(ValueError, match="Incompatible"):
        reuse_field(args.out, {**spec, "seed": 123}, tmp_path / "wrong")
    again = start(
        tmp_path / "results", spec, ["beijing"], dict(name="paper", checkpoints="all"), "train"
    )
    assert (again / "beijing").resolve().parent == city.parent
    assert again.name != args.out.name
    assert (city / "epochs.csv").exists()
    other = start(
        tmp_path / "results",
        {**spec, "seed": 1},
        ["beijing"],
        dict(name="paper", checkpoints="all"),
        "train",
    )
    assert (other / "beijing").resolve().parent != city.parent
    imported = import_run(args.out, tmp_path / "import", "historical")
    assert import_run(args.out, tmp_path / "import", "historical") == imported
    assert read(imported / "beijing/report.json") == read(city / "report.json")
    assert len(records(tmp_path / "import/summary.csv")) == 202


def test_best_last_can_resume(tmp_path):
    dump(tmp_path / "layout.json", dict(checkpoints="best_last"))

    def loop(stop):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(model.parameters())
        stage = Stage(tmp_path, "tokyo", "dynamic", model, opt, "cpu", 5)
        for i in stage:
            v = 0.5 if i == 2 else 0.1
            stage.record(i, 1.0, 2.0, 4, dict(n=5, acc1=v, acc5=v, ndcg5=v))
            if i == stop:
                break
        return stage

    loop(4)
    stage = loop(5)
    assert {p.name for p in stage.root.glob("*.pt")} == {"002.pt", "005.pt", "last.pt"}
    assert stage.best[1] == 2 and len(records(tmp_path / "tokyo/epochs.csv")) == 5
