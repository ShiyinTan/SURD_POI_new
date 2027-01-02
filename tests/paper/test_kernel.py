"""Exercise both protocols without downloading any additional datasets."""

import numpy as np
import pytest
import torch

from kernel_experiment import selection, validate
from surdpoi.config import ROOT, read_yaml
from surdpoi.data.native import build
from surdpoi.kernel import KernelField, batches, closed_trips, dense_top, rank, shards
from surdpoi.model.field import objective


def test_disjoint_basis_and_invisible_target():
    build("kernel_field")
    from surdpoi.data._kernel_field import Kernel

    # Rows 0-1 form the training basis. Query row 2 precedes target 3.
    # A separate trail starts simultaneously with the query.
    tape = np.array(
        [
            [10, 0, 0, 0, 0],
            [20, 0, 1, 1, 1],
            [30, 0, 2, 1, 0],
            [40, 0, 3, 0, 1],
            [30, 0, 2, 1, 0],
            [70, 0, 1, 0, 1],
        ]
    )
    xyz = np.ones((6, 3)) / np.sqrt(3)

    def fit(rows):
        return Kernel(tape, xyz, np.array(rows), np.array([0, 1, 0, 0, 0, 0]), 4)

    model = fit([0, 1])
    x = model.predict(np.array([2]))
    with pytest.raises(ValueError):
        model.predict(np.array([0]))
    with pytest.raises(ValueError):
        fit([1])
    tape[3] = [75, 0, 0, 1, 1]
    tape[4:, 2] = 3
    xyz[3:] = np.nan
    changed = fit([0, 1])
    assert np.array_equal(model.mass(), changed.mass())
    for a, b in zip(x, changed.predict(np.array([2])), strict=True):
        assert np.array_equal(a, b)


def test_stop_is_inferred_from_visible_prefix():
    times = np.array([1, 2, 300000, 100001, 200000])
    trips = np.array([0, 0, 0, 1, 2])
    assert closed_trips(trips, times, times < 150000, 150000).tolist() == [
        False,
        True,
        False,
        False,
        False,
    ]


def test_stable_order_and_selection():
    assert dense_top(np.array([[3.0, 4.0, 3.0, 3.0, 3.0, 3.0]]), np.arange(1, 7)).tolist() == [
        [2, 1, 3, 4, 5]
    ]
    assert (
        selection(
            [
                dict(epoch=1, validation=dict(acc1=0.5, acc5=0.8, ndcg5=0.65)),
                dict(epoch=2, validation=dict(acc1=0.49, acc5=0.95, ndcg5=0.82)),
                dict(epoch=3, validation=dict(acc1=0.5, acc5=0.8, ndcg5=0.7)),
            ]
        )
        == 3
    )
    cfg = read_yaml(ROOT / "configs/kernel_offline.yaml")
    with pytest.raises(ValueError):
        validate({**cfg, "protocol": "past"})


@pytest.mark.parametrize("days", [0, 42])
def test_beijing_full_dictionary(tmp_path, days):
    torch.set_num_threads(1)
    raw = ROOT / "replay_data"
    net = KernelField()
    train = list(shards("beijing", raw, tmp_path, 1, days))
    assert sum(len(b[-1]) for b in train) == 400
    loss = objective(net, train[0])
    assert loss.isfinite()
    loss.backward()
    stream = list(batches("beijing", 1, raw, tmp_path, days=days))
    ppt = np.arange(40 * 373, dtype=np.float32).reshape(40, 373) / 100
    scores = rank(net, stream, 40, ppt=ppt, alpha=0.1)
    assert scores["top"].shape == (40, 5)
    assert len(scores["output_ids"]) == 373
    assert np.isin(scores["top"], scores["output_ids"]).all()
    with pytest.raises(ValueError):
        rank(net, stream + stream[:1], 40, ppt=ppt, alpha=0.1)
    with pytest.raises(ValueError):
        list(batches("beijing", 1, raw, tmp_path, days=days, step=2))


@pytest.mark.parametrize("protocol", ["offline", "past"])
def test_all_cities_require_positive_ppt_grid(protocol):
    cfg = validate(read_yaml(ROOT / f"configs/kernel_{protocol}.yaml"))
    grid = cfg["ppt_grid"]
    assert set(grid) == set(cfg["stride"])
    assert all(min(a) > 0 for a in grid.values())
    with pytest.raises(ValueError):
        validate(dict(cfg, ppt_grid={c: g for c, g in grid.items() if c != "istanbul"}))
    for bad in ([], [0], [0.1, 0], [-0.1], [True], [1e-100], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            validate(dict(cfg, ppt_grid={**grid, "istanbul": bad}))


def test_kernel_scores_are_the_paper_mix():
    from surdpoi.evaluation import mix
    from surdpoi.kernel import rank_grid

    net = KernelField()
    x = np.zeros((2, 187), np.int8)
    row = np.array([0, 1])
    ids = np.array([1, 3])
    mass = np.arange(1, 9, dtype=np.float32)
    vocab = np.array([0, 1, 2, 3, 5, 7])
    order = np.array([1, 0])
    batch = (order, x, row, ids, mass, vocab, np.array([1, 3]), np.array([7, 4]))
    ppt = np.array([[20.0, 0, 0, 0, 0, 0], [0, 20.0, 0, 0, 0, 0]], dtype=np.float32)
    scores = rank_grid(net, [batch], 2, ppt=ppt, alphas=[0.1, 0.5])
    for alpha, result in scores.items():
        expected = mix(
            torch.from_numpy(ppt[order]),
            torch.from_numpy(np.log(mass[vocab])),
            row,
            np.searchsorted(vocab, ids),
            net(torch.from_numpy(x)).detach(),
            [alpha, 1.0, 0.0],
        )
        assert np.array_equal(result["top"][order], dense_top(expected.numpy(), vocab))
    assert np.array_equal(scores[0.5]["top"][:, 0], [0, 1])
    for a in [0, -1, 1e-100, False, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            rank(net, [batch], 2, ppt=ppt, alpha=a)
    with pytest.raises(ValueError):
        rank(net, [batch], 2, ppt=None, alpha=0.1)


def test_positive_checkpoint_and_replay(tmp_path, monkeypatch):
    import sys
    import yaml
    from kernel_experiment import main, verify_checkpoint, audit
    from surdpoi.io import load
    from surdpoi.report import read

    cfg = read_yaml(ROOT / "configs/kernel_offline.yaml")
    cfg.update(
        epochs=1,
        decay_at=[],
        validate_at=[1],
        stride={"beijing": 1},
        ppt_grid={"beijing": [0.1, 0.5]},
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))

    def run(key, arg, root):
        dest = tmp_path / root
        monkeypatch.setattr(
            sys, "argv", ["kernel_experiment.py", key, str(arg), "--out", str(dest)]
        )
        main()
        return next((dest / "_shared").glob("*/layout.json")).parent

    first = run("--config", path, "train")
    replay = run("--checkpoint", first / "kernel.pt", "replay")
    audit(replay)
    a, b = (read(r / "beijing" / "report.json") for r in (first, replay))
    assert a["test"] == b["test"] and a["ppt_id"] == b["ppt_id"] and a["alpha"] == b["alpha"] > 0
    ck = load(first / "kernel.pt")
    local = ck["local"].pop("beijing")
    with pytest.raises(ValueError):
        verify_checkpoint(ck)
    ck["local"]["beijing"] = local
    ck["history"]["beijing"][0]["validation"]["alpha"] = 0.0
    with pytest.raises(ValueError):
        verify_checkpoint(ck)

    # Import a legacy kernel-only run. Missing local models must never be ignored.
    import kernel_experiment as experiment
    from surdpoi.io import dump, save

    source = tmp_path / "legacy"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "kernel_offline.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    old = load(first / "kernel.pt")
    old["local"] = {}
    old["recipe"]["ppt_grid"] = {}
    meta = read(first / "protocol.json")
    meta["recipe"] = old["recipe"]
    save(source / "kernel.pt", old)
    dump(source / "protocol.json", meta)
    with pytest.raises(ValueError, match="missing PPT-17"):
        experiment.previous_run(source, None)
    folder = tmp_path / "ppt" / "beijing"
    save(folder / "best.pt", local["checkpoint"])
    dump(folder / "epochs.json", local["epochs"])
    dump(folder / "effective.json", dict(config=local["parameters"]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kernel_experiment.py",
            "--data",
            str(ROOT / "replay_data"),
            "--out",
            str(tmp_path / "migrated"),
            "--recalibrate",
            str(source),
            "--ppt-from",
            str(folder.parent),
        ],
    )
    main()
    migrated = next((tmp_path / "migrated" / "_shared").glob("*/layout.json")).parent
    assert read(migrated / "beijing" / "report.json")["test"] == a["test"]
    assert load(migrated / "kernel.pt")["calibration"]["beijing"]["epoch"] == 1
