"""CPU regression checks on the bundled Beijing ledger."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from joint_kernel import align_train, fused_logits, validate_config
from surdpoi.config import ROOT, profiles, read_yaml, recipe, settings
from surdpoi.data.dataset import stage
from surdpoi.data.native import build
from surdpoi.evaluation import mix
from surdpoi.kernel import KernelField, batches
from surdpoi.model.ppt17 import PPT17


def test_full_vocabulary_and_positive_weight():
    # Row 1 has no sparse support. Every POI must still contribute.
    p = torch.tensor([[5.0, 2.0, 1.0, 7.0], [2.0, 1.0, 7.0, 3.0]], requires_grad=True)
    net = KernelField()
    x = np.full((2, 187), 7, np.int8)
    mass = np.log(np.array([[0.1, 0.4, 0.2, 0.3], [0.3, 0.3, 0.2, 0.2]], np.float32))
    entries = [(x, np.array([0, 3]), mass[0]), (x[:0], np.array([], np.int64), mass[1])]
    expected = mix(
        p,
        torch.from_numpy(mass),
        [0, 0],
        [0, 3],
        net(torch.from_numpy(x)),
        (0.2, 1.0, 0.0),
    )
    logits = fused_logits(p, net, entries, 0.2)
    torch.testing.assert_close(logits, expected)
    for alpha in [0, -1, 1e-100, float("nan"), float("inf"), False]:
        with pytest.raises(ValueError):
            fused_logits(p, net, entries, alpha)


@pytest.mark.parametrize("days", [0, 42])
def test_real_joint_gradients_and_order(tmp_path, days):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    build()
    city = "beijing"
    raw = ROOT / "replay_data"
    cfg = settings(recipe(), city, "cpu", raw, tmp_path)
    profile = profiles(city, cfg)["dynamic"]
    data = stage(city, cfg, profile, 0)
    stream = list(
        batches(city, 0, raw, tmp_path / "cache", days=days, joint=True, step=3)
    )
    with pytest.raises(ValueError, match="Repeated"):
        align_train(data, stream + stream[:1], 3)
    with pytest.raises(ValueError, match="Missing"):
        align_train(data, stream[:-1], 3)
    table = align_train(data, stream, 3)
    assert len(table) == 134
    ppt = PPT17(profile, data.sizes, dynamic=True)
    kernel = KernelField()
    order = []
    for local, ix, b, sid, width in data.batches(data.rows, 64, training=True):
        order.extend(ix.tolist())
        if kernel.net[-1].weight.grad is None:
            p = ppt(b, data, ix, sid, width)
            z = fused_logits(p, kernel, [table[i] for i in local], 0.1)
            if not any(len(table[i][0]) for i in local):
                continue
            # No auxiliary loss here. The fused CE alone must reach both networks.
            F.cross_entropy(z, data.labels[ix]).backward()
    assert np.array_equal(order, np.argsort(data.time, kind="stable")[::3])
    for param in (ppt.net.W, ppt.controller[-1].weight, kernel.net[0].weight):
        assert param.grad is not None
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="Subsampling"):
        next(batches(city, 1, raw, tmp_path / "cache", days=days, joint=True, step=2))


def test_config_limits():
    cfg = read_yaml(ROOT / "configs/joint_kernel.yaml")
    ck = {"chosen": {"beijing": 1}}
    validate_config(cfg, ck, ["beijing"])
    for bad in [
        {"alpha": 0},
        {"stride": {"beijing": 0}},
        {"lr": 0},
        {"ppt_loss_weight": 0},
    ]:
        with pytest.raises(ValueError):
            validate_config(dict(cfg, **bad), ck, ["beijing"])
    with pytest.raises(ValueError):
        validate_config(cfg, ck, ["shanghai"])


def test_train_replay_and_reject_corruption(tmp_path, monkeypatch):
    import sys

    import yaml

    import joint_kernel
    import kernel_experiment
    from audit_joint import compare, verify
    from surdpoi.io import dump
    from surdpoi.report import read

    cfg = read_yaml(ROOT / "configs/kernel_offline.yaml")
    cfg.update(
        epochs=1,
        decay_at=[],
        validate_at=[1],
        stride={"beijing": 1},
        ppt_grid={"beijing": [0.1]},
    )
    path = tmp_path / "pretrain.yaml"
    path.write_text(yaml.safe_dump(cfg))
    init = tmp_path / "init"
    monkeypatch.setattr(
        sys, "argv", ["kernel_experiment.py", "--config", str(path), "--out", str(init)]
    )
    kernel_experiment.main()
    base = next((init / "_shared").glob("*/layout.json")).parent
    cfg = read_yaml(ROOT / "configs/joint_kernel.yaml")
    cfg.update(epochs=2, stride={"beijing": 2})
    path = tmp_path / "joint.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "joint"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joint_kernel.py",
            "--checkpoint",
            str(base / "kernel.pt"),
            "--config",
            str(path),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--threads",
            "1",
        ],
    )
    joint_kernel.main()
    run = next((out / "_shared").glob("*/layout.json")).parent
    folder = run / "beijing"
    meta, params, hit = verify(folder, "beijing", ROOT / "replay_data", run / "cache")
    row = compare(base / "beijing", "beijing", meta, params, hit)
    assert row["used_train"] == 200 and row["test_n"] == 75 and row["alpha"] == 0.1
    assert row["net_hits"] == row["gained"] - row["lost"]
    assert "kernel_joint_offline" in (out / "summary.csv").read_text()
    assert len(read(folder / "epochs.json")["joint"]) == 2
    dump(folder / "report.json", dict(meta, alpha=0.0))
    with pytest.raises(ValueError, match="mismatch"):
        verify(folder, "beijing")


def test_field9_is_only_a_local_selection():
    from surdpoi.config import experiment

    spec, run = experiment(ROOT / "configs/experiments/field9.yaml")
    assert spec == recipe()
    other = set(run["cities"])
    assert len(other) == 9
    for name in ("kernel_past", "kernel_offline", "joint_kernel"):
        six = set(read_yaml(ROOT / f"configs/{name}.yaml")["stride"])
        assert not six & other
        assert six | other == set(spec["cities"])
