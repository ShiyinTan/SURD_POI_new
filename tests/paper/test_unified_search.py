"""Selection, resume and audit of the optional local search protocol."""

import csv
from copy import deepcopy

import pytest
import yaml

from audit_joint import verify
from surdpoi import tuning, unified
from surdpoi.cli import parser
from surdpoi.config import ROOT, SOURCES, read_yaml
from surdpoi.io import dump, load
from surdpoi.report import read


def plans():
    return tuple(
        read_yaml(ROOT / "configs" / n) for n in ("unified.yaml", "unified_search.yaml")
    )


def test_default_search_is_local_only():
    base, search = plans()
    meta = unified.plan(base, search=search)
    assert meta["kernel_n"] == 665555 and meta["test_n"] == 171568
    assert meta["architecture"] == "ppt17_dynamic"
    for city in SOURCES:
        order = tuning.names(search, city)
        assert len(order) == 3 and order[0] == "base"
        for name in order:
            trial = tuning.trial_plan(meta, name)
            for k in ("protocol", "seed", "past_days", "kernel"):
                assert base[k] == trial["recipe"][k]
            assert trial["recipe"]["joint"]["stride"] == 1
    for change in [
        {"protocol": "offline"},
        {"kernel": {"lr": 1e-6}},
        {"model": "warm"},
        {"joint": {"stride": 2}},
        {"joint": {"kernel_lr": 0}},
        {"ppt": {"epochs": 0}},
        {"lambda_surd": 0},
        {"alpha_grid": [0]},
    ]:
        invalid = deepcopy(search)
        invalid["profiles"]["steady"] = change
        with pytest.raises(ValueError):
            unified.plan(base, search=invalid)
    for change in [
        {"default": ["missing"]},
        {"cities": {"unknown": []}},
        {"eval_grid": [0]},
        {"min_gain_hits": 0},
        {"max_ndcg_drop_pp": -0.1},
        {"eval_grid": [0.5]},
        {"profiles": {"../bad": {"lambda_surd": 0.5}}},
    ]:
        with pytest.raises(ValueError):
            unified.plan(base, search={**search, **change})


def test_validation_guard():
    _, rule = plans()
    first = {"alpha": 0.2, "acc1": 0.20, "hits1": 20, "ndcg5": 0.35, "acc5": 0.50}
    better = dict(first, alpha=0.05, hits1=22, acc1=0.22)
    one_hit = dict(better, acc1=0.21, hits1=21)
    poor_rank = dict(better, ndcg5=0.34)
    assert tuning.best_alpha([one_hit, first, poor_rank], 0.2, rule)[0] == 0.2
    assert tuning.best_alpha([better, first], 0.2, rule)[0] == 0.05


def test_resume_and_replay_tuned(tmp_path, monkeypatch):
    cfg, search = plans()
    cfg["kernel"].update(epochs=1, decay_at=[], stride=2)
    cfg["ppt"].update(epochs=1)
    cfg["joint"].update(epochs=2, stride=2)
    search.update(default=[], cities={"beijing": ["steady"]})
    search["profiles"]["steady"]["joint"]["epochs"] = 1
    for name, obj in [("base", cfg), ("options", search)]:
        (tmp_path / name).write_text(yaml.safe_dump(obj))

    def parse(*args):
        return parser().parse_args(["unified", "--device", "cpu", *map(str, args)])

    flags = ["--config", tmp_path / "base", "--cities", "beijing"]
    # Verify that previous test artifacts are not required by the reuse path.
    init = tmp_path / "initial"
    meta = unified.plan(cfg, ["beijing"])
    dump(init / "unified.json", meta)
    (init / "cache").mkdir()
    import torch

    torch.set_num_threads(2)
    shared = unified.shared_fit(init, meta, ROOT / "replay_data", "cpu")
    with pytest.raises(ValueError):
        tuning.read_shared(unified.plan(cfg, ["tokyo"], search), init)
    actual = unified.finish

    def interrupt(run, *args):
        assert set(read(run / "frozen.json")) == {"beijing"}
        assert not list((run / "beijing").rglob("predictions.npz"))
        raise RuntimeError("test interruption")

    monkeypatch.setattr(unified, "finish", interrupt)
    out = tmp_path / "results"
    with pytest.raises(RuntimeError, match="test interruption"):
        unified.execute(
            parse(
                *flags,
                "--out",
                out,
                "--search",
                tmp_path / "options",
                "--reuse-shared",
                init,
            )
        )
    run = next((out / "_shared").glob("*/unified.json")).parent
    folder = run / "beijing"
    assert load(run / "shared/kernel.pt")["field_id"] == shared["field_id"]
    monkeypatch.setattr(unified, "finish", actual)

    def fail(*args, **kwargs):
        pytest.fail("a complete trial was retrained")

    monkeypatch.setattr(unified, "optimize_city", fail)
    unified.execute(parse("--resume", run))
    report, cfg, _ = verify(folder, "beijing", ROOT / "replay_data", run / "cache")
    assert report["alpha"] > 0 and report["train_alpha"] > 0 and report["beta"] == 1.0
    assert report["profile_name"] in ("base", "steady")
    assert report["selected_model"] == "joint"
    assert cfg["initial_validation"]["alpha"] == cfg["train_alpha"]
    rows = list(csv.DictReader((run / "search.csv").open()))
    assert len(rows) == 2 and sum(int(r["selected"]) for r in rows) == 1
    assert not list((folder / "trials").rglob("predictions.npz"))
    assert read(run / "complete.json")["cities"] == ["beijing"]
    with pytest.raises(ValueError):
        unified.execute(parse("--resume", run, "--search", tmp_path / "options"))
    unified.execute(parse("--resume", run))
    bad_path = folder / "trials" / "steady" / "epochs.json"
    obj = read(bad_path)
    obj["joint"][0]["alpha_grid"][0]["alpha"] = 0
    dump(bad_path, obj)
    with pytest.raises(ValueError, match="validation grid"):
        verify(folder, "beijing")


def test_paired_comparison_requires_identical_initialization(tmp_path, monkeypatch):
    import numpy as np

    from surdpoi import compare_search
    from surdpoi.config import recipe_digest

    cfg, search = plans()
    old, new = tmp_path / "old", tmp_path / "new"
    for folder, extra in [(old, None), (new, search)]:
        spec = unified.plan(cfg, ["beijing"], extra)
        dump(folder / "unified.json", spec)
        dump(
            folder / "complete.json",
            {
                "cities": ["beijing"],
                "plan_id": recipe_digest(spec),
                "shared_kernel_id": "same",
            },
        )

    def fake(folder, city):
        hits = np.arange(75) < (35 if folder.parent == old else 37)
        result = {
            "test": {"acc1": float(hits.mean()), "acc5": 0.65, "ndcg5": 0.55},
            "profile_name": "steady",
            "epochs": {"joint": 1},
            "train_alpha": 0.2,
            "alpha": 0.35,
            "shared_kernel_id": "same",
            "sthgcn": [0.453, 0.64, 0.552],
        }
        return result, {}, hits

    monkeypatch.setattr(compare_search, "verify", fake)
    output = compare_search.compare(old, new)
    assert "subset_1" in output.read_text() and "all15" not in output.read_text()
    rows = list(csv.DictReader(output.with_suffix(".csv").open()))
    assert rows[0]["gained_top1"] == "2" and rows[0]["lost_top1"] == "0"
    assert float(rows[1]["vs_base_acc1_pp"]) == pytest.approx(200 / 75)
    marker = read(new / "complete.json")
    dump(new / "complete.json", {**marker, "shared_kernel_id": "wrong"})
    with pytest.raises(ValueError, match="different shared"):
        compare_search.compare(old, new)


def test_v2_rules_keep_joint_and_history_protocol():
    from surdpoi.config import REFERENCE

    base, _ = plans()
    options = read_yaml(ROOT / "configs/unified_search_v2.yaml")
    meta = unified.plan(base, search=options)
    assert sum(len(tuning.names(options, c)) for c in SOURCES) == 74
    for city in SOURCES:
        order = tuning.names(options, city)
        assert len(order) == (
            6 if REFERENCE["cities"][city]["train_count"] <= 12000 else 4
        )
        for name in order:
            trial = tuning.trial_plan(meta, name)
            cfg = unified.joint_config(trial)
            assert cfg["days"] == {"weekly": 7, "daily": 1}.get(name, 42)
            assert cfg["stride"] == cfg["beta"] == 1 and cfg["protocol"] == "past"
            assert trial["recipe"]["kernel"] == meta["recipe"]["kernel"]
    anchor = {"hits1": 107, "hits5": 168, "ndcg5": 0.375}
    assert not tuning.improves(
        {"hits1": 109, "hits5": 167, "ndcg5": 0.380}, anchor, options
    )
    assert not tuning.improves(
        {"hits1": 109, "hits5": 168, "ndcg5": 0.370}, anchor, options
    )
    assert tuning.improves(
        {"hits1": 109, "hits5": 168, "ndcg5": 0.375}, anchor, options
    )
    with pytest.raises(ValueError):
        unified.plan(dict(base, protocol="offline"), search=options)
    for d in (0, -7, 0.5, True):
        invalid = deepcopy(options)
        invalid["profiles"]["weekly"]["past_days"] = d
        with pytest.raises(ValueError):
            unified.plan(base, search=invalid)


def test_validation_cache_by_cadence_and_city(tmp_path, monkeypatch):
    import numpy as np

    calls = []

    def fake(city, phase, raw, cache, *, days):
        calls.append((city, phase, days))
        for n in range(2):
            yield (np.arange(3, dtype=np.int64), np.ones((n, 2), dtype=np.int8) * days)

    monkeypatch.setattr(tuning, "batches", fake)
    obj = tuning.ValidationInputs(tmp_path, "beijing", None, None)
    for d in (42, 7):
        original = list(obj("beijing", d))
        repeat = list(obj("beijing", d))
        for a, b in zip(original, repeat, strict=True):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y, strict=True)
    assert calls == [("beijing", 1, 42), ("beijing", 1, 7)]
    with pytest.raises(ValueError):
        list(obj("tokyo", 7))


def test_weekly_replay_and_same_validation_scores(tmp_path):
    from surdpoi.kernel import batches
    import numpy as np

    obj = tuning.ValidationInputs(tmp_path, "beijing", ROOT / "replay_data", tmp_path)

    def verify_inputs():
        expected = batches("beijing", 1, ROOT / "replay_data", tmp_path, days=7)
        for b1, b2 in zip(expected, obj("beijing", 7), strict=True):
            for x, y in zip(b1, b2, strict=True):
                np.testing.assert_array_equal(x, y, strict=True)

    verify_inputs()
    verify_inputs()


@pytest.mark.parametrize("days", [1, 7])
def test_historical_index_matches_snapshot_rebuild(tmp_path, days):
    import numpy as np
    from surdpoi.kernel import batches

    def reference(fast):
        return batches(
            "beijing",
            0,
            ROOT / "replay_data",
            tmp_path,
            days=days,
            joint=True,
            incremental=fast,
        )

    def canonical(block):
        sub, x, row, ids, mass, outputs, y, q = block
        order = np.lexsort((ids, row))
        return sub, x[order], row[order], ids[order], mass, outputs, y, q

    n = 0
    for a, b in zip(reference(True), reference(False), strict=True):
        for x, y in zip(canonical(a), canonical(b), strict=True):
            np.testing.assert_array_equal(x, y, strict=True)
        n += len(a[0])
    assert n == 400


def test_incremental_time_boundaries_and_reopened_trip():
    import numpy as np
    from surdpoi.data.native import build
    from surdpoi.kernel import closed_trips

    build("kernel_field")
    from surdpoi.data._kernel_field import Kernel

    # Keep time ties, an expired trip that later resumes, out-of-order tape,
    # and a location/category change in the equality check.
    tape = np.array(
        [
            [100, 0, 0, 0, 0],
            [150, 0, 1, 1, 1],
            [99000, 0, 2, 1, 2],
            [90, 1, 1, 0, 0],
            [90, 1, 0, 0, 1],
            [200000, 0, 1, 1, 0],
        ],
        np.int64,
    )
    trip = np.array([0, 0, 0, 1, 1, 2])
    loc = np.array(
        [[1.0, 0, 0], [0.0, 0, 1], [1.0, 0, 0], [0.0, 1, 0], [1.0, 0, 0], [1.0, 0, 0]]
    )
    online = Kernel(tape, loc, np.empty(0, np.int64), np.zeros(6, np.int64), 3)
    for cutoff in (90, 91, 100, 101, 150, 151, 86550, 86551, 99000, 99001, 190000):
        past = tape[:, 0] < cutoff
        snapshot = Kernel(
            tape,
            loc,
            np.flatnonzero(past),
            closed_trips(trip, tape[:, 0], past, cutoff),
            3,
        )
        online.advance(cutoff)
        np.testing.assert_array_equal(online.mass(), snapshot.mass())

        def features(index):
            ids, _, x = index.predict(np.array([5]))
            return ids[np.argsort(ids)], x[np.argsort(ids)]

        for a, b in zip(features(online), features(snapshot), strict=True):
            np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        online.advance(0)
