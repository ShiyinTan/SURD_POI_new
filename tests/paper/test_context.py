"""Temporal correction isolation, geometry, class identity and ridge solves."""

import numpy as np
import pytest
import torch

from surdpoi import context_ridge as cr, destination as ds
from surdpoi.factor_kernel import factors
from surdpoi.factor_run import summaries
from surdpoi.factor_score import choose
from surdpoi.io import save, load


def tape():
    return dict(
        t=np.arange(12) * 3600 + 1_400_000_000,
        part=np.zeros(12, int),
        u=np.repeat([0, 1, 0, 1], 3),
        trip=np.arange(12) // 3,
        slot=np.arange(12) % 3,
        valid=np.arange(12) % 3 > 0,
        p=np.array([0, 1, 2, 0, 2, 1, 2, 3, 0, 1, 4, 3]),
        xyz=np.eye(3)[np.arange(12) % 3],
        c=np.arange(12) % 2,
        raw_cat=np.array(["park", "駅"]),
        n_train_user=2,
        n_train_poi=5,
    )


@pytest.mark.parametrize("n,d", [(3, 6), (9, 4)])
def test_regularized_classifier(n, d):
    rng = np.random.default_rng(8)
    X = rng.normal(size=(n, d)).astype("f")
    labels = np.arange(n) % 3
    target = rng.random(n).astype("f")
    keys, coef = cr.fit_groups(np.zeros(n, int), labels, X, target, 6)
    expected = np.linalg.solve(
        X.T @ X + 1.5 * np.eye(d), X.T @ (np.eye(3)[labels] * target[:, None])
    )
    np.testing.assert_allclose(coef.numpy().T, expected, rtol=1e-4, atol=1e-6)
    assert keys.tolist() == [0, 1, 2]


def test_training_only_and_heldout_trail(tmp_path):
    a = tape()
    vocab = np.arange(5)
    exclude = a["trip"] == 3
    w = factors(a, vocab, exclude, 8, 1)
    save(tmp_path / "w.pt", w)
    a["t"][-3:] += 55555
    a["p"][-3:] = [4, 2, 1]
    a["u"][-3:] = 0
    a["c"][-3:] = 0
    a["xyz"][-3:] = np.nan
    other = factors(a, vocab, exclude, 8, 1)
    assert w["profile"]["categories"] == other["profile"]["categories"]
    for key in ("context", "profile"):
        before = load(tmp_path / "w.pt")[key]
        current = other[key]
        if key == "profile":
            before, current = before["values"], current["values"]
        torch.testing.assert_close(before, current)
    for fn in [cr.fit, ds.fit]:
        a["part"][-1] = 1
        with pytest.raises(ValueError):
            fn(a, vocab, exclude)


def test_inputs_are_only_from_the_observed_prefix():
    a = tape()
    v = np.arange(5)
    weights = factors(a, v, a["trip"] == 3, 8, 1)
    last = np.array([10])

    def score():
        row = np.zeros(len(v), int)
        return [
            cr.predict(a, last, v, weights["context"], row, v),
            ds.predict(a, last, v, weights["profile"], row, v),
            cr.expand(
                a, last, v, weights["context"], np.array([0]), np.array([[0, 1]])
            ),
        ]

    before = score()
    for k in ("p", "u", "c"):
        a[k][-1] = 0
    a["t"][-1] += 48 * 3600
    a["xyz"][-1] = np.nan
    # Reordering the raw category vocabulary in a later split is harmless.
    a["c"] = a["c"] + 1
    a["raw_cat"] = np.r_[["unseen"], a["raw_cat"]]
    for x, y in zip(before, score(), strict=True):
        np.testing.assert_array_equal(x, y)
    a["t"][10] += 3 * 3600
    assert not np.array_equal(before[0], score()[0])


def test_prefer_top1_over_other_metrics():
    ref = dict(
        hits1=40,
        hits5=70,
        n=100,
        acc1=0.4,
        acc5=0.7,
        ndcg5=0.55,
        alpha=0.025,
        strength=0.0,
    )
    top1 = dict(ref, hits1=43, acc1=0.43, strength=0.9)
    more_top5 = dict(
        ref, hits1=42, hits5=80, acc1=0.42, acc5=0.8, ndcg5=0.61, strength=0.98
    )
    assert choose([ref, top1, more_top5])["selected"] == top1


def test_istanbul_only_is_never_labelled_as_all15(tmp_path):
    sample = dict(
        city="istanbul", alpha=0.025, strength=0.98, n=40522, gained_top1=1, lost_top1=0
    )
    for key in ["acc1", "acc5", "ndcg5"]:
        for m in ["v2", "v5", "sthgcn"]:
            sample[f"{m}_{key}_pct"] = 20.0
        for m in ["v2", "sthgcn"]:
            sample[f"vs_{m}_{key}_pp"] = 0.0
    tables = summaries([sample], tmp_path, tmp_path)
    for s in tables.values():
        assert "all15" not in s and "subset_1" in s
