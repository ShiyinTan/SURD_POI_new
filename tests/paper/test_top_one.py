"""Top-1 selection, hard negatives, saved tensor predictors and split isolation."""

import numpy as np
import pytest
from surdpoi import mobility, time_basis
from surdpoi.factor_score import choose
from surdpoi.io import load, save
from surdpoi.top_one import boost, decision, features, offset, positions, profiles


def tape():
    n = 21
    t = np.arange(n) * 987 + 1_400_000_000
    return dict(
        t=t,
        part=np.zeros(n, int),
        trip=np.arange(n) // 3,
        slot=np.arange(n) % 3,
        valid=np.arange(n) % 3 > 0,
        u=(np.arange(n) // 3) % 2,
        p=np.arange(n) % 9,
        c=np.arange(n) % 2,
        raw_cat=np.array(["park", "cafe"]),
        xyz=np.eye(3)[np.arange(n) % 3],
        n_train_poi=9,
        n_train_user=2,
    )


def test_ignore_rank_five_and_ndcg_even_on_ties():
    ref = dict(
        n=100,
        hits1=20,
        hits5=50,
        acc1=0.2,
        acc5=0.5,
        ndcg5=0.4,
        alpha=0.025,
        strength=0.0,
    )
    more = dict(ref, strength=0.6, hits1=22, acc1=0.22, hits5=36, acc5=0.36, ndcg5=0.29)
    other = dict(
        ref, strength=0.9, hits1=21, acc1=0.21, hits5=68, acc5=0.68, ndcg5=0.48
    )
    assert choose([ref, more, other]) == dict(
        selected=more, all_metrics_preserved=False
    )
    assert choose([ref, dict(other, hits1=22, acc1=0.22), more])["selected"] == more
    with pytest.raises(ValueError):
        choose([ref, dict(more, strength=1.0)])


def test_fewer_than_six_contenders_and_gaps():
    sel, rank, _ = positions(np.array([0, 0, 2]), np.array([1.0, 3.0, 1.0]), 4)
    np.testing.assert_array_equal(sel, [1, 0, 2])
    np.testing.assert_array_equal(rank, [0, 1, 0])


def test_train_only_profiles_and_target_independence():
    a = tape()
    excluded = a["trip"] == 6
    v = np.arange(9)
    params = profiles(a, excluded, v)
    last = np.array([19])
    row = np.zeros(9, dtype=int)
    col = v.copy()
    s = np.arange(9, dtype="f")

    def make(b, w):
        return features(
            b, last, v, w, np.zeros((9, 131), dtype=np.int8), row, col, s, s
        )

    X, idx = make(a, params)
    assert X.shape == (6, 332)
    assert len(idx) == 6 and idx.tolist() == [8, 7, 6, 5, 4, 3]
    for key in ("u", "p", "c"):
        a[key][-1] = 1 - a[key][-1] % 2
    a["t"][-1] += 99000
    a["xyz"][-1] = np.nan
    np.testing.assert_array_equal(make(a, params)[0], X)
    np.testing.assert_array_equal(make(a, profiles(a, excluded, v))[0], X)
    a["part"][-1] = 1
    for module in (time_basis, mobility):
        with pytest.raises(ValueError, match="Train"):
            module.fit(a, excluded, v)


def test_tree_tensor_roundtrip_and_score_support(tmp_path):
    rng = np.random.default_rng(125)
    X = rng.normal(size=(256, 5))
    Y = X[:, 0] > 0
    tree, h = boost(X, Y, 8)
    assert len(h) == 8
    save(tmp_path / "tree.pt", tree)
    check = load(tmp_path / "tree.pt")
    np.testing.assert_array_equal(decision(check, X), decision(tree, X))
    row = np.repeat(np.arange(2), 8)
    s = np.arange(16, dtype="f")
    sel, _, _ = positions(row, s, 2)
    off = offset(X[: len(sel)], sel, row, s, check)
    assert np.all(off[[0, 1, 8, 9]] == 0)
    for i in [0, 1]:
        p = row == i
        assert np.max((s + 0.8 * off)[p]) <= np.max(s[p]) + 1e-6
