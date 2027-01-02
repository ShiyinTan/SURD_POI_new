"""Invariant checks for factor fitting, temporal support and the full-softmax loss."""

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from surdpoi.config import ROOT
from surdpoi.data.native import build
from surdpoi.factor_kernel import Correction, carve, matrix, prepare, update
from surdpoi.factor_run import config
from surdpoi.factor_score import choose, grid, rank
from surdpoi.model.field import objective


def test_factor_fit_excludes_whole_trajectory_and_held_out_splits():
    a = dict(
        t=np.array([1, 2, 3, 4, 5, 6]),
        p=np.array([1, 2, 0, 0, 1, 2]),
        u=np.zeros(6, int),
        trip=np.repeat([0, 1], 3),
        slot=np.tile(np.arange(3), 2),
        n_train_user=1,
        n_train_poi=3,
        valid=np.ones(6, bool),
        part=np.zeros(6, int),
    )
    idx, excluded = carve(a, np.array([2, 5]), 2)
    assert idx.tolist() == [0] and excluded.tolist() == [1, 1, 1, 0, 0, 0]
    for k in ("p", "u"):
        X = matrix(a, np.arange(3), excluded, k)
        other = matrix(
            dict(a, p=np.array([0, 0, 2, 0, 1, 2])), np.arange(3), excluded, k
        )
        assert np.array_equal(X.toarray(), other.toarray())
        a["part"][-1] = 1
        with pytest.raises(ValueError, match="isolated"):
            matrix(a, np.arange(3), excluded, k)
        a["part"][-1] = 0


def test_primal_and_dual_agree_with_full_system():
    X = csr_matrix(np.array([[0, 1, 0, 0], [0.3, 1, 2, 3], [0, 0, 0, 0]], np.float32))
    Y = np.random.default_rng(8).standard_normal((4, 3), dtype=np.float32)
    result = update(X, Y)
    for row, actual in zip(X.toarray(), result, strict=True):
        observed = Y.T * np.minimum(row, 1)
        H = np.eye(3) * 0.2 + Y.T @ Y * 0.001 + observed @ Y
        expected = np.linalg.solve(H, observed @ (np.log1p(row) / 0.693))
        np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_extended_support_preserves_control_and_ignores_future():
    build("kernel_field")
    from surdpoi.data._kernel_field import Kernel

    tape = np.array(
        [
            [10, 0, 0, 0, 0],
            [20, 0, 1, 1, 1],
            [30, 0, 2, 1, 0],
            [40, 0, 3, 0, 1],
            [30, 1, 2, 1, 0],
        ]
    )

    def stream():
        m = Kernel(tape, np.full((5, 3), np.nan), np.empty(0, int), np.zeros(5, int), 4)
        m.advance(30)
        raw = m.predict(np.array([2]))
        (ids, count, x), old = m.expanded(np.array([2]), np.array([[3, 3, 0]]))
        assert count.tolist() == [4] and old.tolist() == [3]
        np.testing.assert_array_equal(raw[0], ids[:3])
        np.testing.assert_array_equal(raw[2], x[:3])
        with pytest.raises(ValueError):
            m.expanded(np.array([2]), np.array([[-1]]))
        return x

    first = stream()
    tape[3:, 2] = 0
    np.testing.assert_array_equal(first, stream())


def test_cold_start_is_stable_and_does_not_consult_target():
    a = dict(p=np.array([3, 0]), u=np.array([2, 0]))
    w = {k: (torch.ones((1, 4)), torch.ones((3, 4))) for k in a}
    pairs, ids = prepare(
        a, np.array([0]), np.array([1, 3, 5]), np.array([0]), w, "cpu", 2
    )
    assert ids.tolist() == [[1, 3, 1, 3]]
    assert not pairs[0][0].any() and not pairs[1][0].any()


def test_selection_and_positive_coefficients():
    cfg = config(ROOT / "configs/factor_v5.yaml")
    assert all(a > 0 for a, _ in grid(0.025, cfg))
    ref = dict(
        hits1=4, hits5=7, n=10, acc1=0.4, acc5=0.7, ndcg5=0.55, alpha=0.5, strength=0.0
    )
    good = dict(ref, hits1=5, acc1=0.5, strength=0.75)
    bad = dict(ref, hits1=6, acc1=0.6, hits5=6, acc5=0.6, ndcg5=0.6, strength=0.95)
    assert choose([ref, bad, good]) == dict(selected=bad, all_metrics_preserved=False)
    assert choose([ref, good])["all_metrics_preserved"]
    with pytest.raises(ValueError):
        choose([ref, dict(good, alpha=0.0)])
    with pytest.raises(ValueError):
        rank(
            "x",
            {"city": "x", "config": dict(alpha=1.0, beta=1.0, days=1, protocol="past")},
            None,
            None,
            None,
            None,
            "cpu",
            2,
            grid(0.1, cfg),
            cfg,
        )


def test_compressed_loss_includes_all_classes_and_off_support_labels():
    torch.manual_seed(15)
    net = Correction()
    ix = torch.tensor([0, 0, 1])
    col = torch.tensor([1, 2, 0])
    x = torch.randint(-8, 8, (3, net.net[0].in_features), dtype=torch.int8)
    base = torch.randn(2, 7)
    y = torch.tensor([1, 6])
    z = base.clone()
    z[ix, col] += net(x)
    dense = torch.nn.functional.cross_entropy(z, y)
    mask = base.clone()
    mask[ix, col] = -torch.inf
    chunk = (
        x,
        ix,
        base[ix, col],
        y[ix] == col,
        base[torch.arange(2), y],
        mask.logsumexp(1),
    )
    torch.testing.assert_close(objective(net, chunk), dense)
