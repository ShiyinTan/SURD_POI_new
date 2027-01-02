"""Use the frozen V2 decision as a paired control. Only validation chooses weights."""

import numpy as np
import torch

from kernel_experiment import score_local

from .evaluation import mix
from .factor_kernel import blocks, inputs
from .top_one import features, offset
from .kernel import dense_top, require_alpha
from .metrics import metrics


def grid(base, cfg):
    result = [(float(base), 0.0)]
    for scale in cfg["alpha_scales"]:
        for w in cfg["strengths"]:
            if w > 0:
                result.append((float(base * scale), float(w)))
    return result


def choose(records):
    # A common architecture, with a strictly positive correction. The control
    # has zero residual and never enters the candidate pool.
    if not records or records[0]["strength"] != 0:
        raise ValueError("Missing paired baseline")
    ref = records[0]
    for r in records:
        require_alpha(r["alpha"])
        if (
            r["n"] != ref["n"]
            or r["n"] < 1
            or not np.isfinite(r["strength"])
            or not 0 <= r["strength"] < 1
        ):
            raise ValueError("Invalid validation row")
        if (
            not (0 <= r["acc1"] <= r["ndcg5"] <= r["acc5"] <= 1)
            or not np.isclose(r["acc1"] * r["n"], r["hits1"], atol=1e-8, rtol=0)
            or not np.isclose(r["acc5"] * r["n"], r["hits5"], atol=1e-8, rtol=0)
        ):
            raise ValueError("Inconsistent validation metrics")
    options = [r for r in records if r["strength"] > 0]
    if not options:
        raise ValueError("Missing positive correction")
    # The extra two metrics are descriptive only. On ties, prefer
    # the smaller score change and the alpha closest to the original.
    chosen = max(
        options,
        key=lambda r: (r["hits1"], -r["strength"], -abs(r["alpha"] - ref["alpha"])),
    )
    return dict(
        selected=chosen,
        all_metrics_preserved=all(
            chosen[k] >= ref[k] for k in ("hits1", "hits5", "ndcg5")
        ),
    )


@torch.inference_mode()
def rank(city, bundle, net, weights, raw, cache, device, phase, settings, cfg):
    local = bundle["config"]
    require_alpha(local["alpha"])
    if (
        bundle["city"] != city
        or local["beta"] != 1
        or local["protocol"] != "past"
        or local["days"] < 1
    ):
        raise ValueError("Expected a past Joint checkpoint")
    if not settings or len(set(settings)) != len(settings):
        raise ValueError("Invalid evaluation settings")
    if phase not in (1, 2) or (phase == 2 and len(settings) not in (1, 2)):
        raise ValueError("Test accepts the control, one frozen selection, or both")
    for alpha, w in settings:
        require_alpha(alpha)
        if not np.isfinite(w) or not 0 <= w < 1:
            raise ValueError("Invalid correction strength")
    ppt = score_local(city, raw, cache, device, bundle["local"], phase)
    n = len(ppt)
    tops = {pair: np.empty((n, 5), np.int64) for pair in settings}
    truth, queries = np.empty(n, np.int64), np.empty(n, np.int64)
    seen = np.zeros(n, np.int64)
    net.eval()
    tape, _, _ = inputs(city, phase, raw, cache)
    stream = blocks(
        city,
        phase,
        raw,
        cache,
        device,
        bundle["kernel"],
        local["days"],
        weights,
        width=cfg["support"],
    )
    for ix, x, row, col, mass, vocab, y, q, delta in stream:
        if ppt.shape[1] != len(vocab):
            raise ValueError("PPT vocabulary mismatch")
        corr = net(torch.from_numpy(x).to(device)).cpu().numpy()
        background = np.log(mass[vocab[col]]) + delta
        xx, sel = features(
            tape, q - 1, vocab, weights["profiles"], x, row, col, background, corr
        )
        relative = offset(xx, sel, row, background + corr, weights["tree"])
        p = torch.as_tensor(ppt[ix])
        base = torch.from_numpy(np.log(mass[vocab])).expand(len(ix), -1)
        for alpha in dict.fromkeys(k[0] for k in settings):
            z = mix(
                p, base, row, col, torch.from_numpy(delta), (alpha, 1.0, 0.0)
            ).numpy()
            for (a, w), top in tops.items():
                if a != alpha:
                    continue
                scores = z.copy()
                if w:
                    scores[row, col] += corr + w * relative
                top[ix] = dense_top(scores, vocab)
        np.add.at(seen, ix, 1)
        truth[ix], queries[ix] = y, q
    if n == 0 or not (seen == 1).all():
        raise ValueError("Missing or duplicate queries")
    return [
        dict(top=top, y=truth, query_index=queries, output_ids=vocab)
        for top in tops.values()
    ]


def validation(city, bundle, net, weights, raw, cache, device, cfg):
    settings = grid(bundle["config"]["alpha"], cfg)
    arrays = rank(city, bundle, net, weights, raw, cache, device, 1, settings, cfg)
    rows = [
        dict(alpha=a, strength=w, **metrics(x["y"], x["top"]))
        for (a, w), x in zip(settings, arrays, strict=True)
    ]
    ref = bundle["validation"]
    if not all(rows[0][k] == ref[k] for k in ("n", "hits1", "hits5")) or not np.isclose(
        rows[0]["ndcg5"], ref["ndcg5"], rtol=0, atol=1e-12
    ):
        raise ValueError(f"{city}: V2 validation replay failed")
    return rows
