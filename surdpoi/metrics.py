"""Exact full-catalogue ranking. The internal POI ID resolves ties."""

import numpy as np
import torch


def metrics(y, top):
    m = top[:, :5] == y[:, None]
    return dict(
        n=len(y),
        hits1=int(m[:, 0].sum()),
        hits5=int(m.sum()),
        acc1=float(m[:, 0].mean()),
        acc5=float(m.any(1).mean()),
        ndcg5=float((m @ (1 / np.log2(np.arange(2, 7)))).mean()),
    )


def full_ranking(scores, labels):
    """Exact rank and top five without sorting V columns. Equal scores prefer lower IDs."""
    y = scores.gather(1, labels[:, None])
    cols = torch.arange(scores.shape[1], device=scores.device)
    ranks = (scores > y).sum(1) + ((scores == y) & (cols < labels[:, None])).sum(1) + 1
    remaining = scores.clone()
    top = []
    for _ in range(5):
        best = remaining.argmax(1, keepdim=True)
        top.append(best)
        remaining.scatter_(1, best, -torch.inf)
    return torch.cat(top, 1), ranks


@torch.inference_mode()
def predict(model, data, rows, size):
    model.eval()
    top = torch.empty((len(rows), 5), dtype=torch.long, device=data.device)
    ranks = torch.empty(len(rows), dtype=torch.long, device=data.device)
    finite = []
    for local, ix, b, sid, width in data.batches(rows, size, training=False):
        scores = model(b, data, ix, sid, width)
        finite.append(torch.isfinite(scores).all())
        # Stable ties in ascending raw POI order, including the rank-five boundary.
        best, rank = full_ranking(scores, data.labels[ix])
        idx = torch.as_tensor(local, device=data.device)
        top[idx] = data.output_ids[best]
        ranks[idx] = rank
    if not torch.stack(finite).all():
        raise ValueError("nonfinite full-vocabulary score")
    y = data.y[torch.as_tensor(rows, device=data.device)].cpu().numpy()
    top, ranks = top.cpu().numpy(), ranks.cpu().numpy()
    return dict(**metrics(y, top), mean_rank=float(ranks.mean()), mrr=float((1 / ranks).mean()))


def quality(m):
    return (m["acc1"] + m["acc5"] + m["ndcg5"], m["acc1"])
