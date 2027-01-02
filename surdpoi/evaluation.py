"""Validation chooses the mixture. Test is scored once using the chosen coefficients."""

import hashlib

import numpy as np
import torch

from .config import PARTS, REFERENCE, profiles
from .data.dataset import stage
from .io import atomic, dump
from .metrics import full_ranking, metrics, quality
from .model.field import fields
from .model.ppt17 import PPT17


def restored(state, data):
    model = PPT17(state["profile"], data.sizes, dynamic=True)
    model.load_state_dict(state["state"])
    return model.to(data.device).eval()


@torch.inference_mode()
def backbone(city, cfg, ck, phase, *, score_file=None):

    state = ck["models"]["dynamic"]
    data = stage(city, cfg, state["profile"], phase)
    if ck["sizes"] != data.sizes or not torch.equal(ck["outputs"], data.output_ids.cpu()):
        raise ValueError("data mismatch")
    data.prepare_sparse()
    model = restored(state, data)
    shape = (len(data.rows), len(data.output_ids))
    if score_file is None:
        scores = torch.empty(shape)
    else:
        # Large cities can require several GiB. Keep the full vocabulary on disk.
        scores = torch.from_numpy(np.memmap(score_file, dtype=np.float32, mode="w+", shape=shape))
    seen = np.zeros(len(data.rows), dtype=np.int8)
    for local, ix, b, sid, width in data.batches(data.rows, cfg["eval_batch_size"]):
        pred = model(b, data, ix, sid, width).cpu()
        if not pred.isfinite().all():
            raise ValueError("nonfinite logits")
        scores[local] = pred
        np.add.at(seen, local, 1)
    if not (seen == 1).all():
        raise ValueError("Incomplete or repeated PPT-17 scores")
    return data, scores


def top_digest(top):
    return hashlib.sha256(np.asarray(top, dtype="<i8").tobytes()).hexdigest()


def field_digest(state):
    """Stable across archive paths and torch.save calls."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        digest.update(str((name, t.dtype, tuple(t.shape))).encode())
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def mix(ppt, log_mass, row, col, delta, params):
    alpha, beta, gamma = params
    if gamma != 0:
        raise ValueError("Unsupported repeat correction")
    z = ppt * alpha + log_mass * beta
    z[row, col] += delta
    return z


@torch.inference_mode()
def evaluate(city, cfg, ck, field, phase, settings):
    data, ppt = backbone(city, cfg, ck, phase)
    phase_name = PARTS[phase]
    if phase == 1 and ck["val_key"] != data.keys[phase_name]:
        raise ValueError("Validation ledger drift")
    if ck.get("test_cache") and phase == 2 and ck["test_cache"] != data.path.name:
        raise ValueError("Test data drift")
    vocab = data.output_ids.cpu()
    y = data.labels.cpu()
    tops = {k: torch.empty((len(y), 5), dtype=torch.long) for k in settings}
    seen_rows = np.zeros(len(y), dtype=bool)
    for r, mass, row, col, x, gold in fields(data.path, phase):
        if (
            seen_rows[r].any()
            or not np.array_equal(gold, y[r].numpy())
            or mass.shape != (len(r), len(vocab))
        ):
            raise ValueError("Query / dictionary misalignment")
        seen_rows[r] = True
        p = ppt[r]
        delta = field(torch.from_numpy(x).to(cfg["device"])).cpu()
        log_mass = torch.from_numpy(np.log(mass))
        for k, params in settings.items():
            z = p if params is None else mix(p, log_mass, row, col, delta, params)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite score")
            top, _ = full_ranking(z, y[r])
            tops[k][r] = vocab[top]
    if not seen_rows.all() or len(y) != data.audit[phase_name]["kept"]:
        raise ValueError("An eligible target was dropped")
    gold = vocab[y].numpy()
    result = {}
    for k, top in tops.items():
        m = metrics(gold, top.numpy())
        result[k] = dict(params=settings[k], **m, top5_sha256=top_digest(top))
    return (
        result,
        dict(
            y=gold,
            output_ids=vocab.numpy(),
            query_index=data.q_np[data.rows],
            **{k: v.numpy() for k, v in tops.items()},
        ),
        data.keys[phase_name],
        data.audit,
    )


def validate_checkpoint(city, cfg, ck, profiles):
    if (ck["city"], ck["history"], ck["model"]) != (city, cfg["history"], cfg["model"]):
        raise ValueError("checkpoint for another experiment")

    # Civil-time labels can vary across manifests. These two metadata
    # fields are never read by the local-time feature pipeline or the model.
    def canonical(p):
        return {k: v for k, v in p.items() if k not in {"utc_offset_hours", "timezone_name"}}

    if {k: canonical(v["profile"]) for k, v in ck["models"].items()} != {
        k: canonical(v) for k, v in profiles.items()
    }:
        raise ValueError("checkpoint profile mismatch")


def choose_branches(grid, zero, values):
    # Preserve positive-alpha selection, including ordering in a tie.
    winner = max(grid, key=lambda k: quality(values[k]))
    solo = max(zero, key=lambda k: quality(values[k]))
    fixed = next(k for k in zero if zero[k][1] == grid[winner][1])
    tests = dict(
        ppt17=None, validation=grid[winner], field_fixed_beta=zero[fixed], field_val_beta=zero[solo]
    )
    return winner, fixed, solo, tests


def paired(arrays, reference, candidate="validation"):
    y = arrays["y"]
    a = arrays[reference][:, 0] == y
    b = arrays[candidate][:, 0] == y
    miss = ~a & ~b
    middle = (arrays[candidate][:, 1:] == y[:, None]).any(1)
    return dict(
        gain=int((b & ~a).sum()),
        loss=int((a & ~b).sum()),
        both_correct=int((a & b).sum()),
        both_wrong=int(miss.sum()),
        both_wrong_full_rank2to5=int((miss & middle).sum()),
        both_wrong_full_outside_top5=int((miss & ~middle).sum()),
        top1_union_pct=100 * float((a | b).mean()),
    )


def score_city(spec, city, cfg, ck, field, out):
    validate_checkpoint(city, cfg, ck, profiles(city, cfg))
    if "tree" in ck or not torch.equal(
        ck["models"]["dynamic"]["state"]["stat_mask"], torch.ones(16)
    ):
        raise ValueError("Checkpoint does not use all sixteen learned statistics")
    grid = {
        f"g{i}_{j}": [a, b, 0.0]
        for i, a in enumerate(spec["alpha_grid"])
        for j, b in enumerate(spec["beta_grid"])
    }
    zero = {f"z{j}": [0.0, b, 0.0] for j, b in enumerate(spec["beta_grid"])}
    val, _, val_key, _ = evaluate(city, cfg, ck, field, 1, {**grid, **zero})
    winner, fixed, solo, tests = choose_branches(grid, zero, val)
    dump(out / "validation.json", dict(winner=winner, grid={k: val[k] for k in grid}))
    dump(
        out / "ablation_validation.json",
        dict(fixed=fixed, winner=solo, grid={k: val[k] for k in zero}),
    )
    test, arrays, key, audit = evaluate(city, cfg, ck, field, 2, tests)
    result = dict(
        city=city,
        train_count=ck["train_used"],
        dictionary=len(ck["outputs"]),
        epochs={k: v["epoch"] for k, v in ck["models"].items()},
        val_key=val_key,
        test_key=key,
        test=test,
        validation_winner=val[winner],
        paired_vs_full={k: paired(arrays, k) for k in tests if k != "validation"},
        audit=audit,
    )
    # Historical results are read only after both selection and scoring.
    ref = REFERENCE["cities"][city]
    for k in ("train_count", "dictionary", "val_key", "test_key"):
        if result[k] != ref[k]:
            raise ValueError(f"{city}: {k} differs from the pinned data ledger")
    if len(arrays["y"]) != ref["n"] or val[winner]["n"] != ref["val_n"]:
        raise ValueError("Different validation or test query count")
    result["sthgcn"] = ref["sthgcn"]
    result["sthgcn_source"] = REFERENCE["sthgcn_source"]
    for m in test.values():
        m["beats"] = [m[k] > b for k, b in zip(("acc1", "acc5", "ndcg5"), ref["sthgcn"])]
    with atomic(out / "predictions.npz") as path, path.open("wb") as f:
        np.savez_compressed(f, **arrays)
    return result
