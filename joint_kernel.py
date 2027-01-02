"""Fine-tune both branches of an existing positive-alpha PPT-17 + Kernel run."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from kernel_experiment import quality, score_local, verify_checkpoint
from surdpoi import catalog
from surdpoi.cli import device as resolve_device
from surdpoi.config import REFERENCE, ROOT, positive, read_yaml
from surdpoi.data.dataset import stage
from surdpoi.data.download import fetch_missing
from surdpoi.data.native import build
from surdpoi.evaluation import field_digest, mix, restored
from surdpoi.io import atomic, dump, epoch_table, load, log, save
from surdpoi.kernel import KernelField, batches, checked_metrics, rank, require_alpha
from surdpoi.metrics import metrics
from surdpoi.provenance import snapshot
from surdpoi.report import read
from surdpoi.training import optimizer, set_seed


def validate_config(cfg, ck, cities):
    rates = {"lr", "stat_lr", "kernel_lr", "ppt_loss_weight"}
    if set(cfg) != rates | {"seed", "epochs", "batch_size", "stride"}:
        raise ValueError("Invalid joint config keys")
    if not all(positive(cfg[k]) for k in rates):
        raise ValueError("Learning rates and PPT loss weight must be positive")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if (
        not isinstance(cfg["stride"], dict)
        or not cities
        or len(set(cities)) != len(cities)
    ):
        raise ValueError("Expected unique cities")
    if not set(cities) <= (ck["chosen"].keys() & cfg["stride"].keys()):
        raise ValueError("Each city requires a stride and pretrained models")
    if not set(cfg["stride"]) <= REFERENCE["cities"].keys() or any(
        type(n) is not int or n < 1
        for n in (cfg["epochs"], cfg["batch_size"], *cfg["stride"].values())
    ):
        raise ValueError("Invalid city, batch size, epoch count or stride")


def align_train(data, stream, step, feature_file=None):
    """Join out-of-fold corrections by canonical query, not by minibatch order."""
    vocab = data.output_ids.cpu().numpy()
    y = data.y.cpu().numpy()
    rows = np.argsort(data.time, kind="stable")[::step]
    table = {}
    priors = {}
    for sub, x, row, ids, mass, outputs, gold, q in stream:
        if not (
            np.array_equal(outputs, vocab)
            and np.array_equal(q, data.q_np[sub])
            and np.array_equal(gold, y[sub])
        ):
            raise ValueError("Kernel and PPT-17 disagree on Train rows or vocabulary")
        # One immutable prior per snapshot/fold. Retain its source to keep ids unique.
        if id(mass) not in priors:
            priors[id(mass)] = (mass, np.log(mass[vocab]))
        base = priors[id(mass)][1]
        col = np.searchsorted(vocab, ids)
        if (np.diff(row) < 0).any() or not np.array_equal(vocab[col], ids):
            raise ValueError("Malformed Kernel sparse rows")
        bounds = np.searchsorted(row, np.arange(len(sub) + 1))
        if feature_file is not None:
            # Store int8 features on disk once, retaining only offsets in RAM.
            offset = feature_file.tell() // x.shape[1]
            feature_file.write(x.tobytes())
        for i, key in enumerate(sub):
            if key in table:
                raise ValueError("Repeated training query")
            sl = slice(bounds[i], bounds[i + 1])
            block = (
                x[sl]
                if feature_file is None
                else slice(offset + sl.start, offset + sl.stop)
            )
            table[key] = (block, col[sl], base)
    if set(table) != set(rows):
        raise ValueError("Missing or unexpected training query")
    data.rows = rows
    data.prepare_sparse()
    if feature_file is not None:
        size = feature_file.tell()
        feature_file.flush()
        packed = (
            np.memmap(feature_file, mode="r", dtype=np.int8, shape=(size // 187, 187))
            if size
            else np.empty((0, 187), np.int8)
        )
        return [(packed[table[i][0]], *table[i][1:]) for i in rows]
    return [table[i] for i in rows]


def fused_logits(scores, kernel, entries, alpha):
    require_alpha(alpha)
    features, cols, priors = zip(*entries, strict=True)
    device = scores.device
    x = torch.as_tensor(np.concatenate(features), device=device)
    col = torch.as_tensor(np.concatenate(cols), device=device)
    row = torch.as_tensor(
        np.repeat(np.arange(len(cols)), list(map(len, cols))), device=device
    )
    base = torch.as_tensor(np.stack(priors), device=device)
    return mix(scores, base, row, col, kernel(x), (alpha, 1.0, 0.0))


def train_epoch(ppt, kernel, data, table, opt, cfg):
    ppt.train()
    kernel.train()
    total = torch.zeros(4, dtype=torch.float64, device=data.device)
    n = 0
    for local, ix, b, sid, width in data.batches(
        data.rows, cfg["batch_size"], training=True
    ):
        opt.zero_grad(set_to_none=True)
        p = ppt(b, data, ix, sid, width)
        z = fused_logits(p, kernel, [table[i] for i in local], cfg["alpha"])
        target = data.labels[ix]
        joint = F.cross_entropy(z, target)
        aux = F.cross_entropy(p, target)
        surd = ppt.regularizer(target, data.sid[ix], data.atoms, data.y[ix])
        loss = joint + cfg["ppt_loss_weight"] * aux + cfg["lambda_surd"] * surd
        loss.backward()
        for model in (ppt, kernel):
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
        opt.step()
        total += torch.stack([loss, joint, aux, surd]).detach() * len(ix)
        n += len(ix)
    if n != len(data.rows) or not n or not total.isfinite().all():
        raise ValueError("Invalid joint training epoch")
    means = (total / n).tolist()
    return dict(
        n=n,
        loss=means[0],
        fused_ce=means[1],
        ppt_ce=means[2],
        surd=means[3],
        lr=[g["lr"] for g in opt.param_groups],
    )


def predict(bundle, raw, cache, device, phase):
    """Use exactly the original full-dictionary evaluator for validation and test."""
    city, cfg = bundle["city"], bundle["config"]
    require_alpha(cfg["alpha"])
    kernel = KernelField().to(device)
    kernel.load_state_dict(bundle["kernel"])
    scores = score_local(city, raw, cache, device, bundle["local"], phase)
    stream = batches(city, phase, raw, cache, days=cfg["days"])
    return rank(kernel, stream, len(scores), device, ppt=scores, alpha=cfg["alpha"])


def pack(city, cfg, epoch, ppt, kernel, local):
    # Never mutate the source checkpoint. Only the dynamic branch is scored.
    state = local["checkpoint"]
    dynamic = dict(state["models"]["dynamic"], state=ppt.state_dict())
    model = dict(state, models=dict(dynamic=dynamic))
    return dict(
        city=city,
        config=cfg,
        epoch=epoch,
        kernel=kernel.state_dict(),
        local=dict(local, checkpoint=model),
    )


def fit(run, city, cfg, local, weights, raw, device, *, previous=None, validation_inputs=None):
    set_seed(cfg["seed"])
    cache = run / "cache"
    folder = run / city
    args = dict(local["parameters"], device=device, cache=str(cache), raw=str(raw))
    dynamic = local["checkpoint"]["models"]["dynamic"]
    data = stage(city, args, dynamic["profile"], 0)
    if local["checkpoint"]["sizes"] != data.sizes or not torch.equal(
        local["checkpoint"]["outputs"], data.output_ids.cpu()
    ):
        raise ValueError("Pretrained PPT vocabulary mismatch")
    ppt = restored(dynamic, data)
    kernel = KernelField().to(device)
    kernel.load_state_dict(weights)
    opt = optimizer(ppt, cfg)
    opt.add_param_group({"params": kernel.parameters(), "lr": cfg["kernel_lr"]})
    stream = batches(
        city, 0, raw, cache, days=cfg["days"], step=cfg["stride"], joint=True
    )
    # As with the validation score map, views keep the temporary mmap alive.
    with TemporaryFile(dir=cache) if cfg.get("unified") else nullcontext() as file:
        table = align_train(data, stream, cfg["stride"], feature_file=file)
    log(run, f"{city} Train {len(table)}/{len(data.q_np)}, alpha={cfg['alpha']}")
    history = []
    best = None
    for epoch in range(1, cfg["epochs"] + 1):
        t = monotonic()
        row = train_epoch(ppt, kernel, data, table, opt, cfg)
        bundle = pack(city, cfg, epoch, ppt, kernel, local)
        if "eval_grid" in cfg:
            from surdpoi.tuning import best_alpha, grid_scores

            grid = grid_scores(bundle, raw, cache, device, validation_inputs)
            alpha, val = best_alpha(grid, cfg["alpha"], cfg)
            row.update(eval_alpha=alpha, alpha_grid=grid)
            # Training uses the fixed pre-joint coefficient. Only the deployment
            # copy stores the recalibrated value used by predict() and replay.
            bundle["config"] = dict(cfg, train_alpha=cfg["alpha"], alpha=alpha)
        else:
            a = predict(bundle, raw, cache, device, 1)
            val = metrics(a["y"], a["top"])
        if best is None or quality(val) > quality(best["validation"]):
            best = dict(epoch=epoch, validation=val)
            save(folder / "joint.pt", dict(bundle, validation=val))
        row.update(
            epoch=epoch,
            validation=val,
            best_epoch=best["epoch"],
            seconds=monotonic() - t,
        )
        history.append(row)
        stages = {**(previous or {}), "joint": history}
        dump(folder / "epochs.json", stages)
        epoch_table(folder, stages)
        log(
            run,
            f"{city} epoch {epoch} loss {row['loss']:.5f} val@1 {100 * val['acc1']:.4f}",
        )
    return len(table)


def lock_selection(run, city):
    folder = run / city
    bundle = load(folder / "joint.pt")
    cfg = bundle["config"]
    if bundle["city"] != city or not 1 <= bundle["epoch"] <= cfg["epochs"]:
        raise ValueError("Invalid joint checkpoint")
    require_alpha(cfg["alpha"])
    field = field_digest(bundle["kernel"])
    ppt = field_digest(bundle["local"]["checkpoint"]["models"]["dynamic"]["state"])
    if field == cfg["initial_kernel"] or ppt == cfg["initial_ppt"]:
        raise ValueError("Both models must change during joint training")
    val = bundle["validation"]
    preferred = quality(val) > quality(cfg["initial_validation"])
    policy = (
        {
            "selected_model": "joint",
            "improved_on_validation": preferred,
            "shared_kernel_id": cfg["initial_kernel"],
        }
        if cfg.get("unified")
        else {"prefer_joint": preferred}
    )
    # The unified policy never falls back to the pretraining checkpoint.
    decision = dict(
        epoch=bundle["epoch"],
        validation=val,
        initial_validation=cfg["initial_validation"],
        **policy,
        ppt_id=ppt,
        field_id=field,
    )
    if "profile_name" in cfg:
        policy.update(profile_name=cfg["profile_name"], train_alpha=cfg["train_alpha"])
        decision.update(policy, alpha=cfg["alpha"])
    frozen = run / "frozen.json"
    if cfg.get("unified") and frozen.exists():
        if decision != read(frozen)[city] or decision != read(
            folder / "selection.json"
        ):
            raise ValueError(f"{city}: joint decision changed after validation")
    else:
        dump(folder / "selection.json", decision)
    return bundle, field, ppt, policy


def finish(run, city, train_s, n, raw, device):
    folder = run / city
    bundle, field, ppt, policy = lock_selection(run, city)
    cfg = bundle["config"]
    val = bundle["validation"]
    t = monotonic()
    a = predict(bundle, raw, run / "cache", device, 2)
    with atomic(folder / "predictions.npz") as path, path.open("wb") as f:
        np.savez_compressed(f, **a)
    with np.load(folder / "predictions.npz") as z:
        test = checked_metrics(city, z)
    ref = REFERENCE["cities"][city]
    key = ("kernel_unified_" if cfg.get("unified") else "kernel_joint_") + cfg[
        "protocol"
    ]
    report = dict(
        city=city,
        branch=key,
        epochs={"joint": bundle["epoch"]},
        field_id=field,
        ppt_id=ppt,
        train_count=ref["train_count"],
        used_train=n,
        dictionary=ref["dictionary"],
        val_key=ref["val_key"],
        test_key=ref["test_key"],
        validation=val,
        initial_validation=cfg["initial_validation"],
        **policy,
        sthgcn=ref["sthgcn"],
        alpha=cfg["alpha"],
        beta=1.0,
        test=test,
        train_s=train_s,
        eval_s=monotonic() - t,
    )
    dump(folder / "report.json", report)
    if cfg.get("unified"):
        from audit_joint import verify

        verify(folder, city)
    catalog.publish(
        run,
        city,
        verified={"results": {key: dict(**test, params=[cfg["alpha"], 1.0, 0.0])}},
    )
    log(
        run,
        f"{city} joint test {test['hits1']}/{test['n']}, {key}",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/joint_kernel.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--data", type=Path, default=ROOT / "replay_data")
    ap.add_argument("--cities", nargs="+")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    args.device = resolve_device(args.device)
    if args.threads < 1:
        ap.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    ck = load(args.checkpoint)
    hashes = verify_checkpoint(ck)
    cfg = read_yaml(args.config)
    cities = args.cities or list(cfg["stride"])
    validate_config(cfg, ck, cities)
    protocol = ck["recipe"]["protocol"]
    name = "kernel_joint_" + protocol
    per_city = {}
    for c in cities:
        epoch = ck["chosen"][c]
        val = ck["history"][c][epoch - 1]["validation"]
        local = ck["local"][c]["parameters"]
        per_city[c] = dict(
            initial_validation=val,
            initial_kernel=hashes[str(epoch)],
            initial_ppt=hashes[c],
            initial_epoch=epoch,
            alpha=val["alpha"],
            beta=1.0,
            stride=cfg["stride"][c],
            lambda_surd=local["lambda_surd"],
            surd_route=local["surd_route"],
        )
    cfg = dict(cfg, days=ck["recipe"]["days"], protocol=protocol)
    fetch_missing(args.data, cities)
    build()
    run = catalog.start(
        args.out,
        None,
        cities,
        dict(name=name, checkpoints="best"),
        name,
        field_cities=list(ck["chosen"]),
        kernel=dict(cfg, per_city=per_city),
    )
    snapshot(run)
    dump(run / "runtime.json", {"device": args.device, "threads": args.threads})
    for c in cities:
        t = monotonic()
        log(run, f"{c} preparing {protocol}")
        n = fit(
            run,
            c,
            dict(cfg, **per_city[c]),
            ck["local"][c],
            ck["states"][ck["chosen"][c]],
            args.data,
            args.device,
        )
        finish(run, c, monotonic() - t, n, args.data, args.device)


if __name__ == "__main__":
    main()
