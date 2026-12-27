"""Construct the chronological ledger and fix the Train vocabulary before evaluation."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from surdpoi.config import PARTS

FIELDS = [
    "user_id",
    "trail_id",
    "venue_id",
    "timestamp",
    "venue_category_id",
    "latitude",
    "longitude",
]


def read_city(city, raw):
    return [pd.read_parquet(Path(raw) / f"tab_{city}_{s}.parquet", columns=FIELDS) for s in PARTS]


def encode(values, train):
    known = np.unique(values[train])
    other = np.setdiff1d(np.unique(values), known, assume_unique=True)
    ids = pd.Index(np.concatenate([known, other])).get_indexer(values)
    return ids, len(known)


def ledger(city, frames):
    # Time is recorded as local civil seconds. The offset is constant per city.
    df = pd.concat([f[FIELDS].assign(part=k) for k, f in enumerate(frames)], ignore_index=True)
    df.timestamp = pd.to_datetime(df.timestamp)
    df.trail_id = df.trail_id.astype(str)
    df.venue_category_id = df.venue_category_id.fillna("").astype(str)
    keys = ["user_id", "trail_id"]
    if df.groupby(keys, sort=False).part.nunique().max() > 1:
        raise ValueError("ambiguous trail shared by multiple partitions")
    df = (
        df.sort_values(keys + ["timestamp"], kind="stable")
        .drop_duplicates(FIELDS)
        .reset_index(drop=True)
    )
    part = df.part.to_numpy()
    p, n = encode(df.venue_id.to_numpy(), part == 0)
    u, nu = encode(df.user_id.to_numpy(), part == 0)
    cat, category = pd.factorize(df.venue_category_id, sort=True)
    t = df.timestamp.to_numpy(dtype="datetime64[s]").astype("int64")
    trail = df.groupby(keys, sort=False).ngroup().to_numpy()
    # The test/validation ledger follows massive_steps.build_split(last_only).
    # Every valid train prefix is available.
    i = np.arange(len(df))
    start = np.maximum.accumulate(np.where(np.r_[True, np.diff(trail) != 0], i, 0))
    slot = i - start
    end = np.r_[np.diff(trail) != 0, True]
    tie = (slot > 0) & (t == np.roll(t, 1))
    ambiguous = tie | np.r_[tie[1:], False]
    last_tie = np.maximum.accumulate(np.where(ambiguous, i, -1))
    valid = (slot > 0) & (last_tie < np.maximum(start, i - 50))
    selected = valid & end & (p < n) & (u < nu)
    # Exclude ambiguous transitions from the joint table, not from the observation tape.
    edge = (slot > 0) & ~ambiguous & ~np.roll(ambiguous, 1)
    lat, lon = [df[key].to_numpy(dtype=float) for key in ("latitude", "longitude")]
    ok = (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    a, b = np.radians(lat), np.radians(lon)
    xyz = np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))
    xyz[~ok] = np.nan
    q = i[selected]
    uid = df.user_id.to_numpy()
    tr = df.trail_id.to_numpy()
    event_keys = np.asarray([f"{city}|{PARTS[part[j]]}|{uid[j]}|{tr[j]}|{slot[j]}" for j in q])
    # Canonical evaluation order also matches the previous route experiment.
    order = np.lexsort((event_keys, t[q - 1], part[q]))
    q, event_keys = q[order], event_keys[order]
    output = dict(
        p=p,
        u=u,
        c=cat,
        t=t,
        trip=trail,
        slot=slot,
        edge=edge,
        part=part,
        xyz=xyz,
        q=q,
        n_train_poi=n,
        n_train_user=nu,
        raw_poi=df.venue_id.to_numpy(),
        raw_cat=np.asarray(category, dtype=str),
        valid=valid,
        ambiguous=ambiguous,
    )
    for k, name in enumerate(PARTS):
        data = "\n".join(event_keys[part[q] == k])
        output[name + "_hash"] = hashlib.sha256(data.encode()).hexdigest()
    return output


def prepare(city, out, raw=None, *, verbose=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a = ledger(city, read_city(city, raw))
    np.savez(out / "events.npz", **a)
    if verbose:
        print(city, len(a["p"]), np.bincount(a["part"][a["q"]], minlength=3), flush=True)
    return a


def read_events(path):
    with np.load(Path(path) / "events.npz") as f:
        return dict(f)


def visibility(a):
    # UserRank=1 and trajectory rank=1 are ignored before train membership is fitted.
    # On the 15 released splits the earliest row of a user is always a trail start.
    u, p, t, part = (a[k] for k in ("u", "p", "t", "part"))
    first_user = np.full(int(u.max()) + 1, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first_user, u, t)
    usable = (a["slot"] > 0) & (t > first_user[u])
    train = usable & (part == 0)
    users = np.zeros(len(first_user), bool)
    pois = np.zeros(int(p.max()) + 1, bool)
    users[u[train]] = True
    pois[p[train]] = True
    first_poi = np.full(len(pois), np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first_poi, p, t)
    terminal = np.r_[np.diff(a["trip"]) != 0, True]
    # Preserve strict timestamp exclusions. Never replace an excluded last target.
    possible = usable & terminal & a["valid"]
    known_user = users[u]
    known_poi = pois[p]
    keep = possible & known_user & known_poi
    audit = dict(
        train_users=int(users.sum()),
        train_pois=int(pois.sum()),
        raw_train_users=int(a["n_train_user"]),
        raw_train_pois=int(a["n_train_poi"]),
    )
    for k, name in [(1, "validation"), (2, "test")]:
        mask = possible & (part == k)
        audit[name] = dict(
            before=int(mask.sum()),
            unseen_user=int((mask & ~known_user).sum()),
            unseen_poi_after_user=int((mask & known_user & ~known_poi).sum()),
            kept=int((keep & (part == k)).sum()),
        )
    return keep, pois, first_poi, audit


def snapshot_ids(released, target):
    return np.searchsorted(released, target, side="left") - 1
