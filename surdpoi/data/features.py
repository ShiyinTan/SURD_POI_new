"""Sparse, time-causal visit and transition counts packed into 64-bit integers."""

from collections import Counter, defaultdict

import numpy as np

FIELDS = (
    ("pop", 4),
    ("user_cat", 4),
    ("cat_transition", 4),
    ("proximity", 4),
    ("near", 1),
    ("same_cat", 1),
    ("singleton", 1),
    ("repeat", 4),
    ("same", 1),
    ("user_count", 4),
    ("age", 4),
    ("user_hour", 4),
    ("user_share", 4),
    ("user_direct", 4),
    ("direct", 4),
    ("direct_share", 4),
    ("back", 4),
)

SHIFT = {name: sum(n for _, n in FIELDS[:i]) for i, (name, _) in enumerate(FIELDS)}


def bucket(n):
    # Exact small counts and coarser tails for sparse histories.
    return n if n <= 7 else min(15, 5 + int(n).bit_length())


class Links:
    """Sparse personal and transition features at t_minus. Consume queries chronologically."""

    def __init__(self, a, outputs):
        self.a = a
        self.order = np.argsort(a["t"], kind="stable")
        self.index = 0
        self.previous = None
        self.column = np.full(int(max(a["p"].max(), np.max(outputs))) + 1, -1, np.int64)
        self.column[outputs] = np.arange(len(outputs))
        self.user = defaultdict(dict)
        self.u_count = Counter()
        self.hour = Counter()
        self.u_pair = Counter()
        self.direct = defaultdict(Counter)
        self.back = defaultdict(Counter)
        self.total = Counter()

    def add(self, keys, queries):
        a = self.a
        t, p, u = a["t"], a["p"], a["u"]
        for row, q in zip(keys, queries):
            cutoff = t[q]
            if self.previous is not None and cutoff < self.previous:
                raise ValueError("feature stream moved backwards")
            self.previous = cutoff
            while self.index < len(self.order) and t[self.order[self.index]] < cutoff:
                i = self.order[self.index]
                self.index += 1
                uid, poi = u[i], p[i]
                col = int(self.column[poi])
                self.u_count[uid] += 1
                if col >= 0:
                    old = self.user[uid].get(col, (0, None))
                    self.user[uid][col] = (old[0] + 1, t[i])
                    self.hour[uid, col, t[i] // 10800 % 8] += 1
                if a["edge"][i]:
                    src = p[i - 1]
                    self.total[src] += 1
                    if col >= 0:
                        self.direct[src][col] += 1
                        self.u_pair[uid, src, col] += 1
                    origin = int(self.column[src])
                    if origin >= 0:
                        self.back[poi][origin] += 1
            uid, src = u[q - 1], p[q - 1]
            if self.column[src] >= 0:
                row[self.column[src]] |= 1 << SHIFT["same"]
            hour = t[q - 1] // 10800 % 8
            for col, (n, last) in self.user[uid].items():
                age = min(15, int(1 + (cutoff - last) // 3600).bit_length())
                row[col] |= (
                    (bucket(n) << SHIFT["user_count"])
                    | (age << SHIFT["age"])
                    | (bucket(self.hour[uid, col, hour]) << SHIFT["user_hour"])
                    | (min(15, 1 + int(15 * n / self.u_count[uid])) << SHIFT["user_share"])
                    | (bucket(self.u_pair[uid, src, col]) << SHIFT["user_direct"])
                )
            for col, n in self.direct[src].items():
                row[col] |= (bucket(n) << SHIFT["direct"]) | (
                    min(15, 1 + int(15 * n / self.total[src])) << SHIFT["direct_share"]
                )
            for col, n in self.back[src].items():
                row[col] |= bucket(n) << SHIFT["back"]
