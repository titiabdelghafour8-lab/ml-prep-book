"""Synthetic daily files of a gateway that counts the calls to ten language models. Nothing in it is real data.

One row is one day, one region and one model. Each morning one file arrives, delivery-001.csv for 1 March 2025 and so on. The
files of `deliveries` contain the faults of Section 10.1. `clean_days` returns the same world without any fault.
"""
from __future__ import annotations

import datetime

import numpy as np

REGIONS = ("AS", "EU", "NA", "SA")  # Asia, Europe, North America, South America
MODELS = ("atlas", "birch", "comet", "delta", "ember", "flint", "grove", "harbor", "iris", "juno")
HEADER = "day,region,model,calls,tokens"
Row = tuple[str, str, str, int, int]


def day_text(k: int) -> str:
    """Day 0 is 2025-03-01."""
    return (datetime.date(2025, 3, 1) + datetime.timedelta(days=k)).isoformat()


def clean_days(seed: int = 0, days: int = 31) -> list[list[Row]]:
    """The true rows of each day. About 2% of the combinations have no row: nobody called that model there."""
    rng = np.random.default_rng(seed)
    size = rng.normal(8.0, 0.8, size=(len(REGIONS), len(MODELS)))  # logarithm of the calls per day
    length = rng.uniform(200, 1800, size=len(MODELS))  # tokens per call
    out = []
    for k in range(days):
        week = 0.75 if (k + 5) % 7 >= 5 else 1.0  # 1 March 2025 was a Saturday
        rows: list[Row] = []
        for r, region in enumerate(REGIONS):
            for m, model in enumerate(MODELS):
                calls = int(week * np.exp(size[r, m] + rng.normal(0, 0.1)))
                tokens = int(calls * length[m] * np.exp(rng.normal(0, 0.08)))
                if rng.random() >= 0.02:
                    rows.append((day_text(k), region, model, calls, tokens))
        out.append(rows)
    return out


def to_csv(rows: list[Row], header: str = HEADER) -> bytes:
    return "\n".join([header, *(",".join(map(str, row)) for row in rows), ""]).encode()


def deliveries(seed: int = 0) -> dict[str, bytes]:
    """File name -> content, in the order of arrival. The last file was sent again on request (Section 10.9)."""
    days = clean_days(seed)
    files: list[bytes] = []
    for k, rows in enumerate(days):
        sent = list(rows)
        if k == 8:  # half of the calls from Asia were not counted yet
            sent = [(d, r, m, c // 2, t // 2) if r == "AS" else (d, r, m, c, t) for d, r, m, c, t in rows]
        if k == 14:  # six days later the right numbers for that day arrive
            sent += [row for row in days[8] if row[1] == "AS"]
        if k >= 17:  # one model counts in thousands of tokens from now on
            sent = [(d, r, m, c, round(t / 1000) if m == "atlas" else t) for d, r, m, c, t in sent]
        data = to_csv(sent, HEADER.replace("tokens", "total_tokens") if k >= 26 else HEADER)
        if k == 22:  # the transfer stopped
            whole, data = data, data[:len(data) * 6 // 10]
        files.append(data)
        if k == 11:
            files.append(data)  # sent twice
    files.append(whole)
    return {f"delivery-{i + 1:03}.csv": data for i, data in enumerate(files)}


def true_tokens(seed: int = 0) -> dict[str, int]:
    """Tokens in March for each region, as they really were."""
    total = dict.fromkeys(REGIONS, 0)
    for rows in clean_days(seed):
        for _, region, _, _, tokens in rows:
            total[region] += tokens
    return total
