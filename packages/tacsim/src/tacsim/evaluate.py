"""Evaluation helpers: Wilson intervals and per-category outcome tables."""
from __future__ import annotations

import math

import pandas as pd

OUTCOMES = ["success", "crushed", "dropped", "timeout", "not_grasped", "sim_error"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def outcome_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """df has one row per episode with an `outcome` column. Returns rates + a Wilson CI on success."""
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        n = len(g)
        r = dict(zip(by, key), n=n)
        for o in OUTCOMES:
            r[o] = (g.outcome == o).mean()
        k = int((g.outcome == "success").sum())
        r["success_lo"], r["success_hi"] = wilson(k, n)
        rows.append(r)
    return pd.DataFrame(rows)
