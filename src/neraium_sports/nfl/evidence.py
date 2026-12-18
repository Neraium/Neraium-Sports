"""Preregistered conservative gates. Only earlier OOS predictions can support grades."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t

MIN_TRAIN = 300
MIN_EVIDENCE = 500
MIN_BUCKET = 150
# Three markets and three positive-edge buckets. assess additionally spends
# this error budget across annual gates; no repeated in-season significance search.
ALPHA = 0.01 / 9


def edge_bucket(edge):
    if not np.isfinite(edge) or edge < 0.02:
        return "BELOW_2pct"
    if edge < 0.05:
        return "2_to_5pct"
    if edge < 0.10:
        return "5_to_10pct"
    return "10pct_plus"


def lower_bound(frame, column, alpha=ALPHA):
    """Cluster by NFL season/week to avoid treating a slate as independent bets."""
    values = frame[column].astype(float)
    clusters = frame.groupby(["season", "week"], sort=True)[column].agg(
        ["sum", "count"]
    )
    k, n = len(clusters), len(frame)
    if k < 20 or n < 2:
        return float("-inf")
    avg = values.mean()
    residuals = clusters["sum"] - clusters["count"] * avg
    se = np.sqrt(k / (k - 1) * (residuals**2).sum()) / n
    return float(avg - t.ppf(1 - alpha, k - 1) * se)


def assess(history: pd.DataFrame, candidate: dict) -> dict:
    result = {
        "grade": "PASS",
        "validated_edge": None,
        "evidence_n": 0,
        "bucket_n": 0,
        "evidence_strength": "INSUFFICIENT",
        "reason": "Insufficient prior out-of-sample evidence",
    }
    if history.empty:
        return result
    prior = history[
        (history.available_at < candidate["decision_at"])
        & (history.decision_at < candidate["decision_at"])
        & (history.market == candidate["market"])
        & (history.season < candidate["season"])
        & history.result.isin(["WIN", "LOSS", "PUSH"])
    ].copy()
    result["evidence_n"] = len(prior)
    # Gate evidence is frozen to completed earlier seasons. A telescoping annual
    # allocation limits repeated-year selection: sum 1/(k*(k+1)) <= 1.
    stage = max(1, int(candidate["season"]) - 1999)
    alpha = ALPHA / (stage * (stage + 1))
    if len(prior) < MIN_EVIDENCE or prior.season.nunique() < 2:
        return result
    nonpush = prior[prior.result != "PUSH"].copy()
    if nonpush.empty:
        return result
    eps = 1e-9
    y = nonpush.primary_won.astype(float).to_numpy()

    def loss(col):
        p = nonpush[col].clip(eps, 1 - eps).to_numpy()
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    nonpush["incremental_gain"] = loss("football_probability") - loss(
        "full_probability"
    )
    nonpush["market_gain"] = loss("market_probability") - loss("full_probability")
    if (
        lower_bound(nonpush, "incremental_gain", alpha) <= 0
        or lower_bound(nonpush, "market_gain", alpha) <= 0
    ):
        result["reason"] = (
            "No reliable incremental structural improvement over football and market baselines"
        )
        return result
    bucket = prior[prior.edge_bucket.eq(edge_bucket(candidate["research_edge"]))]
    result["bucket_n"] = len(bucket)
    if len(bucket) < MIN_BUCKET or bucket.season.nunique() < 2:
        result["reason"] = "Insufficient evidence in this edge bucket"
        return result
    bound = lower_bound(bucket, "net_units", alpha)
    finite_bound = bound if np.isfinite(bound) else None
    result["roi_lower_bound"] = finite_bound
    settled = bucket[bucket.result != "PUSH"]
    calibration = abs(
        settled.model_probability.mean() - settled.result.eq("WIN").mean()
    )
    if (
        bound <= 0
        or calibration > 0.05
        or not 0.02 <= candidate["research_edge"] <= 0.20
    ):
        result["reason"] = "Return, calibration, or extrapolation gate failed"
        return result
    # Grades reflect strength of prior evidence, not a hand-built signal score.
    grade = (
        "A"
        if len(bucket) >= 1000 and bound >= 0.02
        else "B"
        if len(bucket) >= 500 and bound >= 0.01
        else "C"
    )
    result.update(
        grade=grade,
        validated_edge=candidate["research_edge"],
        evidence_strength="SUPPORTED_OOS",
        reason="Prior-season OOS incremental-skill and positive-return gates passed",
    )
    return result
