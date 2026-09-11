"""Chronological weekly walk-forward, out-of-sample evidence and flat-unit reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .markets import clv
from .model import chronological_train, fit_models, predict


def walk_forward(data, quotes):
    if data.empty:
        return pd.DataFrame()
    predictions = []
    # All games in a season/week share a model trained before the first decision.
    batches = list(data.groupby(["season", "week"], sort=False))
    batches.sort(key=lambda item: item[1].decision_at.min())
    for _, slate in batches:
        cutoff = slate.decision_at.min()
        for market, games in slate.groupby("market", sort=True):
            train = chronological_train(data, cutoff, market)
            models = fit_models(train)
            eligible = data[
                (data.available_at < cutoff)
                & data.market.eq(market)
                & data.primary_result.isin(["WIN", "LOSS", "PUSH"])
            ]
            push = (eligible.primary_result.eq("PUSH").sum() + 0.5) / (
                len(eligible) + 1
            )
            for row in games.sort_values(["decision_at", "game_id"]).to_dict("records"):
                candidate = predict(
                    models, row, pd.DataFrame(predictions), len(train), cutoff, push
                )
                if candidate is not None:
                    candidate.update(clv(quotes, candidate, row["kickoff"]))
                    predictions.append(candidate)
    return pd.DataFrame(predictions)


def metrics(df):
    if df.empty:
        return {"n": 0, "units": 0.0, "net_units": 0.0, "roi": None, "hit_rate": None}
    settled = df[df.result.isin(["WIN", "LOSS", "PUSH"])]
    decisive = settled[settled.result != "PUSH"]
    risked = float(settled.units.sum())
    result = {
        "n": len(settled),
        "wins": int(settled.result.eq("WIN").sum()),
        "losses": int(settled.result.eq("LOSS").sum()),
        "pushes": int(settled.result.eq("PUSH").sum()),
        "units": risked,
        "net_units": float(settled.net_units.sum()),
        "roi": float(settled.net_units.sum() / risked) if risked else None,
        "hit_rate": float(decisive.result.eq("WIN").mean()) if len(decisive) else None,
    }
    if len(decisive):
        y = decisive.primary_won.to_numpy(float)
        for name in ["market", "football", "full"]:
            p = decisive[f"{name}_probability"].clip(1e-9, 1 - 1e-9).to_numpy(float)
            result[f"{name}_brier"] = float(np.mean((p - y) ** 2))
            result[f"{name}_log_loss"] = float(
                -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            )
        result["calibration"] = []
        bins = pd.cut(
            decisive.model_probability, np.linspace(0, 1, 11), include_lowest=True
        )
        for label, group in decisive.groupby(bins, observed=True):
            result["calibration"].append(
                {
                    "bin": str(label),
                    "n": len(group),
                    "predicted": float(group.model_probability.mean()),
                    "observed": float(group.result.eq("WIN").mean()),
                }
            )
    for col in ["clv_points", "clv_implied"]:
        if col in settled:
            v = settled[col].dropna()
            result[col] = {"n": len(v), "mean": float(v.mean()) if len(v) else None}
    return result


def report(predictions, scheduled_n, quoted_n):
    output = {
        "status": "NO_VALIDATED_EDGE",
        "scheduled_games": scheduled_n,
        "quoted_game_markets": quoted_n,
        "oos_game_markets": len(predictions),
        "staking": "1 unit risked per selection; pushes returned; American odds paid",
        "research_candidates": metrics(predictions),
        "validated_bets": metrics(pd.DataFrame()),
        "interpretation": "Research candidates include PASS and are diagnostic only. Grades use earlier OOS evidence. Absence of timestamped quotes is absence of evidence, not a zero-return backtest.",
    }
    if predictions.empty:
        output["reason"] = (
            "No eligible OOS predictions; supply timestamped two-sided quotes and sufficient training history"
        )
        return output
    validated = predictions[predictions.grade != "PASS"]
    output["validated_bets"] = metrics(validated)
    if len(validated):
        output["status"] = "HISTORICAL_GATES_PASSED_REVIEW_FORWARD_RESULTS"
    for col in ["market", "season", "edge_bucket", "structural_bucket", "grade"]:
        output[f"by_{col}"] = {
            str(key): metrics(group)
            for key, group in predictions.groupby(col, sort=True)
        }
    return output
