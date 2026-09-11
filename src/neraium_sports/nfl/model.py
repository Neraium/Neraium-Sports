"""Fixed regularized baselines, fitted only on outcomes available before a slate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evidence import MIN_TRAIN, assess, edge_bucket
from .markets import SIDES, decimal_odds, select_pair, settlement
from .matchups import BASE_FEATURES, STATE_FEATURES

MODEL_SPEC = "logistic-C0.1-v1; weekly-refit; median+missing-indicators; no-tuning"
MARKET_FEATURES = ["market_logit", "line"]


def market_dataset(matchups, quote_data, book, max_age_hours=24):
    rows = []
    for row in matchups.to_dict("records"):
        for market in SIDES:
            quote = select_pair(
                quote_data,
                row["game_id"],
                market,
                row["decision_at"],
                book,
                max_age_hours,
            )
            if quote is None:
                continue
            entry = row | quote | {"market": market}
            p = quote["market_probability"]
            entry["market_logit"] = float(np.log(p / (1 - p)))
            entry["primary_won"] = np.nan
            entry["primary_result"] = "UNSETTLED"
            if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
                outcome = settlement(
                    market,
                    SIDES[market][0],
                    quote["line"],
                    quote["price"],
                    row["home_score"],
                    row["away_score"],
                )
                entry["primary_result"] = outcome["result"]
                if outcome["result"] != "PUSH":
                    entry["primary_won"] = float(outcome["result"] == "WIN")
            rows.append(entry)
    return pd.DataFrame(rows)


def chronological_train(data, cutoff, market):
    train = data[
        (data.available_at < cutoff)
        & (data.decision_at < cutoff)
        & (data.kickoff < cutoff)
        & data.market.eq(market)
        & data.primary_won.notna()
    ].copy()
    assert train.empty or train.available_at.max() < cutoff
    return train.sort_values(["decision_at", "game_id"])


def fit_models(train):
    if len(train) < MIN_TRAIN or train.primary_won.nunique() != 2:
        return None
    models = {}
    for name, cols in [
        ("football", MARKET_FEATURES + BASE_FEATURES),
        ("full", MARKET_FEATURES + BASE_FEATURES + STATE_FEATURES),
    ]:
        pipeline = make_pipeline(
            SimpleImputer(
                strategy="median", add_indicator=True, keep_empty_features=True
            ),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000, solver="lbfgs", random_state=0),
        )
        pipeline.fit(
            train[cols].replace([np.inf, -np.inf], np.nan),
            train.primary_won.astype(int),
        )
        models[name] = (pipeline, cols)
    # Jeffreys estimate of push probability, using ALL eligible outcomes, supplied by caller.
    return models


def predict(models, row, evidence, train_n, train_cutoff, push_probability=0.03):
    if models is None:
        return None
    probabilities = {
        name: float(
            model.predict_proba(
                pd.DataFrame([row])[cols].replace([np.inf, -np.inf], np.nan)
            )[0, 1]
        )
        for name, (model, cols) in models.items()
    }
    p = probabilities["full"]
    first, second = SIDES[row["market"]]
    values = [
        (1 - push_probability) * (p * decimal_odds(row["price"]) - 1),
        (1 - push_probability) * ((1 - p) * decimal_odds(row["opposite_price"]) - 1),
    ]
    opposite = values[1] > values[0]
    candidate = row.copy()
    candidate.update(
        side=second if opposite else first,
        line=row["opposite_line"] if opposite else row["line"],
        price=row["opposite_price"] if opposite else row["price"],
        full_probability=p,
        football_probability=probabilities["football"],
        model_probability=1 - p if opposite else p,
        research_edge=max(values),
        push_probability=push_probability,
        train_n=train_n,
        train_cutoff=train_cutoff,
        model_spec=MODEL_SPEC,
        units=1.0,
        edge_bucket=edge_bucket(max(values)),
        structural_bucket=f"{row['home_state']}/{row['away_state']}",
    )
    candidate.update(assess(evidence, candidate))
    if candidate["history_min"] < 9:
        candidate.update(
            grade="PASS",
            validated_edge=None,
            reason="At least one team lacks structural history",
        )
    if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
        candidate.update(
            settlement(
                candidate["market"],
                candidate["side"],
                candidate["line"],
                candidate["price"],
                row["home_score"],
                row["away_score"],
            )
        )
    else:
        candidate.update(result="UNSETTLED", net_units=np.nan)
    return candidate
