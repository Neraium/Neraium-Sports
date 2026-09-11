import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from neraium_sports.nfl.backtest import metrics, report, walk_forward
from neraium_sports.nfl.evidence import assess, edge_bucket, lower_bound
from neraium_sports.nfl.matchups import BASE_FEATURES, STATE_FEATURES
from neraium_sports.nfl.model import chronological_train
from neraium_sports.nfl.pipeline import load_quotes


def synthetic_market_data():
    rng = np.random.default_rng(6)
    rows = []
    for week in range(1, 11):
        for i in range(10):
            kickoff = pd.Timestamp("2023-09-10T17:00Z") + pd.Timedelta(
                weeks=week - 1, hours=i % 3
            )
            won = float((i + week) % 2)
            row = {col: rng.normal() for col in BASE_FEATURES + STATE_FEATURES}
            row.update(
                game_id=f"2023_{week}_{i}",
                season=2023,
                week=week,
                kickoff=kickoff,
                decision_at=kickoff - pd.Timedelta(hours=24),
                available_at=kickoff + pd.Timedelta(hours=48),
                market="spread",
                side="home",
                line=-3.0,
                opposite_line=3.0,
                price=-110.0,
                opposite_price=-110.0,
                market_probability=0.5,
                market_logit=0.0,
                primary_won=won,
                primary_result="WIN" if won else "LOSS",
                home_score=24.0 if won else 17.0,
                away_score=20.0,
                home_state="BASELINE",
                away_state="ELEVATED",
                book="test",
                source="synthetic",
                observed_at=kickoff - pd.Timedelta(hours=25),
                history_min=12,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_chronological_splits_and_future_result_invariance(monkeypatch):
    monkeypatch.setattr("neraium_sports.nfl.model.MIN_TRAIN", 20)
    data = synthetic_market_data()
    cutoff = data[data.week == 7].decision_at.min()
    train = chronological_train(data, cutoff, "spread")
    assert train.available_at.max() < cutoff
    assert train.week.max() == 6
    empty_quotes = load_quotes(None, data)
    original = walk_forward(data, empty_quotes)
    assert (original.train_cutoff <= original.decision_at).all()
    changed = data.copy()
    future = changed.decision_at >= cutoff
    changed.loc[future, "primary_won"] = 1 - changed.loc[future, "primary_won"]
    changed.loc[future, ["home_score", "away_score"]] = [100.0, 0.0]
    changed.loc[future, BASE_FEATURES + STATE_FEATURES] = 10000.0
    altered = walk_forward(changed, empty_quotes)
    columns = [
        "game_id",
        "full_probability",
        "football_probability",
        "research_edge",
        "grade",
        "train_n",
    ]
    assert_frame_equal(
        original.loc[original.decision_at < cutoff, columns].reset_index(drop=True),
        altered.loc[altered.decision_at < cutoff, columns].reset_index(drop=True),
    )
    repeated = walk_forward(data, empty_quotes)
    assert_frame_equal(original, repeated)
    summary = report(original, 100, 100)
    assert summary["validated_bets"]["n"] == 0
    assert summary["status"] == "NO_VALIDATED_EDGE"
    assert summary["by_market"]["spread"]["full_brier"] >= 0
    assert summary["research_candidates"]["units"] == len(original)


def evidence(n=1000):
    # Artificial regular outcomes exercise a gate, not a claim about NFL profitability.
    i = np.arange(n)
    wins = i % 10 < 6
    return pd.DataFrame(
        {
            "season": 2020 + (i // 170),
            "week": (i // 10) % 17 + 1,
            "available_at": pd.Timestamp("2023-01-01T00:00Z"),
            "decision_at": pd.Timestamp("2022-12-01T00:00Z"),
            "market": "spread",
            "result": np.where(wins, "WIN", "LOSS"),
            "primary_won": wins.astype(float),
            "full_probability": 0.6,
            "football_probability": 0.51,
            "market_probability": 0.5,
            "model_probability": 0.6,
            "edge_bucket": "5_to_10pct",
            "net_units": np.where(wins, 100 / 110, -1.0),
        }
    )


def candidate():
    return {
        "decision_at": pd.Timestamp("2027-01-01T00:00Z"),
        "season": 2026,
        "market": "spread",
        "research_edge": 0.08,
    }


@pytest.mark.parametrize("n,grade", [(499, "PASS"), (500, "B"), (1000, "A")])
def test_explicit_grading_thresholds(n, grade):
    assert assess(evidence(n), candidate())["grade"] == grade


def test_c_grade_requires_bucket_evidence():
    data = evidence(1000)
    data.loc[150:, "edge_bucket"] = "2_to_5pct"
    assert (
        assess(data, candidate())["grade"] == "PASS"
    )  # fewer than 20 independent week clusters
    data.loc[200:, "edge_bucket"] = "2_to_5pct"
    data.loc[:199, "edge_bucket"] = "5_to_10pct"
    assert assess(data, candidate())["grade"] == "C"
    data.loc[:199, "season"] = 2020
    assert assess(data, candidate())["grade"] == "PASS"


def test_edge_gates_reject_no_incremental_skill_future_and_miscalibration():
    data = evidence()
    data["football_probability"] = data.full_probability
    assert assess(data, candidate())["grade"] == "PASS"
    data = evidence()
    data["available_at"] = candidate()["decision_at"]
    assert assess(data, candidate())["evidence_n"] == 0
    data = evidence()
    data["model_probability"] = 0.9
    assert assess(data, candidate())["grade"] == "PASS"
    assert assess(evidence(), candidate() | {"research_edge": 0.3})["grade"] == "PASS"
    assert edge_bucket(0.0199) == "BELOW_2pct"
    assert edge_bucket(0.02) == "2_to_5pct"
    assert edge_bucket(0.05) == "5_to_10pct"
    assert edge_bucket(0.1) == "10pct_plus"
    assert lower_bound(evidence(10), "net_units") == -np.inf


def test_pushes_do_not_count_as_losses():
    frame = evidence(10).iloc[:2].copy()
    frame["result"] = ["PUSH", "WIN"]
    frame["net_units"] = [0.0, 100 / 110]
    frame["units"] = 1.0
    m = metrics(frame)
    assert m["hit_rate"] == 1
    assert m["roi"] == pytest.approx(100 / 110 / 2)
    assert m["pushes"] == 1


def test_empty_backtest_reports_absence_not_edge():
    r = report(pd.DataFrame(), 100, 0)
    assert r["status"] == "NO_VALIDATED_EDGE"
    assert r["research_candidates"]["roi"] is None


def test_grading_does_not_repeatedly_search_current_season_results():
    data = evidence()
    data["season"] = candidate()["season"]
    result = assess(data, candidate())
    assert result["grade"] == "PASS"
    assert result["evidence_n"] == 0
