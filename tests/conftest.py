import numpy as np
import pandas as pd
import pytest

from neraium_sports.nfl.features import FOOTBALL


@pytest.fixture
def history():
    rng = np.random.default_rng(19)
    n = 18
    df = pd.DataFrame({c: rng.normal(size=n) for c in FOOTBALL})
    df["team"] = "AAA"
    df["opponent"] = "BBB"
    df["season"] = 2023
    df["game_id"] = [f"g{i:02d}" for i in range(n)]
    df["kickoff"] = pd.date_range("2023-09-01", periods=n, freq="7D", tz="UTC")
    df["available_at"] = df.kickoff + pd.Timedelta(hours=48)
    return df


@pytest.fixture
def games():
    return pd.DataFrame(
        [
            {
                "game_id": "g",
                "season": 2023,
                "week": 15,
                "kickoff": pd.Timestamp("2023-12-15T18:00Z"),
                "available_at": pd.Timestamp("2023-12-17T18:00Z"),
                "home_team": "AAA",
                "away_team": "BBB",
                "neutral": 0,
                "home_score": 24.0,
                "away_score": 20.0,
            }
        ]
    )


@pytest.fixture
def market_quotes(games):
    from neraium_sports.nfl.markets import quotes

    rows = []
    for market, sides, lines in [
        ("spread", ["home", "away"], [-3.0, 3.0]),
        ("total", ["over", "under"], [43.5, 43.5]),
        ("moneyline", ["home", "away"], [0.0, 0.0]),
    ]:
        for side, line in zip(sides, lines):
            rows.append(
                {
                    "game_id": "g",
                    "market": market,
                    "side": side,
                    "line": line,
                    "price": -110
                    if market != "moneyline"
                    else (-150 if side == "home" else 130),
                    "observed_at": "2023-12-14T17:00Z",
                    "book": "test",
                    "source": "synthetic-fixture",
                    "is_closing": False,
                }
            )
    return quotes(pd.DataFrame(rows), games)
