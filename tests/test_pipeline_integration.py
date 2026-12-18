"""Offline integration: real parquet, source build, all markets, board and ledger."""

import json

import pandas as pd
from pandas.testing import assert_frame_equal

from neraium_sports.nfl import ledger, pipeline
from neraium_sports.nfl.data import read_frame


def test_complete_pipeline_and_reproducibility(tmp_path, monkeypatch):
    schedule_rows, pbp = [], {}
    for year in [2022, 2023, 2024]:
        plays = []
        for week in range(1, 13):
            day = pd.Timestamp(f"{year}-09-01") + pd.Timedelta(weeks=week - 1)
            game_id = f"{year}_{week:02d}_BUF_HOU"
            schedule_rows.append(
                {
                    "game_id": game_id,
                    "season": year,
                    "game_type": "REG",
                    "week": week,
                    "gameday": day.strftime("%Y-%m-%d"),
                    "gametime": "13:00",
                    "location": "Home",
                    "home_team": "HOU",
                    "away_team": "BUF",
                    "home_score": 24 if week % 2 else 17,
                    "away_score": 20,
                    "spread_line": 3.0,
                    "total_line": 43.5,
                    "home_spread_odds": -110,
                    "away_spread_odds": -110,
                    "over_odds": -110,
                    "under_odds": -110,
                    "home_moneyline": -150,
                    "away_moneyline": 130,
                }
            )
            for i in range(8):
                team, opponent = ("HOU", "BUF") if i < 4 else ("BUF", "HOU")
                plays.append(
                    {
                        "game_id": game_id,
                        "season": year,
                        "week": week,
                        "play_id": i + 1,
                        "posteam": team,
                        "defteam": opponent,
                        "play_type": "pass" if i % 2 else "run",
                        "down": i % 4 + 1,
                        "qtr": 1,
                        "ydstogo": 10,
                        "yardline_100": 40 - (i % 4) * 10,
                        "half_seconds_remaining": 1200 - i * 20,
                        "touchdown": int(i % 4 == 3),
                        "td_team": team if i % 4 == 3 else None,
                        "field_goal_result": None,
                        "safety": 0,
                        "yards_gained": week + i,
                        "interception": 0,
                        "fumble_lost": 0,
                        "qb_dropback": i % 2,
                        "third_down_converted": int(i % 4 == 2),
                        "sack": 0,
                        "qb_hit": 0,
                        "qb_kneel": 0,
                        "qb_spike": 0,
                    }
                )
        pbp[year] = pd.DataFrame(plays)
    raw_schedule = pd.DataFrame(schedule_rows)

    def fake_download(url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "games.csv":
            raw_schedule.to_csv(path, index=False)
        else:
            pbp[int(path.stem.split("_")[1])].to_parquet(path, index=False)
        return {"source": "SYNTHETIC_TEST_ONLY"}

    monkeypatch.setattr(pipeline, "download", fake_download)
    monkeypatch.setattr("neraium_sports.nfl.model.MIN_TRAIN", 10)
    raw, built, analyzed, backtested, board_out = [
        tmp_path / name for name in ["raw", "build", "analysis", "backtest", "board"]
    ]
    pipeline.build([2022, 2023, 2024], raw, built)
    pipeline.analyze(built, analyzed, 24)
    games = read_frame(built / "games.parquet")
    quotes = []
    for g in games.itertuples():
        for market, sides, lines in [
            ("spread", ["home", "away"], [-3.0, 3.0]),
            ("total", ["over", "under"], [43.5, 43.5]),
            ("moneyline", ["home", "away"], [0.0, 0.0]),
        ]:
            for side, line in zip(sides, lines):
                quotes.append(
                    {
                        "game_id": g.game_id,
                        "market": market,
                        "side": side,
                        "line": line,
                        "price": -110,
                        "book": "test",
                        "source": "SYNTHETIC_TEST_ONLY",
                        "is_closing": False,
                        "observed_at": g.kickoff - pd.Timedelta(hours=25),
                    }
                )
    quote_path = tmp_path / "quotes.parquet"
    pd.DataFrame(quotes).to_parquet(quote_path, index=False)
    summary = pipeline.run_backtest(analyzed, quote_path, "test", backtested)
    assert set(summary["by_market"]) == {"spread", "total", "moneyline"}
    assert summary["validated_bets"]["n"] == 0
    as_of = games.kickoff.iloc[-1] - pd.Timedelta(hours=24)
    display = pipeline.board(
        built, analyzed, quote_path, "test", board_out, as_of, days=2
    )
    assert len(display) == 3
    assert all(row["grade"] == "PASS" for row in display)
    recommendations = json.loads((board_out / "recommendations.json").read_text())
    assert len(recommendations) == 3
    assert "home_score" not in recommendations[0]
    bet_id = ledger.record(tmp_path / "ledger.sqlite", recommendations[0], paper=True)
    ledger.settle(
        tmp_path / "ledger.sqlite",
        bet_id,
        24,
        20,
        "2025-01-01T00:00Z",
        "SYNTHETIC_TEST_ONLY",
    )
    assert ledger.export(tmp_path / "ledger.sqlite")[0]["grade"] == "PASS"
    rebuilt = tmp_path / "rebuild"
    pipeline.build([2024, 2023, 2022, 2022], raw, rebuilt)
    assert_frame_equal(
        read_frame(built / "team_games.parquet"),
        read_frame(rebuilt / "team_games.parquet"),
    )
    from neraium_sports.nfl.data import digest

    assert digest(built / "team_games.parquet") == digest(
        rebuilt / "team_games.parquet"
    )
    # No quotes still produces the slate with explicitly untimed references and PASS.
    unquoted = pipeline.board(
        built, analyzed, None, "test", tmp_path / "unquoted", as_of, days=2
    )
    assert len(unquoted) == 3
    assert all(row["line_status"] == "REFERENCE_ONLY_UNTIMED" for row in unquoted)
