import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from neraium_sports.nfl.ep import PriorSeasonEP, prepare
from neraium_sports.nfl.features import efficiency, history_at, snapshot
from neraium_sports.nfl.matchups import BASE_FEATURES, STATE_FEATURES, build_matchups
from neraium_sports.nfl.structure import structural_state


def test_football_denominators_and_missing():
    p = pd.DataFrame(
        {
            "play_type": ["pass", "run", "pass", "no_play", "run"],
            "epa_pit": [1.0, -0.5, -2.0, 100.0, 90.0],
            "yards_gained": [20, 10, -5, 200, 100],
            "down": [1, 2, 3, 1, 1],
            "qb_dropback": [1, 0, 1, 1, 0],
            "qb_kneel": [0, 0, 0, 0, 1],
            "sack": [0, 0, 1, 0, 0],
            "interception": [0, 0, 0, 1, 0],
            "fumble_lost": [0, 0, 1, 0, 0],
            "third_down_converted": [0, 0, 0, 1, 1],
        }
    )
    f = efficiency(p)
    assert f["plays"] == 3
    assert f["epa"] == -0.5
    assert f["success"] == pytest.approx(1 / 3)
    assert f["yards"] == pytest.approx(25 / 3)
    assert f["explosive"] == pytest.approx(2 / 3)
    assert f["turnover"] == pytest.approx(1 / 3)
    assert f["early_pass"] == 0.5
    assert f["sack"] == 0.5
    assert f["pass_epa"] == -0.5
    assert np.isnan(f["qb_hit"])
    assert all(np.isnan(v) for k, v in efficiency(p.iloc[:0]).items() if k != "plays")


def test_asof_lag_and_season_reset(history):
    cutoff = history.available_at.iloc[5]
    h = history_at(history, "AAA", 2023, cutoff)
    assert len(h) == 5  # Equality excluded, not just shift(1).
    s = snapshot(h, cutoff)
    assert s["off_epa_r3"] == pytest.approx(history.off_epa.iloc[2:5].mean())
    assert s["off_epa_r5"] == pytest.approx(history.off_epa.iloc[:5].mean())
    assert s["off_epa_std"] == s["off_epa_r5"]
    assert history_at(history, "AAA", 2024, cutoff).empty


def test_structural_determinism_and_baseline_imputation(history):
    h = history.iloc[:13].copy()
    h.loc[0, "off_epa"] = np.nan
    a = structural_state(h)
    b = structural_state(h.copy())
    assert a == b
    assert 0 <= a["persistence"] <= 1
    assert 0 <= a["relational_stability"] <= 1
    assert "->" in a["transition"]
    assert structural_state(history.iloc[:8])["state"] == "INSUFFICIENT_HISTORY"


def test_future_and_target_mutation_invariance(history, games):
    other = history.assign(team="BBB", opponent="AAA")
    team_data = pd.concat([history, other], ignore_index=True)
    original = build_matchups(games, team_data)
    cutoff = original.decision_at.iloc[0]
    changed = team_data.copy()
    numeric = changed.select_dtypes("number").columns.difference(["season"])
    changed.loc[changed.available_at >= cutoff, numeric] = 99999
    altered_games = games.assign(home_score=1000, away_score=0)
    altered = build_matchups(altered_games, changed)
    cols = (
        BASE_FEATURES + STATE_FEATURES + ["home_state", "away_state", "home_transition"]
    )
    assert_frame_equal(original[cols], altered[cols])
    truncated = build_matchups(games, team_data[team_data.available_at < cutoff])
    assert_frame_equal(original[cols], truncated[cols])


def test_no_outcomes_in_feature_allowlist():
    forbidden = {
        "home_score",
        "away_score",
        "available_at",
        "primary_won",
        "result",
        "net_units",
        "closing_line",
    }
    assert not forbidden.intersection(BASE_FEATURES + STATE_FEATURES)


def plays(season):
    return pd.DataFrame(
        {
            "season": [season] * 4,
            "game_id": [str(season)] * 4,
            "play_id": [1, 2, 3, 4],
            "qtr": [1] * 4,
            "posteam": ["AAA"] * 4,
            "defteam": ["BBB"] * 4,
            "down": [1, 2, 3, 4],
            "ydstogo": [10, 5, 2, 1],
            "yardline_100": [40, 30, 10, 1],
            "half_seconds_remaining": [900, 870, 830, 800],
            "touchdown": [0, 0, 0, 1],
            "td_team": [None, None, None, "AAA"],
            "safety": [0] * 4,
            "field_goal_result": [None] * 4,
        }
    )


def test_ep_frozen_before_season_and_terminal_reward():
    train = prepare(plays(2022))
    assert list(train.ep_target) == [7.0] * 4
    model = PriorSeasonEP().fit(train)
    with pytest.raises(ValueError, match="precede"):
        model.transform(train)
    test = prepare(plays(2023))
    output = model.transform(test)
    assert output.epa_pit.iloc[-1] == pytest.approx(7 - output.ep.iloc[-1])
    assert_frame_equal(output, model.transform(test))
    assert PriorSeasonEP().fit(train.iloc[:0]).transform(test).epa_pit.isna().all()
    # Changing target labels in the scored season cannot change fitted EP estimates.
    altered = test.assign(ep_target=-1000)
    assert np.allclose(output.ep, model.transform(altered).ep)
