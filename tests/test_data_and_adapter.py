import pandas as pd
import pytest

from neraium_sports.nfl.data import schedule, utc
from neraium_sports.nfl.odds_api import normalize
from neraium_sports.nfl.pipeline import fresh, manifest, verify


def test_schedule_postseason_timezone_and_aliases():
    raw = pd.DataFrame(
        {
            "game_id": ["reg", "sb"],
            "season": [2026, 2026],
            "game_type": ["REG", "SB"],
            "gameday": ["2026-09-13", "2027-02-14"],
            "gametime": ["13:00", "18:30"],
            "home_team": ["OAK", "LA"],
            "away_team": ["SD", "WAS"],
            "location": ["Home", "Neutral"],
        }
    )
    result = schedule(raw, [2026])
    assert len(result) == 2
    assert result.kickoff.iloc[0] == pd.Timestamp("2026-09-13T17:00Z")
    assert result.kickoff.iloc[1] == pd.Timestamp("2027-02-14T23:30Z")
    assert result.home_team.iloc[0] == "LV"
    assert result.away_team.iloc[0] == "LAC"
    assert list(result.neutral) == [0, 1]
    raw.loc[0, "gametime"] = None
    with pytest.raises(ValueError, match="kickoff"):
        schedule(raw, [2026])


def test_naive_time_rejected():
    with pytest.raises(ValueError, match="timezone"):
        utc(pd.Series(["2026-09-11 12:00"]))


def test_manifest_integrity_and_no_overwrite(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("original")
    out = fresh(tmp_path / "output")
    (out / "data.csv").write_text("a,b\n1,2\n")
    first = manifest(out, [source], {"seed": 0})
    assert first == manifest(out, [source], {"seed": 0})
    assert verify(out)["run_id"] == first["run_id"]
    with pytest.raises(ValueError, match="overwrite"):
        fresh(out)
    (out / "data.csv").write_text("tampered")
    with pytest.raises(ValueError, match="integrity"):
        verify(out)


def envelope():
    event = {
        "id": "provider-id",
        "commence_time": "2026-09-13T17:00Z",
        "home_team": "Houston Texans",
        "away_team": "Buffalo Bills",
        "bookmakers": [
            {
                "key": "test",
                "last_update": "2026-09-11T11:59Z",
                "markets": [
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": "Houston Texans", "price": -110, "point": -3},
                            {"name": "Buffalo Bills", "price": -110, "point": 3},
                        ],
                    }
                ],
            }
        ],
    }
    return {
        "payload": {"timestamp": "2026-09-11T12:00Z", "data": [event]},
        "requested_at": "2026-09-11T12:01Z",
        "retrieved_at": "2026-09-12T12:00Z",
    }


def adapter_games():
    return pd.DataFrame(
        {
            "game_id": ["2026_01_BUF_HOU"],
            "kickoff": [pd.Timestamp("2026-09-13T17:00Z")],
            "home_team": ["HOU"],
            "away_team": ["BUF"],
        }
    )


def test_historical_adapter_uses_snapshot_time_and_validated_match():
    q, rejected = normalize(envelope(), adapter_games())
    assert len(q) == 2 and rejected == []
    assert q.observed_at.iloc[0] == pd.Timestamp("2026-09-11T12:00Z")
    assert q.quote_updated_at.iloc[0] == pd.Timestamp("2026-09-11T11:59Z")
    assert not q.is_closing.any()
    bad = envelope()
    bad["payload"]["timestamp"] = "2026-09-11T12:02Z"
    with pytest.raises(ValueError, match="after"):
        normalize(bad, adapter_games())


def test_live_adapter_never_backdates_to_book_last_update():
    e = envelope()
    e["payload"] = e["payload"]["data"]
    q, _ = normalize(e, adapter_games())
    assert q.observed_at.iloc[0] == pd.Timestamp(e["retrieved_at"])


def test_adapter_rejects_future_book_update():
    e = envelope()
    e["payload"]["data"][0]["bookmakers"][0]["last_update"] = "2026-09-11T13:00Z"
    with pytest.raises(ValueError, match="update"):
        normalize(e, adapter_games())
