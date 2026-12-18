import sqlite3

import pytest

from neraium_sports.nfl import ledger


def recommendation():
    return {
        "game_id": "g",
        "kickoff": "2023-12-15T18:00Z",
        "decision_at": "2023-12-14T18:00Z",
        "market": "spread",
        "side": "home",
        "line": -3.0,
        "price": -110.0,
        "book": "test",
        "source": "synthetic",
        "model_probability": 0.55,
        "research_edge": 0.05,
        "validated_edge": None,
        "grade": "PASS",
        "model_spec": "fixture",
        "run_id": "fixture",
        "units": 1.0,
        "observed_at": "2023-12-14T17:00Z",
    }


def test_append_only_recommendation_and_settlement(tmp_path):
    path = tmp_path / "ledger.sqlite"
    rec = recommendation()
    with pytest.raises(ValueError, match="paper"):
        ledger.record(path, rec)
    bet_id = ledger.record(path, rec, paper=True)
    assert ledger.record(path, rec, paper=True) == bet_id
    with pytest.raises(ValueError, match="overwrite"):
        ledger.record(path, rec | {"line": -2.0}, paper=True)
    result = ledger.settle(path, bet_id, 24, 20, "2023-12-16T00:00Z", "fixture")
    assert result["result"] == "WIN"
    assert ledger.settle(path, bet_id, 24, 20, "2023-12-16T00:00Z", "fixture") == result
    with pytest.raises(ValueError, match="overwrite"):
        ledger.settle(path, bet_id, 17, 20, "2023-12-16T00:00Z", "fixture")
    exported = ledger.export(path)
    assert len(exported) == 1
    assert exported[0]["line"] == -3
    assert exported[0]["grade"] == "PASS"
    assert exported[0]["net_units"] == pytest.approx(100 / 110)
    with sqlite3.connect(path) as db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE events SET payload='{}'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM events")


def test_ledger_time_and_probability_validation(tmp_path):
    rec = recommendation()
    with pytest.raises(ValueError):
        ledger.record(tmp_path / "x", rec | {"decision_at": rec["kickoff"]}, True)
    with pytest.raises(ValueError):
        ledger.record(tmp_path / "x", rec | {"model_probability": 1.1}, True)
    with pytest.raises(ValueError):
        ledger.record(tmp_path / "x", rec | {"units": 5.0}, True)
    bet_id = ledger.record(tmp_path / "x", rec, True)
    with pytest.raises(ValueError):
        ledger.settle(tmp_path / "x", bet_id, 20, 10, rec["kickoff"], "fixture")
    ledger.settle(
        tmp_path / "x", bet_id, 0, 0, "2023-12-16T00:00Z", "canceled fixture", void=True
    )
    assert ledger.export(tmp_path / "x")[0]["result"] == "VOID"
