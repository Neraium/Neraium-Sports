import pandas as pd
import pytest

from neraium_sports.nfl.markets import (
    clv,
    decimal_odds,
    quotes,
    select_pair,
    settlement,
)


def test_odds_vig_and_timestamp(market_quotes):
    q = market_quotes
    decision = pd.Timestamp("2023-12-14T18:00Z")
    pair = select_pair(q, "g", "spread", decision, "test")
    assert pair["market_probability"] == 0.5
    assert pair["overround"] == pytest.approx(1 / 21)
    assert decimal_odds(-110) == pytest.approx(1 + 100 / 110)
    assert decimal_odds(150) == 2.5
    assert (
        select_pair(q, "g", "spread", decision - pd.Timedelta(hours=2), "test") is None
    )
    assert (
        select_pair(q, "g", "spread", decision + pd.Timedelta(days=2), "test") is None
    )
    assert select_pair(q, "g", "spread", decision, "another_book") is None


def test_future_close_cannot_change_decision(games, market_quotes):
    future = market_quotes.copy()
    future["observed_at"] = pd.Timestamp("2023-12-15T17:59Z")
    future["is_closing"] = True
    future.loc[(future.market == "spread") & (future.side == "home"), "line"] = -4
    future.loc[(future.market == "spread") & (future.side == "away"), "line"] = 4
    q = quotes(pd.concat([market_quotes, future]), games)
    decision = pd.Timestamp("2023-12-14T18:00Z")
    chosen = select_pair(q, "g", "spread", decision, "test")
    assert chosen["line"] == -3
    close = clv(
        q,
        chosen | {"game_id": "g", "market": "spread", "decision_at": decision},
        games.kickoff.iloc[0],
    )
    assert close["clv_points"] == 1


@pytest.mark.parametrize(
    "change", ["untimed", "postkickoff", "duplicate", "badprice", "unknown"]
)
def test_invalid_quotes_fail(games, market_quotes, change):
    q = market_quotes.copy()
    if change == "untimed":
        q.loc[0, "observed_at"] = pd.NaT
    if change == "postkickoff":
        q.loc[0, "observed_at"] = games.kickoff.iloc[0]
    if change == "duplicate":
        q = pd.concat([q, q.iloc[:1]])
    if change == "badprice":
        q.loc[0, "price"] = -50
    if change == "unknown":
        q.loc[0, "game_id"] = "unknown"
    with pytest.raises(ValueError):
        quotes(q, games)


def test_no_mismatched_or_one_sided_pairs(market_quotes):
    q = market_quotes.copy()
    q.loc[q.side == "away", "line"] = 10
    assert (
        select_pair(q, "g", "spread", pd.Timestamp("2023-12-14T18:00Z"), "test") is None
    )
    q = market_quotes[market_quotes.side == "home"]
    assert (
        select_pair(q, "g", "spread", pd.Timestamp("2023-12-14T18:00Z"), "test") is None
    )


@pytest.mark.parametrize(
    "market,side,line,price,h,a,result,net",
    [
        ("spread", "home", -3, -110, 24, 20, "WIN", 100 / 110),
        ("spread", "home", -4, -110, 24, 20, "PUSH", 0),
        ("spread", "away", 3, -105, 24, 20, "LOSS", -1),
        ("total", "over", 44, -110, 24, 20, "PUSH", 0),
        ("total", "under", 45, -110, 24, 20, "WIN", 100 / 110),
        ("moneyline", "away", 0, 150, 17, 20, "WIN", 1.5),
        ("moneyline", "home", 0, -150, 20, 20, "PUSH", 0),
    ],
)
def test_settlement(market, side, line, price, h, a, result, net):
    got = settlement(market, side, line, price, h, a)
    assert got["result"] == result
    assert got["net_units"] == pytest.approx(net)


def test_total_and_moneyline_clv_signs(games, market_quotes):
    future = market_quotes.copy()
    future["observed_at"] = pd.Timestamp("2023-12-15T17:59Z")
    future["is_closing"] = True
    future.loc[future.market.eq("total"), "line"] = 45.5
    future.loc[future.market.eq("moneyline") & future.side.eq("home"), "price"] = -180
    future.loc[future.market.eq("moneyline") & future.side.eq("away"), "price"] = 160
    q = quotes(pd.concat([market_quotes, future]), games)
    decision = pd.Timestamp("2023-12-14T18:00Z")
    for market, side, expected in [("total", "over", 2.0), ("total", "under", -2.0)]:
        rec = (
            market_quotes[market_quotes.market.eq(market) & market_quotes.side.eq(side)]
            .iloc[0]
            .to_dict()
        )
        got = clv(q, rec | {"decision_at": decision}, games.kickoff.iloc[0])
        assert got["clv_points"] == expected
    rec = (
        market_quotes[
            market_quotes.market.eq("moneyline") & market_quotes.side.eq("home")
        ]
        .iloc[0]
        .to_dict()
    )
    got = clv(q, rec | {"decision_at": decision}, games.kickoff.iloc[0])
    assert got["clv_implied"] == pytest.approx(180 / 280 - 150 / 250)


def test_nflverse_spread_sign_is_converted(games):
    from neraium_sports.nfl.markets import references

    g = games.assign(
        spread_line=3.0,
        total_line=44.0,
        home_spread_odds=-110,
        away_spread_odds=-110,
        over_odds=-110,
        under_odds=-110,
        home_moneyline=-150,
        away_moneyline=130,
    )
    reference = references(g)
    assert (
        reference[reference.market.eq("spread") & reference.side.eq("home")].line.iloc[
            0
        ]
        == -3
    )
    assert reference.observed_at.isna().all()
