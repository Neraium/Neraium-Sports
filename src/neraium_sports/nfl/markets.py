"""Timestamped executable quotes, untimed reference lines, settlement and CLV."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import utc

QUOTE_COLUMNS = [
    "game_id",
    "market",
    "side",
    "line",
    "price",
    "observed_at",
    "book",
    "source",
    "is_closing",
]
SIDES = {
    "spread": ("home", "away"),
    "total": ("over", "under"),
    "moneyline": ("home", "away"),
}


def decimal_odds(price):
    price = float(price)
    if not np.isfinite(price) or abs(price) < 100:
        raise ValueError("American odds must be finite and <= -100 or >= +100")
    return 1 + (price / 100 if price > 0 else 100 / abs(price))


def quotes(raw: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    missing = set(QUOTE_COLUMNS) - set(raw)
    if missing:
        raise ValueError(f"Missing quote columns: {sorted(missing)}")
    q = raw[
        QUOTE_COLUMNS + (["quote_updated_at"] if "quote_updated_at" in raw else [])
    ].copy()
    q["observed_at"] = utc(q.observed_at)
    if "quote_updated_at" in q:
        q["quote_updated_at"] = utc(q.quote_updated_at)
        if (
            q.quote_updated_at.isna().any()
            or (q.quote_updated_at > q.observed_at).any()
        ):
            raise ValueError("Quote update must be known and no later than observation")
    if q.observed_at.isna().any():
        raise ValueError("Untimed lines cannot enter execution or validation")
    for col in ["game_id", "market", "side", "book", "source"]:
        if q[col].isna().any() or q[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {col}")
    closing = (
        q.is_closing.astype(str)
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if closing.isna().any():
        raise ValueError("is_closing must be a boolean")
    q["is_closing"] = closing
    q["price"] = pd.to_numeric(q.price, errors="raise")
    q.price.map(decimal_odds)
    q["line"] = pd.to_numeric(q.line, errors="raise")
    if not np.isfinite(q.line).all():
        raise ValueError("All lines must be finite; moneyline uses 0")
    known = games.set_index("game_id").kickoff
    if not q.game_id.isin(known.index).all():
        raise ValueError("Quote references unknown game")
    if (q.observed_at >= q.game_id.map(known)).any():
        raise ValueError("Post-kickoff quotes cannot enter pregame research")
    keys = ["game_id", "market", "side", "book", "observed_at"]
    if q.duplicated(keys).any():
        raise ValueError("Duplicate/conflicting quote timestamps")
    for row in q.itertuples():
        if row.market not in SIDES or row.side not in SIDES[row.market]:
            raise ValueError("Invalid market/side")
        if row.market == "moneyline" and row.line != 0:
            raise ValueError("Moneyline line must be zero")
        if row.market == "total" and row.line <= 0:
            raise ValueError("Total must be positive")
    return q.sort_values(keys).reset_index(drop=True)


def select_pair(q, game_id, market, decision_at, book, max_age_hours=24):
    """Only a complete simultaneous two-sided quote; no synthetic odds or line shopping."""
    eligible = q[
        (q.game_id == game_id)
        & (q.market == market)
        & (q.book == book)
        & (q.observed_at <= decision_at)
        & (q.observed_at >= decision_at - pd.Timedelta(hours=max_age_hours))
    ]
    if "quote_updated_at" in eligible:
        eligible = eligible[
            eligible.quote_updated_at >= decision_at - pd.Timedelta(hours=max_age_hours)
        ]
    for timestamp in sorted(eligible.observed_at.unique(), reverse=True):
        pair = eligible[eligible.observed_at == timestamp].set_index("side")
        first, second = SIDES[market]
        if first not in pair.index or second not in pair.index:
            continue
        a, b = pair.loc[first], pair.loc[second]
        if market == "spread" and not np.isclose(a.line, -b.line):
            continue
        if market == "total" and not np.isclose(a.line, b.line):
            continue
        implied = np.array([1 / decimal_odds(a.price), 1 / decimal_odds(b.price)])
        # Reject arbitrage/corrupt feed rather than monetizing it in the simulation.
        if implied.sum() < 1 or implied.sum() > 1.25:
            continue
        return a.to_dict() | {
            "side": first,
            "opposite_price": float(b.price),
            "opposite_line": float(b.line),
            "market_probability": float(implied[0] / implied.sum()),
            "overround": float(implied.sum() - 1),
        }
    return None


def settlement(market, side, line, price, home_score, away_score, units=1.0):
    if units <= 0 or not np.isfinite(units):
        raise ValueError("Units must be positive and finite")
    if market not in SIDES or side not in SIDES[market]:
        raise ValueError("Invalid bet market/side")
    if (
        not np.isfinite([line, home_score, away_score]).all()
        or min(home_score, away_score) < 0
    ):
        raise ValueError("Settlement requires finite line and final nonnegative scores")
    if home_score != int(home_score) or away_score != int(away_score):
        raise ValueError("NFL final scores must be integers")
    if market == "moneyline" and line != 0:
        raise ValueError("Moneyline line must be zero")
    if market == "total" and line <= 0:
        raise ValueError("Total must be positive")
    profit = decimal_odds(price) - 1
    if market == "total":
        value = (home_score + away_score - line) * (1 if side == "over" else -1)
    else:
        value = (home_score - away_score) * (1 if side == "home" else -1)
        if market == "spread":
            value += line
    result = "WIN" if value > 0 else "LOSS" if value < 0 else "PUSH"
    return {
        "result": result,
        "net_units": units * (profit if value > 0 else -1 if value < 0 else 0.0),
    }


def clv(q, recommendation, kickoff):
    """Same-book closing comparison; untimed reference closes are deliberately excluded."""
    eligible = q[
        (q.game_id == recommendation["game_id"])
        & (q.market == recommendation["market"])
        & (q.side == recommendation["side"])
        & (q.book == recommendation["book"])
        & q.is_closing
        & (q.observed_at > recommendation["decision_at"])
        & (q.observed_at < kickoff)
    ]
    if eligible.empty:
        return {"clv_points": None, "clv_implied": None}
    close = eligible.sort_values("observed_at").iloc[-1]
    market = recommendation["market"]
    if market == "moneyline":
        return {
            "clv_points": None,
            "clv_implied": 1 / decimal_odds(close.price)
            - 1 / decimal_odds(recommendation["price"]),
        }
    points = recommendation["line"] - close.line
    if market == "total" and recommendation["side"] == "over":
        points *= -1
    return {"clv_points": float(points), "clv_implied": None}


def references(games):
    """nflverse spread_line is expected HOME margin, opposite to home betting handicap."""
    rows = []
    for g in games.itertuples():
        for market, side, line, price_col in [
            ("spread", "home", -g.spread_line, "home_spread_odds"),
            ("spread", "away", g.spread_line, "away_spread_odds"),
            ("total", "over", g.total_line, "over_odds"),
            ("total", "under", g.total_line, "under_odds"),
            ("moneyline", "home", 0.0, "home_moneyline"),
            ("moneyline", "away", 0.0, "away_moneyline"),
        ]:
            price = getattr(g, price_col)
            if pd.notna(line):
                rows.append(
                    {
                        "game_id": g.game_id,
                        "market": market,
                        "side": side,
                        "line": line,
                        "price": price,
                        "observed_at": None,
                        "source": "nflverse/nfldata",
                        "usage": "REFERENCE_ONLY_UNTIMED",
                    }
                )
    return pd.DataFrame(rows)
