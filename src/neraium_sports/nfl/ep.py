"""Frozen prior-season next-score EP, avoiding revised nflfastR EPA model leakage.

This deliberately simple EP estimator is distinct from nflfastR EPA. Targets are
next TD (7), FG (3), safety (2), or no score (0) before the half ends, signed for
the possession team. Fixed TD value avoids future kicker information. Overtime
is treated as a separate half. Binned state means shrink to the training mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def numeric(df, name):
    return pd.to_numeric(
        df.get(name, pd.Series(np.nan, index=df.index)), errors="coerce"
    )


def prepare(pbp: pd.DataFrame) -> pd.DataFrame:
    df = pbp.sort_values(["game_id", "play_id"]).copy()
    df["half"] = np.where(
        numeric(df, "qtr") <= 2, 1, np.where(numeric(df, "qtr") <= 4, 2, 3)
    )
    scoring = (
        numeric(df, "touchdown").eq(1)
        | df.get("field_goal_result", pd.Series("", index=df.index)).eq("made")
        | numeric(df, "safety").eq(1)
    )
    df["reward"] = np.select(
        [
            numeric(df, "touchdown").eq(1),
            df.get("field_goal_result", pd.Series("", index=df.index)).eq("made"),
            numeric(df, "safety").eq(1),
        ],
        [7.0, 3.0, 2.0],
        default=0.0,
    )
    scorer = df.get("td_team", pd.Series(None, index=df.index, dtype=object)).where(
        numeric(df, "touchdown").eq(1), df.posteam
    )
    scorer = scorer.where(~numeric(df, "safety").eq(1), df.defteam)
    df["scorer"] = scorer.where(scoring)
    df["score_value"] = df.reward.where(scoring)
    group = df.groupby(["game_id", "half"], sort=False)
    next_team = group.scorer.bfill()
    df["ep_target"] = group.score_value.bfill().fillna(0) * np.where(
        next_team.eq(df.posteam), 1, -1
    )
    df["reward"] *= np.where(df.scorer.eq(df.posteam), 1, -1)
    df["state_key"] = list(
        zip(
            numeric(df, "down").fillna(0).astype(int),
            (numeric(df, "ydstogo").clip(0, 30) // 5).fillna(-1).astype(int),
            (numeric(df, "yardline_100") // 10).fillna(-1).astype(int),
            (numeric(df, "half_seconds_remaining").clip(0, 1800) // 300)
            .fillna(-1)
            .astype(int),
        )
    )
    return df


class PriorSeasonEP:
    def fit(self, historical: pd.DataFrame):
        train = historical[
            historical.down.isin([1, 2, 3, 4]) & historical.posteam.notna()
        ]
        self.last_season = int(train.season.max()) if len(train) else None
        self.mean = float(train.ep_target.mean()) if len(train) else np.nan
        stats = train.groupby("state_key").ep_target.agg(["sum", "count"])
        self.table = ((stats["sum"] + 50 * self.mean) / (stats["count"] + 50)).to_dict()
        return self

    def transform(self, prepared: pd.DataFrame) -> pd.DataFrame:
        if self.last_season is not None and (prepared.season <= self.last_season).any():
            raise ValueError("EP model training must precede the scored season")
        df = prepared.copy()
        ep = pd.Series(
            [self.table.get(k, self.mean) for k in df.state_key], index=df.index
        )
        # Administrative rows/timeouts have no EP state. Carry the next genuine
        # state backwards within a half instead of inserting a global-mean state.
        valid = numeric(df, "down").isin([1, 2, 3, 4]) & df.posteam.notna()
        df["ep"] = ep.where(valid)
        df["ep_team"] = df.posteam.where(valid)
        # A return TD/safety on a non-down play is a terminal next-score event.
        terminal = ~df.reward.eq(0)
        df.loc[terminal & ~valid, "ep"] = df.loc[terminal & ~valid, "reward"]
        df.loc[terminal & ~valid, "ep_team"] = df.loc[terminal & ~valid, "posteam"]
        groups = df.groupby(["game_id", "half"], sort=False)
        df["ep"] = groups.ep.bfill()
        df["ep_team"] = groups.ep_team.bfill()
        groups = df.groupby(["game_id", "half"], sort=False)
        next_ep = groups.ep.shift(-1).fillna(0)
        next_team = groups.ep_team.shift(-1)
        continuation = next_ep * np.where(next_team.eq(df.posteam), 1, -1)
        continuation = continuation.where(df.reward.eq(0), 0.0)
        df["epa_pit"] = df.reward + continuation - ep
        if self.last_season is None:
            df["epa_pit"] = np.nan
        return df
