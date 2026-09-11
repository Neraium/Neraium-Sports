"""Raw multivariate shift and relationships, never betting direction or value."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .features import STRUCTURAL

BASELINE_GAMES = 6


def correlation(x):
    centered = x - x.mean(axis=0)
    scale = np.sqrt((centered**2).sum(axis=0))
    z = centered / np.where(scale > 1e-12, scale, 1)
    return z.T @ z


def structural_state(history: pd.DataFrame) -> dict:
    result = {
        "state": "INSUFFICIENT_HISTORY",
        "shift": np.nan,
        "velocity": np.nan,
        "persistence": np.nan,
        "relational_change": np.nan,
        "relational_stability": np.nan,
        "transition": "UNAVAILABLE",
        "structural_n": len(history),
    }
    if len(history) < BASELINE_GAMES + 3:
        return result
    x = history[STRUCTURAL].to_numpy(float)
    base = x[:BASELINE_GAMES]
    # Retain only metrics actually measured during the baseline, and report coverage.
    keep = np.isfinite(base).sum(axis=0) >= 4
    result["structural_dimensions"] = int(keep.sum())
    if keep.sum() < 4 or (np.isfinite(x[-3:, keep]).sum(axis=0) >= 2).sum() < max(
        4, np.ceil(0.8 * keep.sum())
    ):
        return result
    base = base[:, keep]
    median = np.nanmedian(base, axis=0)
    base = np.where(np.isfinite(base), base, median)
    scale = base.std(axis=0, ddof=1)
    scale = np.where(scale > 1e-6, scale, 1.0)
    z = (np.where(np.isfinite(x[:, keep]), x[:, keep], median) - median) / scale
    model = LedoitWolf().fit(z[:BASELINE_GAMES])
    scores, states, relations = [], [], []
    for end in range(BASELINE_GAMES + 3, len(z) + 1):
        recent = z[end - 3 : end].mean(axis=0)
        delta = recent - model.location_
        shift = float(np.sqrt(max(0.0, delta @ model.precision_ @ delta) / keep.sum()))
        # Descriptive standardized RMS thresholds, fixed before any market evaluation.
        state = "HIGH_SHIFT" if shift >= 2 else "ELEVATED" if shift >= 1 else "BASELINE"
        current = correlation(z[max(BASELINE_GAMES, end - 5) : end])
        baseline = correlation(z[:BASELINE_GAMES])
        mask = np.triu(np.ones(current.shape, bool), 1)
        relations.append(float(np.sqrt(np.mean((current[mask] - baseline[mask]) ** 2))))
        scores.append(shift)
        states.append(state)
    result.update(
        state=states[-1],
        shift=scores[-1],
        velocity=scores[-1] - scores[-2] if len(scores) > 1 else np.nan,
        persistence=float(np.mean(np.array(scores[-3:]) >= 1)),
        relational_change=relations[-1],
        relational_stability=1 - relations[-1] / 2,
        transition=f"{states[-2]}->{states[-1]}"
        if len(states) > 1
        else f"UNAVAILABLE->{states[-1]}",
    )
    return result
