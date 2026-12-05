"""Error monitoring once actual delivery times arrive.

Drift checks only say the inputs look different. Whether the model is
actually worse is only known once deliveries complete, usually days after the
prediction. This module scores the rows that have an actual, overall and per
segment (for example per region), and compares each against the same
segment's error in the reference period.

A regional problem is easy to miss overall: if one region in five gets 35 %
slower, the overall error moves much less than that region's error. That is
why every segment is compared with its own baseline.

Error in hours also grows with trip length, so a week with more long truck
trips has a higher MAE even when the model is exactly as good as before.
With ``mix_by="vehicle_type"`` the baseline is re-weighted to the current
week's vehicle mix: the reference MAE of each vehicle type, weighted by that
type's share of the current rows. A mix shift then moves the baseline along
with the error, and only a real loss of accuracy moves the ratio.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .schema import LABEL

WARN_RATIO = 1.25  # current MAE / reference MAE
ALERT_RATIO = 1.5
MIN_ROWS = 30  # fewer labelled rows than this: not enough evidence
MIN_MIX_ROWS = 10  # reference rows needed before a mix group gets its own MAE


@dataclass(frozen=True)
class ErrorStats:
    rows: int
    mae: float
    bias: float  # mean(predicted - actual); negative means deliveries take longer than promised
    p90_abs_error: float


@dataclass(frozen=True)
class SegmentPerformance:
    segment: str  # "overall" or "<column>=<value>"
    current: ErrorStats
    reference: ErrorStats | None
    mae_ratio: float | None
    status: str  # "ok" | "warn" | "alert" | "insufficient"
    baseline_mae: float | None = None  # reference MAE the ratio used (mix-adjusted if requested)


def error_stats(predicted: np.ndarray, actual: np.ndarray) -> ErrorStats:
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if predicted.shape != actual.shape:
        raise ValueError(f"predicted and actual have different shapes: {predicted.shape} vs {actual.shape}")
    # A row without an actual is not scored yet; a row without a prediction
    # cannot be scored at all. Either way it must not turn the MAE into NaN.
    keep = ~np.isnan(actual) & ~np.isnan(predicted)
    err = predicted[keep] - actual[keep]
    if err.size == 0:
        return ErrorStats(0, float("nan"), float("nan"), float("nan"))
    return ErrorStats(
        rows=int(err.size),
        mae=float(np.mean(np.abs(err))),
        bias=float(np.mean(err)),
        p90_abs_error=float(np.quantile(np.abs(err), 0.9)),
    )


def _status(current: ErrorStats, reference: ErrorStats | None, min_rows: int) -> tuple[float | None, str]:
    if reference is None or reference.rows < min_rows or current.rows < min_rows:
        return None, "insufficient"
    if np.isnan(current.mae) or np.isnan(reference.mae):
        return None, "insufficient"
    if reference.mae > 0:
        ratio = current.mae / reference.mae
    else:
        ratio = 1.0 if current.mae == 0 else float("inf")
    if ratio >= ALERT_RATIO:
        return ratio, "alert"
    if ratio >= WARN_RATIO:
        return ratio, "warn"
    return ratio, "ok"


def segment_performance(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    by: str = "region",
    prediction_col: str = "predicted_hours",
    min_rows: int = MIN_ROWS,
    mix_by: str | None = None,
) -> list[SegmentPerformance]:
    """Overall row first, then one row per segment value seen in either period."""
    needed = [prediction_col, LABEL, by] + ([mix_by] if mix_by else [])
    for name, df in (("reference", reference), ("current", current)):
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"{name} frame is missing columns: {', '.join(missing)}")

    def stats(df: pd.DataFrame) -> ErrorStats:
        return error_stats(df[prediction_col].to_numpy(), df[LABEL].to_numpy())

    def baseline(ref_df: pd.DataFrame, cur_df: pd.DataFrame, ref_stats: ErrorStats) -> ErrorStats:
        if not mix_by or ref_stats.rows == 0:
            return ref_stats
        cur_labelled = cur_df[cur_df[LABEL].notna() & cur_df[prediction_col].notna()]
        if cur_labelled.empty:
            return ref_stats
        shares = cur_labelled[mix_by].astype(str).value_counts(normalize=True)
        adjusted = 0.0
        for group, share in shares.items():
            group_stats = stats(ref_df[ref_df[mix_by].astype(str) == group])
            # A group the reference barely saw keeps the segment's overall MAE.
            adjusted += share * (group_stats.mae if group_stats.rows >= MIN_MIX_ROWS else ref_stats.mae)
        return replace(ref_stats, mae=float(adjusted))

    def row(segment: str, ref_df: pd.DataFrame | None, cur_df: pd.DataFrame) -> SegmentPerformance:
        cur_stats = stats(cur_df)
        ref_stats = stats(ref_df) if ref_df is not None and len(ref_df) else None
        base = baseline(ref_df, cur_df, ref_stats) if ref_stats is not None else None
        ratio, status = _status(cur_stats, base, min_rows)
        return SegmentPerformance(segment, cur_stats, ref_stats, ratio, status, base.mae if base else None)

    out: list[SegmentPerformance] = [row("overall", reference, current)]

    values = sorted(set(reference[by].dropna().astype(str)) | set(current[by].dropna().astype(str)))
    for value in values:
        ref_seg = reference[reference[by].astype(str) == value]
        cur_seg = current[current[by].astype(str) == value]
        out.append(row(f"{by}={value}", ref_seg, cur_seg))
    return out
