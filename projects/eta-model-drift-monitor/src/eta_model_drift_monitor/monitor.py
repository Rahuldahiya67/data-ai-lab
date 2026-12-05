"""Weekly monitoring run: one verdict per week from drift, feed and error checks.

Each monitoring week gets exactly one action, checked in this order:

``check_feed``
    The data itself looks broken: the reject rate is well above its reference
    level, a feature has no values, or many rows carry categories the
    reference never had. Retraining on a broken feed would make things worse,
    so this wins over everything else.
``retrain``
    Actual delivery times show the model is clearly worse than in the
    reference period, overall or in one segment (error ratio at alert level).
``watch``
    Inputs or predictions have shifted (PSI at alert level) or the error is
    creeping up (warn level), but there is no proof yet that the model is
    wrong. Someone should look; nothing needs to be rebuilt.
``ok``
    Nothing above.

Actuals arrive late. With ``label_delay_weeks=1`` the week-``w`` verdict
uses the error of week ``w-1``, the latest week whose deliveries are all in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .drift import FeatureDrift, feature_drift, prediction_drift
from .model import EtaModel
from .performance import SegmentPerformance, segment_performance
from .schema import validate

VERDICTS = ("ok", "watch", "retrain", "check_feed")

REJECT_RATE_FLOOR = 0.02  # a reject rate below this is never a feed problem
REJECT_RATE_MULTIPLE = 3.0  # ... and above this multiple of the reference rate it is
UNSEEN_SHARE_ALERT = 0.02


@dataclass(frozen=True)
class MonitorConfig:
    reference_weeks: int = 8
    label_delay_weeks: int = 1
    segment_by: str = "region"
    mix_by: str | None = "vehicle_type"  # re-weight the error baseline to this week's mix
    psi_bins: int = 10

    def __post_init__(self) -> None:
        if self.reference_weeks < 1:
            raise ValueError("reference_weeks must be >= 1")
        if self.label_delay_weeks < 0:
            raise ValueError("label_delay_weeks must be >= 0")


@dataclass(frozen=True)
class WeekReport:
    week: int
    rows: int
    valid_rows: int
    reject_rate: float
    features: list[FeatureDrift]
    prediction: FeatureDrift | None
    performance_week: int | None  # the week whose actuals were scored
    performance: list[SegmentPerformance]
    verdict: str
    reasons: list[str] = field(default_factory=list)


def decide(
    reject_rate: float,
    reference_reject_rate: float,
    features: list[FeatureDrift],
    prediction: FeatureDrift | None,
    performance: list[SegmentPerformance],
) -> tuple[str, list[str]]:
    """Turn one week's checks into a single verdict and the reasons for it."""
    feed: list[str] = []
    reject_limit = max(REJECT_RATE_FLOOR, REJECT_RATE_MULTIPLE * reference_reject_rate)
    if reject_rate > reject_limit:
        feed.append(f"reject rate {reject_rate:.1%} above {reject_limit:.1%}")
    for f in features:
        if f.status == "no_data":
            feed.append(f"{f.feature} has no values")
        elif f.unseen_share >= UNSEEN_SHARE_ALERT:
            feed.append(f"{f.feature} unseen categories {f.unseen_share:.1%}")
    if feed:
        return "check_feed", feed

    retrain = [
        f"{p.segment} MAE x{p.mae_ratio:.2f}" for p in performance if p.status == "alert" and p.mae_ratio is not None
    ]
    if retrain:
        return "retrain", retrain

    watch = [f"{f.feature} PSI {f.psi:.2f}" for f in features if f.status == "alert"]
    if prediction is not None and prediction.status == "alert":
        watch.append(f"predictions PSI {prediction.psi:.2f}")
    watch += [f"{p.segment} MAE x{p.mae_ratio:.2f}" for p in performance if p.status == "warn" and p.mae_ratio]
    if watch:
        return "watch", watch
    return "ok", []


def run_monitor(shipments: pd.DataFrame, config: MonitorConfig = MonitorConfig()) -> list[WeekReport]:
    """Fit on the reference weeks, then report every later week in order."""
    if "week" not in shipments.columns:
        raise ValueError("shipments need a week column")
    weeks = sorted(int(w) for w in pd.to_numeric(shipments["week"], errors="coerce").dropna().unique())
    ref_weeks = [w for w in weeks if w <= config.reference_weeks]
    if not ref_weeks:
        raise ValueError(f"no rows in the reference weeks 1-{config.reference_weeks}")

    raw_by_week = {w: shipments[shipments["week"] == w] for w in weeks}
    checked = {w: validate(raw_by_week[w]) for w in weeks}

    reference = pd.concat([checked[w].valid for w in ref_weeks], ignore_index=True)
    ref_total = sum(len(raw_by_week[w]) for w in ref_weeks)
    ref_rejected = sum(len(checked[w].rejected) for w in ref_weeks)
    reference_reject_rate = ref_rejected / ref_total if ref_total else 0.0

    model = EtaModel.fit(reference)
    reference = reference.assign(predicted_hours=model.predict(reference))
    scored = {
        w: checked[w].valid.assign(predicted_hours=model.predict(checked[w].valid) if len(checked[w].valid) else [])
        for w in weeks
    }

    reports: list[WeekReport] = []
    for week in (w for w in weeks if w > config.reference_weeks):
        current = scored[week]
        features = feature_drift(reference, current, bins=config.psi_bins)
        prediction = (
            prediction_drift(reference["predicted_hours"].to_numpy(), current["predicted_hours"].to_numpy(), config.psi_bins)
            if len(current)
            else None
        )

        label_week = week - config.label_delay_weeks
        performance: list[SegmentPerformance] = []
        if label_week > config.reference_weeks and label_week in scored and len(scored[label_week]):
            performance = segment_performance(
                reference, scored[label_week], by=config.segment_by, mix_by=config.mix_by
            )

        reject_rate = checked[week].reject_rate
        verdict, reasons = decide(reject_rate, reference_reject_rate, features, prediction, performance)
        reports.append(
            WeekReport(
                week=week,
                rows=len(raw_by_week[week]),
                valid_rows=len(current),
                reject_rate=reject_rate,
                features=features,
                prediction=prediction,
                performance_week=label_week if performance else None,
                performance=performance,
                verdict=verdict,
                reasons=reasons,
            )
        )
    return reports


def verdict_table(reports: list[WeekReport]) -> pd.DataFrame:
    """One row per week: the numbers an analyst would scan first."""
    rows = []
    for r in reports:
        worst_psi = max((f.psi for f in r.features if not np.isnan(f.psi)), default=float("nan"))
        ratios = [p.mae_ratio for p in r.performance if p.mae_ratio is not None]
        rows.append(
            {
                "week": r.week,
                "rows": r.rows,
                "reject_rate": round(r.reject_rate, 4),
                "max_feature_psi": round(worst_psi, 3),
                "prediction_psi": round(r.prediction.psi, 3) if r.prediction else float("nan"),
                "max_mae_ratio": round(max(ratios), 2) if ratios else float("nan"),
                "verdict": r.verdict,
                "reasons": "; ".join(r.reasons),
            }
        )
    return pd.DataFrame(rows)
