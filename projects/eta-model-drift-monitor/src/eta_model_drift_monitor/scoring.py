"""Score weekly verdicts against the planted scenarios.

Each scenario kind has one correct action:

- ``mix_shift``: the inputs moved but the model is still right -> ``watch``
- ``unit_bug``: a feed is broken -> ``check_feed``
- ``slowdown``: the world changed and the model is wrong -> ``retrain``

A scenario counts as detected in the first week, from its start up to
``label_delay_weeks`` after its end, whose verdict is the correct action.
Detection delay is that week minus the start week. A week outside every
scenario window (including that label-delay tail) with any verdict other
than ``ok`` is a false alarm. A week inside a window with a different
non-ok verdict is a wrong action: the monitor noticed, but sent people to
the wrong fix.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

EXPECTED_VERDICT = {"mix_shift": "watch", "unit_bug": "check_feed", "slowdown": "retrain"}


@dataclass(frozen=True)
class ScenarioScore:
    kind: str
    start_week: int
    end_week: int
    expected: str
    detected_week: int | None
    delay_weeks: int | None
    wrong_action_weeks: list[int]


@dataclass(frozen=True)
class Scorecard:
    scenarios: list[ScenarioScore]
    false_alarm_weeks: list[int]
    quiet_weeks: int  # monitoring weeks outside every scenario window

    @property
    def detected(self) -> int:
        return sum(s.detected_week is not None for s in self.scenarios)

    @property
    def false_alarm_rate(self) -> float:
        return len(self.false_alarm_weeks) / self.quiet_weeks if self.quiet_weeks else 0.0


def _check_truth(truth: pd.DataFrame) -> None:
    missing = [c for c in ("kind", "start_week", "end_week") if c not in truth.columns]
    if missing:
        raise ValueError(f"ground truth is missing columns: {', '.join(missing)}")
    unknown = sorted(set(truth["kind"]) - set(EXPECTED_VERDICT))
    if unknown:
        raise ValueError(f"unknown scenario kinds in ground truth: {', '.join(unknown)}")
    if (truth["end_week"] < truth["start_week"]).any():
        raise ValueError("ground truth has a scenario that ends before it starts")


def score(verdicts: dict[int, str], truth: pd.DataFrame, label_delay_weeks: int = 1) -> Scorecard:
    """``verdicts`` maps monitoring week -> verdict; ``truth`` has kind, start_week, end_week."""
    if label_delay_weeks < 0:
        raise ValueError("label_delay_weeks must be >= 0")
    _check_truth(truth)

    covered: set[int] = set()
    results: list[ScenarioScore] = []
    for row in truth.sort_values("start_week").itertuples(index=False):
        start, end = int(row.start_week), int(row.end_week)
        window = range(start, end + label_delay_weeks + 1)
        covered.update(window)
        expected = EXPECTED_VERDICT[row.kind]
        hits = [w for w in window if verdicts.get(w) == expected]
        wrong = [w for w in window if verdicts.get(w, "ok") not in ("ok", expected)]
        detected = hits[0] if hits else None
        results.append(
            ScenarioScore(
                kind=row.kind,
                start_week=start,
                end_week=end,
                expected=expected,
                detected_week=detected,
                delay_weeks=None if detected is None else detected - start,
                wrong_action_weeks=wrong,
            )
        )

    quiet = [w for w in sorted(verdicts) if w not in covered]
    false_alarms = [w for w in quiet if verdicts[w] != "ok"]
    return Scorecard(scenarios=results, false_alarm_weeks=false_alarms, quiet_weeks=len(quiet))


def scorecard_table(card: Scorecard) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scenario": s.kind,
                "weeks": f"{s.start_week}-{s.end_week}",
                "expected": s.expected,
                "detected_week": s.detected_week,
                "delay_weeks": s.delay_weeks,
                "wrong_action_weeks": ",".join(map(str, s.wrong_action_weeks)),
            }
            for s in card.scenarios
        ]
    )
