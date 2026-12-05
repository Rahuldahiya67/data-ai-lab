import pandas as pd
import pytest

from eta_model_drift_monitor.generator import GeneratorConfig, generate
from eta_model_drift_monitor.monitor import run_monitor
from eta_model_drift_monitor.scoring import score, scorecard_table

TRUTH = pd.DataFrame(
    [
        {"kind": "mix_shift", "start_week": 12, "end_week": 14},
        {"kind": "slowdown", "start_week": 20, "end_week": 22},
    ]
)


def _verdicts(**overrides):
    base = {w: "ok" for w in range(9, 25)}
    base.update({int(k[1:]): v for k, v in overrides.items()})
    return base


def test_detection_delay_counts_from_start_week():
    card = score(_verdicts(w13="watch", w21="retrain"), TRUTH)
    mix, slow = card.scenarios
    assert (mix.detected_week, mix.delay_weeks) == (13, 1)
    assert (slow.detected_week, slow.delay_weeks) == (21, 1)
    assert card.detected == 2


def test_missed_scenario_has_no_delay():
    card = score(_verdicts(), TRUTH)
    assert card.scenarios[0].detected_week is None
    assert card.scenarios[0].delay_weeks is None
    assert card.detected == 0


def test_label_delay_tail_is_part_of_the_window():
    card = score(_verdicts(w23="retrain"), TRUTH, label_delay_weeks=1)
    assert card.scenarios[1].detected_week == 23
    assert card.false_alarm_weeks == []
    strict = score(_verdicts(w23="retrain"), TRUTH, label_delay_weeks=0)
    assert strict.scenarios[1].detected_week is None
    assert strict.false_alarm_weeks == [23]


def test_wrong_action_inside_a_window_is_reported_not_a_false_alarm():
    card = score(_verdicts(w12="retrain", w13="watch"), TRUTH)
    assert card.scenarios[0].wrong_action_weeks == [12]
    assert card.scenarios[0].detected_week == 13
    assert card.false_alarm_weeks == []


def test_false_alarms_and_rate_use_quiet_weeks_only():
    card = score(_verdicts(w10="watch", w17="check_feed"), TRUTH)
    assert card.false_alarm_weeks == [10, 17]
    assert card.quiet_weeks == 16 - 4 - 4  # two 3-week scenarios plus one tail week each
    assert card.false_alarm_rate == pytest.approx(2 / 8)


def test_bad_ground_truth_is_rejected():
    with pytest.raises(ValueError, match="missing columns"):
        score({}, pd.DataFrame({"kind": ["slowdown"]}))
    with pytest.raises(ValueError, match="unknown scenario"):
        score({}, pd.DataFrame([{"kind": "flood", "start_week": 10, "end_week": 11}]))
    with pytest.raises(ValueError, match="ends before"):
        score({}, pd.DataFrame([{"kind": "slowdown", "start_week": 12, "end_week": 11}]))
    with pytest.raises(ValueError):
        score({}, TRUTH, label_delay_weeks=-1)


def test_sample_run_detects_every_scenario_without_false_alarms():
    shipments, truth = generate(GeneratorConfig())
    verdicts = {r.week: r.verdict for r in run_monitor(shipments)}
    card = score(verdicts, truth)
    assert card.detected == 3
    assert card.false_alarm_weeks == []
    assert all(s.wrong_action_weeks == [] for s in card.scenarios)
    table = scorecard_table(card)
    assert list(table["scenario"]) == ["mix_shift", "unit_bug", "slowdown"]
