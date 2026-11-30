import numpy as np
import pandas as pd
import pytest

from eta_model_drift_monitor.drift import FeatureDrift
from eta_model_drift_monitor.generator import GeneratorConfig, Scenario, generate
from eta_model_drift_monitor.monitor import MonitorConfig, decide, run_monitor, verdict_table
from eta_model_drift_monitor.performance import ErrorStats, SegmentPerformance


def _feature(name="distance_km", psi=0.01, status="ok", unseen=0.0):
    return FeatureDrift(name, psi, status, unseen, 0.0)


def _perf(status, ratio):
    stats = ErrorStats(rows=100, mae=1.0, bias=0.0, p90_abs_error=2.0)
    return SegmentPerformance("region=north", stats, stats, ratio, status, 1.0)


def test_quiet_week_is_ok():
    assert decide(0.004, 0.004, [_feature()], _feature("predicted_hours"), []) == ("ok", [])


def test_high_reject_rate_is_check_feed_and_wins_over_retrain():
    verdict, reasons = decide(0.06, 0.004, [_feature()], None, [_perf("alert", 2.0)])
    assert verdict == "check_feed"
    assert "reject rate" in reasons[0]


def test_reject_rate_below_floor_is_never_a_feed_problem():
    assert decide(0.015, 0.001, [_feature()], None, [])[0] == "ok"


def test_missing_feature_and_unseen_categories_are_check_feed():
    assert decide(0.0, 0.0, [_feature(psi=float("nan"), status="no_data")], None, [])[0] == "check_feed"
    assert decide(0.0, 0.0, [_feature("region", 0.05, "ok", unseen=0.05)], None, [])[0] == "check_feed"


def test_error_alert_is_retrain_and_warn_is_watch():
    assert decide(0.0, 0.0, [_feature()], None, [_perf("alert", 1.8)])[0] == "retrain"
    assert decide(0.0, 0.0, [_feature()], None, [_perf("warn", 1.3)])[0] == "watch"


def test_input_drift_alone_is_watch_not_retrain():
    verdict, reasons = decide(0.0, 0.0, [_feature(psi=0.3, status="alert")], None, [_perf("ok", 1.0)])
    assert verdict == "watch"
    assert reasons == ["distance_km PSI 0.30"]


@pytest.fixture(scope="module")
def sample_reports():
    shipments, _ = generate(GeneratorConfig())
    return run_monitor(shipments)


def test_one_report_per_monitoring_week(sample_reports):
    assert [r.week for r in sample_reports] == list(range(9, 25))


def test_first_monitoring_week_has_no_labelled_week_yet(sample_reports):
    assert sample_reports[0].performance == []
    assert sample_reports[1].performance_week == 9


def test_planted_scenarios_get_the_expected_verdicts(sample_reports):
    by_week = {r.week: r.verdict for r in sample_reports}
    assert all(by_week[w] == "watch" for w in (12, 13, 14))  # mix shift
    assert all(by_week[w] == "check_feed" for w in (17, 18))  # metres feed
    assert all(by_week[w] == "retrain" for w in (21, 22, 23, 24))  # north slowdown, one week label delay


def test_no_alarms_on_clean_data():
    shipments, _ = generate(GeneratorConfig(scenarios=()))
    assert {r.verdict for r in run_monitor(shipments)} == {"ok"}


def test_without_mix_adjustment_the_mix_shift_looks_like_a_model_problem():
    shipments, _ = generate(GeneratorConfig(scenarios=(Scenario("mix_shift", 12, 14),)))
    plain = {r.week: r.verdict for r in run_monitor(shipments, MonitorConfig(mix_by=None))}
    adjusted = {r.week: r.verdict for r in run_monitor(shipments)}
    assert "retrain" in plain.values()
    assert "retrain" not in adjusted.values()


def test_week_with_every_row_rejected_is_check_feed():
    shipments, _ = generate(GeneratorConfig(monitoring_weeks=2, scenarios=()))
    shipments.loc[shipments["week"] == 10, "distance_km"] = np.nan
    reports = run_monitor(shipments)
    assert reports[-1].valid_rows == 0
    assert reports[-1].verdict == "check_feed"


def test_verdict_table_has_one_row_per_week(sample_reports):
    table = verdict_table(sample_reports)
    assert list(table["week"]) == list(range(9, 25))
    assert set(table["verdict"]) <= {"ok", "watch", "retrain", "check_feed"}


def test_config_and_input_errors():
    with pytest.raises(ValueError):
        MonitorConfig(reference_weeks=0)
    with pytest.raises(ValueError):
        MonitorConfig(label_delay_weeks=-1)
    with pytest.raises(ValueError, match="week"):
        run_monitor(pd.DataFrame({"x": [1]}))
    shipments, _ = generate(GeneratorConfig(monitoring_weeks=1, scenarios=()))
    with pytest.raises(ValueError, match="reference weeks"):
        run_monitor(shipments[shipments["week"] > 8])
