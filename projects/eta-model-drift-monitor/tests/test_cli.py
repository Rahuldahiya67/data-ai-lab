import json
from pathlib import Path

import pytest

from eta_model_drift_monitor.cli import main

DATA = Path(__file__).resolve().parents[1] / "data"


def test_generate_writes_both_files(tmp_path):
    assert main(["generate", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "shipments.csv").is_file()
    assert (tmp_path / "scenarios.csv").is_file()


def test_run_with_truth_prints_verdicts_and_scorecard(capsys, tmp_path):
    out = tmp_path / "report.json"
    code = main(
        ["run", "--shipments", str(DATA / "shipments.csv"), "--truth", str(DATA / "scenarios.csv"), "--json", str(out)]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "check_feed" in printed
    assert "detected 3/3 scenarios; false alarms 0/" in printed
    report = json.loads(out.read_text())
    assert [w["week"] for w in report["weeks"]] == list(range(9, 25))
    assert len(report["scorecard"]["scenarios"]) == 3
    assert "NaN" not in out.read_text()


def test_run_without_truth_has_no_scorecard(capsys):
    assert main(["run", "--shipments", str(DATA / "shipments.csv")]) == 0
    assert "detected" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "args,message",
    [
        (["run", "--shipments", "nope.csv"], "shipments file not found"),
        (["run", "--shipments", str(DATA / "shipments.csv"), "--truth", "nope.csv"], "ground truth file not found"),
        (["run", "--shipments", str(DATA / "scenarios.csv")], "error:"),
    ],
)
def test_bad_inputs_exit_with_code_2(args, message, capsys):
    assert main(args) == 2
    assert message in capsys.readouterr().err
