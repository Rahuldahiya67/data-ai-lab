"""Command line entry point.

    eta-drift-monitor generate --out data
    eta-drift-monitor run --shipments data/shipments.csv --truth data/scenarios.csv
    eta-drift-monitor run --shipments data/shipments.csv --json report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .generator import GeneratorConfig, write_dataset
from .monitor import MonitorConfig, run_monitor, verdict_table
from .schema import SchemaError
from .scoring import score, scorecard_table


def _clean(value):
    """JSON has no NaN: write null instead."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _cmd_generate(args: argparse.Namespace) -> int:
    paths = write_dataset(Path(args.out), GeneratorConfig(seed=args.seed))
    for path in paths:
        print(f"wrote {path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    shipments_path = Path(args.shipments)
    if not shipments_path.is_file():
        print(f"error: shipments file not found: {shipments_path}", file=sys.stderr)
        return 2
    config = MonitorConfig(
        reference_weeks=args.reference_weeks,
        label_delay_weeks=args.label_delay,
        mix_by=None if args.no_mix_adjust else "vehicle_type",
    )
    try:
        reports = run_monitor(pd.read_csv(shipments_path), config)
    except (SchemaError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    table = verdict_table(reports)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(table.to_string(index=False))

    output: dict[str, object] = {"weeks": [asdict(r) for r in reports]}
    if args.truth:
        truth_path = Path(args.truth)
        if not truth_path.is_file():
            print(f"error: ground truth file not found: {truth_path}", file=sys.stderr)
            return 2
        try:
            card = score({r.week: r.verdict for r in reports}, pd.read_csv(truth_path), args.label_delay)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print()
        print(scorecard_table(card).to_string(index=False))
        print(
            f"\ndetected {card.detected}/{len(card.scenarios)} scenarios; "
            f"false alarms {len(card.false_alarm_weeks)}/{card.quiet_weeks} quiet weeks"
        )
        output["scorecard"] = {
            "scenarios": [asdict(s) for s in card.scenarios],
            "false_alarm_weeks": card.false_alarm_weeks,
            "quiet_weeks": card.quiet_weeks,
        }

    if args.json:
        Path(args.json).write_text(json.dumps(_clean(output), indent=2, default=str) + "\n")
        print(f"\nwrote {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eta-drift-monitor", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write the synthetic shipments and scenario ground truth")
    gen.add_argument("--out", default="data")
    gen.add_argument("--seed", type=int, default=42)
    gen.set_defaults(func=_cmd_generate)

    run = sub.add_parser("run", help="run the weekly monitor over a shipments file")
    run.add_argument("--shipments", required=True)
    run.add_argument("--truth", help="scenario ground truth CSV; adds a scorecard")
    run.add_argument("--reference-weeks", type=int, default=8)
    run.add_argument("--label-delay", type=int, default=1, help="weeks until actual delivery times are in")
    run.add_argument("--no-mix-adjust", action="store_true", help="compare error against the raw reference MAE")
    run.add_argument("--json", help="also write the full report as JSON")
    run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
