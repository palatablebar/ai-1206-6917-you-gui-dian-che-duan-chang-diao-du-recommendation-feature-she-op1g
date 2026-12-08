#!/usr/bin/env python3
"""Run the same-batch track-baseline replay against the tram_depot_feats API.

By default this builds an isolated in-process hub, starts the real stdlib HTTP
server on an ephemeral port, and drives the replay batch over HTTP — so the
feature frames and drift alerts under check are exactly those returned by the
interface. Use ``--base-url http://127.0.0.1:8000`` to verify an already running
service (e.g. ``PYTHONPATH=src python3 -m tram_depot_feats.cli serve``).

Exit code 0 means every replay expectation passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tram_depot_feats.replay_verify import (  # noqa: E402
    DEFAULT_REPLAY_PATH,
    verify_replay_file,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify track-baseline replay frames and alerts via HTTP")
    parser.add_argument("--replay-file", default=str(DEFAULT_REPLAY_PATH))
    parser.add_argument("--base-url", default=None, help="Running API base URL; default starts an in-process server")
    parser.add_argument("--quiet", action="store_true", help="Only print the summary line on success")
    args = parser.parse_args(argv)

    report = verify_replay_file(args.replay_file, base_url=args.base_url)
    if args.quiet and report["ok"]:
        print(
            f"REPLAY OK batch={report['batch_id']} checks={report['passed_checks']}/{report['total_checks']} "
            f"frames={len(report['frames'])} drift_cases={len(report['drift_cases'])} "
            f"alerts={len(report['alert_codes'])}"
        )
        return 0

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["ok"]:
        print("\nFAILED CHECKS:", file=sys.stderr)
        for check in report["failed_checks"]:
            print(
                f"- [{check['stage']}] {check['case_id']}: {check['detail']}",
                file=sys.stderr,
            )
        return 1
    print(
        f"\nREPLAY OK: {report['passed_checks']}/{report['total_checks']} checks passed; "
        f"{len(report['alert_codes'])} alert codes observed.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
