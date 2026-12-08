"""Same-batch replay verification through the HTTP API and the hub client.

The single fixture ``sample_data/track_baseline_replay.json`` is replayed once
against the real ``ThreadingHTTPServer`` (frames + drift alerts + contract
invalidation) and once through the in-process hub client, proving the interface
returns exactly the frames and alerts the batch expects.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

from tram_depot_feats.feature_hub import TramFeatureHub
from tram_depot_feats.http_server import create_http_server
from tram_depot_feats.replay_verify import (
    load_replay_file,
    run_replay_batch,
    verify_replay_over_http,
)
from tram_depot_feats.replay_verify import HubClient


ROOT = Path(__file__).resolve().parents[1]
REPLAY_PATH = ROOT / "sample_data" / "track_baseline_replay.json"


def _make_hub(tmpdir: str) -> TramFeatureHub:
    return TramFeatureHub(
        db_path=Path(tmpdir) / "replay.sqlite3",
        policy_path=ROOT / "configs" / "tram_feature_policy.json",
        baseline_path=ROOT / "configs" / "depot_baseline_stats.json",
    )


class TestTrackBaselineReplayBatch(unittest.TestCase):
    """Runs the shared replay batch and cross-checks frames and alerts."""

    def test_replay_batch_over_http_matches_all_expectations(self) -> None:
        replay = load_replay_file(REPLAY_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            hub = _make_hub(tmpdir)
            server = create_http_server(hub, host="127.0.0.1", port=0)
            port = int(server.server_address[1])
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                report = verify_replay_over_http(f"http://127.0.0.1:{port}", replay)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

        if not report["ok"]:
            failures = "\n".join(
                f"- [{c['stage']}] {c['case_id']}: {c['detail']}" for c in report["failed_checks"]
            )
            self.fail(f"replay batch {report['batch_id']} had failures:\n{failures}")

        self.assertEqual(report["total_checks"], report["passed_checks"])
        self.assertEqual(len(report["frames"]), 5)
        self.assertEqual(len(report["drift_cases"]), 4)

        codes = "\n".join(report["alert_codes"])
        self.assertIn("BASELINE_SHIFT_ALERT_UP:headway_sec", codes)
        self.assertIn("BASELINE_SHIFT_ALERT_DOWN:headway_sec", codes)
        self.assertIn("BASELINE_SHIFT_ALERT_UP:dwell_sec", codes)

        contract = report["contract_scenario"]
        self.assertIsNotNone(contract)
        self.assertEqual(contract["old_snapshot_status"], "INVALIDATED_CONTRACT")
        self.assertEqual(contract["blocked_frame"]["http_status"], 409)
        self.assertEqual(
            contract["blocked_frame"]["response"]["code"], "NO_USABLE_BASELINE"
        )
        self.assertEqual(
            contract["frame_after_refit"]["snapshot_id"], "replay_primary_v2"
        )

    def test_same_batch_through_hub_client_is_equivalent(self) -> None:
        replay = load_replay_file(REPLAY_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            hub = _make_hub(tmpdir)
            report = run_replay_batch(HubClient(hub), replay)
        if not report["ok"]:
            failures = "\n".join(
                f"- [{c['stage']}] {c['case_id']}: {c['detail']}" for c in report["failed_checks"]
            )
            self.fail(f"hub-client replay had failures:\n{failures}")
        self.assertTrue(report["ok"])

    def test_replay_fixture_is_valid_json_and_self_contained(self) -> None:
        payload = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(payload["training_records"]), 20)
        self.assertTrue(payload["baseline_snapshots"])
        for frame in payload["frames"]:
            self.assertIn("request", frame)
            self.assertIn("expect", frame)
        for case in payload["drift_cases"]:
            self.assertTrue(case["frame_case_id"])
            self.assertIn("actual_values", case)


if __name__ == "__main__":
    unittest.main()
