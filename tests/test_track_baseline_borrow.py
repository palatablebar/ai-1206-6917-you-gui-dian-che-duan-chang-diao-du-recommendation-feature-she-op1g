"""Unit tests for per-track baseline fitting, channel-aware yard borrowing,
causal/contract selection, immediate invalidation, and symmetric drift alerts."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tram_depot_feats.track_baseline_borrow import (
    NoEligibleBaselineError,
    TrackBaselinePolicy,
    TrackBaselineRegistry,
    build_track_baseline_snapshot,
    evaluate_baseline_drift,
    resolve_track_blend,
)
from tram_depot_feats.wal_store import TramWalStore


ROOT = Path(__file__).resolve().parents[1]


def _records() -> list[dict]:
    """Two sparse tracks with very different posted speed limits."""
    return [
        {"tram_id": "1", "track_id": "T-01", "event_ts": "2026-12-05T04:10:00Z",
         "headway_sec": 300.0, "dwell_sec": 45.0, "turnaround_sec": 240.0, "speed_limit_kph": 35.0},
        {"tram_id": "2", "track_id": "T-01", "event_ts": "2026-12-05T04:15:30Z",
         "headway_sec": 330.0, "dwell_sec": 50.0, "turnaround_sec": 265.0, "speed_limit_kph": 35.0},
        {"tram_id": "3", "track_id": "T-02", "event_ts": "2026-12-05T04:21:00Z",
         "headway_sec": 315.0, "dwell_sec": 42.0, "turnaround_sec": 250.0, "speed_limit_kph": 40.0},
        {"tram_id": "4", "track_id": "T-02", "event_ts": "2026-12-05T04:27:00Z",
         "headway_sec": 360.0, "dwell_sec": 55.0, "turnaround_sec": 285.0, "speed_limit_kph": 40.0},
        {"tram_id": "5", "track_id": "T-03", "event_ts": "2026-12-05T04:32:00Z",
         "headway_sec": 295.0, "dwell_sec": 38.0, "turnaround_sec": 220.0, "speed_limit_kph": 25.0},
        {"tram_id": "6", "track_id": "T-03", "event_ts": "2026-12-05T04:38:00Z",
         "headway_sec": 345.0, "dwell_sec": 48.0, "turnaround_sec": 270.0, "speed_limit_kph": 25.0},
    ]


class TestTrackBaselineBorrow(unittest.TestCase):
    """Core borrowing policy and selection invariants."""

    def setUp(self) -> None:
        self.policy = TrackBaselinePolicy.from_mapping(
            json.loads((ROOT / "configs" / "tram_feature_policy.json").read_text())["track_baseline"]
        )
        self.snapshot = build_track_baseline_snapshot(
            snapshot_id="snap",
            records=_records(),
            fit_cutoff_ts="2026-12-05T06:00:00Z",
            config_hash="h-v1",
            policy=self.policy,
            seq=1,
        )
        self.registry = TrackBaselineRegistry(policy=self.policy)
        self.registry.register(self.snapshot, persist=False)

    def test_sparse_tracks_borrow_headway_but_keep_speed_limit_gaps(self) -> None:
        for track, limit in (("T-01", 35.0), ("T-02", 40.0), ("T-03", 25.0)):
            sel = self.registry.select(
                track_id=track,
                decision_ts="2026-12-06T07:30:00Z",
                config_hash="h-v1",
            )
            speed = sel.channels["speed_limit_kph"]
            self.assertEqual(speed.blended_mean, limit, msg=track)
            self.assertEqual(speed.decision, "STRUCTURAL_PRESERVED")
            self.assertEqual(speed.track_weight, 1.0)
            self.assertEqual(speed.yard_weight, 0.0)
            self.assertEqual(sel.strategy, "YARD_SHRUNK")

        # The yard speed mean is diluted (~33.3); structural preservation must
        # keep T-03 at 25 and T-02 at 40 instead of pulling both toward the yard.
        yard_speed_mean = self.snapshot.yard_channels["speed_limit_kph"].mean
        self.assertAlmostEqual(yard_speed_mean, (35 + 35 + 40 + 40 + 25 + 25) / 6, places=6)
        t03 = self.registry.select("T-03", "2026-12-06T07:30:00Z", "h-v1")
        self.assertNotAlmostEqual(t03.channels["speed_limit_kph"].blended_mean, yard_speed_mean, delta=2.0)

        # Observational headway is credibility-shrunk: blend lies between local
        # track mean and yard mean and is dominated by the yard for n=2.
        t01_hw = t01 = self.registry.select("T-01", "2026-12-06T07:30:00Z", "h-v1").channels["headway_sec"]
        self.assertEqual(t01_hw.decision, "CREDIBILITY_SHRINK")
        self.assertLess(t01_hw.track_weight, 0.25)
        self.assertGreater(t01_hw.yard_weight, 0.75)
        self.assertAlmostEqual(
            t01_hw.blended_mean,
            t01_hw.track_weight * 315.0 + t01_hw.yard_weight * t01_hw.yard_mean,
            places=6,
        )
        self.assertGreater(t01_hw.blended_mean, 315.0)  # yard mean 320 > local 315

    def test_well_sampled_track_is_track_local(self) -> None:
        records = list(_records())
        for i in range(16):
            records.append(
                {
                    "tram_id": f"H{i}",
                    "track_id": "T-07",
                    "event_ts": f"2026-12-05T{6 + i // 6:02d}:{(i % 6) * 10:02d}:00Z",
                    "headway_sec": 320.0 + i,
                    "dwell_sec": 46.0,
                    "turnaround_sec": 255.0,
                    "speed_limit_kph": 45.0,
                }
            )
        snap = build_track_baseline_snapshot(
            snapshot_id="heavy", records=records, fit_cutoff_ts="2026-12-05T12:00:00Z",
            config_hash="h-v1", policy=self.policy, seq=2,
        )
        model, blends, strategy = resolve_track_blend(snap, "T-07", self.policy)
        self.assertEqual(strategy, "TRACK_LOCAL")
        self.assertGreaterEqual(blends["headway_sec"].track_weight, 0.6)
        self.assertEqual(blends["speed_limit_kph"].blended_mean, 45.0)
        self.assertEqual(model.channels["headway_sec"].mean, blends["headway_sec"].blended_mean)

    def test_unknown_track_falls_back_to_yard_pool(self) -> None:
        sel = self.registry.select("T-99", "2026-12-06T07:30:00Z", "h-v1")
        self.assertEqual(sel.strategy, "YARD_FALLBACK")
        hw = sel.channels["headway_sec"]
        self.assertEqual(hw.decision, "YARD_PRIOR_FALLBACK")
        self.assertEqual(hw.blended_mean, self.snapshot.yard_channels["headway_sec"].mean)
        self.assertEqual(hw.track_weight, 0.0)

    def test_future_cutoff_snapshot_is_never_selected(self) -> None:
        future = build_track_baseline_snapshot(
            snapshot_id="future",
            records=[
                {"track_id": "T-03", "event_ts": "2026-12-07T08:00:00Z",
                 "headway_sec": 520.0, "dwell_sec": 60.0, "turnaround_sec": 300.0,
                 "speed_limit_kph": 15.0},
            ],
            fit_cutoff_ts="2026-12-08T00:00:00Z",
            config_hash="h-v1", policy=self.policy, seq=2,
        )
        self.registry.register(future, persist=False)
        sel = self.registry.select("T-03", "2026-12-06T07:30:00Z", "h-v1")
        self.assertEqual(sel.snapshot_id, "snap")
        reasons = {c["snapshot_id"]: c["reason"] for c in sel.excluded_candidates}
        self.assertEqual(reasons["future"], "FUTURE_CUTOFF")
        # The future snapshot's diluted speed (15) must not leak into the frame.
        self.assertEqual(sel.channels["speed_limit_kph"].blended_mean, 25.0)

    def test_cutoff_equal_to_decision_is_allowed(self) -> None:
        sel = self.registry.select("T-01", "2026-12-05T06:00:00Z", "h-v1")
        self.assertEqual(sel.status, "SELECTED")
        self.assertEqual(sel.snapshot_id, "snap")

    def test_newest_eligible_cutoff_wins(self) -> None:
        newer = build_track_baseline_snapshot(
            snapshot_id="newer", records=_records(),
            fit_cutoff_ts="2026-12-05T11:00:00Z",
            config_hash="h-v1", policy=self.policy, seq=2,
        )
        self.registry.register(newer, persist=False)
        sel = self.registry.select("T-01", "2026-12-06T07:30:00Z", "h-v1")
        self.assertEqual(sel.snapshot_id, "newer")

    def test_contract_hash_mismatch_rejects_and_change_invalidates_immediately(self) -> None:
        with self.assertRaises(NoEligibleBaselineError) as ctx:
            self.registry.select("T-01", "2026-12-06T07:30:00Z", config_hash="h-v2")
        reasons = {c["snapshot_id"]: c["reason"] for c in ctx.exception.selection.excluded_candidates}
        self.assertEqual(reasons["snap"], "CONTRACT_HASH_MISMATCH")

        result = self.registry.invalidate_for_contract_change("h-v2", previous_hash="h-v1")
        self.assertEqual(result["invalidated_count"], 1)
        self.assertNotIn("snap", self.registry.active_snapshot_ids)
        self.assertIn("snap", self.registry.invalidated_snapshot_ids)

        with self.assertRaises(NoEligibleBaselineError) as ctx2:
            self.registry.select("T-01", "2026-12-06T07:30:00Z", config_hash="h-v2")
        reasons2 = {c["snapshot_id"]: c["reason"] for c in ctx2.exception.selection.excluded_candidates}
        self.assertEqual(reasons2["snap"], "INVALIDATED_CONTRACT")

        # A fresh snapshot bound to the new hash serves frames immediately.
        refreshed = build_track_baseline_snapshot(
            snapshot_id="snap-v2", records=_records(),
            fit_cutoff_ts="2026-12-05T06:00:00Z", config_hash="h-v2",
            contract_version=2, policy=self.policy, seq=3,
        )
        self.registry.register(refreshed, persist=False)
        sel = self.registry.select("T-01", "2026-12-06T07:30:00Z", "h-v2")
        self.assertEqual(sel.snapshot_id, "snap-v2")


class TestBaselineDriftSymmetry(unittest.TestCase):
    """Drift must reuse the frame-selected baseline and alert both directions."""

    def _selection_dict(self, track: str) -> dict:
        policy = TrackBaselinePolicy()
        snap = build_track_baseline_snapshot(
            snapshot_id="drift-snap", records=_records(),
            fit_cutoff_ts="2026-12-05T06:00:00Z", config_hash="h", policy=policy,
        )
        reg = TrackBaselineRegistry(policy=policy)
        reg.register(snap, persist=False)
        return reg.select(track, "2026-12-06T07:30:00Z", "h").to_dict()

    def test_stable_window_ok_constant_shifts_alert_both_directions(self) -> None:
        t01 = self._selection_dict("T-01")
        t02 = self._selection_dict("T-02")
        t03 = self._selection_dict("T-03")
        cases = [
            {"case_id": "stable", "frame": {"track_baseline": t01},
             "actual_values": {"headway_sec": [300.0, 312.0, 318.0, 325.0, 330.0, 338.0]}},
            {"case_id": "up_constant", "frame": {"track_baseline": t02},
             "actual_values": {"headway_sec": [460.0] * 6}},
            {"case_id": "down_constant", "frame": {"track_baseline": t03},
             "actual_values": {"headway_sec": [170.0] * 6}},
        ]
        report = evaluate_baseline_drift(cases, policy=TrackBaselinePolicy())
        by_id = {c.case_id: c for c in report.case_reports}
        self.assertEqual(by_id["stable"].status, "OK")
        self.assertEqual(by_id["up_constant"].status, "ALERT")
        self.assertEqual(by_id["down_constant"].status, "ALERT")
        alerts = list(report.alerts)
        self.assertTrue(any("BASELINE_SHIFT_ALERT_UP:headway_sec" in a for a in alerts))
        self.assertTrue(any("BASELINE_SHIFT_ALERT_DOWN:headway_sec" in a for a in alerts))
        # Every report proves it reused the frame-selected snapshot id.
        for case in report.case_reports:
            self.assertTrue(case.reused_frame_selection)
            self.assertEqual(case.snapshot_id, "drift-snap")
        self.assertEqual(report.alert_case_count, 2)

    def test_missing_frame_selection_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_baseline_drift(
                [{"case_id": "bad", "actual_values": {"headway_sec": [1.0, 2.0, 3.0, 4.0]}}],
                policy=TrackBaselinePolicy(),
            )

    def test_snapshot_id_mismatch_is_alerted(self) -> None:
        sel = self._selection_dict("T-01")
        report = evaluate_baseline_drift(
            [
                {
                    "case_id": "mismatch",
                    "frame": {"track_baseline": sel},
                    "expected_snapshot_id": "someone-else",
                    "actual_values": {"headway_sec": [320.0] * 6},
                }
            ],
            policy=TrackBaselinePolicy(),
        )
        case = report.case_reports[0]
        self.assertFalse(case.expected_snapshot_match)
        self.assertEqual(case.status, "ALERT")
        self.assertTrue(any("BASELINE_SNAPSHOT_MISMATCH" in a for a in case.alerts))


class TestBaselineSnapshotPersistence(unittest.TestCase):
    """Snapshots survive hub/registry restarts through the SQLite WAL store."""

    def test_snapshot_roundtrip_and_invalidation_tombstone(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "wal.sqlite3"
            wal = TramWalStore(db_path=db)
            policy = TrackBaselinePolicy()
            reg1 = TrackBaselineRegistry(policy=policy, wal_store=wal)
            snap = build_track_baseline_snapshot(
                snapshot_id="persisted", records=_records(),
                fit_cutoff_ts="2026-12-05T06:00:00Z", config_hash="h1", policy=policy,
                seq=1,
            )
            reg1.register(snap)
            self.assertEqual(reg1.select("T-03", "2026-12-06T07:30:00Z", "h1").snapshot_id, "persisted")

            reg2 = TrackBaselineRegistry(policy=policy, wal_store=TramWalStore(db_path=db))
            self.assertIn("persisted", reg2.active_snapshot_ids)
            sel = reg2.select("T-03", "2026-12-06T07:30:00Z", "h1")
            self.assertEqual(sel.channels["speed_limit_kph"].blended_mean, 25.0)

            reg2.invalidate_for_contract_change("h2")
            reg3 = TrackBaselineRegistry(policy=policy, wal_store=TramWalStore(db_path=db))
            self.assertNotIn("persisted", reg3.active_snapshot_ids)
            self.assertIn("persisted", reg3.invalidated_snapshot_ids)


if __name__ == "__main__":
    unittest.main()
