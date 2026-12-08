"""Same-batch replay verifier for feature frames and baseline drift alerts.

The replay batch (``sample_data/track_baseline_replay.json``) is the single source
of truth for an end-to-end cross-check:

* every frame case is POSTed to ``/api/features/frame`` (over real HTTP or through
  a hub-backed client with identical route semantics) and its selected track
  baseline, causal cutoff, borrowing weights, and standardized values are checked;
* every drift case is POSTed to ``/api/drift/baseline-evaluate`` carrying the exact
  frame response returned by the interface, so drift evaluation literally reuses
  the baseline selected at frame output;
* the contract scenario upgrades the active contract, proves old training snapshots
  are immediately invalidated, observes the blocked frame (409), refits under the
  new hash, and confirms frames serve the new snapshot.

The runner is deterministic and dependency-free (stdlib urllib only).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tram_depot_feats.http_server import create_http_server
from tram_depot_feats.feature_hub import TramFeatureHub
from tram_depot_feats.track_baseline_borrow import NoEligibleBaselineError


_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_PATH = _REPO_ROOT / "sample_data" / "track_baseline_replay.json"
DEFAULT_POLICY_PATH = _REPO_ROOT / "configs" / "tram_feature_policy.json"
DEFAULT_BASELINE_PATH = _REPO_ROOT / "configs" / "depot_baseline_stats.json"

_MISSING = object()


def load_replay_file(path: str | Path = DEFAULT_REPLAY_PATH) -> dict[str, Any]:
    """Load and JSON-parse the replay batch."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_records(spec: Mapping[str, Any], replay: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve a snapshot's records from inline ``records`` or a top-level ``records_from`` key."""
    if isinstance(spec.get("records"), list):
        return list(spec["records"])
    key = spec.get("records_from")
    if key:
        records = replay.get(str(key))
        if isinstance(records, list):
            return list(records)
    raise ValueError(f"snapshot {spec.get('snapshot_id')!r} has no resolvable records")


def get_path(obj: Any, dotted: str) -> Any:
    """Navigate a dotted path (list indices supported as numeric tokens)."""
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, Mapping):
            if part not in cur:
                return _MISSING
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
            except (TypeError, ValueError):
                return _MISSING
            if idx < 0 or idx >= len(cur):
                return _MISSING
            cur = cur[idx]
        else:
            return _MISSING
    return cur


def values_match(expected: Any, actual: Any) -> tuple[bool, str]:
    """Compare expectation values, supporting ``{"$near": x, "tol": d}`` markers."""
    if isinstance(expected, Mapping) and "$near" in expected:
        target = float(expected["$near"])
        tol = float(expected.get("tol", 1e-6))
        try:
            actual_num = float(actual)
        except (TypeError, ValueError):
            return False, f"expected numeric near {target}, got {actual!r}"
        if abs(actual_num - target) <= tol:
            return True, f"{actual_num!r} ~ {target!r} (tol={tol})"
        return False, f"{actual_num!r} not within {tol} of {target!r}"
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (expected == actual), f"expected {expected!r}, got {actual!r}"
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(actual, bool):
            return False, f"expected numeric {expected!r}, got bool {actual!r}"
        tol = 1e-7 * max(1.0, abs(float(expected)), abs(float(actual)))
        if abs(float(actual) - float(expected)) <= tol:
            return True, f"{actual!r} == {expected!r}"
        return False, f"{actual!r} != {expected!r} (tol={tol})"
    if expected == actual:
        return True, f"{actual!r} == {expected!r}"
    return False, f"expected {expected!r}, got {actual!r}"


class CheckRecorder:
    """Collects pass/fail checks with stable ids."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self._counter = 0

    def record(
        self,
        stage: str,
        case_id: str,
        passed: bool,
        detail: str,
        check_id: str | None = None,
    ) -> bool:
        self._counter += 1
        self.checks.append(
            {
                "check_id": check_id or f"CHK-{self._counter:04d}",
                "stage": stage,
                "case_id": case_id,
                "passed": bool(passed),
                "detail": detail,
            }
        )
        return bool(passed)

    def check_path(self, stage: str, case_id: str, payload: Mapping[str, Any], path: str, expected: Any) -> bool:
        actual = get_path(payload, path)
        if actual is _MISSING:
            return self.record(stage, case_id, False, f"path {path!r} missing in response")
        ok, detail = values_match(expected, actual)
        return self.record(stage, case_id, ok, f"{path}: {detail}")


class HttpClient:
    """Minimal JSON HTTP client used by the replay verifier."""

    def __init__(self, base_url: str, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method=method,
        )
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return int(resp.status), json.loads(raw) if raw else {}
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            try:
                payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                payload = {"error": raw}
            return int(exc.code), payload


class HubClient:
    """In-process client reproducing the HTTP route semantics against a hub."""

    def __init__(self, hub: TramFeatureHub) -> None:
        self.hub = hub

    def request(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        body = body or {}
        try:
            if method == "GET" and path == "/api/contract/active":
                active = self.hub.contract_vault.get_active_contract()
                return 200, {
                    "active_contract": active.to_dict(),
                    "versions": [v.to_dict() for v in self.hub.contract_vault.list_versions()],
                }
            if method == "GET" and path == "/api/baselines":
                return 200, self.hub.list_track_baselines()
            if method == "POST" and path == "/api/features/frame":
                return 200, self.hub.assemble_frame(dict(body))
            if method == "POST" and path == "/api/baselines/fit":
                return (
                    200,
                    self.hub.fit_track_baselines(
                        records=body.get("records") or [],
                        fit_cutoff_ts=body.get("fit_cutoff_ts"),
                        snapshot_id=body.get("snapshot_id"),
                    ),
                )
            if method == "POST" and path == "/api/baselines/select":
                return 200, self.hub.select_track_baseline(
                    track_id=str(body.get("track_id") or body.get("depot_track")),
                    decision_ts=body.get("decision_ts"),
                    snapshot_id=body.get("snapshot_id"),
                )
            if method == "POST" and path == "/api/drift/baseline-evaluate":
                return 200, self.hub.evaluate_track_baseline_drift(body.get("cases") or [])
            if method == "POST" and path == "/api/contract/upgrade":
                return (
                    200,
                    self.hub.upgrade_contract(
                        expected_version=int(body["expected_version"]),
                        schema_family=str(body.get("schema_family", "v3")),
                        payload=body.get("payload") or {},
                        dag_edges=body.get("dag_edges") or {"depot_stream_guard": []},
                        actor=str(body.get("actor", "replay")),
                        note=str(body.get("note", "replay upgrade")),
                    ),
                )
            if method == "POST" and path == "/api/contract/rollback":
                return (
                    200,
                    self.hub.rollback_contract(
                        target_version=int(body["target_version"]),
                        expected_version=int(body["expected_version"]),
                        actor=str(body.get("actor", "replay")),
                        note=str(body.get("note", "replay rollback")),
                    ),
                )
        except NoEligibleBaselineError as exc:
            return 409, {
                "error": str(exc),
                "code": "NO_USABLE_BASELINE",
                "selection": exc.selection.to_dict(),
            }
        except Exception as exc:  # mirror the HTTP handler's error envelope
            return 400, {"error": str(exc)}
        return 404, {"error": f"unknown route: {path}"}


def start_inproc_server(
    hub: TramFeatureHub,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[Any, threading.Thread, str]:
    """Start the real HTTP API on an ephemeral port in a daemon thread."""
    server = create_http_server(hub, host=host, port=port)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, name="replay-http", daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{actual_port}"


def stop_inproc_server(server: Any, thread: threading.Thread) -> None:
    """Shut down a replay HTTP server and join its thread."""
    try:
        server.shutdown()
    finally:
        server.server_close()
        thread.join(timeout=3)


def _find_candidate(selection: Mapping[str, Any], snapshot_id: str) -> Mapping[str, Any] | None:
    for group in ("excluded_candidates", "eligible_candidates"):
        for cand in selection.get(group) or []:
            if isinstance(cand, Mapping) and cand.get("snapshot_id") == snapshot_id:
                return cand
    return None


def run_contract_scenario(
    client: Any,
    scenario: Mapping[str, Any],
    replay: Mapping[str, Any],
    frames: Mapping[str, dict[str, Any] | None],
    recorder: CheckRecorder,
) -> dict[str, Any]:
    """Execute the contract-version invalidation segment of the replay batch."""
    cid = "contract_scenario"
    result: dict[str, Any] = {"steps": []}
    upgrade_spec = scenario.get("upgrade") or {}

    status, active_resp = client.request("GET", "/api/contract/active")
    recorder.record(cid, cid, status == 200, f"GET /api/contract/active -> {status}")
    active = active_resp.get("active_contract") or {}
    expected_version = active.get("version")

    upgrade_body = {
        "expected_version": upgrade_spec.get("expected_version", expected_version),
        "schema_family": upgrade_spec.get("schema_family", "v3"),
        "payload": upgrade_spec.get("payload") or {"release": "replay-contract-rev"},
        "dag_edges": upgrade_spec.get("dag_edges") or active.get("dag_edges") or {"depot_stream_guard": []},
        "actor": "replay_verifier",
        "note": upgrade_spec.get("note", "replay contract 换版"),
    }
    status, upgrade_resp = client.request("POST", "/api/contract/upgrade", upgrade_body)
    recorder.record(
        cid,
        cid,
        status == 200 and upgrade_resp.get("active_version") == (expected_version or 0) + 1,
        f"contract upgrade -> {status}: {json.dumps(upgrade_resp, ensure_ascii=False)[:300]}",
    )
    result["upgrade"] = upgrade_resp
    new_hash = upgrade_resp.get("new_config_hash")

    old_id = str(scenario.get("old_snapshot_id") or "")
    status, baselines_resp = client.request("GET", "/api/baselines")
    old_rows = [s for s in baselines_resp.get("snapshots", []) if s.get("snapshot_id") == old_id]
    old_status = old_rows[0].get("status") if old_rows else None
    recorder.record(
        cid,
        old_id,
        status == 200 and old_status == "INVALIDATED_CONTRACT",
        f"old snapshot {old_id} status={old_status!r} (expected INVALIDATED_CONTRACT)",
    )
    result["old_snapshot_status"] = old_status

    frame_case_id = str(scenario.get("frame_case_id") or "")
    frame_spec = next((f for f in replay.get("frames", []) if f.get("case_id") == frame_case_id), None)
    frame_request = (frame_spec or {}).get("request") or {}
    err_expect = scenario.get("frame_error") or {}
    status, err_resp = client.request("POST", "/api/features/frame", frame_request)
    expected_status = int(err_expect.get("http_status", 409))
    code_ok = err_resp.get("code") == err_expect.get("code", "NO_USABLE_BASELINE")
    selection = err_resp.get("selection") or {}
    old_excluded = _find_candidate(selection, old_id) if isinstance(selection, Mapping) else None
    exclusion_ok = bool(old_excluded and old_excluded.get("reason") == "INVALIDATED_CONTRACT")
    not_selected = selection.get("snapshot_id") is None or selection.get("snapshot_id") != old_id
    recorder.record(
        cid,
        frame_case_id,
        status == expected_status and code_ok and exclusion_ok and not_selected,
        f"post-upgrade frame -> http={status} code={err_resp.get('code')} "
        f"selection_status={selection.get('status')} old_excluded={old_excluded}",
    )
    result["blocked_frame"] = {"http_status": status, "response": err_resp}

    refit_spec = scenario.get("refit") or {}
    if refit_spec:
        refit_body = {
            "snapshot_id": refit_spec.get("snapshot_id"),
            "fit_cutoff_ts": refit_spec.get("fit_cutoff_ts"),
            "records": resolve_records(refit_spec, replay),
        }
        status, refit_resp = client.request("POST", "/api/baselines/fit", refit_body)
        refit_hash = (refit_resp.get("snapshot") or {}).get("config_hash")
        hash_ok = refit_hash == new_hash
        recorder.record(
            cid,
            str(refit_spec.get("snapshot_id")),
            status == 200 and hash_ok,
            f"refit under new contract -> http={status} hash_match={hash_ok}",
        )
        result["refit"] = refit_resp

        status, frame_resp = client.request("POST", "/api/features/frame", frame_request)
        after = scenario.get("frame_after_refit") or {}
        expected_sid = after.get("expect_selected_snapshot") or refit_spec.get("snapshot_id")
        actual_sid = (frame_resp.get("track_baseline") or {}).get("snapshot_id") if status == 200 else None
        recorder.record(
            cid,
            frame_case_id,
            status == 200 and actual_sid == expected_sid,
            f"post-refit frame -> http={status} selected={actual_sid!r} expected={expected_sid!r}",
        )
        result["frame_after_refit"] = {"http_status": status, "snapshot_id": actual_sid}

    return result


def run_replay_batch(client: Any, replay: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the complete replay batch against a route-compatible client."""
    recorder = CheckRecorder()
    batch_id = str(replay.get("batch_id") or "replay-batch")
    frames: dict[str, dict[str, Any] | None] = {}
    frame_summaries: list[dict[str, Any]] = []

    # 1) Register every baseline snapshot in the batch (causal + future-cutoff).
    for spec in replay.get("baseline_snapshots", []) or []:
        sid = str(spec["snapshot_id"])
        body = {
            "snapshot_id": sid,
            "fit_cutoff_ts": spec["fit_cutoff_ts"],
            "records": resolve_records(spec, replay),
        }
        status, resp = client.request("POST", "/api/baselines/fit", body)
        ok = status == 200 and (resp.get("snapshot") or {}).get("snapshot_id") == sid
        recorder.record(
            "baseline_fit",
            sid,
            ok,
            f"POST /api/baselines/fit -> {status} "
            f"cutoff={(resp.get('snapshot') or {}).get('fit_cutoff_iso')}",
        )

    # 2) Frame cases through the interface; verify selected baselines and values.
    for fc in replay.get("frames", []) or []:
        case_id = str(fc["case_id"])
        expect = fc.get("expect") or {}
        status, resp = client.request("POST", "/api/features/frame", fc.get("request") or {})
        expected_status = int(expect.get("http_status", 200))
        status_ok = recorder.record(
            "frame",
            case_id,
            status == expected_status,
            f"POST /api/features/frame -> http={status} (expected {expected_status})",
        )
        if status != 200:
            frames[case_id] = None
            frame_summaries.append({"case_id": case_id, "http_status": status, "error": resp})
            continue
        frames[case_id] = resp
        tb = resp.get("track_baseline") or {}
        frame_summaries.append(
            {
                "case_id": case_id,
                "http_status": status,
                "snapshot_id": tb.get("snapshot_id"),
                "strategy": tb.get("strategy"),
                "status": tb.get("status"),
            }
        )
        if "selected_snapshot" in expect:
            recorder.check_path(
                "frame", case_id, resp, "track_baseline.snapshot_id", expect["selected_snapshot"]
            )
        for path, expected in (expect.get("paths") or {}).items():
            recorder.check_path("frame", case_id, resp, path, expected)
        for excluded in expect.get("excluded", []) or []:
            cand = _find_candidate(tb, str(excluded["snapshot_id"]))
            ok = cand is not None and cand.get("reason") == excluded.get("reason")
            recorder.record(
                "frame_excluded",
                case_id,
                ok,
                f"excluded candidate {excluded.get('snapshot_id')} "
                f"reason={ (cand or {}).get('reason') if cand else None!r} "
                f"expected={excluded.get('reason')!r}",
            )
        for forbidden in expect.get("must_not_select", []) or []:
            ok = tb.get("snapshot_id") != forbidden
            recorder.record(
                "frame_selection",
                case_id,
                ok,
                f"selected snapshot {tb.get('snapshot_id')!r} must not be {forbidden!r}",
            )

    # 3) Drift cases: attach the exact interface-returned frame to each case and
    #    evaluate all drift cases in one /api/drift/baseline-evaluate call.
    drift_cases = replay.get("drift_cases", []) or []
    drift_body_cases: list[dict[str, Any]] = []
    for dc in drift_cases:
        case_body = {k: v for k, v in dc.items() if k not in ("frame_case_id", "expect")}
        case_body["frame"] = frames.get(str(dc.get("frame_case_id")))
        drift_body_cases.append(case_body)

    drift_report: dict[str, Any] = {}
    drift_summaries: list[dict[str, Any]] = []
    alert_codes: list[str] = []
    if drift_body_cases:
        status, drift_resp = client.request(
            "POST", "/api/drift/baseline-evaluate", {"cases": drift_body_cases}
        )
        recorder.record(
            "drift",
            "batch",
            status == 200 and isinstance(drift_resp, Mapping),
            f"POST /api/drift/baseline-evaluate -> {status}",
        )
        drift_report = drift_resp if status == 200 else {"error": drift_resp}
        by_id = {r.get("case_id"): r for r in drift_report.get("case_reports", [])}
        alert_codes = list(drift_report.get("alerts") or [])
        for dc in drift_cases:
            case_id = str(dc["case_id"])
            rep = by_id.get(case_id)
            if rep is None:
                recorder.record("drift", case_id, False, "missing case report")
                continue
            drift_summaries.append(
                {
                    "case_id": case_id,
                    "status": rep.get("status"),
                    "snapshot_id": rep.get("snapshot_id"),
                    "alerts": rep.get("alerts"),
                }
            )
            exp = dc.get("expect") or {}
            if "status" in exp:
                recorder.record(
                    "drift_status",
                    case_id,
                    rep.get("status") == exp["status"],
                    f"case status={rep.get('status')!r} expected={exp['status']!r}",
                )
            if "snapshot_id" in exp:
                recorder.record(
                    "drift_baseline",
                    case_id,
                    rep.get("snapshot_id") == exp["snapshot_id"],
                    f"drift used snapshot={rep.get('snapshot_id')!r} expected={exp['snapshot_id']!r}",
                )
            for code in exp.get("alerts_contain", []) or []:
                ok = any(code in str(a) for a in rep.get("alerts", []))
                recorder.record(
                    "drift_alert",
                    case_id,
                    ok,
                    f"expected alert containing {code!r}; actual={rep.get('alerts')}",
                )
            for code in exp.get("alerts_not_contain", []) or []:
                ok = not any(code in str(a) for a in rep.get("alerts", []))
                recorder.record(
                    "drift_alert",
                    case_id,
                    ok,
                    f"alert {code!r} must not fire; actual={rep.get('alerts')}",
                )
            for channel, chexp in (exp.get("channels") or {}).items():
                chr_rep = next(
                    (r for r in rep.get("channel_reports", []) if r.get("channel") == channel),
                    None,
                )
                if chr_rep is None:
                    recorder.record("drift_channel", case_id, False, f"channel {channel} missing")
                    continue
                for key, expected in chexp.items():
                    actual = chr_rep.get(key)
                    if key == "shift_z_near":
                        ok, detail = values_match({"$near": expected, "tol": chexp.get("z_tol", 0.2)}, chr_rep.get("shift_z"))
                    else:
                        ok, detail = values_match(expected, actual)
                    recorder.record(
                        "drift_channel",
                        case_id,
                        ok,
                        f"{channel}.{key}: {detail}",
                    )

    # 4) Contract 换版 invalidation scenario (old snapshots die immediately).
    contract_result: dict[str, Any] | None = None
    if replay.get("contract_scenario"):
        contract_result = run_contract_scenario(
            client, replay["contract_scenario"], replay, frames, recorder
        )

    ok = all(c["passed"] for c in recorder.checks)
    return {
        "batch_id": batch_id,
        "ok": ok,
        "total_checks": len(recorder.checks),
        "passed_checks": sum(1 for c in recorder.checks if c["passed"]),
        "failed_checks": [c for c in recorder.checks if not c["passed"]],
        "checks": recorder.checks,
        "frames": frame_summaries,
        "drift_cases": drift_summaries,
        "alert_codes": alert_codes,
        "drift_report": drift_report,
        "contract_scenario": contract_result,
    }


def verify_replay_over_http(base_url: str, replay: Mapping[str, Any]) -> dict[str, Any]:
    """Run the batch against a running HTTP API."""
    return run_replay_batch(HttpClient(base_url), replay)


def verify_replay_with_hub(hub: TramFeatureHub, replay: Mapping[str, Any]) -> dict[str, Any]:
    """Run the same batch through the hub in-process (route-semantics client)."""
    return run_replay_batch(HubClient(hub), replay)


def build_replay_hub(db_path: str | Path | None = None) -> TramFeatureHub:
    """Build a hub pointed at the repository configs with an isolated SQLite DB."""
    if db_path is None:
        tmp = tempfile.mkdtemp(prefix="tram_replay_")
        db_path = Path(tmp) / "replay.sqlite3"
    return TramFeatureHub(
        db_path=db_path,
        policy_path=DEFAULT_POLICY_PATH,
        baseline_path=DEFAULT_BASELINE_PATH,
    )


def verify_replay_file(
    replay_path: str | Path = DEFAULT_REPLAY_PATH,
    *,
    base_url: str | None = None,
    hub: TramFeatureHub | None = None,
) -> dict[str, Any]:
    """Load a replay file and verify it over HTTP (default: start an in-process server)."""
    replay = load_replay_file(replay_path)
    server = None
    thread = None
    if base_url is None:
        active_hub = hub or build_replay_hub()
        server, thread, base_url = start_inproc_server(active_hub)
    try:
        return verify_replay_over_http(base_url, replay)
    finally:
        if server is not None and thread is not None:
            stop_inproc_server(server, thread)
