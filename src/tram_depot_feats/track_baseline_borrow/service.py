"""Per-track baseline fitting, yard-wide credibility borrowing, and baseline drift.

Invariants enforced here:

1. Causal cutoff: only records with ``event_ts <= fit_cutoff_ts`` are fitted, and
   snapshot selection never returns a snapshot whose training cutoff is later
   than the frame decision time (no feature leakage).
2. Contract binding: every snapshot carries the active ``config_hash``; a contract
   upgrade/rollback immediately invalidates all snapshots bound to the old hash.
3. Channel-aware borrowing: observational channels shrink location toward the yard
   pool by sample credibility; the structural ``speed_limit_kph`` channel keeps the
   track's own posted limit (zero location borrow) so inter-track speed gaps are
   not diluted. Scale (variance) is always stabilized with the yard dispersion.
4. Drift is evaluated against the exact blended baseline selected at frame time
   and alerts on large shifts in *either* direction (signed z-score).
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import threading
from typing import Any, Iterable, Mapping, Sequence

from tram_depot_feats.headway_welford_stat.contracts import (
    WelfordChannelState,
    WelfordFittedModel,
)
from tram_depot_feats.headway_welford_stat.service import RunningWelfordAccumulator
from tram_depot_feats.tram_drift_probe.service import compute_psi

from tram_depot_feats.track_baseline_borrow.contracts import (
    BaselineDriftCaseReport,
    BaselineDriftReport,
    BaselineSelection,
    BaselineShiftReport,
    ChannelBlend,
    NoEligibleBaselineError,
    TrackBaselinePolicy,
    TrackBaselineSnapshot,
)


def parse_epoch_utc(value: Any) -> tuple[float, str]:
    """Parse an epoch number or ISO-8601 timestamp into ``(epoch_seconds, iso_z)``."""
    if isinstance(value, bool):
        raise ValueError(f"invalid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"non-finite epoch: {value!r}")
        dt = datetime.fromtimestamp(fval, tz=timezone.utc)
        return fval, dt.isoformat().replace("+00:00", "Z")
    text = str(value or "").strip()
    if not text:
        raise ValueError("empty timestamp")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp(), dt.isoformat().replace("+00:00", "Z")


def _finite_float(value: Any) -> float | None:
    """Extract a finite numeric value, treating contract sentinels as missing."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip().lower()
        if not stripped or stripped in {"n/a", "na", "null", "none", "--", "-"}:
            return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num in (-999.0, -9999.0):
        return None
    return num


def _clean_series(values: Sequence[Any]) -> list[float]:
    """Drop non-numeric and sentinel entries from a drift window."""
    cleaned: list[float] = []
    for raw in values:
        num = _finite_float(raw)
        if num is not None:
            cleaned.append(num)
    return cleaned


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Snapshot fitting
# ---------------------------------------------------------------------------


def build_track_baseline_snapshot(
    *,
    snapshot_id: str,
    records: Iterable[Mapping[str, Any]],
    fit_cutoff_ts: Any,
    config_hash: str,
    policy: TrackBaselinePolicy | None = None,
    contract_version: int | None = None,
    seq: int = 0,
    created_at_iso: str | None = None,
) -> TrackBaselineSnapshot:
    """Fit per-track and yard-pooled Welford channel states under the cutoff."""
    cfg = policy or TrackBaselinePolicy()
    names = cfg.feature_names
    cutoff_epoch, cutoff_iso = parse_epoch_utc(fit_cutoff_ts)

    yard_acc = {name: RunningWelfordAccumulator(name=name, eps=cfg.eps) for name in names}
    track_acc: dict[str, dict[str, RunningWelfordAccumulator]] = {}
    track_counts: dict[str, int] = {}

    total_seen = 0
    kept = 0
    skipped_future = 0

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        total_seen += 1
        raw_ts = rec.get("event_ts")
        if raw_ts is None:
            continue
        try:
            evt_epoch, _ = parse_epoch_utc(raw_ts)
        except ValueError:
            continue
        if evt_epoch > cutoff_epoch:
            skipped_future += 1
            continue
        kept += 1
        track_id = str(rec.get("track_id") or rec.get("depot_track") or "DEFAULT").strip() or "DEFAULT"
        track_counts[track_id] = track_counts.get(track_id, 0) + 1
        t_acc = track_acc.setdefault(
            track_id,
            {name: RunningWelfordAccumulator(name=name, eps=cfg.eps) for name in names},
        )
        for name in names:
            val = _finite_float(rec.get(name))
            if val is not None:
                yard_acc[name].update(val)
                t_acc[name].update(val)

    yard_channels = {name: acc.finalize() for name, acc in yard_acc.items()}
    track_channels: dict[str, dict[str, WelfordChannelState]] = {}
    for track_id, accs in track_acc.items():
        track_channels[track_id] = {name: acc.finalize() for name, acc in accs.items()}

    return TrackBaselineSnapshot(
        snapshot_id=str(snapshot_id),
        seq=int(seq),
        fit_cutoff_epoch=cutoff_epoch,
        fit_cutoff_iso=cutoff_iso,
        config_hash=str(config_hash),
        created_at_iso=created_at_iso or _utc_now_iso(),
        total_records_seen=total_seen,
        kept_historical_records=kept,
        skipped_future_records=skipped_future,
        track_record_counts=track_counts,
        yard_channels=yard_channels,
        track_channels=track_channels,
        contract_version=contract_version,
        status="ACTIVE",
    )


# ---------------------------------------------------------------------------
# Channel-aware borrowing / shrinkage
# ---------------------------------------------------------------------------


def blend_channel(
    channel: str,
    local: WelfordChannelState | None,
    yard: WelfordChannelState | None,
    policy: TrackBaselinePolicy,
) -> ChannelBlend:
    """Blend one track channel with the yard prior using credibility weights."""
    n_local = int(local.count) if local is not None else 0
    n_yard = int(yard.count) if yard is not None else 0
    local_mean = float(local.mean) if local is not None and n_local > 0 else None
    yard_mean = float(yard.mean) if yard is not None and n_yard > 0 else None
    local_std = float(local.std) if local is not None else 0.0
    yard_std = float(yard.std) if yard is not None else 0.0
    local_var = float(local.variance) if local is not None else 0.0
    yard_var = float(yard.variance) if yard is not None else 0.0
    structural = policy.is_structural(channel)
    role = "structural" if structural else "observational"

    if n_local <= 0:
        return ChannelBlend(
            channel=channel,
            role=role,
            decision="YARD_PRIOR_FALLBACK",
            local_count=0,
            yard_count=n_yard,
            local_mean=None,
            yard_mean=yard_mean,
            local_std=local_std,
            yard_std=yard_std,
            track_weight=0.0,
            yard_weight=1.0,
            scale_yard_weight=1.0,
            blended_mean=yard_mean if yard_mean is not None else 0.0,
            blended_variance=yard_var,
            blended_std=yard_std,
            zero_variance_flag=(yard is None or yard.zero_variance_flag),
        )

    kappa_loc = policy.location_kappa(channel)
    cap = policy.location_cap(channel)
    yard_weight_raw = kappa_loc / (n_local + kappa_loc) if (n_local + kappa_loc) > 0 else 1.0
    yard_weight = min(cap, max(0.0, yard_weight_raw))
    track_weight = 1.0 - yard_weight

    if local_mean is None:
        blended_mean = yard_mean if yard_mean is not None else 0.0
    elif yard_mean is None:
        blended_mean = local_mean
    else:
        blended_mean = track_weight * local_mean + yard_weight * yard_mean

    kappa_var = policy.variance_kappa(channel)
    scale_yard_weight = (
        kappa_var / (n_local + kappa_var) if (n_local + kappa_var) > 0 else 1.0
    )
    scale_yard_weight = min(1.0, max(0.0, scale_yard_weight))
    blended_variance = (1.0 - scale_yard_weight) * local_var + scale_yard_weight * yard_var
    blended_variance = max(0.0, blended_variance)
    blended_std = math.sqrt(blended_variance)
    zero_flag = blended_variance <= (policy.eps * policy.eps) or blended_std <= policy.eps

    if structural and yard_weight <= 1e-12:
        decision = "STRUCTURAL_PRESERVED"
    elif track_weight >= 0.6:
        decision = "TRACK_LOCAL"
    else:
        decision = "CREDIBILITY_SHRINK"

    return ChannelBlend(
        channel=channel,
        role=role,
        decision=decision,
        local_count=n_local,
        yard_count=n_yard,
        local_mean=local_mean,
        yard_mean=yard_mean,
        local_std=local_std,
        yard_std=yard_std,
        track_weight=track_weight,
        yard_weight=yard_weight,
        scale_yard_weight=scale_yard_weight,
        blended_mean=blended_mean,
        blended_variance=blended_variance,
        blended_std=blended_std,
        zero_variance_flag=zero_flag,
    )


def resolve_track_blend(
    snapshot: TrackBaselineSnapshot,
    track_id: str,
    policy: TrackBaselinePolicy,
) -> tuple[WelfordFittedModel, dict[str, ChannelBlend], str]:
    """Produce the blended Welford model and per-channel decisions for one track."""
    track_states = snapshot.track_channels.get(track_id, {})
    blends: dict[str, ChannelBlend] = {}
    channels: dict[str, WelfordChannelState] = {}

    for name in policy.feature_names:
        blend = blend_channel(
            name,
            track_states.get(name),
            snapshot.yard_channels.get(name),
            policy,
        )
        blends[name] = blend
        count = blend.local_count if blend.local_count > 0 else blend.yard_count
        channels[name] = WelfordChannelState(
            name=name,
            count=max(1, count),
            mean=blend.blended_mean,
            m2=blend.blended_variance * max(1, count),
            variance=blend.blended_variance,
            std=blend.blended_std,
            min_val=None,
            max_val=None,
            zero_variance_flag=blend.zero_variance_flag,
        )

    local_records = snapshot.track_record_counts.get(track_id, 0)
    if local_records <= 0:
        strategy = "YARD_FALLBACK"
    elif local_records < policy.min_track_samples:
        strategy = "YARD_SHRUNK"
    else:
        strategy = "TRACK_LOCAL"

    model = WelfordFittedModel(
        fit_cutoff_epoch=snapshot.fit_cutoff_epoch,
        fit_cutoff_iso=snapshot.fit_cutoff_iso,
        config_hash=snapshot.config_hash,
        total_records_seen=snapshot.total_records_seen,
        kept_historical_records=snapshot.kept_historical_records,
        skipped_future_records=snapshot.skipped_future_records,
        eps=policy.eps,
        channels=channels,
    )
    return model, blends, strategy


# ---------------------------------------------------------------------------
# Snapshot registry with causal + contract selection and immediate invalidation
# ---------------------------------------------------------------------------


class TrackBaselineRegistry:
    """In-memory registry of training snapshots with optional WAL persistence."""

    def __init__(
        self,
        policy: TrackBaselinePolicy | None = None,
        wal_store: Any | None = None,
    ) -> None:
        self.policy = policy or TrackBaselinePolicy()
        self._wal = wal_store
        self._snapshots: dict[str, TrackBaselineSnapshot] = {}
        self._invalidated: dict[str, TrackBaselineSnapshot] = {}
        self._seq = 0
        self._lock = threading.RLock()
        if self._wal is not None:
            self.load_persisted()

    # -- persistence ---------------------------------------------------------
    def load_persisted(self) -> int:
        """Reload ACTIVE and invalidated snapshot rows from the WAL store."""
        if self._wal is None or not hasattr(self._wal, "load_baseline_snapshots"):
            return 0
        rows = self._wal.load_baseline_snapshots()
        loaded = 0
        with self._lock:
            for row in rows:
                snap = TrackBaselineSnapshot.from_dict(
                    row["snapshot"], status=str(row.get("status", "ACTIVE"))
                )
                self._seq = max(self._seq, snap.seq)
                if snap.status == "ACTIVE":
                    self._snapshots[snap.snapshot_id] = snap
                else:
                    self._invalidated[snap.snapshot_id] = snap
                loaded += 1
        return loaded

    def _persist(self, snap: TrackBaselineSnapshot) -> None:
        if self._wal is None or not hasattr(self._wal, "save_baseline_snapshot"):
            return
        self._wal.save_baseline_snapshot(
            snapshot_id=snap.snapshot_id,
            fit_cutoff_iso=snap.fit_cutoff_iso,
            config_hash=snap.config_hash,
            contract_version=snap.contract_version,
            status=snap.status,
            snapshot_dict=snap.to_dict(),
        )

    # -- mutation ------------------------------------------------------------
    def register(self, snapshot: TrackBaselineSnapshot, persist: bool = True) -> TrackBaselineSnapshot:
        """Register a fitted snapshot as selectable."""
        with self._lock:
            if snapshot.seq <= 0:
                self._seq += 1
                snapshot = replace_snapshot_seq(snapshot, self._seq)
            self._snapshots[snapshot.snapshot_id] = snapshot
            self._invalidated.pop(snapshot.snapshot_id, None)
            if persist:
                self._persist(snapshot)
            return snapshot

    def fit_snapshot(
        self,
        *,
        snapshot_id: str,
        records: Iterable[Mapping[str, Any]],
        fit_cutoff_ts: Any,
        config_hash: str,
        contract_version: int | None = None,
        policy: TrackBaselinePolicy | None = None,
    ) -> TrackBaselineSnapshot:
        """Fit and register a new snapshot under the given contract hash."""
        with self._lock:
            self._seq += 1
            snap = build_track_baseline_snapshot(
                snapshot_id=snapshot_id,
                records=records,
                fit_cutoff_ts=fit_cutoff_ts,
                config_hash=config_hash,
                policy=policy or self.policy,
                contract_version=contract_version,
                seq=self._seq,
            )
            self._snapshots[snap.snapshot_id] = snap
            self._invalidated.pop(snap.snapshot_id, None)
            self._persist(snap)
            return snap

    def invalidate_for_contract_change(
        self,
        new_config_hash: str,
        previous_hash: str | None = None,
    ) -> dict[str, Any]:
        """Immediately invalidate every active snapshot not bound to the new hash."""
        with self._lock:
            invalidated_ids: list[str] = []
            now = _utc_now_iso()
            for sid in list(self._snapshots.keys()):
                snap = self._snapshots[sid]
                if snap.config_hash == new_config_hash:
                    continue
                dead = TrackBaselineSnapshot(
                    snapshot_id=snap.snapshot_id,
                    seq=snap.seq,
                    fit_cutoff_epoch=snap.fit_cutoff_epoch,
                    fit_cutoff_iso=snap.fit_cutoff_iso,
                    config_hash=snap.config_hash,
                    created_at_iso=snap.created_at_iso,
                    total_records_seen=snap.total_records_seen,
                    kept_historical_records=snap.kept_historical_records,
                    skipped_future_records=snap.skipped_future_records,
                    track_record_counts=dict(snap.track_record_counts),
                    yard_channels=dict(snap.yard_channels),
                    track_channels={t: dict(c) for t, c in snap.track_channels.items()},
                    contract_version=snap.contract_version,
                    status="INVALIDATED_CONTRACT",
                    invalidated_at_iso=now,
                )
                self._invalidated[sid] = dead
                del self._snapshots[sid]
                invalidated_ids.append(sid)
                self._persist(dead)
            if self._wal is not None and hasattr(self._wal, "mark_baseline_snapshots_invalid"):
                self._wal.mark_baseline_snapshots_invalid(new_config_hash=new_config_hash)
            return {
                "invalidated_count": len(invalidated_ids),
                "snapshot_ids": invalidated_ids,
                "new_config_hash": new_config_hash,
                "previous_config_hash": previous_hash,
                "invalidated_at": now,
            }

    # Convention-compatible hook for the contract vault broadcast protocol.
    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        """Invalidate snapshots for a contract mutation; return cleared count."""
        if not new_config_hash:
            return 0
        return int(self.invalidate_for_contract_change(new_config_hash)["invalidated_count"])

    # -- reads ---------------------------------------------------------------
    @property
    def active_snapshot_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._snapshots.keys())

    @property
    def invalidated_snapshot_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._invalidated.keys())

    def list_snapshots(self, include_invalidated: bool = True) -> list[dict[str, Any]]:
        """List active (and optionally invalidated tombstone) snapshots."""
        with self._lock:
            items = [s.to_dict() for s in self._snapshots.values()]
            if include_invalidated:
                items.extend(s.to_dict() for s in self._invalidated.values())
            return items

    def get(self, snapshot_id: str) -> TrackBaselineSnapshot | None:
        with self._lock:
            return self._snapshots.get(snapshot_id) or self._invalidated.get(snapshot_id)

    def select(
        self,
        track_id: str,
        decision_ts: Any,
        config_hash: str | None = None,
        snapshot_id: str | None = None,
        policy: TrackBaselinePolicy | None = None,
    ) -> BaselineSelection:
        """Select the newest causal, contract-bound snapshot for a frame decision."""
        cfg = policy or self.policy
        decision_epoch, decision_iso = parse_epoch_utc(decision_ts)
        track = str(track_id or "DEFAULT").strip() or "DEFAULT"

        with self._lock:
            active = list(self._snapshots.values())
            tombstones = list(self._invalidated.values())

        excluded: list[dict[str, Any]] = []
        eligible: list[TrackBaselineSnapshot] = []

        def _candidate_view(snap: TrackBaselineSnapshot, reason: str | None) -> dict[str, Any]:
            return {
                "snapshot_id": snap.snapshot_id,
                "fit_cutoff_iso": snap.fit_cutoff_iso,
                "fit_cutoff_epoch": snap.fit_cutoff_epoch,
                "config_hash": snap.config_hash,
                "contract_version": snap.contract_version,
                "status": snap.status,
                "seq": snap.seq,
                **({"reason": reason} if reason else {}),
            }

        pool = active + tombstones
        for snap in pool:
            if snapshot_id is not None and snap.snapshot_id != snapshot_id:
                continue
            reason: str | None = None
            if snap.status == "INVALIDATED_CONTRACT":
                reason = "INVALIDATED_CONTRACT"
            elif config_hash is not None and snap.config_hash != config_hash:
                reason = "CONTRACT_HASH_MISMATCH"
            elif snap.fit_cutoff_epoch > decision_epoch:
                reason = "FUTURE_CUTOFF"
            if reason is not None:
                excluded.append(_candidate_view(snap, reason))
            else:
                eligible.append(snap)

        if snapshot_id is not None and not any(
            c["snapshot_id"] == snapshot_id for c in excluded
        ) and not any(s.snapshot_id == snapshot_id for s in eligible):
            excluded.append(
                {
                    "snapshot_id": snapshot_id,
                    "reason": "SNAPSHOT_NOT_FOUND",
                }
            )

        if not eligible:
            selection = BaselineSelection(
                track_id=track,
                decision_ts_iso=decision_iso,
                decision_epoch=decision_epoch,
                config_hash=config_hash,
                status="NO_USABLE_BASELINE",
                strategy=None,
                snapshot_id=None,
                snapshot_cutoff_iso=None,
                snapshot_cutoff_epoch=None,
                contract_version=None,
                channels={},
                model=None,
                eligible_candidates=(),
                excluded_candidates=tuple(excluded),
            )
            raise NoEligibleBaselineError(selection)

        chosen = max(eligible, key=lambda s: (s.fit_cutoff_epoch, s.seq))
        model, blends, strategy = resolve_track_blend(chosen, track, cfg)
        eligible_views = tuple(
            _candidate_view(s, None)
            for s in sorted(eligible, key=lambda s: (s.fit_cutoff_epoch, s.seq), reverse=True)
        )
        return BaselineSelection(
            track_id=track,
            decision_ts_iso=decision_iso,
            decision_epoch=decision_epoch,
            config_hash=config_hash,
            status="SELECTED",
            strategy=strategy,
            snapshot_id=chosen.snapshot_id,
            snapshot_cutoff_iso=chosen.fit_cutoff_iso,
            snapshot_cutoff_epoch=chosen.fit_cutoff_epoch,
            contract_version=chosen.contract_version,
            channels=blends,
            model=model,
            eligible_candidates=eligible_views,
            excluded_candidates=tuple(excluded),
        )


def replace_snapshot_seq(
    snapshot: TrackBaselineSnapshot, seq: int
) -> TrackBaselineSnapshot:
    """Return a copy of a snapshot with a new registration sequence."""
    return TrackBaselineSnapshot(
        snapshot_id=snapshot.snapshot_id,
        seq=seq,
        fit_cutoff_epoch=snapshot.fit_cutoff_epoch,
        fit_cutoff_iso=snapshot.fit_cutoff_iso,
        config_hash=snapshot.config_hash,
        created_at_iso=snapshot.created_at_iso,
        total_records_seen=snapshot.total_records_seen,
        kept_historical_records=snapshot.kept_historical_records,
        skipped_future_records=snapshot.skipped_future_records,
        track_record_counts=dict(snapshot.track_record_counts),
        yard_channels=dict(snapshot.yard_channels),
        track_channels={t: dict(c) for t, c in snapshot.track_channels.items()},
        contract_version=snapshot.contract_version,
        status=snapshot.status,
        invalidated_at_iso=snapshot.invalidated_at_iso,
    )


# ---------------------------------------------------------------------------
# Baseline-anchored bidirectional drift evaluation
# ---------------------------------------------------------------------------


def _extract_frame_selection(case: Mapping[str, Any]) -> Mapping[str, Any]:
    """Locate the frame-selected baseline block inside a drift case."""
    selection = case.get("selection")
    if isinstance(selection, Mapping):
        return selection
    frame = case.get("frame")
    if isinstance(frame, Mapping):
        tb = frame.get("track_baseline")
        if isinstance(tb, Mapping):
            return tb
    raise ValueError(
        "drift case requires the frame response ('frame.track_baseline') or an explicit 'selection'"
    )


def evaluate_baseline_shift_case(
    case: Mapping[str, Any],
    policy: TrackBaselinePolicy | None = None,
) -> BaselineDriftCaseReport:
    """Evaluate one replay drift case against the baseline selected by its frame."""
    cfg = policy or TrackBaselinePolicy()
    case_id = str(case.get("case_id") or "drift_case")
    selection = _extract_frame_selection(case)
    if selection.get("status") != "SELECTED":
        raise ValueError(
            f"drift case {case_id!r} references a non-SELECTED baseline: {selection.get('status')!r}"
        )

    track_id = str(selection.get("track_id") or case.get("track_id") or "UNKNOWN")
    snapshot_id = str(selection.get("snapshot_id") or "")
    channels = selection.get("channels") or {}
    expected_snapshot = case.get("expected_snapshot_id")
    snapshot_match = (
        expected_snapshot is None or str(expected_snapshot) == snapshot_id
    )

    actual_values = case.get("actual_values")
    actual_frames = case.get("actual_frames")
    series_by_channel: dict[str, list[float]] = {}
    if isinstance(actual_values, Mapping):
        for ch, vals in actual_values.items():
            series_by_channel[str(ch)] = _clean_series(vals if isinstance(vals, Sequence) else [])
    if isinstance(actual_frames, Sequence):
        for ch in cfg.feature_names:
            series = [row.get(ch) for row in actual_frames if isinstance(row, Mapping)]
            if series:
                series_by_channel[ch] = _clean_series(series)

    reference_values = case.get("reference_values")
    ref_by_channel: dict[str, list[float]] = {}
    if isinstance(reference_values, Mapping):
        for ch, vals in reference_values.items():
            ref_by_channel[str(ch)] = _clean_series(vals if isinstance(vals, Sequence) else [])

    reports: list[BaselineShiftReport] = []
    alerts: list[str] = []

    # Only channels the replay window actually provides are evaluated; channels
    # absent from the case are not part of this drift observation.
    monitored_channels = [ch for ch in cfg.feature_names if ch in series_by_channel]
    for channel in monitored_channels:
        blend = channels.get(channel)
        if not isinstance(blend, Mapping):
            continue
        window = series_by_channel.get(channel, [])
        baseline_mean = float(blend.get("blended_mean") or 0.0)
        baseline_var = float(blend.get("blended_variance") or 0.0)
        baseline_std = float(blend.get("blended_std") or 0.0)

        if len(window) < cfg.drift_min_samples:
            rep = BaselineShiftReport(
                channel=channel,
                track_id=track_id,
                snapshot_id=snapshot_id,
                baseline_mean=baseline_mean,
                baseline_std=baseline_std,
                window_count=len(window),
                window_mean=None,
                window_std=None,
                mean_shift=None,
                shift_z=None,
                direction="unknown",
                warn_z=cfg.shift_warn_z,
                alert_z=cfg.shift_alert_z,
                status="INSUFFICIENT_DATA",
                alerts=(),
            )
            reports.append(rep)
            continue

        n = len(window)
        wmean = sum(window) / n
        m2 = sum((x - wmean) ** 2 for x in window)
        wvar = max(0.0, m2 / n)
        wstd = math.sqrt(wvar)
        shift = wmean - baseline_mean
        denom = math.sqrt(max(baseline_var, 0.0) + cfg.eps * cfg.eps)
        z = shift / denom if denom > 0 else (math.inf if abs(shift) > cfg.eps else 0.0)

        if z >= cfg.shift_alert_z:
            status, direction, code_level = "ALERT_UP", "up", "ALERT"
        elif z <= -cfg.shift_alert_z:
            status, direction, code_level = "ALERT_DOWN", "down", "ALERT"
        elif z >= cfg.shift_warn_z:
            status, direction, code_level = "WARN_UP", "up", "WARN"
        elif z <= -cfg.shift_warn_z:
            status, direction, code_level = "WARN_DOWN", "down", "WARN"
        else:
            status, direction, code_level = "OK", "stable", None

        channel_alerts: list[str] = []
        if code_level == "ALERT":
            code = (
                f"BASELINE_SHIFT_ALERT_{direction.upper()}:{channel}:z={z:.2f}"
            )
            channel_alerts.append(code)
            alerts.append(code)
        elif code_level == "WARN":
            code = f"BASELINE_SHIFT_WARN_{direction.upper()}:{channel}:z={z:.2f}"
            channel_alerts.append(code)
            alerts.append(code)

        psi_value: float | None = None
        psi_status: str | None = None
        ref = ref_by_channel.get(channel)
        if ref:
            psi_rep = compute_psi(
                channel,
                ref,
                window,
                config=_psi_config(cfg),
            )
            psi_value = psi_rep.psi
            psi_status = psi_rep.status
            if psi_rep.status == "ALERT":
                code = f"psi_alert:{channel}={psi_rep.psi:.4f}"
                channel_alerts.append(code)
                alerts.append(code)
            elif psi_rep.status == "WARN":
                code = f"psi_warn:{channel}={psi_rep.psi:.4f}"
                channel_alerts.append(code)
                alerts.append(code)

        reports.append(
            BaselineShiftReport(
                channel=channel,
                track_id=track_id,
                snapshot_id=snapshot_id,
                baseline_mean=baseline_mean,
                baseline_std=baseline_std,
                window_count=n,
                window_mean=wmean,
                window_std=wstd,
                mean_shift=shift,
                shift_z=z if math.isfinite(z) else None,
                direction=direction,
                warn_z=cfg.shift_warn_z,
                alert_z=cfg.shift_alert_z,
                status=status,
                psi=psi_value,
                psi_status=psi_status,
                alerts=tuple(channel_alerts),
            )
        )

    if not snapshot_match:
        code = (
            f"BASELINE_SNAPSHOT_MISMATCH:case={case_id}:frame={snapshot_id}:"
            f"expected={expected_snapshot}"
        )
        alerts.append(code)

    if any(r.status.startswith("ALERT") for r in reports) or not snapshot_match:
        case_status = "ALERT"
    elif any(r.status.startswith("WARN") for r in reports):
        case_status = "WARN"
    elif any(r.status == "INSUFFICIENT_DATA" for r in reports):
        case_status = "INSUFFICIENT_DATA"
    else:
        case_status = "OK"

    return BaselineDriftCaseReport(
        case_id=case_id,
        track_id=track_id,
        snapshot_id=snapshot_id,
        reused_frame_selection=True,
        status=case_status,
        channel_reports=tuple(reports),
        alerts=tuple(alerts),
        expected_snapshot_match=snapshot_match,
    )


def _psi_config(policy: TrackBaselinePolicy):
    from tram_depot_feats.tram_drift_probe.contracts import DriftProbeConfig

    return DriftProbeConfig(
        num_bins=policy.psi_num_bins,
        psi_warn_threshold=policy.psi_warn_threshold,
        psi_alert_threshold=policy.psi_alert_threshold,
        eps=policy.eps,
    )


def evaluate_baseline_drift(
    cases: Sequence[Mapping[str, Any]],
    policy: TrackBaselinePolicy | None = None,
) -> BaselineDriftReport:
    """Evaluate a batch of replay drift cases against their frame-selected baselines."""
    cfg = policy or TrackBaselinePolicy()
    reports = [evaluate_baseline_shift_case(case, cfg) for case in cases]
    all_alerts: list[str] = []
    alert_cases = 0
    warn_cases = 0
    for rep in reports:
        all_alerts.extend(rep.alerts)
        if rep.status == "ALERT":
            alert_cases += 1
        elif rep.status == "WARN":
            warn_cases += 1
    return BaselineDriftReport(
        total_cases=len(reports),
        alert_case_count=alert_cases,
        warn_case_count=warn_cases,
        case_reports=tuple(reports),
        alerts=tuple(all_alerts),
    )
