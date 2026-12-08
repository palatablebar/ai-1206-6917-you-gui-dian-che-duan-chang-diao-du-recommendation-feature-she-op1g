"""Contracts for per-track baseline fitting and yard-wide borrowing (shrinkage).

The depot yard recommends standardized headway (车距) and posted speed limits to
dispatch. Every track gets its own fitted baseline, but sparse tracks borrow the
whole-yard pooled statistics for stability. Borrowing is channel-aware:

* observational channels (``headway_sec`` / ``dwell_sec`` / ``turnaround_sec``)
  shrink their *location* toward the yard mean with a sample-count credibility
  weight;
* structural channels (``speed_limit_kph``) are contractual track attributes with
  large between-track gaps and near-zero within-track variance, so their track
  location is preserved exactly and only the dispersion scale is borrowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Sequence
from typing import Any, Mapping

from tram_depot_feats.headway_welford_stat.contracts import (
    DEFAULT_WELFORD_FEATURES,
    WelfordChannelState,
    WelfordFittedModel,
)


class NoEligibleBaselineError(RuntimeError):
    """Raised when no causal, contract-bound baseline snapshot can serve a frame."""

    def __init__(self, selection: "BaselineSelection") -> None:
        self.selection = selection
        ids = [c.get("snapshot_id") for c in selection.excluded_candidates]
        super().__init__(
            "no usable track baseline for "
            f"track={selection.track_id!r} decision={selection.decision_ts_iso!r} "
            f"config_hash={selection.config_hash!r}; excluded={ids}"
        )


@dataclass(frozen=True)
class TrackBaselinePolicy:
    """Policy controlling per-track fitting, borrowing strength, and drift alerts."""

    feature_names: tuple[str, ...] = DEFAULT_WELFORD_FEATURES
    eps: float = 1e-8
    min_track_samples: int = 5
    # Effective prior sample strength (in observation units) for the location blend.
    prior_strength: dict[str, float] = field(
        default_factory=lambda: {
            "headway_sec": 10.0,
            "dwell_sec": 10.0,
            "turnaround_sec": 10.0,
            "speed_limit_kph": 0.0,
        }
    )
    # Hard cap on the yard location weight so sparse tracks can never be fully
    # overwritten by the yard pool (protects between-track speed-limit gaps).
    yard_weight_cap: dict[str, float] = field(
        default_factory=lambda: {
            "headway_sec": 0.85,
            "dwell_sec": 0.85,
            "turnaround_sec": 0.85,
            "speed_limit_kph": 0.0,
        }
    )
    # Prior strength for the variance/scale shrinkage toward the yard dispersion.
    variance_prior_strength: dict[str, float] = field(
        default_factory=lambda: {
            "headway_sec": 20.0,
            "dwell_sec": 20.0,
            "turnaround_sec": 20.0,
            "speed_limit_kph": 8.0,
        }
    )
    structural_channels: tuple[str, ...] = ("speed_limit_kph",)
    shift_warn_z: float = 2.0
    shift_alert_z: float = 3.0
    drift_min_samples: int = 4
    psi_num_bins: int = 10
    psi_warn_threshold: float = 0.15
    psi_alert_threshold: float = 0.25

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "TrackBaselinePolicy":
        """Build policy from the ``track_baseline`` section of the feature policy."""
        if not raw:
            return cls()

        def _float_map(key: str, default: dict[str, float]) -> dict[str, float]:
            section = raw.get(key) or {}
            merged = dict(default)
            for name, value in section.items():
                merged[str(name)] = float(value)
            return merged

        names_raw = raw.get("feature_names")
        names = tuple(str(n) for n in names_raw) if names_raw else DEFAULT_WELFORD_FEATURES
        structural_raw = raw.get("structural_channels")
        structural = (
            tuple(str(n) for n in structural_raw)
            if structural_raw
            else ("speed_limit_kph",)
        )
        return cls(
            feature_names=names,
            eps=max(1e-12, float(raw.get("eps", 1e-8))),
            min_track_samples=max(1, int(raw.get("min_track_samples", 5))),
            prior_strength=_float_map("prior_strength", cls().prior_strength),
            yard_weight_cap=_float_map("yard_weight_cap", cls().yard_weight_cap),
            variance_prior_strength=_float_map(
                "variance_prior_strength", cls().variance_prior_strength
            ),
            structural_channels=structural,
            shift_warn_z=max(0.0, float(raw.get("shift_warn_z", 2.0))),
            shift_alert_z=max(0.0, float(raw.get("shift_alert_z", 3.0))),
            drift_min_samples=max(1, int(raw.get("drift_min_samples", 4))),
            psi_num_bins=max(2, int(raw.get("psi_num_bins", 10))),
            psi_warn_threshold=float(raw.get("psi_warn_threshold", 0.15)),
            psi_alert_threshold=float(raw.get("psi_alert_threshold", 0.25)),
        )

    def with_feature_names(self, names: Sequence[str]) -> "TrackBaselinePolicy":
        """Return a copy bound to the Welford feature ordering used by the hub."""
        return replace(self, feature_names=tuple(str(n) for n in names))

    def is_structural(self, channel: str) -> bool:
        """Return True for contractual per-track channels whose location must be kept."""
        return channel in self.structural_channels

    def location_kappa(self, channel: str) -> float:
        return float(self.prior_strength.get(channel, 10.0))

    def location_cap(self, channel: str) -> float:
        return min(1.0, max(0.0, float(self.yard_weight_cap.get(channel, 0.85))))

    def variance_kappa(self, channel: str) -> float:
        return float(self.variance_prior_strength.get(channel, 20.0))


@dataclass(frozen=True)
class ChannelBlend:
    """Per-channel borrowing decision and the resulting blended statistics."""

    channel: str
    role: str  # "structural" | "observational"
    decision: str  # TRACK_LOCAL | CREDIBILITY_SHRINK | STRUCTURAL_PRESERVED | YARD_PRIOR_FALLBACK
    local_count: int
    yard_count: int
    local_mean: float | None
    yard_mean: float | None
    local_std: float
    yard_std: float
    track_weight: float
    yard_weight: float
    scale_yard_weight: float
    blended_mean: float
    blended_variance: float
    blended_std: float
    zero_variance_flag: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the blend decision to a JSON-friendly dictionary."""
        return {
            "channel": self.channel,
            "role": self.role,
            "decision": self.decision,
            "local_count": self.local_count,
            "yard_count": self.yard_count,
            "local_mean": self.local_mean,
            "yard_mean": self.yard_mean,
            "local_std": self.local_std,
            "yard_std": self.yard_std,
            "track_weight": self.track_weight,
            "yard_weight": self.yard_weight,
            "scale_yard_weight": self.scale_yard_weight,
            "blended_mean": self.blended_mean,
            "blended_variance": self.blended_variance,
            "blended_std": self.blended_std,
            "zero_variance_flag": self.zero_variance_flag,
        }


@dataclass(frozen=True)
class TrackBaselineSnapshot:
    """An immutable fitted depot-wide baseline snapshot bound to one contract hash."""

    snapshot_id: str
    seq: int
    fit_cutoff_epoch: float
    fit_cutoff_iso: str
    config_hash: str
    created_at_iso: str
    total_records_seen: int
    kept_historical_records: int
    skipped_future_records: int
    track_record_counts: dict[str, int]
    yard_channels: dict[str, WelfordChannelState]
    track_channels: dict[str, dict[str, WelfordChannelState]]
    contract_version: int | None = None
    status: str = "ACTIVE"
    invalidated_at_iso: str | None = None

    @property
    def track_ids(self) -> tuple[str, ...]:
        """Return all track ids present in the snapshot, sorted deterministically."""
        return tuple(sorted(self.track_record_counts.keys()))

    def channel_state_dict(self) -> dict[str, Any]:
        """Serialize all channel states for WAL persistence."""
        return {
            "yard_channels": {k: v.to_dict() for k, v in self.yard_channels.items()},
            "track_channels": {
                tid: {ch: state.to_dict() for ch, state in channels.items()}
                for tid, channels in self.track_channels.items()
            },
            "track_record_counts": dict(self.track_record_counts),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot metadata and fitted statistics."""
        return {
            "snapshot_id": self.snapshot_id,
            "seq": self.seq,
            "fit_cutoff_epoch": self.fit_cutoff_epoch,
            "fit_cutoff_iso": self.fit_cutoff_iso,
            "config_hash": self.config_hash,
            "contract_version": self.contract_version,
            "created_at_iso": self.created_at_iso,
            "status": self.status,
            "invalidated_at_iso": self.invalidated_at_iso,
            "total_records_seen": self.total_records_seen,
            "kept_historical_records": self.kept_historical_records,
            "skipped_future_records": self.skipped_future_records,
            "track_ids": list(self.track_ids),
            "track_record_counts": dict(self.track_record_counts),
            "yard_channels": {k: v.to_dict() for k, v in self.yard_channels.items()},
            "track_channels": {
                tid: {ch: state.to_dict() for ch, state in channels.items()}
                for tid, channels in self.track_channels.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], status: str | None = None) -> "TrackBaselineSnapshot":
        """Rebuild a snapshot from a persisted dictionary."""
        yard = {
            name: WelfordChannelState(**state)
            for name, state in (data.get("yard_channels") or {}).items()
        }
        tracks = {
            tid: {name: WelfordChannelState(**state) for name, state in channels.items()}
            for tid, channels in (data.get("track_channels") or {}).items()
        }
        return cls(
            snapshot_id=str(data["snapshot_id"]),
            seq=int(data.get("seq", 0)),
            fit_cutoff_epoch=float(data["fit_cutoff_epoch"]),
            fit_cutoff_iso=str(data["fit_cutoff_iso"]),
            config_hash=str(data["config_hash"]),
            created_at_iso=str(data.get("created_at_iso", "")),
            total_records_seen=int(data.get("total_records_seen", 0)),
            kept_historical_records=int(data.get("kept_historical_records", 0)),
            skipped_future_records=int(data.get("skipped_future_records", 0)),
            track_record_counts={
                str(k): int(v) for k, v in (data.get("track_record_counts") or {}).items()
            },
            yard_channels=yard,
            track_channels=tracks,
            contract_version=data.get("contract_version"),
            status=status or str(data.get("status", "ACTIVE")),
            invalidated_at_iso=data.get("invalidated_at_iso"),
        )


@dataclass(frozen=True)
class BaselineSelection:
    """The exact baseline resolution used (or rejected) for one feature frame."""

    track_id: str
    decision_ts_iso: str
    decision_epoch: float
    config_hash: str | None
    status: str  # SELECTED | NO_USABLE_BASELINE
    strategy: str | None  # TRACK_LOCAL | YARD_SHRUNK | YARD_FALLBACK
    snapshot_id: str | None
    snapshot_cutoff_iso: str | None
    snapshot_cutoff_epoch: float | None
    contract_version: int | None
    channels: dict[str, ChannelBlend]
    model: WelfordFittedModel | None
    eligible_candidates: tuple[dict[str, Any], ...]
    excluded_candidates: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize selection provenance and per-channel borrowing decisions."""
        return {
            "status": self.status,
            "track_id": self.track_id,
            "decision_ts": self.decision_ts_iso,
            "decision_epoch": self.decision_epoch,
            "config_hash": self.config_hash,
            "strategy": self.strategy,
            "snapshot_id": self.snapshot_id,
            "snapshot_fit_cutoff_iso": self.snapshot_cutoff_iso,
            "snapshot_fit_cutoff_epoch": self.snapshot_cutoff_epoch,
            "contract_version": self.contract_version,
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
            "eligible_candidates": [dict(c) for c in self.eligible_candidates],
            "excluded_candidates": [dict(c) for c in self.excluded_candidates],
        }


@dataclass(frozen=True)
class BaselineShiftReport:
    """Bidirectional shift test of one actual window against a frame-selected baseline."""

    channel: str
    track_id: str
    snapshot_id: str
    baseline_mean: float
    baseline_std: float
    window_count: int
    window_mean: float | None
    window_std: float | None
    mean_shift: float | None
    shift_z: float | None
    direction: str  # up | down | stable | unknown
    warn_z: float
    alert_z: float
    status: str  # OK | WARN_UP | WARN_DOWN | ALERT_UP | ALERT_DOWN | INSUFFICIENT_DATA
    psi: float | None = None
    psi_status: str | None = None
    alerts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the shift report."""
        return {
            "channel": self.channel,
            "track_id": self.track_id,
            "snapshot_id": self.snapshot_id,
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
            "window_count": self.window_count,
            "window_mean": self.window_mean,
            "window_std": self.window_std,
            "mean_shift": self.mean_shift,
            "shift_z": self.shift_z,
            "direction": self.direction,
            "warn_z": self.warn_z,
            "alert_z": self.alert_z,
            "status": self.status,
            "psi": self.psi,
            "psi_status": self.psi_status,
            "alerts": list(self.alerts),
        }


@dataclass(frozen=True)
class BaselineDriftCaseReport:
    """Drift result for one replay case evaluated against the frame-selected baseline."""

    case_id: str
    track_id: str
    snapshot_id: str | None
    reused_frame_selection: bool
    status: str
    channel_reports: tuple[BaselineShiftReport, ...]
    alerts: tuple[str, ...]
    expected_snapshot_match: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize one drift case report."""
        return {
            "case_id": self.case_id,
            "track_id": self.track_id,
            "snapshot_id": self.snapshot_id,
            "reused_frame_selection": self.reused_frame_selection,
            "expected_snapshot_match": self.expected_snapshot_match,
            "status": self.status,
            "channel_reports": [r.to_dict() for r in self.channel_reports],
            "alerts": list(self.alerts),
        }


@dataclass(frozen=True)
class BaselineDriftReport:
    """Aggregate baseline-anchored drift evaluation for a replay batch."""

    total_cases: int
    alert_case_count: int
    warn_case_count: int
    case_reports: tuple[BaselineDriftCaseReport, ...]
    alerts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the aggregate drift report."""
        return {
            "total_cases": self.total_cases,
            "alert_case_count": self.alert_case_count,
            "warn_case_count": self.warn_case_count,
            "ok": self.alert_case_count == 0,
            "case_reports": [r.to_dict() for r in self.case_reports],
            "alerts": list(self.alerts),
        }
