"""Shared buffer action pin-assertion and commit-summary contract helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _validate_pin_name(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def parse_declared_buffer_pins(action: Mapping[str, Any]) -> tuple[str, str] | None:
    """Validate the atomic optional (buffer_input_pin_name, buffer_output_pin_name) pair."""
    raw_in = action.get("buffer_input_pin_name")
    raw_out = action.get("buffer_output_pin_name")
    if raw_in is None and raw_out is None:
        return None
    if raw_in is None or raw_out is None:
        raise ValueError(
            "buffer_input_pin_name and buffer_output_pin_name must be declared together"
        )
    return validate_buffer_pin_pair((raw_in, raw_out))


def validate_buffer_pin_pair(pin_pair: tuple[str, str] | list[str]) -> tuple[str, str]:
    """Validate a native buffer master's ordered input and output pins."""
    if not isinstance(pin_pair, (tuple, list)) or len(pin_pair) != 2:
        raise ValueError("buffer pin pair must contain exactly (input_pin, output_pin)")
    pin_in = _validate_pin_name(pin_pair[0], "buffer_input_pin_name")
    pin_out = _validate_pin_name(pin_pair[1], "buffer_output_pin_name")
    if pin_in == pin_out:
        raise ValueError("buffer input and output pins must differ")
    return pin_in, pin_out


def attach_declared_buffer_pins(
    action: dict[str, Any], pin_pair: tuple[str, str] | list[str] | None
) -> dict[str, Any]:
    """Attach a validated canonical (input_pin, output_pin) pair onto an action."""
    if pin_pair is None:
        return action
    pin_in, pin_out = validate_buffer_pin_pair(pin_pair)
    action["buffer_input_pin_name"] = pin_in
    action["buffer_output_pin_name"] = pin_out
    return action


_COUNT_KEY_PAIRS = (
    ("requested_action_count", "action_count"),
    ("accepted_action_count", "accepted_count"),
    ("rejected_action_count", "rejected_count"),
    ("failed_action_count", "failed_count"),
)


def parse_nonnegative_int(value: Any) -> int | None:
    """Return value iff it is a strict nonnegative int (rejecting bool and float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def commit_count(
    summary: Mapping[str, Any],
    canonical_key: str,
    legacy_key: str,
    *,
    default: int | None = None,
) -> int | None:
    """Read one buffer commit count with strict canonical precedence."""
    if canonical_key in summary:
        return parse_nonnegative_int(summary[canonical_key])
    if legacy_key in summary:
        return parse_nonnegative_int(summary[legacy_key])
    return default


def normalize_buffer_commit_summary(
    summary: Mapping[str, Any], *, removing: bool = False
) -> dict[str, Any]:
    """Normalize native buffer transaction counts into canonical *_action_count fields.

    Preserves malformed values so downstream completeness checks reject them instead
    of coercing or defaulting them away.
    """
    normalized = dict(summary or {})
    # ECCDB counts only insertions in accepted_count. Do not add removals
    # twice when a higher layer checks an already normalized summary.
    if removing and "accepted_action_count" not in normalized:
        inserted = parse_nonnegative_int(normalized.get("accepted_count", 0))
        removed = parse_nonnegative_int(normalized.get("removed_count"))
        if inserted is not None and removed is not None:
            normalized["accepted_action_count"] = inserted + removed
    for canonical_key, legacy_key in _COUNT_KEY_PAIRS:
        if canonical_key in normalized:
            continue
        if legacy_key in normalized:
            normalized[canonical_key] = normalized[legacy_key]
    return normalized


def is_complete_buffer_commit(
    summary: Mapping[str, Any],
    *,
    expected_count: int | None = None,
    removing: bool = False,
) -> bool:
    """Return True iff a non-empty atomic buffer commit succeeded completely."""
    status = str(summary.get("status") or "")
    if status not in {"accepted", "ok"}:
        return False
    if summary.get("ok") is False:
        return False
    requested = commit_count(summary, "requested_action_count", "action_count")
    removed = parse_nonnegative_int(summary.get("removed_count", 0))
    if removed != (requested if removing else 0):
        return False
    if removing and "accepted_action_count" not in summary:
        summary = normalize_buffer_commit_summary(summary, removing=True)
    accepted = commit_count(summary, "accepted_action_count", "accepted_count")
    rejected = commit_count(summary, "rejected_action_count", "rejected_count", default=0)
    failed = commit_count(summary, "failed_action_count", "failed_count", default=0)
    if requested is None or accepted is None or rejected is None or failed is None:
        return False
    if expected_count is not None:
        if expected_count <= 0 or requested != expected_count or accepted != expected_count:
            return False
    return requested > 0 and accepted == requested and rejected == 0 and failed == 0


def finalize_buffer_commit_summary(
    summary: Mapping[str, Any],
    *,
    expected_count: int | None = None,
    fill_missing_requested: bool = False,
    removing: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Normalize and enforce completeness for a buffer commit summary.

    When ``fill_missing_requested`` is True (intended exclusively for the native
    ``PlaceIOFunction.apply_buffer_actions`` boundary), an omitted requested count
    is populated from ``expected_count`` only when both aliases are absent.
    """
    normalized = normalize_buffer_commit_summary(summary, removing=removing)
    if (
        fill_missing_requested
        and expected_count is not None
        and "requested_action_count" not in normalized
        and "action_count" not in normalized
    ):
        normalized["requested_action_count"] = expected_count
    complete = is_complete_buffer_commit(
        normalized, expected_count=expected_count, removing=removing
    )
    if not complete and (expected_count is None or expected_count > 0):
        status = str(normalized.get("status") or "")
        if status in {"accepted", "ok"} or (
            status == "skipped" and expected_count is not None and expected_count > 0
        ):
            normalized["status"] = "failed"
            normalized["reason"] = normalized.get("reason") or "incomplete_buffer_commit"
        normalized["ok"] = False
    dirty = bool(
        normalized.get("native_db_mutated")
        or normalized.get("topology_mutated")
        or normalized.get("requires_refresh")
        or normalized.get("refresh_required")
    )
    if dirty or not complete:
        normalized["refresh_required"] = normalized["requires_refresh"] = dirty
    return normalized, complete
