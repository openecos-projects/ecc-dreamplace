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
    pin_in = _validate_pin_name(raw_in, "buffer_input_pin_name")
    pin_out = _validate_pin_name(raw_out, "buffer_output_pin_name")
    if pin_in == pin_out:
        raise ValueError("buffer input and output pins must differ")
    return pin_in, pin_out


def attach_declared_buffer_pins(
    action: dict[str, Any], pin_pair: tuple[str, str] | list[str] | None
) -> dict[str, Any]:
    """Attach a validated canonical (input_pin, output_pin) pair onto an action."""
    if pin_pair is None:
        return action
    if not isinstance(pin_pair, (tuple, list)) or len(pin_pair) != 2:
        raise ValueError("buffer pin pair must contain exactly (input_pin, output_pin)")
    pin_in = _validate_pin_name(pin_pair[0], "buffer_input_pin_name")
    pin_out = _validate_pin_name(pin_pair[1], "buffer_output_pin_name")
    if pin_in == pin_out:
        raise ValueError("buffer input and output pins must differ")
    action["buffer_input_pin_name"] = pin_in
    action["buffer_output_pin_name"] = pin_out
    return action


def normalize_buffer_commit_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize native buffer transaction counts into canonical *_action_count fields."""
    normalized = dict(summary or {})
    if (
        "requested_action_count" in normalized
        and normalized["requested_action_count"] is not None
    ):
        normalized["requested_action_count"] = int(normalized["requested_action_count"])
    elif "action_count" in normalized and normalized["action_count"] is not None:
        normalized["requested_action_count"] = int(normalized["action_count"])
    for kind in ("accepted", "rejected", "failed"):
        count_key = f"{kind}_count"
        action_key = f"{kind}_action_count"
        if action_key in normalized and normalized[action_key] is not None:
            normalized[action_key] = int(normalized[action_key])
        elif count_key in normalized and normalized[count_key] is not None:
            normalized[action_key] = int(normalized[count_key])
    return normalized


def is_complete_buffer_commit(summary: Mapping[str, Any]) -> bool:
    """Return True iff a non-empty atomic buffer commit succeeded completely."""
    status = str(summary.get("status") or "")
    if status not in {"accepted", "ok"}:
        return False
    if summary.get("ok") is False:
        return False
    raw_requested = summary.get("requested_action_count", summary.get("action_count"))
    raw_accepted = summary.get("accepted_action_count", summary.get("accepted_count"))
    if raw_requested is None or raw_accepted is None:
        return False
    requested = int(raw_requested)
    accepted = int(raw_accepted)
    rejected = int(summary.get("rejected_action_count", summary.get("rejected_count", 0)) or 0)
    failed = int(summary.get("failed_action_count", summary.get("failed_count", 0)) or 0)
    return requested > 0 and accepted == requested and rejected == 0 and failed == 0
