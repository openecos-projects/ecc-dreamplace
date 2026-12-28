"""Typed ECOS exception hierarchy for first-party ecc-dreamplace (S1 / §1.4)."""

from __future__ import annotations

from typing import Any


class DreamPlaceError(RuntimeError):
    """Base structured exception emitted by DreamPlace."""

    rule_id: str = "dreamplace.error"

    def __init__(
        self,
        message: str,
        *,
        phase: str = "placement",
        solver_started: bool = False,
        facts: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.phase = phase
        self.solver_started = solver_started
        self.facts = dict(facts) if facts else {}

    def to_structured_dict(self) -> dict[str, Any]:
        return {
            "exception_type": type(self).__name__,
            "rule_id": self.rule_id,
            "message": self.message,
            "phase": self.phase,
            "solver_started": self.solver_started,
            "facts": self.facts,
        }


class GpuInitFailure(DreamPlaceError):
    """Trusted typed GPU/CUDA initialization failure before solver execution (§1.4)."""

    rule_id: str = "dreamplace.gpu_init_failure"

    def __init__(
        self,
        message: str,
        *,
        phase: str = "gpu_initialization",
        solver_started: bool = False,
        facts: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            phase=phase,
            solver_started=solver_started,
            facts=facts,
        )


class PlacementInfeasible(DreamPlaceError):
    """Structured placement infeasibility (area/density/macro constraints)."""

    rule_id: str = "dreamplace.placement_infeasible"


class NumericalDivergence(DreamPlaceError):
    """Structured NaN/Inf/divergence failure during nonlinear placement."""

    rule_id: str = "dreamplace.numerical_divergence"
