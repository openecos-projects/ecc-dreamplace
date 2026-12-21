"""Verify configured_target_density is preserved separately from effective_target_density."""

import pytest

from dreamplace.macroPlaceDB import resolve_effective_target_density


@pytest.mark.parametrize(
    ("configured", "movable_area", "space_area", "expected_util", "expected_effective"),
    [
        (0.6, 40.0, 100.0, 0.4, 0.6),
        (0.6, 75.0, 100.0, 0.75, 0.75),
        (0.6, 120.0, 100.0, 1.2, 1.0),
    ],
)
def test_resolve_effective_target_density(
    configured, movable_area, space_area, expected_util, expected_effective
):
    cfg, padded_util, effective = resolve_effective_target_density(
        configured, movable_area, space_area
    )
    assert cfg == pytest.approx(configured)
    assert padded_util == pytest.approx(expected_util)
    assert effective == pytest.approx(expected_effective)
