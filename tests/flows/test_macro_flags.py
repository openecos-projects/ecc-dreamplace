from types import SimpleNamespace

import pytest

from dreamplace.flows.config.resolver import apply_fast_egr_defaults, resolve_macro_flags


@pytest.mark.parametrize(
    "macros, macro_flag, bb, timing, expected",
    [
        (False, "auto", "auto", 0, (0, 0, 1)),
        (True, "auto", "auto", 0, (1, 1, 0)),
        (True, 0, "auto", 0, (0, 1, 1)),
        (True, "auto", "0", 0, (1, 0, 0)),
        (False, 1, 1, 0, (0, 1, 0)),
        (True, "auto", "auto", 1, (0, 0, 1)),
    ],
)
def test_macro_flags_and_cell_placement_defaults(macros, macro_flag, bb, timing, expected):
    params = SimpleNamespace(
        macro_place_flag=macro_flag, use_bb=bb, place_io_engine="ecc",
        timing_opt_enabled=timing, global_place_flag=1,
    )
    apply_fast_egr_defaults(params)
    resolve_macro_flags(params, macros)
    assert (params.macro_place_flag, params.use_bb, params.fast_egr_area_adjust_flag) == expected
