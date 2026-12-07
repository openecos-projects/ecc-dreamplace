import math
import pytest

from dreamplace.Params import Params
from dreamplace.flows.config.resolver import (
    apply_coarse_gp_overrides,
    apply_flow_defaults,
    resolve_flow_config,
)


def test_coarse_gp_only_flag_forces_pure_wl_checkpoint_settings():
    params = Params()
    params.fromJson(
        {
            "flow_kind": "placement",
            "timing_opt_enabled": 1,
            "inflation_s5b1_enabled": 1,
            "diff_timing_driven_placement": 1,
            "with_sta": 1,
            "routability_opt_flag": 1,
            "l_shape_routability_flag": 1,
            "legalize_flag": 1,
            "detailed_place_flag": 1,
            "repair_buffering_midplace_enable": True,
            "coarse_gp_only_flag": 1,
            "coarse_gp_stop_overflow": 0.28,
        }
    )
    apply_flow_defaults(params)

    assert params.coarse_gp_only_flag == 1
    assert params.global_place_flag == 1
    assert params.legalize_flag == 0
    assert params.detailed_place_flag == 0
    assert params.stop_overflow == pytest.approx(0.28)
    assert params.timing_opt_enabled == 0
    assert params.inflation_s5b1_enabled == 0
    assert params.diff_timing_driven_placement == 0
    assert params.with_sta == 0
    assert params.routability_opt_flag == 0
    assert params.l_shape_routability_flag == 0
    assert params.repair_buffering_midplace_enable is False


def test_coarse_gp_default_stop_overflow_is_0_1():
    params = Params()
    params.fromJson({"flow_kind": "placement", "coarse_gp_only_flag": 1})
    apply_flow_defaults(params)

    assert params.coarse_gp_stop_overflow == pytest.approx(0.1)
    assert params.stop_overflow == pytest.approx(0.1)


def test_coarse_gp_respects_explicit_stop_overflow_when_coarse_threshold_unset():
    resolved = resolve_flow_config(
        {
            "flow_kind": "placement",
            "coarse_gp_only_flag": 1,
            "stop_overflow": 0.25,
        },
        explicit_keys=("coarse_gp_only_flag", "stop_overflow"),
    )
    assert resolved["stop_overflow"] == pytest.approx(0.25)
    assert resolved["legalize_flag"] == 0
    assert resolved["detailed_place_flag"] == 0


@pytest.mark.parametrize("bad_stop", [0.0, -0.1, 1.0, 1.5, math.nan, "abc"])
def test_coarse_gp_rejects_invalid_stop_overflow(bad_stop):
    params = Params()
    with pytest.raises(ValueError, match="coarse_gp_stop_overflow"):
        apply_coarse_gp_overrides(params, stop_overflow=bad_stop)


def test_coarse_gp_disabled_preserves_production_placement_defaults():
    params = Params()
    params.fromJson(
        {
            "flow_kind": "placement",
            "timing_opt_enabled": 1,
            "legalize_flag": 1,
            "detailed_place_flag": 1,
            "coarse_gp_only_flag": 0,
        }
    )
    apply_flow_defaults(params)

    assert params.timing_opt_enabled == 1
    assert params.diff_timing_driven_placement == 1
    assert params.routability_opt_flag == 1
    assert params.legalize_flag == 1
    assert params.detailed_place_flag == 1


def test_filter_non_authoritative_timing_arcs_handles_inout_multidriver():
    import torch
    from dreamplace.flows.gp.timing_arc_filters import (
        filter_non_authoritative_timing_arcs,
    )

    # Net 0: normal driver=1 -> sinks 2, 3
    # Net 1: bidirectional INOUT with authoritative driver=10, plus stray arcs from source=11
    net2driver = torch.tensor([1, 10], dtype=torch.long)
    arcs = torch.tensor(
        [
            [1, 2],
            [1, 3],
            [10, 12],
            [11, 12],  # non-authoritative source
            [10, 10],  # self-loop
            [10, 12],  # duplicate sink
            [10, 13],
        ],
        dtype=torch.long,
    )
    starts = torch.tensor([0, 2, 7], dtype=torch.long)

    f_arcs, f_starts = filter_non_authoritative_timing_arcs(net2driver, arcs, starts)
    assert f_starts.tolist() == [0, 2, 4]
    assert f_arcs.tolist() == [[1, 2], [1, 3], [10, 12], [10, 13]]
