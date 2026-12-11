"""Bidirectional top-level INOUT driver conflicts fall back cleanly in GR sizing."""

import numpy as np
import pytest
import torch
from dreamplace.flows.post_gp.rc_sizing import exclude_bidirectional_inout_driver_conflicts
from dreamplace.ops.gr_parasitics.route_snapshot import PinMapping, prepare_snapshot


def test_excludes_top_level_inout_driver_conflict_to_fallback_rc(snapshot_inputs):
    route, rc, mapping, identity = snapshot_inputs
    # Mirror real bidirectional INOUT nets (e.g. ddr_dqs_0 / usb_dp):
    # top-level INOUT port has pin_is_driver=0 in native GR, while an internal
    # cell output has pin_is_driver=1, and PyDB marks the top-level port as driver.
    pin_names = ["ddr_dqs_0", "U1:A", "U_DRV:Q"]
    pin_is_driver = np.array([0, 0, 1], dtype=np.int32)
    inout_route = dict(route, pin_names=pin_names, pin_is_driver=pin_is_driver)
    inout_mapping = PinMapping(
        {"ddr_dqs_0": 0, "U1:A": 1, "U_DRV:Q": 2},
        mapping.net_names,
        mapping.pin_net,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([True]),
    )

    # Raw prepare_snapshot still fails loudly on driver mismatch.
    with pytest.raises(RuntimeError, match="native/PyDB driver mismatch"):
        prepare_snapshot(inout_route, rc, inout_mapping, identity)

    # rc_sizing excludes the bidirectional top-level IO net to fallback RC.
    filtered_mapping, excluded = exclude_bidirectional_inout_driver_conflicts(
        inout_route, inout_mapping
    )
    assert excluded == list(mapping.net_names.keys())
    assert not filtered_mapping.eligible_nets[0].item()
    assert inout_mapping.eligible_nets[0].item()

    snapshot = prepare_snapshot(inout_route, rc, filtered_mapping, identity)
    assert snapshot.net_ids.numel() == 0
    assert snapshot.filtered_net_count == 1


def test_internal_only_driver_conflict_is_not_silently_excluded(snapshot_inputs):
    route, rc, mapping, identity = snapshot_inputs
    pin_names = ["U0:Y", "U1:A", "U3:A"]
    pin_is_driver = np.array([1, 0, 0], dtype=np.int32)
    internal_route = dict(route, pin_names=pin_names, pin_is_driver=pin_is_driver)
    mismatched_mapping = PinMapping(
        {"U0:Y": 0, "U1:A": 1, "U3:A": 2},
        mapping.net_names,
        mapping.pin_net,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([True]),
    )
    filtered_mapping, excluded = exclude_bidirectional_inout_driver_conflicts(
        internal_route, mismatched_mapping
    )
    assert excluded == []
    assert filtered_mapping.eligible_nets[0].item()
    with pytest.raises(RuntimeError, match="native/PyDB driver mismatch"):
        prepare_snapshot(internal_route, rc, filtered_mapping, identity)
