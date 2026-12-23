"""Select the timing operators for the physical state committed by placement."""

import copy
from pathlib import Path

import torch


def committed_sta_params(params):
    sta = copy.copy(params)
    sta.global_place_flag = 0
    sta.legalize_flag = 0
    sta.detailed_place_flag = 0
    sta.placement_sizing_mode = "place_only"
    sta.sizing_parameterization = "logits"
    sta.timing_surrogate_mode = "lut_only"
    sta.timing_opt_enabled = 0
    sta.differentiable_timing_obj = 0
    sta.diff_timing_driven_placement = 0
    sta.enable_relaxed_buffer_timing = False
    return sta


def timing_after_writeback(placer, params, placedb, model):
    """Keep topology, positions and timing tensors on the same generation."""
    lease = getattr(getattr(placer, "data_collections", None), "timing_model_lease", None)
    if lease is None or lease.is_current():
        return placer, model

    if placedb is None:
        placedb = placer.placedb
    sta_params = committed_sta_params(params)
    fresh = type(placer)(sta_params, placedb, placer.timer)
    return fresh, fresh._build_sta_model(sta_params, placedb)


@torch.no_grad()
def evaluate_final_timing(placer, params, placedb, model):
    """Report timing and wirelength before any subsequent projection writeback."""
    owner, model = timing_after_writeback(placer, params, placedb, model)
    pos = owner.pos[0]
    topology = owner._refresh_live_timing_topology(pos)
    if getattr(params, "dump_flute_length_flag", False):
        _write_flute_lengths(params, placedb, owner.data_collections, topology)

    values = model.timing_obj(pos)
    if hasattr(model, "check_log") and not placer._openroad_backed_aimp_db_enabled(params):
        model.check_log(*values)
    placer._record_timing_metrics(*values)
    return owner.op_collections.rsmt_wl_op(pos) / placedb.dbu, topology["node_x"].device


def _write_flute_lengths(params, placedb, data, topology):
    x, y = topology["node_x"], topology["node_y"]
    src, dst = data.flat_pin_from, data.flat_pin_to
    lengths = (
        (torch.abs(x[src] - x[dst]) + torch.abs(y[src] - y[dst]))
        / params.scale_factor
        / placedb.dbu
    )
    path = Path(params.result_dir) / f"{params.design_name()}_flute_length.txt"
    with path.open("w") as stream:
        stream.write("net_name, flute_length (um), cap (pF)\n")
        for net_id in range(placedb.num_nets):
            start, end = data.net_flat_topo_sort_start[net_id : net_id + 2]
            nodes = data.net_flat_topo_sort[start:end]
            starts = data.flat_pin_to_start[nodes]
            ends = data.flat_pin_to_start[nodes + 1]
            length = sum(lengths[a:b].sum().item() for a, b in zip(starts, ends))
            stream.write(f"{placedb.net_names[net_id]}, {length}, {placedb.c_unit * length}\n")
