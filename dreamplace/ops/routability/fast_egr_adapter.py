# SPDX-License-Identifier: Apache-2.0

"""Connect placement grids and FLUTE trees to FastEGR."""

import hashlib
import logging
import sys

import numpy as np
import torch

from .gpugr_context import compute_route_grid_like_xplace, extract_movable_lpos
from .profile_timing import l_shape_log_verbose, profile_scope
from .route_map_utils import (
    normalize_placedb_name,
    project_xy_map,
    resolve_l_shape_wire_width,
)


def as_bool(value, default=False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("", "0", "false", "no", "off"):
            return False
        try:
            return bool(float(text))
        except ValueError as exc:
            raise ValueError(f"Invalid boolean flag value: {value!r}") from exc
    return bool(value)


def _as_num(value, caster, default):
    return caster(default if value is None else value)


def is_fast_egr_l_shape_enabled(params) -> bool:
    return as_bool(getattr(params, "fast_egr_l_shape_flag", 0), False)


def validate_fast_egr_params(params):
    use_l_shape = is_fast_egr_l_shape_enabled(params)
    use_area_adjust = is_fast_egr_area_adjust_enabled(params)
    if not (use_l_shape or use_area_adjust):
        return
    _ensure_ecc_engine(params)
    if use_l_shape and as_bool(getattr(params, "l_shape_use_ggr_topology", 0), False):
        raise RuntimeError(
            "l_shape_use_ggr_topology is incompatible with fast_egr_l_shape_flag=1"
        )
    fast_egr_active = (
        use_l_shape and as_bool(getattr(params, "l_shape_routability_flag", 0), False)
    ) or (
        use_area_adjust and as_bool(getattr(params, "routability_opt_flag", 0), False)
    )
    if fast_egr_active and as_bool(getattr(params, "macro_only", 0), False):
        logging.warning(
            "FastEGR uses static macro obstacles; "
            "macro_only=1 moves macros without refreshing static supply."
        )


def invalidate_fast_egr_state(placedb):
    for key in (
        "_fast_egr_session",
        "_fast_egr_session_key",
        "_fast_egr_node_size_sig",
        "_fast_egr_last_pos",
        "_fast_egr_area_adjust_session",
        "_fast_egr_area_adjust_session_key",
    ):
        placedb.__dict__.pop(key, None)


def _ensure_ecc_engine(params):
    engine = str(getattr(params, "place_io_engine", "ecc") or "ecc").strip().lower()
    if engine not in ("ecc", "eccdb"):
        raise RuntimeError(f"FastEGR requires an ECC placement backend, got {engine!r}")
    return engine


def _coordinate_transform(params):
    return (
        1.0 / float(getattr(params, "scale_factor", 1.0) or 1.0),
        getattr(params, "shift_factor", (0.0, 0.0)),
    )


def _load_ecc_py():
    # Importing the same native extension under two names double-registers
    # its process-global state and can abort the interpreter on shutdown.
    ecc_mod = sys.modules.get("ecc_tools_bin.ecc_py") or sys.modules.get("ecc_py")
    if ecc_mod is None:
        try:
            import ecc_tools_bin.ecc_py as ecc_mod
        except ModuleNotFoundError as exc:
            if exc.name not in {"ecc_tools_bin", "ecc_tools_bin.ecc_py"}:
                raise
            import ecc_py as ecc_mod
    if not hasattr(ecc_mod, "FastEgrSession"):
        raise ImportError("The active ECC binding does not provide FastEgrSession")
    return ecc_mod


def _get_session(
    params, placedb, grid, *, bbox, exact_track_clearance, inflation=False
):
    engine = _ensure_ecc_engine(params)
    config = dict(
        uniform_mode=True,
        bottom_routing_layer=str(
            getattr(params, "fast_egr_bottom_routing_layer", "")
            or getattr(params, "gpugr_bottom_routing_layer", "")
            or ""
        ),
        top_routing_layer=str(
            getattr(params, "fast_egr_top_routing_layer", "")
            or getattr(params, "gpugr_top_routing_layer", "")
            or ""
        ),
        num_threads=int(getattr(params, "num_threads", 0) or 0),
    )
    if exact_track_clearance:
        config["exact_track_clearance"] = True
    if bbox == "core":
        unscale, shift = _coordinate_transform(params)
        for name, offset in zip(("xl", "yl", "xh", "yh"), (shift[0], shift[1]) * 2):
            config[name] = float(getattr(placedb, name)) * unscale + float(offset)

    # Inflation can resample the shared core grid without resetting L-shape history.
    share = (
        inflation
        and bbox == "core"
        and exact_track_clearance
        == as_bool(getattr(params, "fast_egr_exact_track_clearance", 0))
    )
    separate = inflation and not share
    slot = "_fast_egr_area_adjust_session" if separate else "_fast_egr_session"
    settings = {
        k: round(v, 3) if isinstance(v, float) else v for k, v in config.items()
    }
    key = (
        id(getattr(placedb, "rawdb", None)),
        int(getattr(placedb, "topology_generation", 0) or 0),
        settings,
    )
    previous_key, previous_grid = getattr(placedb, slot + "_key", None) or (None, None)
    if previous_key == key and (previous_grid == grid or share):
        return getattr(placedb, slot), previous_grid

    options = dict(config, nx=grid[0], ny=grid[1])
    if engine == "eccdb":
        session = placedb.rawdb.create_fast_egr_session(options)
    else:
        options["build_netlist_from_idb"] = False
        session = _load_ecc_py().FastEgrSession(config_dict=options)
    if not separate:
        placedb.__dict__.pop("_fast_egr_node_size_sig", None)
        placedb.__dict__.pop("_fast_egr_last_pos", None)
    setattr(placedb, slot, session)
    setattr(placedb, slot + "_key", (key, grid))
    if l_shape_log_verbose(params) >= 1:
        logging.info(
            "FastEGR session mode=%s bbox=%s grid=%dx%d",
            "inflation" if inflation else "l_shape",
            bbox,
            *grid,
        )
    return session, grid


def get_or_create_fast_egr_session(params, placedb, num_bins_x, num_bins_y):
    exact_track_clearance = as_bool(
        getattr(params, "fast_egr_exact_track_clearance", 0)
    )
    grid = (int(num_bins_x), int(num_bins_y))
    session, _ = _get_session(
        params, placedb, grid, bbox="core", exact_track_clearance=exact_track_clearance
    )
    return session


def get_or_create_fast_egr_area_adjust_session(params, placedb, num_bins_x, num_bins_y):
    bbox = (
        str(getattr(params, "fast_egr_area_adjust_bbox_mode", "die") or "die")
        .strip()
        .lower()
    )
    if bbox not in ("die", "core"):
        raise ValueError(
            f"fast_egr_area_adjust_bbox_mode must be 'die' or 'core', got {bbox!r}"
        )
    exact_track_clearance = as_bool(
        getattr(params, "fast_egr_area_adjust_exact_track_clearance", 1), True
    )
    grid = (int(num_bins_x), int(num_bins_y))
    return _get_session(
        params,
        placedb,
        grid,
        bbox=bbox,
        exact_track_clearance=exact_track_clearance,
        inflation=True,
    )


def _array(values, dtype=None):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.ascontiguousarray(values, dtype=dtype).reshape(-1)


def build_steiner_edge_net_ids(
    placedb, steiner_topo_op, edge_from_np, edge_to_np, num_vertices, num_real_pins
):
    if not 0 <= num_real_pins <= num_vertices:
        raise ValueError("Invalid FLUTE real pin count")
    if len(placedb.pin2net_map) < num_real_pins:
        raise ValueError("FLUTE real pins exceed pin2net_map length")
    if edge_from_np.shape != edge_to_np.shape:
        raise ValueError("FLUTE edge endpoint arrays must have the same shape")
    vertex_to_net = np.full(num_vertices, -1, dtype=np.int32)
    vertex_to_net[:num_real_pins] = _array(
        placedb.pin2net_map[:num_real_pins], np.int32
    )
    starts = getattr(steiner_topo_op, "net_steiner_start", None)
    if starts is not None and len(starts):
        starts = _array(starts, np.int64)
        counts = np.diff(starts)
        if (
            starts[0] != num_real_pins
            or starts[-1] != num_vertices
            or np.any(counts < 0)
        ):
            raise ValueError(
                "FLUTE net_steiner_start does not span the Steiner vertices"
            )
        vertex_to_net[num_real_pins:] = np.repeat(
            np.arange(len(counts), dtype=np.int32), counts
        )

    u, v = edge_from_np, edge_to_np
    valid = (u >= 0) & (v >= 0) & (u < num_vertices) & (v < num_vertices)
    edge_net_ids = np.full(u.shape, -1, dtype=np.int32)
    from_net = vertex_to_net[u[valid]]
    edge_net_ids[valid] = np.where(from_net >= 0, from_net, vertex_to_net[v[valid]])
    return edge_net_ids


def _size_signature(placedb, model):
    count = placedb.num_movable_nodes
    digest = hashlib.blake2b(digest_size=16)
    live = getattr(model, "data_collections", None)
    for name in ("node_size_x", "node_size_y"):
        sizes = _array(getattr(placedb, name)[:count])
        digest.update(sizes)
        live_sizes = getattr(live, name, None)
        if live_sizes is not None:
            current = _array(live_sizes[:count])
            if not np.shares_memory(current, sizes):
                digest.update(current)
    return count, digest.digest()


def _ignored_net_ids(placedb, *, net2pin_start=None, max_net_degree=0):
    from dreamplace.ops.buffer_insertion.net_eligibility import clock_net_ids

    ignored_ids = set(clock_net_ids(placedb))
    mapping = getattr(placedb, "net_name2id_map", {})
    names = getattr(placedb, "clock_net_names", ())
    if names is not None and mapping:
        for name in names:
            name = normalize_placedb_name(name)
            net_id = mapping.get(name, mapping.get(name.encode()))
            if net_id is not None:
                ignored_ids.add(int(net_id))
    degree_limit = int(max_net_degree) if max_net_degree is not None else 0
    if degree_limit > 0 and net2pin_start is not None:
        starts = np.asarray(net2pin_start, dtype=np.int64)
        if starts.ndim == 1 and starts.size > 1:
            high_deg = np.flatnonzero(np.diff(starts) > degree_limit)
            if high_deg.size:
                ignored_ids.update(int(i) for i in high_deg)
    return np.array(sorted(i for i in ignored_ids if i >= 0), dtype=np.int32)


def _refresh_config(params, reset_history, *, include_history=True):
    defaults = dict(
        num_iters=3,
        eta=0.5,
        tau=0.25,
        w_ovfl=10.0,
        w_util=1.0,
        w_macro=100.0,
        mov_pin_weight=1.0,
        mov_bottom_pin_coeff=1.25,
        mov_orth_pin_coeff=0.10,
        via_weight=0.25,
    )
    if include_history:
        defaults.update(
            hysteresis_delta=0.10,
            steiner_match_max_dist_bins=1.5,
            moved_ratio_reset_threshold=0.50,
            cell_move_bin_threshold=3.0,
        )
    config = {
        key: _as_num(
            getattr(params, "fast_egr_" + key, default), type(default), default
        )
        for key, default in defaults.items()
    }
    for key, default in (
        ("include_mov_usage_in_solver", 1),
        ("enable_macro_inbox_z", 1),
    ):
        config[key] = as_bool(
            getattr(params, "fast_egr_" + key, default), bool(default)
        )
    want_soft = as_bool(getattr(params, "soft_l_assignment", 0), False)
    return dict(
        config,
        reset_history=bool(reset_history),
        return_topology=False,
        return_soft_l_prob=want_soft,
        return_hard_l_dir=True,
    )


def _flute_inputs(params, placedb, steiner_topo_op, pos):
    """Return FLUTE coordinates in DBU and the net ID of each edge."""
    unscale, shift = _coordinate_transform(params)
    sx = _array(_array(steiner_topo_op.newx) * unscale + shift[0], np.float32)
    sy = _array(_array(steiner_topo_op.newy) * unscale + shift[1], np.float32)
    u = _array(steiner_topo_op.flat_pin_from, np.int32)
    v = _array(steiner_topo_op.flat_pin_to, np.int32)
    starts = getattr(steiner_topo_op, "net_steiner_start", None)
    num_real_pins = (
        int(starts[0].item())
        if starts is not None and len(starts)
        else min(len(sx), len(getattr(placedb, "pin_names", [])))
    )
    edge_net_ids = build_steiner_edge_net_ids(
        placedb, steiner_topo_op, u, v, len(sx), num_real_pins
    )
    inputs = dict(
        steiner_x=sx,
        steiner_y=sy,
        edge_from=u,
        edge_to=v,
        edge_net_id=edge_net_ids,
        num_real_pins=num_real_pins,
        ignored_net_ids=_ignored_net_ids(placedb),
    )
    if pos is not None:
        x, y = extract_movable_lpos(pos, params, placedb)
        inputs.update(node_x=_array(x, np.float32), node_y=_array(y, np.float32))
    return inputs


def prepare_l_shape_inputs_from_fast_egr(
    params, placedb, pos, steiner_topo_op, model=None, reset_history=False
):
    nx = int(getattr(params, "num_bins_x", placedb.num_bins_x))
    ny = int(getattr(params, "num_bins_y", placedb.num_bins_y))
    session = get_or_create_fast_egr_session(params, placedb, nx, ny)
    refresh_args = _flute_inputs(params, placedb, steiner_topo_op, pos)
    signature = _size_signature(placedb, model)
    changed = signature != getattr(placedb, "_fast_egr_node_size_sig", signature)
    config = _refresh_config(params, reset_history or changed)
    with profile_scope(
        params, "fast_egr_prepare.refresh", tensor=pos, grid=f"{nx}x{ny}"
    ):
        result = session.refresh(**refresh_args, config_dict=config)
    placedb._fast_egr_node_size_sig = signature
    placedb._fast_egr_last_pos = pos
    metrics = result["metrics"]
    if l_shape_log_verbose(params) >= 1:
        logging.info(
            "FastEGR elapsed_ms=%(elapsed_ms).2f (prep/topo/solver/output="
            "%(prep_ms).2f/%(topo_ms).2f/%(solver_ms).2f/%(output_ms).2f) "
            "h_util_max/top1=%(h_util_max).3f/%(h_util_top1pct).3f "
            "v_util_max/top1=%(v_util_max).3f/%(v_util_top1pct).3f "
            "overflow_nets=%(num_overflow_nets)d "
            "flip_ratio=%(flip_ratio).3f moved_ratio=%(moved_ratio).3f "
            "macro_detour=%(macro_detour_edge_count)d "
            "hist_reset=%(history_reset_triggered)s",
            metrics,
        )

    def tensor(key):
        return torch.as_tensor(result[key], device=pos.device, dtype=pos.dtype)

    inputs = {
        "metrics": metrics,
        "wire_width": resolve_l_shape_wire_width(
            placedb, route_xsize=nx, route_ysize=ny
        ),
        "hard_l_dir": torch.from_numpy(_array(result["hard_l_dir"], np.int32)),
    }
    if config["return_soft_l_prob"] and "soft_l_prob" in result:
        inputs["soft_l_prob"] = torch.from_numpy(
            _array(result["soft_l_prob"], np.float32)
        ).to(dtype=pos.dtype)
    alpha_mov = _as_num(getattr(params, "fast_egr_mov_usage_weight", 1.0), float, 1.0)
    alpha_via = _as_num(getattr(params, "fast_egr_via_usage_weight", 1.0), float, 1.0)
    for axis in ("h", "v"):
        supply = tensor("raw_capacity_" + axis)
        mov = tensor("mov_usage_" + axis)
        wire = tensor("wire_demand_" + axis)
        via = tensor("via_demand_" + axis)
        inputs["supply_map_" + axis] = supply
        inputs["supply_original_" + axis] = supply.clone()
        inputs["fix_usage_map_" + axis] = (
            tensor("fix_usage_" + axis) + alpha_mov * mov + alpha_via * via
        ).clamp(min=0)
        inputs["raw_wire_demand_map_" + axis] = wire
        inputs["demand_map_" + axis] = wire + via
    for key in ("supply_map", "fix_usage_map", "raw_wire_demand_map", "demand_map"):
        inputs[key] = inputs[key + "_h"] + inputs[key + "_v"]
    inputs["supply_original"] = inputs["supply_map"].clone()
    return inputs


class FastEGRDirectionResolver:
    """Refresh L-directions after a FLUTE rebuild without advancing route history."""

    def __init__(self, params, placedb, model=None, pos=None):
        self.params = params
        self.placedb = placedb
        self.model = model
        self.pos = pos

    def resolve_l_directions(self, steiner_topo_op):
        params, placedb = self.params, self.placedb
        nx = int(getattr(params, "num_bins_x", placedb.num_bins_x))
        ny = int(getattr(params, "num_bins_y", placedb.num_bins_y))
        session = get_or_create_fast_egr_session(params, placedb, nx, ny)
        config = _refresh_config(params, reset_history=False)
        config["update_history"] = False
        pos = (
            self.pos
            if self.pos is not None
            else getattr(placedb, "_fast_egr_last_pos", None)
        )
        result = session.refresh(
            **_flute_inputs(params, placedb, steiner_topo_op, pos), config_dict=config
        )
        l_shape_op = (
            getattr(self.model, "l_shape_routability_op", None)
            if self.model is not None
            else None
        )
        if (
            l_shape_op is not None
            and config["return_soft_l_prob"]
            and "soft_l_prob" in result
        ):
            l_shape_op.set_external_soft_l_prob(
                torch.from_numpy(_array(result["soft_l_prob"], np.float32)),
                topology_generation=getattr(
                    steiner_topo_op, "topology_generation", None
                ),
            )
        return torch.from_numpy(_array(result["hard_l_dir"], np.int32))


def is_fast_egr_area_adjust_enabled(params) -> bool:
    return as_bool(getattr(params, "fast_egr_area_adjust_flag", 0), False)


def sync_route_grid_for_fast_egr(params, placedb, model=None):
    """Select the inflation grid independently of the persistent session grid."""
    grid_mode = (
        str(
            getattr(params, "fast_egr_area_adjust_grid_mode", "placement")
            or "placement"
        )
        .strip()
        .lower()
    )
    if grid_mode == "route_grid":
        grid = compute_route_grid_like_xplace(params, placedb)
    elif grid_mode == "placement":
        grid = (
            _as_num(getattr(params, "route_num_bins_x", 0), int, 0),
            _as_num(getattr(params, "route_num_bins_y", 0), int, 0),
        )
        auto_bins = as_bool(getattr(params, "auto_adjust_bins", 0), False) or as_bool(
            getattr(params, "enhanced_auto_adjust_bins", 0), False
        )
        if auto_bins or min(grid) <= 0:
            grid = (
                int(getattr(params, "num_bins_x", placedb.num_bins_x)),
                int(getattr(params, "num_bins_y", placedb.num_bins_y)),
            )
    else:
        raise ValueError(
            "fast_egr_area_adjust_grid_mode must be 'placement' "
            f"or 'route_grid'; got {grid_mode!r}"
        )
    previous = (
        getattr(placedb, "num_routing_grids_x", None),
        getattr(placedb, "num_routing_grids_y", None),
    )
    params.route_num_bins_x, params.route_num_bins_y = grid
    placedb.num_routing_grids_x, placedb.num_routing_grids_y = grid
    if previous != grid and model is not None:
        model.refresh_routability_operators()
    return grid


def _session_grid_bounds(session):
    get_info = getattr(session, "get_grid_info", None)
    if not callable(get_info):
        return None
    info = get_info()
    if not isinstance(info, dict):
        return None
    vals = tuple(info.get(k) for k in ("xl", "yl", "xh", "yh"))
    if all(isinstance(v, (int, float, np.floating, np.integer)) for v in vals):
        return tuple(float(v) for v in vals)
    return None


def _routing_grid_bounds_dbu(params, placedb):
    unscale, shift = _coordinate_transform(params)
    xl = getattr(placedb, "routing_grid_xl", None)
    yl = getattr(placedb, "routing_grid_yl", None)
    xh = getattr(placedb, "routing_grid_xh", None)
    yh = getattr(placedb, "routing_grid_yh", None)
    if None in (xl, yl, xh, yh):
        xl, yl, xh, yh = placedb.xl, placedb.yl, placedb.xh, placedb.yh
    return (
        float(xl) * unscale + float(shift[0]),
        float(yl) * unscale + float(shift[1]),
        float(xh) * unscale + float(shift[0]),
        float(yh) * unscale + float(shift[1]),
    )


def _extract_live_pin_inputs(params, placedb, pin_pos_op, pos):
    with torch.no_grad():
        pin_pos = pin_pos_op(pos)
    num_pins = getattr(placedb, "num_pins", pin_pos.numel() // 2)
    if pin_pos.ndim != 1 or pin_pos.numel() != 2 * num_pins:
        raise ValueError("Expected flat pin positions with length 2 * num_pins")
    coords = _array(pin_pos)
    unscale, shift = _coordinate_transform(params)
    pin_x = _array(coords[:num_pins] * unscale + shift[0], np.float32)
    pin_y = _array(coords[num_pins:] * unscale + shift[1], np.float32)
    pin_nodes = getattr(placedb, "pin2node_map", None)
    pin_movable = None
    if (
        pin_nodes is not None
        and len(pin_nodes) >= num_pins
        and getattr(placedb, "num_movable_nodes", None) is not None
    ):
        pin_movable = _array(pin_nodes[:num_pins], np.int64) < int(
            placedb.num_movable_nodes
        )
    return pin_x, pin_y, pin_movable


def _area_adjust_ignore_net_degree(params):
    value = getattr(params, "fast_egr_area_adjust_ignore_net_degree", 100)
    return 100 if value is None else int(value)


def _area_adjust_refresh_config(params):
    def option(name, default):
        value = getattr(params, "fast_egr_area_adjust_" + name, default)
        return default if value is None else value

    config = _refresh_config(params, reset_history=True, include_history=False)
    config.update(
        update_history=False,
        compute_inflation_map=True,
        return_soft_l_prob=False,
        return_hard_l_dir=False,
        eff_cap_floor_ratio=float(option("eff_cap_floor_ratio", 0.25)),
        mask_macro_blocked_overflow=as_bool(option("mask_macro_blocked", 1), True),
        enable_macro_outbox_u=as_bool(option("enable_macro_outbox_u", 1), True),
        max_outbox_detour_bins=int(option("max_outbox_detour_bins", 48)),
        outbox_detour_len_penalty=float(option("outbox_detour_len_penalty", 0.05)),
        outbox_u_max_channels=int(option("outbox_u_max_channels", 8)),
        outbox_u_tau=float(option("outbox_u_tau", 4.0)),
        outbox_u_trunk_spread=int(option("outbox_u_trunk_spread", 6)),
        solver_use_eff_cap=as_bool(option("solver_use_eff_cap", 1), True),
        exempt_endpoint_macro_block=as_bool(
            option("exempt_endpoint_macro_block", 1), True
        ),
        enable_congestion_z=as_bool(option("enable_congestion_z", 1), True),
        congestion_z_max_channels=int(option("congestion_z_max_channels", 6)),
        congestion_z_tau=float(option("congestion_z_tau", 2.0)),
        pin_via_bottom_coeff=float(option("pin_via_bottom_coeff", 2.0)),
        pin_via_orth_coeff=float(option("pin_via_orth_coeff", 1.6)),
        num_iters=int(option("num_iters", 3)),
    )
    return config


class FastEGRAreaAdjust:
    """Estimate cell inflation from live pin coordinates on shared static supply."""

    def __init__(self, params, placedb, pin_pos_op):
        self.params = params
        self.placedb = placedb
        self.pin_pos_op = pin_pos_op
        self.last_result = None
        self.last_metrics = {}
        self.last_src_bounds = None
        self.last_dst_bounds = None

    def forward(self, pos):
        db = self.placedb
        grid = (int(db.num_routing_grids_x), int(db.num_routing_grids_y))
        if min(grid) <= 0:
            raise ValueError("FastEGR inflation requires a positive routing grid")

        session, session_grid = get_or_create_fast_egr_area_adjust_session(
            self.params, db, *grid
        )
        pin_x, pin_y, pin_movable = _extract_live_pin_inputs(
            self.params, db, self.pin_pos_op, pos
        )

        mode = (
            str(
                getattr(self.params, "fast_egr_area_adjust_congestion_mode", "max_hv")
                or "max_hv"
            )
            .strip()
            .lower()
        )
        mode_map = {"max_hv": 0, "max_hv_effective": 1, "union": 2}
        if mode not in mode_map:
            raise ValueError(
                "fast_egr_area_adjust_congestion_mode must be one of "
                f"{tuple(mode_map)}; got {mode!r}"
            )
        config = _area_adjust_refresh_config(self.params)
        config["inflation_congestion_mode"] = mode_map[mode]
        flat_net2pin_start = _array(db.flat_net2pin_start_map, np.int32)
        result = session.refresh(
            pin_x=pin_x,
            pin_y=pin_y,
            flat_net2pin=_array(db.flat_net2pin_map, np.int32),
            flat_net2pin_start=flat_net2pin_start,
            pin_movable=pin_movable,
            ignored_net_ids=_ignored_net_ids(
                db,
                net2pin_start=flat_net2pin_start,
                max_net_degree=_area_adjust_ignore_net_degree(self.params),
            ),
            config_dict=config,
        )
        overflow = torch.as_tensor(
            result["inflation_overflow"], device=pos.device, dtype=pos.dtype
        )
        src_bounds = _session_grid_bounds(session)
        dst_bounds = (
            _routing_grid_bounds_dbu(self.params, db)
            if src_bounds is not None
            else None
        )
        utilization = (
            project_xy_map(overflow, src_bounds, dst_bounds, *grid) + 1.0
        ).contiguous()
        metrics = result["metrics"]
        self.last_result = result
        self.last_src_bounds = src_bounds
        self.last_dst_bounds = dst_bounds
        self.last_metrics = dict(
            metrics,
            gr_est_shorts=metrics["est_shorts"],
            elapsed_sec=metrics["elapsed_ms"] / 1000.0,
            congestion_mode=mode,
            route_xsize=grid[0],
            route_ysize=grid[1],
        )
        logging.info(
            "FastEGR inflation signal=%s grid=%dx%d session=%dx%d "
            "ovfl_max=%.3f ovfl_mean=%.3f "
            "ovfl_bin%%=%.2f h_util_max/top1=%.3f/%.3f v_util_max/top1=%.3f/%.3f "
            "overflow_nets=%d est_shorts=%.3f outbox_detours=%d elapsed_ms=%.2f",
            mode,
            *grid,
            *session_grid,
            metrics["inflation_ovfl_max"],
            metrics["inflation_ovfl_mean"],
            100 * metrics["inflation_ovfl_bin_ratio"],
            metrics["h_util_max"],
            metrics["h_util_top1pct"],
            metrics["v_util_max"],
            metrics["v_util_top1pct"],
            metrics["num_overflow_nets"],
            metrics["est_shorts"],
            metrics["outbox_detour_edge_count"],
            metrics["elapsed_ms"],
        )
        return utilization

    __call__ = forward
