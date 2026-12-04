"""Timing-driven net weighting for ABCDPlace detailed placement.

Computes per-net criticality weights from post-legalization STA pin slacks so
K-Reorder, Independent Set Matching, and Global Swap minimize timing-weighted
HPWL instead of undoing timing-driven global placement clustering.
"""

import logging
import math
import time
from typing import Iterable, Optional, Tuple

import torch

from dreamplace.flows.post_gp.detailed_place_star_tdp import (
    compute_detailed_place_star_tdp_guidance,
    compute_detailed_place_star_tdp_net_weights,
    evaluate_star_tdp_adjoints,
)
from dreamplace.ops.utility.star_pairs import StarPairCSR

_UNCONSTRAINED_SLACK_ABS = 1.0e15


def compute_detailed_place_net_weights(
    pin_slack: torch.Tensor,
    flat_net2pin_map: torch.Tensor,
    flat_net2pin_start_map: torch.Tensor,
    *,
    wns: Optional[float] = None,
    max_weight: float = 10.0,
    exponent: float = 2.0,
    slack_margin_ratio: float = 0.05,
    ignore_net_degree: Optional[int] = None,
    clock_net_ids: Optional[Iterable[int]] = None,
    zero_clock_net_weight: bool = False,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, dict]:
    """Map per-pin timing slacks to per-net detailed-placement weights.

    For each eligible net ``e`` with worst pin slack ``s_e``:
      - If ``wns < 0``:
          ``m = max(0, slack_margin_ratio * |wns|)``
          ``c_e = clip((s_e - m) / (wns - m), 0, 1)``
          ``w_e = 1 + (max_weight - 1) * c_e ** exponent``
      - Otherwise all eligible nets keep weight ``1.0``.
    """
    starts = torch.as_tensor(flat_net2pin_start_map, dtype=torch.long).reshape(-1)
    num_nets = max(0, int(starts.numel()) - 1)
    target_device = device if device is not None else torch.device("cpu")
    if num_nets == 0:
        empty = torch.empty(0, dtype=dtype, device=target_device)
        return empty, {
            "status": "empty",
            "num_nets": 0,
            "num_negative_nets": 0,
            "num_weighted_nets": 0,
            "wns": 0.0,
            "max_weight_actual": 1.0,
            "mean_weight": 1.0,
        }

    net_weights = torch.ones(num_nets, dtype=torch.float64)
    max_w = max(1.0, float(max_weight))
    exp = max(1.0e-6, float(exponent))
    margin_ratio = max(0.0, float(slack_margin_ratio))

    slack_cpu = torch.as_tensor(pin_slack, dtype=torch.float64).detach().cpu().reshape(-1)
    flat_pins = torch.as_tensor(flat_net2pin_map, dtype=torch.long).detach().cpu().reshape(-1)
    starts_cpu = starts.detach().cpu()

    degrees = starts_cpu[1 : num_nets + 1] - starts_cpu[:num_nets]
    eligible = degrees >= 2
    if ignore_net_degree is not None and int(ignore_net_degree) > 0:
        eligible = eligible & (degrees < int(ignore_net_degree))

    total_entries = int(starts_cpu[num_nets].item())
    net_slack = torch.full((num_nets,), float("inf"), dtype=torch.float64)
    if total_entries > 0 and slack_cpu.numel() > 0:
        flat_pins_slice = flat_pins[:total_entries]
        net_ids = torch.repeat_interleave(
            torch.arange(num_nets, dtype=torch.long), degrees
        )
        valid_pin = (flat_pins_slice >= 0) & (flat_pins_slice < slack_cpu.numel())
        if bool(valid_pin.any().item()):
            pin_vals = slack_cpu[flat_pins_slice[valid_pin]]
            finite_pin = torch.isfinite(pin_vals) & (
                pin_vals.abs() < _UNCONSTRAINED_SLACK_ABS
            )
            if bool(finite_pin.any().item()):
                v_nets = net_ids[valid_pin][finite_pin]
                v_slacks = pin_vals[finite_pin]
                if hasattr(net_slack, "scatter_reduce_"):
                    net_slack.scatter_reduce_(
                        0, v_nets, v_slacks, reduce="amin", include_self=True
                    )
                else:
                    for n_id, val in zip(v_nets.tolist(), v_slacks.tolist()):
                        if val < net_slack[n_id].item():
                            net_slack[n_id] = val

    finite_net = eligible & torch.isfinite(net_slack)
    ref_wns = None
    if wns is not None and math.isfinite(float(wns)):
        ref_wns = float(wns)
    elif bool(finite_net.any().item()):
        ref_wns = float(net_slack[finite_net].min().item())
    else:
        ref_wns = 0.0

    neg_mask = finite_net & (net_slack < 0.0)
    num_negative_nets = int(neg_mask.sum().item())

    if ref_wns < 0.0 and max_w > 1.0 and bool(finite_net.any().item()):
        margin = margin_ratio * abs(ref_wns)
        denom = ref_wns - margin  # strictly negative
        crit = torch.zeros(num_nets, dtype=torch.float64)
        crit_vals = torch.clamp((net_slack[finite_net] - margin) / denom, 0.0, 1.0)
        crit[finite_net] = crit_vals
        net_weights = 1.0 + (max_w - 1.0) * torch.pow(crit, exp)
        net_weights = torch.where(eligible, net_weights, torch.ones_like(net_weights))

    if zero_clock_net_weight and clock_net_ids is not None:
        clk_idx = [
            int(nid) for nid in clock_net_ids if 0 <= int(nid) < num_nets
        ]
        if clk_idx:
            net_weights[clk_idx] = 0.0

    weighted_mask = net_weights > 1.0 + 1.0e-6
    summary = {
        "status": "active" if bool(weighted_mask.any().item()) else "unit",
        "mode": "slack",
        "num_nets": num_nets,
        "num_negative_nets": num_negative_nets,
        "num_weighted_nets": int(weighted_mask.sum().item()),
        "wns": float(ref_wns),
        "max_weight_actual": float(net_weights.max().item()),
        "mean_weight": float(net_weights.mean().item()),
    }
    return net_weights.to(dtype=dtype, device=target_device).contiguous(), summary


def find_movable_clock_tree_nodes(
    clock_net_ids: Optional[Iterable[int]],
    net2driver_pin_map: Optional[torch.Tensor],
    pin2node_map: Optional[torch.Tensor],
    flat_node2pin_map: torch.Tensor,
    flat_node2pin_start_map: torch.Tensor,
    pin2net_map: torch.Tensor,
    *,
    num_movable_nodes: int,
) -> list[int]:
    """Identify movable cells that drive clock nets (CTS buffers/inverters/ICGs).

    Registers whose clock pins are sinks of clock nets are NOT locked here; only
    movable cells whose output drives a clock net are returned, walking upstream
    through 2-pin buffer/inverter chains so trunk clock buffers are included even
    when only leaf clock pins were seeded.
    """
    if not clock_net_ids or num_movable_nodes <= 0:
        return []

    p2net_cpu = torch.as_tensor(pin2net_map, dtype=torch.long).detach().cpu().reshape(-1)
    node_pins_cpu = torch.as_tensor(flat_node2pin_map, dtype=torch.long).detach().cpu().reshape(-1)
    node_starts_cpu = (
        torch.as_tensor(flat_node2pin_start_map, dtype=torch.long).detach().cpu().reshape(-1)
    )
    n_mov = min(int(num_movable_nodes), max(0, int(node_starts_cpu.numel()) - 1))
    if n_mov == 0 or p2net_cpu.numel() == 0:
        return []

    max_net_from_pins = int(p2net_cpu.max().item()) + 1 if p2net_cpu.numel() > 0 else 0
    drv_cpu = (
        torch.as_tensor(net2driver_pin_map, dtype=torch.long).detach().cpu().reshape(-1)
        if net2driver_pin_map is not None
        else None
    )
    p2node_cpu = (
        torch.as_tensor(pin2node_map, dtype=torch.long).detach().cpu().reshape(-1)
        if pin2node_map is not None
        else None
    )
    num_nets = max(max_net_from_pins, int(drv_cpu.numel()) if drv_cpu is not None else 0)
    if num_nets <= 0:
        return []

    seen_nets = {int(nid) for nid in clock_net_ids if 0 <= int(nid) < num_nets}
    if not seen_nets:
        return []

    locked_nodes: set[int] = set()

    # 1. Topology rule (works even when placeio_ecc masks net2driver_pin_map[clk] = -1):
    #    any movable cell connected to >= 2 distinct clock nets (CTS buffers/inverters,
    #    ICGs, clock muxes) or having all connected nets in seen_nets is a clock-tree cell,
    #    whereas sequential sinks only touch a single clock net on their CK pin.
    total_mov_pins = int(node_starts_cpu[n_mov].item())
    if total_mov_pins > 0 and total_mov_pins <= int(node_pins_cpu.numel()):
        clk_mask = torch.zeros(num_nets, dtype=torch.bool)
        clk_mask[torch.tensor(sorted(seen_nets), dtype=torch.long)] = True
        mov_pins = node_pins_cpu[:total_mov_pins]
        valid = (mov_pins >= 0) & (mov_pins < p2net_cpu.numel())
        if bool(valid.any().item()):
            degrees = node_starts_cpu[1 : n_mov + 1] - node_starts_cpu[:n_mov]
            owners = torch.repeat_interleave(torch.arange(n_mov, dtype=torch.long), degrees)
            v_owners = owners[valid]
            v_nets = p2net_cpu[mov_pins[valid]]
            in_net_range = (v_nets >= 0) & (v_nets < num_nets)
            v_owners = v_owners[in_net_range]
            v_nets = v_nets[in_net_range]
            is_clk = clk_mask[v_nets]
            clk_pin_counts = torch.bincount(v_owners[is_clk], minlength=n_mov)
            tot_pin_counts = torch.bincount(v_owners, minlength=n_mov)
            cand = torch.nonzero(
                (clk_pin_counts >= 2) | ((tot_pin_counts > 0) & (clk_pin_counts == tot_pin_counts))
            ).reshape(-1)
            for node_id in cand.tolist():
                p_beg = int(node_starts_cpu[node_id].item())
                p_end = int(node_starts_cpu[node_id + 1].item())
                clk_nets_on_node = {
                    int(p2net_cpu[int(node_pins_cpu[idx].item())].item())
                    for idx in range(p_beg, p_end)
                    if 0 <= int(node_pins_cpu[idx].item()) < p2net_cpu.numel()
                    and int(p2net_cpu[int(node_pins_cpu[idx].item())].item()) in seen_nets
                }
                if len(clk_nets_on_node) >= 2 or (
                    int(tot_pin_counts[node_id].item()) > 0
                    and int(clk_pin_counts[node_id].item()) == int(tot_pin_counts[node_id].item())
                ):
                    locked_nodes.add(int(node_id))

    # 2. Driver-map walk when net2driver_pin_map carries >= 0 clock drivers.
    if drv_cpu is not None and p2node_cpu is not None and p2node_cpu.numel() > 0:
        num_pins = int(p2node_cpu.numel())
        frontier = [nid for nid in seen_nets if nid < drv_cpu.numel()]
        while frontier:
            next_frontier: list[int] = []
            for nid in frontier:
                drv_pin = int(drv_cpu[nid].item())
                if not (0 <= drv_pin < num_pins):
                    continue
                node_id = int(p2node_cpu[drv_pin].item())
                if not (0 <= node_id < n_mov):
                    continue
                locked_nodes.add(node_id)
                p_beg = int(node_starts_cpu[node_id].item())
                p_end = int(node_starts_cpu[node_id + 1].item())
                if p_end - p_beg == 2 and p_end <= int(node_pins_cpu.numel()):
                    for idx in (p_beg, p_beg + 1):
                        pin_id = int(node_pins_cpu[idx].item())
                        if 0 <= pin_id < int(p2net_cpu.numel()):
                            up_net = int(p2net_cpu[pin_id].item())
                            if 0 <= up_net < drv_cpu.numel() and up_net not in seen_nets:
                                seen_nets.add(up_net)
                                next_frontier.append(up_net)
            frontier = next_frontier

    return sorted(locked_nodes)


def find_movable_clock_sink_nodes(
    clock_net_ids: Optional[Iterable[int]],
    flat_node2pin_map: torch.Tensor,
    flat_node2pin_start_map: torch.Tensor,
    pin2net_map: torch.Tensor,
    *,
    num_movable_nodes: int,
    excluded_node_ids: Optional[Iterable[int]] = None,
) -> list[int]:
    """Identify movable sequential clock-sink cells (registers/latches).

    Returns movable cells that connect to at least one clock net and are not in
    ``excluded_node_ids`` (such as locked CTS clock-tree buffers/ICGs).
    """
    if not clock_net_ids or num_movable_nodes <= 0:
        return []

    p2net_cpu = torch.as_tensor(pin2net_map, dtype=torch.long).detach().cpu().reshape(-1)
    node_pins_cpu = torch.as_tensor(flat_node2pin_map, dtype=torch.long).detach().cpu().reshape(-1)
    node_starts_cpu = (
        torch.as_tensor(flat_node2pin_start_map, dtype=torch.long).detach().cpu().reshape(-1)
    )
    n_mov = min(int(num_movable_nodes), max(0, int(node_starts_cpu.numel()) - 1))
    if n_mov == 0 or p2net_cpu.numel() == 0:
        return []

    num_nets = int(p2net_cpu.max().item()) + 1
    if num_nets <= 0:
        return []
    seen_nets = sorted({int(nid) for nid in clock_net_ids if 0 <= int(nid) < num_nets})
    if not seen_nets:
        return []

    total_mov_pins = int(node_starts_cpu[n_mov].item())
    if total_mov_pins <= 0 or total_mov_pins > int(node_pins_cpu.numel()):
        return []

    clk_mask = torch.zeros(num_nets, dtype=torch.bool)
    clk_mask[torch.tensor(seen_nets, dtype=torch.long)] = True
    mov_pins = node_pins_cpu[:total_mov_pins]
    valid = (mov_pins >= 0) & (mov_pins < p2net_cpu.numel())
    if not bool(valid.any().item()):
        return []

    degrees = node_starts_cpu[1 : n_mov + 1] - node_starts_cpu[:n_mov]
    owners = torch.repeat_interleave(torch.arange(n_mov, dtype=torch.long), degrees)[valid]
    nets = p2net_cpu[mov_pins[valid]]
    in_range = (nets >= 0) & (nets < num_nets)
    clk_owners = owners[in_range][clk_mask[nets[in_range]]].unique().tolist()
    if not excluded_node_ids:
        return [int(nid) for nid in clk_owners]
    excluded = {int(nid) for nid in excluded_node_ids}
    return [int(nid) for nid in clk_owners if int(nid) not in excluded]


def compute_detailed_place_node_max_disp(
    net_weights: Optional[torch.Tensor],
    flat_node2pin_map: torch.Tensor,
    flat_node2pin_start_map: torch.Tensor,
    pin2net_map: torch.Tensor,
    *,
    num_movable_nodes: int,
    row_height: float,
    critical_max_disp_rows: float = -1.0,
    sequential_node_ids: Optional[Iterable[int]] = None,
    sequential_max_disp_rows: float = -1.0,
    locked_node_ids: Optional[Iterable[int]] = None,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> Tuple[Optional[torch.Tensor], int]:
    """Build per-node Manhattan displacement limits by timing/clock role.

    Returns ``(node_max_disp, num_limited_nodes)`` where entries ``< 0`` mean
    unlimited movement (allowing combinational cells and newly inserted buffers
    to contract wirelength freely), ``> 0`` cap displacement (for sequential
    registers and optionally critical cells when ``critical_max_disp_rows >= 0``),
    and ``0`` locks CTS clock-tree buffers in place.
    """
    max_rows = float(critical_max_disp_rows)
    seq_rows = float(sequential_max_disp_rows)
    if num_movable_nodes <= 0:
        return None, 0

    starts_cpu = torch.as_tensor(flat_node2pin_start_map, dtype=torch.long).detach().cpu().reshape(-1)
    n_mov = min(int(num_movable_nodes), max(0, int(starts_cpu.numel()) - 1))
    if n_mov == 0:
        return None, 0

    locked_idx = (
        [int(nid) for nid in locked_node_ids if 0 <= int(nid) < n_mov]
        if locked_node_ids is not None
        else []
    )
    seq_idx = (
        [int(nid) for nid in sequential_node_ids if 0 <= int(nid) < n_mov]
        if sequential_node_ids is not None and seq_rows >= 0.0
        else []
    )
    has_weights = net_weights is not None and net_weights.numel() > 0 and max_rows >= 0.0
    if not has_weights and not seq_idx and not locked_idx:
        return None, 0

    row_h = max(0.0, float(row_height))
    node_max_disp = torch.full((n_mov,), -1.0, dtype=torch.float64)
    total_entries = int(starts_cpu[n_mov].item())
    if has_weights and total_entries > 0:
        nw_cpu = torch.as_tensor(net_weights, dtype=torch.float64).detach().cpu().reshape(-1)
        degrees = starts_cpu[1 : n_mov + 1] - starts_cpu[:n_mov]
        node_ids = torch.repeat_interleave(
            torch.arange(n_mov, dtype=torch.long), degrees
        )
        pins = torch.as_tensor(flat_node2pin_map, dtype=torch.long).detach().cpu().reshape(-1)[:total_entries]
        pin2net = torch.as_tensor(pin2net_map, dtype=torch.long).detach().cpu().reshape(-1)
        valid_pin = (pins >= 0) & (pins < pin2net.numel())
        if bool(valid_pin.any().item()):
            nets = pin2net[pins[valid_pin]]
            valid_net = (nets >= 0) & (nets < nw_cpu.numel())
            if bool(valid_net.any().item()):
                crit_edge = nw_cpu[nets[valid_net]] > (1.0 + 1.0e-6)
                if bool(crit_edge.any().item()):
                    crit_nodes = node_ids[valid_pin][valid_net][crit_edge].unique()
                    node_max_disp[crit_nodes] = max(0.0, max_rows) * row_h

    if seq_idx:
        seq_tensor = torch.tensor(seq_idx, dtype=torch.long)
        seq_limit = max(0.0, seq_rows) * row_h
        existing = node_max_disp[seq_tensor]
        node_max_disp[seq_tensor] = torch.where(
            existing >= 0.0,
            torch.clamp(existing, max=seq_limit),
            torch.full_like(existing, seq_limit),
        )

    if locked_idx:
        node_max_disp[torch.tensor(locked_idx, dtype=torch.long)] = 0.0

    num_limited = int((node_max_disp >= 0.0).sum().item())
    if num_limited == 0:
        return None, 0
    target_device = device if device is not None else torch.device("cpu")
    return node_max_disp.to(dtype=dtype, device=target_device).contiguous(), num_limited


def evaluate_detailed_place_guidance(
    *,
    model,
    placedb,
    data_collections,
    op_collections,
    params,
    pos: torch.Tensor,
    stage_label: str = "pre_dp",
    refresh_topology_fn=None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[StarPairCSR], dict]:
    """Run a lightweight STA pass on ``pos`` and build timing guidance for DP."""
    if not int(getattr(params, "detailed_place_timing_weight_flag", 1)):
        return None, None, None, {"status": "disabled"}

    weight_mode = str(
        getattr(params, "detailed_place_timing_weight_mode", "star_tdp") or "star_tdp"
    ).strip().lower()
    if weight_mode not in ("slack", "star_tdp"):
        raise ValueError(
            f"Unsupported detailed_place_timing_weight_mode: {weight_mode!r}; "
            "expected 'slack' or 'star_tdp'"
        )

    timing_op = getattr(op_collections, "timing_propagation_op", None)
    if timing_op is None or model is None or not hasattr(model, "timing_obj"):
        return None, None, None, {"status": "no_timing_op"}

    started = time.perf_counter()
    prev_use_timing_obj = bool(getattr(model, "use_timing_obj", False))
    prev_req_slack = getattr(timing_op, "_request_pin_slack_snapshot", False)
    prev_log_top = getattr(timing_op, "log_top_violations", True)
    prev_log_stage = getattr(timing_op, "log_stage_progress", True)
    prev_log_mismatch = getattr(timing_op, "log_violation_shape_mismatch", True)

    pin_slack = None
    star_adjoints = None
    try:
        with torch.no_grad():
            if callable(refresh_topology_fn):
                refresh_topology_fn(pos.detach())
            else:
                steiner_op = getattr(op_collections, "steiner_topo_op", None)
                pin_pos_op = getattr(op_collections, "pin_pos_op", None)
                if steiner_op is not None and pin_pos_op is not None:
                    pin_pos = pin_pos_op(pos)
                    pin_pos_cpu = pin_pos.detach().cpu().contiguous()
                    (
                        data_collections.net_flat_topo_sort,
                        data_collections.net_flat_topo_sort_start,
                        data_collections.pin_fa,
                        data_collections.flat_pin_to,
                        data_collections.flat_pin_to_start,
                        data_collections.flat_pin_from,
                    ) = steiner_op.rebuild_tree(pin_pos_cpu)
            if hasattr(model, "_timing_geometry_cache"):
                model._timing_geometry_cache = None

        model.use_timing_obj = False
        timing_op.log_top_violations = False
        timing_op.log_stage_progress = False
        timing_op.log_violation_shape_mismatch = False

        if weight_mode == "star_tdp":
            timing_op._request_pin_slack_snapshot = False
            wns, tns, *star_adjoints = evaluate_star_tdp_adjoints(
                model=model,
                placedb=placedb,
                data_collections=data_collections,
                op_collections=op_collections,
                params=params,
                pos=pos,
            )
        else:
            with torch.no_grad():
                timing_op._request_pin_slack_snapshot = True
                wns, tns, _, _ = model.timing_obj(pos.detach())
                pin_slack = timing_op.get_pin_slack()
    except Exception as exc:
        logging.warning(
            "DetailedPlace timing weight evaluation (%s, mode=%s) failed; "
            "falling back to unweighted DP: %s",
            stage_label,
            weight_mode,
            exc,
        )
        return None, None, None, {"status": "error", "mode": weight_mode, "error": str(exc)}
    finally:
        model.use_timing_obj = prev_use_timing_obj
        timing_op._request_pin_slack_snapshot = prev_req_slack
        timing_op.log_top_violations = prev_log_top
        timing_op.log_stage_progress = prev_log_stage
        timing_op.log_violation_shape_mismatch = prev_log_mismatch

    wns_val = float(wns.detach().cpu().item()) if torch.is_tensor(wns) else float(wns)
    tns_val = float(tns.detach().cpu().item()) if torch.is_tensor(tns) else float(tns)

    clk_ids = None
    dp_zero_clk = getattr(params, "detailed_place_zero_clock_net_weight_flag", None)
    zero_clk = (
        bool(int(dp_zero_clk))
        if dp_zero_clk is not None
        else bool(getattr(params, "zero_clock_net_weight_flag", 0))
    )
    lock_clk = bool(getattr(params, "detailed_place_lock_clock_tree_flag", 1))
    seq_max_disp_rows = float(
        getattr(params, "detailed_place_sequential_max_disp_rows", 14.0)
    )
    if zero_clk or lock_clk or seq_max_disp_rows >= 0.0:
        try:
            from dreamplace.ops.buffer_insertion.net_eligibility import clock_net_ids

            clk_ids = clock_net_ids(placedb, data_collections, timing_op)
        except Exception:
            clk_ids = None

    net2driver = next(
        (
            m
            for obj in (
                data_collections,
                timing_op,
                getattr(op_collections, "elmore_delay_op", None),
                placedb,
                getattr(placedb, "pydb", None),
                getattr(placedb, "rawdb", None),
            )
            if (m := getattr(obj, "net2driver_pin_map", None)) is not None
        ),
        None,
    )
    pin2node = getattr(data_collections, "pin2node_map", None)
    if pin2node is None:
        pin2node = getattr(placedb, "pin2node_map", None)

    star_pairs = None
    if weight_mode == "star_tdp":
        (
            grad_delay_pin,
            grad_delay_cap_pin,
            grad_load_pin,
            r_unit,
            c_unit,
            coordinate_to_um,
        ) = star_adjoints
        weights, star_pairs, summary = compute_detailed_place_star_tdp_guidance(
            grad_delay_pin=grad_delay_pin,
            grad_load_pin=grad_load_pin,
            flat_net2pin_map=data_collections.flat_net2pin_map,
            flat_net2pin_start_map=data_collections.flat_net2pin_start_map,
            net2driver_pin_map=net2driver,
            pin2node_map=pin2node,
            num_movable_nodes=int(placedb.num_movable_nodes),
            grad_delay_cap_pin=grad_delay_cap_pin,
            r_unit=r_unit,
            c_unit=c_unit,
            coordinate_to_um=coordinate_to_um,
            row_height=float(placedb.row_height),
            wns=wns_val,
            max_weight=float(getattr(params, "detailed_place_net_weight_max", 4.0)),
            ignore_net_degree=getattr(params, "ignore_net_degree", None),
            clock_net_ids=clk_ids,
            zero_clock_net_weight=zero_clk,
            dtype=pos.dtype,
            device=pos.device,
        )
    else:
        weights, summary = compute_detailed_place_net_weights(
            pin_slack=pin_slack,
            flat_net2pin_map=data_collections.flat_net2pin_map,
            flat_net2pin_start_map=data_collections.flat_net2pin_start_map,
            wns=wns_val,
            max_weight=float(getattr(params, "detailed_place_net_weight_max", 4.0)),
            exponent=float(getattr(params, "detailed_place_net_weight_exponent", 2.0)),
            slack_margin_ratio=float(
                getattr(params, "detailed_place_net_weight_slack_margin_ratio", 0.05)
            ),
            ignore_net_degree=getattr(params, "ignore_net_degree", None),
            clock_net_ids=clk_ids,
            zero_clock_net_weight=zero_clk,
            dtype=pos.dtype,
            device=pos.device,
        )
    locked_clock_nodes = (
        find_movable_clock_tree_nodes(
            clock_net_ids=clk_ids,
            net2driver_pin_map=net2driver,
            pin2node_map=pin2node,
            flat_node2pin_map=data_collections.flat_node2pin_map,
            flat_node2pin_start_map=data_collections.flat_node2pin_start_map,
            pin2net_map=data_collections.pin2net_map,
            num_movable_nodes=int(placedb.num_movable_nodes),
        )
        if lock_clk
        else []
    )
    sequential_clock_nodes = (
        find_movable_clock_sink_nodes(
            clock_net_ids=clk_ids,
            flat_node2pin_map=data_collections.flat_node2pin_map,
            flat_node2pin_start_map=data_collections.flat_node2pin_start_map,
            pin2net_map=data_collections.pin2net_map,
            num_movable_nodes=int(placedb.num_movable_nodes),
            excluded_node_ids=locked_clock_nodes,
        )
        if seq_max_disp_rows >= 0.0
        else []
    )
    crit_max_disp_rows = float(
        getattr(params, "detailed_place_critical_max_disp_rows", -1.0)
    )
    node_max_disp, num_disp_limited = compute_detailed_place_node_max_disp(
        net_weights=weights,
        flat_node2pin_map=data_collections.flat_node2pin_map,
        flat_node2pin_start_map=data_collections.flat_node2pin_start_map,
        pin2net_map=data_collections.pin2net_map,
        num_movable_nodes=int(placedb.num_movable_nodes),
        row_height=float(placedb.row_height),
        critical_max_disp_rows=crit_max_disp_rows,
        sequential_node_ids=sequential_clock_nodes,
        sequential_max_disp_rows=seq_max_disp_rows,
        locked_node_ids=locked_clock_nodes,
        dtype=pos.dtype,
        device=pos.device,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    summary["tns"] = tns_val
    summary["num_disp_limited_nodes"] = num_disp_limited
    summary["num_clock_locked_nodes"] = len(locked_clock_nodes)
    summary["num_sequential_limited_nodes"] = len(sequential_clock_nodes)
    summary["critical_max_disp_rows"] = crit_max_disp_rows
    summary["sequential_max_disp_rows"] = seq_max_disp_rows
    summary["elapsed_ms"] = round(elapsed_ms, 2)
    logging.info(
        "DetailedPlace timing weights (%s): mode=%s status=%s wns=%.4f tns=%.2f "
        "neg_nets=%d weighted_nets=%d/%d star_pairs=%d max_w=%.3f mean_w=%.3f "
        "disp_limited=%d/%d (clock_locked=%d, seq_limited=%d@%.1fr, crit_rows=%.1f) (%.1f ms)",
        stage_label,
        summary.get("mode", weight_mode),
        summary["status"],
        wns_val,
        tns_val,
        summary["num_negative_nets"],
        summary["num_weighted_nets"],
        summary["num_nets"],
        int(summary.get("num_star_pairs", 0)),
        summary["max_weight_actual"],
        summary["mean_weight"],
        num_disp_limited,
        int(placedb.num_movable_nodes),
        len(locked_clock_nodes),
        len(sequential_clock_nodes),
        seq_max_disp_rows,
        crit_max_disp_rows,
        elapsed_ms,
    )
    return weights, node_max_disp, star_pairs, summary


def evaluate_detailed_place_net_weights(**kwargs) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], dict]:
    """Backward-compatible wrapper returning ``(net_weights, node_max_disp, summary)``."""
    weights, node_max_disp, _, summary = evaluate_detailed_place_guidance(**kwargs)
    return weights, node_max_disp, summary


def build_detailed_place_guidance_fn(*, placer, params, placedb, model=None):
    """Build the lazy STA guidance callback passed to ``detailed_place_op``."""
    if not int(getattr(params, "detailed_place_timing_weight_flag", 1)):
        return None
    if (
        getattr(placer.op_collections, "timing_propagation_op", None) is None
        and not bool(getattr(params, "with_sta", 0))
    ):
        return None

    dp_model = model or getattr(placer, "last_global_place_model", None)
    if dp_model is None or not hasattr(dp_model, "timing_obj"):
        import dreamplace.PlaceObj as PlaceObj

        stage_params = (getattr(params, "global_place_stages", None) or [{}])[0]
        dp_model = PlaceObj.PlaceObj(
            0.0,
            params,
            placedb,
            placer.data_collections,
            placer.op_collections,
            stage_params,
        ).to(placer.pos[0].device)
        placer.last_global_place_model = dp_model

    refresh_topo_fn = getattr(placer, "_refresh_live_timing_topology", None)

    def _guidance(cur_pos, stage_label):
        weights, max_disp, star_pairs, _ = evaluate_detailed_place_guidance(
            model=dp_model,
            placedb=placedb,
            data_collections=placer.data_collections,
            op_collections=placer.op_collections,
            params=params,
            pos=cur_pos,
            stage_label=stage_label,
            refresh_topology_fn=refresh_topo_fn,
        )
        return weights, max_disp, star_pairs

    return _guidance
