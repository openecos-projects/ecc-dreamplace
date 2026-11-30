"""StarTdp 1st+2nd-order adjoint guidance for detailed placement.

Decomposes the depth-1 StarTdp Elmore timing surrogate cleanly without double counting:
  - Per-net HPWL weights carry physical wirelength + total net capacitance adjoint:
    ``w_e = 1 + scale_um * c_u * B+_e``.
  - Per-pair ``StarPairCSR`` entries ``p = (driver_pin, sink_pin)`` carry exact
    1st-order resistive delay (using pure rise/fall base pin capacitances) and
    2nd-order distributed wire RC delay:
    ``a_p * L_p + b_p * L_p^2`` where
    ``a_p = scale_um * r_u * (K_{p,r} C_{base,r} + K_{p,f} C_{base,f})`` and
    ``b_p = scale_um * 0.5 * r_u * c_u * (K_{p,r} + K_{p,f}) * um_per_pos``.
"""

import math
from collections.abc import Iterable

import torch

from dreamplace.ops.utility.star_pairs import StarPairCSR


def _make_leaf_sense_pair(tensor_map: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone rise/fall timing tensors as detached leaf tensors for one-shot VJP."""
    out: dict[str, torch.Tensor] = {}
    for sense in ("rise", "fall"):
        val = tensor_map[sense]
        out[sense] = val.detach().clone().requires_grad_(requires_grad=True)
    return out


def evaluate_star_tdp_adjoints(
    *,
    model,
    placedb,
    data_collections,
    op_collections,
    params,
    pos: torch.Tensor,
):
    """Run one lightweight Steiner-RC + TimingPropagation VJP pass for StarTdp DP.

    Returns ``(wns, tns, grad_delay_pin, grad_delay_cap_pin, grad_load_pin,
    r_unit, c_unit, coordinate_to_um)`` where ``grad_delay_cap_pin`` already
    multiplies rise/fall delay adjoints by pure base pin capacitances
    ``c_rise / c_fall`` (excluding current wire capacitance to avoid double
    counting with the 2nd-order distributed RC term).
    """
    timing_op = op_collections.timing_propagation_op
    elmore_op = getattr(op_collections, "elmore_delay_op", None)
    if elmore_op is None or not hasattr(model, "_timing_geometry_for_pos"):
        raise RuntimeError(
            "star_tdp DP weighting requires elmore_delay_op and model timing geometry"
        )

    with torch.no_grad():
        _, new_x, new_y = model._timing_geometry_for_pos(pos.detach())
        pin_caps_base, pin_rcaps_base, pin_fcaps_base = model.pin_caps_op(
            data_collections.inst_libcell_offset, data_collections
        )
        elmore_device = new_x.device
        c_base = model._timing_rc_cap_input_tensor(pin_caps_base.to(elmore_device))
        c_rise = model._timing_rc_cap_input_tensor(pin_rcaps_base.to(elmore_device))
        c_fall = model._timing_rc_cap_input_tensor(pin_fcaps_base.to(elmore_device))
        if getattr(placedb, "gr_sizing", None) is not None:
            _, loads, delays, _, _, impulses = elmore_op(c_base, c_rise, c_fall)
        else:
            _, loads, delays, _, _, impulses = elmore_op(
                new_x,
                new_y,
                data_collections.net_flat_topo_sort,
                data_collections.net_flat_topo_sort_start,
                data_collections.pin_fa,
                data_collections.flat_pin_to_start,
                data_collections.flat_pin_to,
                data_collections.flat_pin_from,
                c_base,
                c_rise,
                c_fall,
            )

    delays_leaf = _make_leaf_sense_pair(delays)
    loads_leaf = _make_leaf_sense_pair(loads)
    impulses_leaf = _make_leaf_sense_pair(impulses)

    timing_kwargs = {
        "surrogate_mode": getattr(params, "timing_surrogate_mode", None),
        "smooth_extremum": True,
        "extremum_tau_ps": float(getattr(params, "timing_aggregation_tau_ps", 2.0) or 2.0),
    }
    if getattr(timing_op, "hold_rc", None) is not None:
        timing_kwargs["early_rc_inputs"] = timing_op.hold_rc.evaluate(model, new_x, new_y, c_base)

    with torch.enable_grad():
        wns, tns, _, _ = timing_op(delays_leaf, impulses_leaf, loads_leaf, **timing_kwargs)
        soft_loss = getattr(timing_op, "last_soft_tns_loss", None)
        timing_loss = (
            soft_loss if (torch.is_tensor(soft_loss) and soft_loss.requires_grad) else -tns
        )
        grad_inputs = [
            delays_leaf["rise"],
            delays_leaf["fall"],
            loads_leaf["rise"],
            loads_leaf["fall"],
        ]
        if torch.is_tensor(timing_loss) and timing_loss.requires_grad:
            g_dr, g_df, g_lr, g_lf = torch.autograd.grad(
                timing_loss,
                grad_inputs,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
        else:
            g_dr = g_df = g_lr = g_lf = None

    def _pos_grad(grad, ref):
        if grad is None:
            return torch.zeros_like(ref, dtype=torch.float64)
        return grad.detach().to(dtype=torch.float64).clamp(min=0.0)

    g_dr_pos = _pos_grad(g_dr, delays_leaf["rise"])
    g_df_pos = _pos_grad(g_df, delays_leaf["fall"])
    grad_delay_pin = g_dr_pos + g_df_pos
    grad_load_pin = _pos_grad(g_lr, loads_leaf["rise"]) + _pos_grad(g_lf, loads_leaf["fall"])

    c_r_f64 = c_rise.detach().to(dtype=torch.float64, device=g_dr_pos.device).clamp(min=0.0)
    c_f_f64 = c_fall.detach().to(dtype=torch.float64, device=g_df_pos.device).clamp(min=0.0)
    n_cap = min(int(g_dr_pos.numel()), int(c_r_f64.numel()), int(c_f_f64.numel()))
    grad_delay_cap_pin = torch.zeros_like(grad_delay_pin)
    grad_delay_cap_pin[:n_cap] = (
        g_dr_pos[:n_cap] * c_r_f64[:n_cap] + g_df_pos[:n_cap] * c_f_f64[:n_cap]
    )

    r_unit = float(getattr(elmore_op, "r_unit", 1.0) or 0.0)
    c_unit = float(getattr(elmore_op, "c_unit", 1.0) or 0.0)
    scale_factor = float(
        getattr(elmore_op, "scale_factor", getattr(params, "scale_factor", 1.0)) or 1.0
    )
    dbu = float(getattr(elmore_op, "dbu", getattr(placedb, "dbu", 1.0)) or 1.0)
    coordinate_to_um = scale_factor * dbu
    return (
        wns,
        tns,
        grad_delay_pin,
        grad_delay_cap_pin,
        grad_load_pin,
        r_unit,
        c_unit,
        coordinate_to_um,
    )


def compute_detailed_place_star_tdp_guidance(
    grad_delay_pin: torch.Tensor,
    grad_load_pin: torch.Tensor,
    flat_net2pin_map: torch.Tensor,
    flat_net2pin_start_map: torch.Tensor,
    net2driver_pin_map: torch.Tensor | None = None,
    pin2node_map: torch.Tensor | None = None,
    *,
    num_movable_nodes: int = 0,
    pin_caps: torch.Tensor | None = None,
    grad_delay_cap_pin: torch.Tensor | None = None,
    r_unit: float = 1.0,
    c_unit: float = 1.0,
    coordinate_to_um: float = 1.0,
    row_height: float = 1.0,
    wns: float | None = None,
    max_weight: float = 4.0,
    quantile: float = 0.95,
    ignore_net_degree: int | None = None,
    clock_net_ids: Iterable[int] | None = None,
    zero_clock_net_weight: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, StarPairCSR | None, dict]:
    """Build StarTdp net weights and optional 1st+2nd-order ``StarPairCSR`` for DP.

    When ``net2driver_pin_map`` and ``pin2node_map`` are provided (with
    ``num_movable_nodes > 0``), decomposes net weights into capacitance adjoint
    only and emits exact 1st+2nd-order ``StarPairCSR``. Otherwise returns
    net-only StarTdp weights combining capacitance and resistive delay adjoints.
    """
    starts = torch.as_tensor(flat_net2pin_start_map, dtype=torch.long).detach().cpu().reshape(-1)
    num_nets = max(0, int(starts.numel()) - 1)
    target_device = device if device is not None else torch.device("cpu")
    n_mov = int(num_movable_nodes)
    use_star_pairs = net2driver_pin_map is not None and pin2node_map is not None and n_mov > 0

    if num_nets == 0:
        empty = torch.empty(0, dtype=dtype, device=target_device)
        return (
            empty,
            None,
            {
                "status": "empty",
                "mode": "star_tdp",
                "num_nets": 0,
                "num_negative_nets": 0,
                "num_weighted_nets": 0,
                "num_star_pairs": 0,
                "max_star_pair_a": 0.0,
                "max_star_pair_b": 0.0,
                "wns": 0.0,
                "sens_ref": 0.0,
                "max_weight_actual": 1.0,
                "mean_weight": 1.0,
            },
        )

    net_weights = torch.ones(num_nets, dtype=torch.float64)
    max_w = max(1.0, float(max_weight))
    extra_cap = max_w - 1.0
    q = min(max(float(quantile), 0.5), 1.0)
    r_u = max(0.0, float(r_unit or 0.0))
    c_u = max(0.0, float(c_unit or 0.0))
    if r_u == 0.0 and c_u == 0.0:
        r_u = 1.0
        c_u = 1.0
    pos_per_um = float(coordinate_to_um or 1.0)
    if not math.isfinite(pos_per_um) or pos_per_um <= 1.0e-12:
        pos_per_um = 1.0
    um_per_pos = 1.0 / pos_per_um

    kd = (
        torch.as_tensor(grad_delay_pin, dtype=torch.float64)
        .detach()
        .cpu()
        .reshape(-1)
        .clamp(min=0.0)
    )
    bl = (
        torch.as_tensor(grad_load_pin, dtype=torch.float64)
        .detach()
        .cpu()
        .reshape(-1)
        .clamp(min=0.0)
    )
    num_pins = min(int(kd.numel()), int(bl.numel()))

    if grad_delay_cap_pin is not None:
        kd_cap = (
            torch.as_tensor(grad_delay_cap_pin, dtype=torch.float64)
            .detach()
            .cpu()
            .reshape(-1)
            .clamp(min=0.0)
        )
        num_pins = min(num_pins, int(kd_cap.numel()))
        res_sens_pin = r_u * kd_cap[:num_pins]
    elif pin_caps is not None:
        caps = (
            torch.as_tensor(pin_caps, dtype=torch.float64).detach().cpu().reshape(-1).clamp(min=0.0)
        )
        num_pins = min(num_pins, int(caps.numel()))
        res_sens_pin = r_u * caps[:num_pins] * kd[:num_pins]
    else:
        res_sens_pin = r_u * kd[:num_pins]

    cap_sens_pin = c_u * bl[:num_pins]
    cap_sens_pin = torch.where(
        torch.isfinite(cap_sens_pin), cap_sens_pin, torch.zeros_like(cap_sens_pin)
    )
    res_sens_pin = torch.where(
        torch.isfinite(res_sens_pin), res_sens_pin, torch.zeros_like(res_sens_pin)
    )

    flat_pins = torch.as_tensor(flat_net2pin_map, dtype=torch.long).detach().cpu().reshape(-1)
    degrees = starts[1 : num_nets + 1] - starts[:num_nets]
    eligible = degrees >= 2
    if ignore_net_degree is not None and int(ignore_net_degree) > 0:
        eligible = eligible & (degrees < int(ignore_net_degree))

    total_entries = int(starts[num_nets].item())
    net_cap_sens = torch.zeros(num_nets, dtype=torch.float64)
    net_total_sens = torch.zeros(num_nets, dtype=torch.float64)
    net_ids_per_entry = None
    flat_pins_slice = None
    if total_entries > 0 and num_pins > 0:
        flat_pins_slice = flat_pins[:total_entries]
        net_ids_per_entry = torch.repeat_interleave(
            torch.arange(num_nets, dtype=torch.long), degrees
        )
        valid_pin = (flat_pins_slice >= 0) & (flat_pins_slice < num_pins)
        if bool(valid_pin.any().item()):
            vp_nets = net_ids_per_entry[valid_pin]
            vp_pins = flat_pins_slice[valid_pin]
            net_cap_sens.scatter_add_(0, vp_nets, cap_sens_pin[vp_pins])
            net_total_sens.scatter_add_(0, vp_nets, cap_sens_pin[vp_pins] + res_sens_pin[vp_pins])

    clk_idx: list[int] = []
    if zero_clock_net_weight and clock_net_ids is not None:
        clk_idx = [int(nid) for nid in clock_net_ids if 0 <= int(nid) < num_nets]
        if clk_idx:
            net_cap_sens[clk_idx] = 0.0
            net_total_sens[clk_idx] = 0.0
            eligible[clk_idx] = False

    ref_wns = float(wns) if (wns is not None and math.isfinite(float(wns))) else -1.0
    pos_mask = eligible & (net_total_sens > 0.0)
    num_pos_nets = int(pos_mask.sum().item())
    sens_ref = 0.0
    star_pairs: StarPairCSR | None = None
    num_unique_pairs = 0
    max_a_actual = 0.0
    max_b_actual = 0.0

    if ref_wns < 0.0 and extra_cap > 0.0 and num_pos_nets > 0:
        pos_vals = net_total_sens[pos_mask]
        sens_ref = (
            float(torch.quantile(pos_vals, q).item())
            if num_pos_nets >= 4
            else float(pos_vals.max().item())
        )
        if sens_ref > 1.0e-30:
            scale_um = extra_cap / sens_ref
            net_sens_for_weights = net_cap_sens if use_star_pairs else net_total_sens
            extra_w = torch.clamp(scale_um * net_sens_for_weights, 0.0, extra_cap)
            net_weights = torch.where(eligible, 1.0 + extra_w, torch.ones_like(net_weights))

            if use_star_pairs and flat_pins_slice is not None and net_ids_per_entry is not None:
                star_pairs, num_unique_pairs, max_a_actual, max_b_actual = _build_star_pair_csr(
                    flat_pins_slice=flat_pins_slice,
                    net_ids_per_entry=net_ids_per_entry,
                    eligible=eligible,
                    net2driver_pin_map=net2driver_pin_map,
                    pin2node_map=pin2node_map,
                    num_nets=num_nets,
                    num_pins=num_pins,
                    num_movable_nodes=n_mov,
                    kd=kd,
                    res_sens_pin=res_sens_pin,
                    scale_um=scale_um,
                    extra_cap=extra_cap,
                    r_u=r_u,
                    c_u=c_u,
                    um_per_pos=um_per_pos,
                    row_height=row_height,
                    dtype=dtype,
                    target_device=target_device,
                )

    if clk_idx:
        net_weights[clk_idx] = 0.0

    weighted_mask = net_weights > 1.0 + 1.0e-6
    summary = {
        "status": "active"
        if (bool(weighted_mask.any().item()) or num_unique_pairs > 0)
        else "unit",
        "mode": "star_tdp",
        "num_nets": num_nets,
        "num_negative_nets": num_pos_nets,
        "num_weighted_nets": int(weighted_mask.sum().item()),
        "num_star_pairs": num_unique_pairs,
        "max_star_pair_a": max_a_actual,
        "max_star_pair_b": max_b_actual,
        "wns": float(ref_wns),
        "sens_ref": float(sens_ref),
        "max_weight_actual": float(net_weights.max().item()),
        "mean_weight": float(net_weights.mean().item()),
    }
    return net_weights.to(dtype=dtype, device=target_device).contiguous(), star_pairs, summary


def _build_star_pair_csr(
    *,
    flat_pins_slice: torch.Tensor,
    net_ids_per_entry: torch.Tensor,
    eligible: torch.Tensor,
    net2driver_pin_map: torch.Tensor,
    pin2node_map: torch.Tensor,
    num_nets: int,
    num_pins: int,
    num_movable_nodes: int,
    kd: torch.Tensor,
    res_sens_pin: torch.Tensor,
    scale_um: float,
    extra_cap: float,
    r_u: float,
    c_u: float,
    um_per_pos: float,
    row_height: float,
    dtype: torch.dtype,
    target_device: torch.device,
) -> tuple[StarPairCSR | None, int, float, float]:
    """Vectorized CSR builder for active (driver, sink) timing pairs."""
    drv_map = torch.as_tensor(net2driver_pin_map, dtype=torch.long).detach().cpu().reshape(-1)
    p2node = torch.as_tensor(pin2node_map, dtype=torch.long).detach().cpu().reshape(-1)
    num_real_pins = min(num_pins, int(p2node.numel()))
    if int(drv_map.numel()) < num_nets or num_real_pins <= 0:
        return None, 0, 0.0, 0.0

    entry_drv = drv_map[net_ids_per_entry]
    pair_mask = (
        eligible[net_ids_per_entry]
        & (flat_pins_slice >= 0)
        & (flat_pins_slice < num_real_pins)
        & (entry_drv >= 0)
        & (entry_drv < num_real_pins)
        & (flat_pins_slice != entry_drv)
    )
    if not bool(pair_mask.any().item()):
        return None, 0, 0.0, 0.0

    s_pins = flat_pins_slice[pair_mask]
    d_pins = entry_drv[pair_mask]
    s_nodes = p2node[s_pins]
    d_nodes = p2node[d_pins]
    kd_s = kd[s_pins]
    valid_pair = (
        (s_nodes != d_nodes)
        & (kd_s > 0.0)
        & ((s_nodes < num_movable_nodes) | (d_nodes < num_movable_nodes))
    )
    if not bool(valid_pair.any().item()):
        return None, 0, 0.0, 0.0

    s_pins = s_pins[valid_pair]
    d_pins = d_pins[valid_pair]
    s_nodes = s_nodes[valid_pair]
    d_nodes = d_nodes[valid_pair]
    kd_s = kd_s[valid_pair]

    a_raw = scale_um * res_sens_pin[s_pins]
    a_val = torch.clamp(a_raw, 0.0, extra_cap)
    b_raw = scale_um * 0.5 * r_u * c_u * kd_s * um_per_pos
    clamp_ratio = torch.where(
        a_raw > extra_cap,
        extra_cap / torch.clamp(a_raw, min=1.0e-30),
        torch.ones_like(a_raw),
    )
    max_b_cap = extra_cap / max(float(row_height or 1.0), 1.0)
    b_val = torch.clamp(b_raw * clamp_ratio, 0.0, max_b_cap)
    a_val = torch.where(torch.isfinite(a_val), a_val, torch.zeros_like(a_val))
    b_val = torch.where(torch.isfinite(b_val), b_val, torch.zeros_like(b_val))

    nz = (a_val > 1.0e-12) | (b_val > 1.0e-15)
    if not bool(nz.any().item()):
        return None, 0, 0.0, 0.0

    s_pins = s_pins[nz]
    d_pins = d_pins[nz]
    s_nodes = s_nodes[nz]
    d_nodes = d_nodes[nz]
    a_val = a_val[nz]
    b_val = b_val[nz]
    num_unique_pairs = int(s_pins.numel())
    max_a = float(a_val.max().item())
    max_b = float(b_val.max().item())

    d_mov = (d_nodes >= 0) & (d_nodes < num_movable_nodes)
    s_mov = (s_nodes >= 0) & (s_nodes < num_movable_nodes)
    owners = torch.cat([d_nodes[d_mov], s_nodes[s_mov]])
    self_pins = torch.cat([d_pins[d_mov], s_pins[s_mov]])
    other_pins = torch.cat([s_pins[d_mov], d_pins[s_mov]])
    pair_a = torch.cat([a_val[d_mov], a_val[s_mov]])
    pair_b = torch.cat([b_val[d_mov], b_val[s_mov]])
    if int(owners.numel()) == 0:
        return None, 0, 0.0, 0.0

    order = torch.argsort(owners, stable=True)
    counts = torch.bincount(owners[order], minlength=num_movable_nodes)
    csr_start = torch.zeros(num_movable_nodes + 1, dtype=torch.int32)
    csr_start[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
    csr = StarPairCSR(
        node_start=csr_start.to(device=target_device).contiguous(),
        self_pin=self_pins[order].to(dtype=torch.int32, device=target_device).contiguous(),
        other_pin=other_pins[order].to(dtype=torch.int32, device=target_device).contiguous(),
        coeff_a=pair_a[order].to(dtype=dtype, device=target_device).contiguous(),
        coeff_b=pair_b[order].to(dtype=dtype, device=target_device).contiguous(),
    )
    return csr, num_unique_pairs, max_a, max_b


def compute_detailed_place_star_tdp_net_weights(
    grad_delay_pin: torch.Tensor,
    grad_load_pin: torch.Tensor,
    flat_net2pin_map: torch.Tensor,
    flat_net2pin_start_map: torch.Tensor,
    *,
    pin_caps: torch.Tensor | None = None,
    r_unit: float = 1.0,
    c_unit: float = 1.0,
    wns: float | None = None,
    max_weight: float = 4.0,
    quantile: float = 0.95,
    ignore_net_degree: int | None = None,
    clock_net_ids: Iterable[int] | None = None,
    zero_clock_net_weight: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict]:
    """Map StarTdp delay/load adjoints to net-only detailed-placement weights."""
    weights, _, summary = compute_detailed_place_star_tdp_guidance(
        grad_delay_pin=grad_delay_pin,
        grad_load_pin=grad_load_pin,
        flat_net2pin_map=flat_net2pin_map,
        flat_net2pin_start_map=flat_net2pin_start_map,
        net2driver_pin_map=None,
        pin2node_map=None,
        num_movable_nodes=0,
        pin_caps=pin_caps,
        r_unit=r_unit,
        c_unit=c_unit,
        wns=wns,
        max_weight=max_weight,
        quantile=quantile,
        ignore_net_degree=ignore_net_degree,
        clock_net_ids=clock_net_ids,
        zero_clock_net_weight=zero_clock_net_weight,
        dtype=dtype,
        device=device,
    )
    return weights, summary
