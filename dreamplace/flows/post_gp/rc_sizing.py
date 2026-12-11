"""Initial and terminal routing for frozen-GR standalone sizing/STA.

The optimizer references one immutable snapshot. Only this module invokes the
router; the terminal invocation parses the committed DEF into a new router DB.
"""


import copy
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import torch
from dreamplace.ops.buffer_insertion.net_eligibility import clock_net_ids
from dreamplace.ops.gpugr.xplace_backend import XplaceGPUGR
from dreamplace.ops.gr_parasitics.gr_parasitics import GRParasiticsOp
from dreamplace.ops.gr_parasitics.rc_parameters import RCParameters
from dreamplace.ops.gr_parasitics.route_snapshot import PinMapping, RouteIdentity
from dreamplace.ops.routability.gpugr_context import compute_route_grid_like_xplace


__all__ = [
    "exclude_bidirectional_inout_driver_conflicts",
    "prepare_spef_sizing",
    "resolve_spef_input",
]

logger = logging.getLogger(__name__)


def _names(values):
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


_SDC_GET_PORTS = re.compile(r"\[get_ports\b(.*?)\]", flags=re.IGNORECASE | re.DOTALL)
_SDC_SET = re.compile(r"^\s*set\s+([A-Za-z_]\w*)\s+(.+?)\s*$", flags=re.IGNORECASE)
_SDC_CLOCK = re.compile(
    r"\b(?:create_clock|create_generated_clock)\b(.*?)(?:;|\n|$)",
    flags=re.IGNORECASE | re.DOTALL,
)
_SDC_VARIABLE = re.compile(r"\$([A-Za-z_]\w*)")


def _sdc_words(value):
    return [
        word.strip('{}"')
        for word in value.strip().strip("{}").split()
        if word.strip('{}"') and not word.startswith("-")
    ]


def _sdc_clock_port_names(params):
    """Return top-level ports used as SDC clock sources.

    Some native DB inputs do not mark a top-level clock net as ``is_clock``
    even though the SDC creates a clock on that port.  GR has no access point
    for those IO pins, so they must be excluded before packing route trees.
    """
    inputs = dict(getattr(params, "design_inputs", {}) or {})
    sdc_path = inputs.get("sdc") or getattr(params, "sdc", "")
    if not sdc_path:
        return set()
    try:
        text = Path(str(sdc_path)).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()
    text = text.replace("\\\n", " ")
    text = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    variables = {}
    port_variables = set()
    for line in text.splitlines():
        match = _SDC_SET.match(line)
        if match is None:
            continue
        name, value = match.groups()
        ports = _SDC_GET_PORTS.search(value)
        variables[name] = _sdc_words(ports.group(1) if ports else value)
        if ports:
            port_variables.add(name)

    def resolve(name, seen=frozenset()):
        if name in seen:
            return set()
        result = set()
        for word in variables.get(name, ()):
            if word.startswith("$"):
                result.update(resolve(word[1:], seen | {name}))
            else:
                result.add(word)
        return result

    def collect(expression):
        result = set()
        for body in _SDC_GET_PORTS.findall(expression):
            for word in _sdc_words(body):
                if word.startswith("$"):
                    result.update(resolve(word[1:]))
                else:
                    result.add(word)
        for name in _SDC_VARIABLE.findall(expression):
            if name in port_variables:
                result.update(resolve(name))
        return result

    names = set()
    for match in _SDC_CLOCK.finditer(text):
        names.update(collect(match.group(1)))
    return names


@dataclass
class GRSizingSession:
    op: GRParasiticsOp
    report: dict
    pin_names: dict[str, int]


def build_signal_pin_mapping(params, placedb) -> PinMapping:
    pin_names, net_names = _names(placedb.pin_names), _names(placedb.net_names)
    pin_name_to_id = dict(zip(pin_names, range(len(pin_names)), strict=True))
    if len(set(pin_names)) != len(pin_names) or len(set(net_names)) != len(net_names):
        raise ValueError("GR timing requires unique physical pin and net names")
    eligible = torch.ones(len(net_names), dtype=torch.bool)
    excluded = sorted(clock_net_ids(placedb))
    pin_to_net = torch.as_tensor(placedb.pin2net_map, dtype=torch.long)
    for port_name in _sdc_clock_port_names(params):
        pin_id = pin_name_to_id.get(port_name)
        if pin_id is None or pin_id < 0 or pin_id >= pin_to_net.numel():
            continue
        net_id = int(pin_to_net[pin_id].item())
        if 0 <= net_id < len(net_names):
            excluded.append(net_id)
    excluded = sorted(set(excluded))
    eligible[excluded] = False
    return PinMapping(
        pin_name_to_id,
        dict(zip(net_names, range(len(net_names)), strict=True)),
        torch.as_tensor(placedb.pin2net_map),
        torch.as_tensor(placedb.net2driver_pin_map),
        eligible,
    )


def compute_placedb_geometry_sha256(placedb) -> str:
    geometry_hash = hashlib.sha256()
    for values in (
        placedb.node_x,
        placedb.node_y,
        placedb.node_size_x,
        placedb.node_size_y,
        placedb.pin_offset_x,
        placedb.pin_offset_y,
        placedb.inst_libcell_offset,
    ):
        geometry_hash.update(np.ascontiguousarray(values).tobytes())
    geometry_hash.update("\n".join(_names(placedb.node_names)).encode())
    return geometry_hash.hexdigest()


def exclude_bidirectional_inout_driver_conflicts(
    pack: dict,
    mapping: PinMapping,
) -> tuple[PinMapping, list[str]]:
    """Exclude eligible nets where a top-level bidirectional IO port conflicts
    with an internal physical driver.

    A bidirectional top-level INOUT port connected to an internal output pin
    can be marked as the net driver in PyDB while native GR marks the internal
    cell output as ``pin_is_driver=1``.  Leave those multi-directional nets on
    the existing fallback RC estimator instead of aborting GR tree packing.
    """
    pin_is_driver = pack.get("pin_is_driver")
    pin_net = pack.get("pin_net")
    pin_names_raw = pack.get("pin_names")
    net_names_raw = pack.get("net_names")
    if (
        pin_is_driver is None
        or pin_net is None
        or pin_names_raw is None
        or net_names_raw is None
    ):
        return mapping, []
    driver_route_pins = np.flatnonzero(np.asarray(pin_is_driver, dtype=np.int64))
    if driver_route_pins.size == 0:
        return mapping, []
    route_pin_net = np.asarray(pin_net, dtype=np.int64)
    route_pin_names = _names(pin_names_raw)
    route_net_names = _names(net_names_raw)
    eligible = mapping.eligible_nets.clone()
    py_drivers = mapping.driver_pin.tolist()
    py_pin_id_to_name: dict[int, str] | None = None
    excluded_names: list[str] = []
    for route_pin_idx in driver_route_pins.tolist():
        route_net_idx = int(route_pin_net[route_pin_idx])
        if route_net_idx < 0 or route_net_idx >= len(route_net_names):
            continue
        net_name = route_net_names[route_net_idx]
        py_net_id = mapping.net_names.get(net_name)
        if py_net_id is None or not bool(eligible[py_net_id].item()):
            continue
        py_drv_pin = int(py_drivers[py_net_id])
        if py_drv_pin < 0:
            continue
        native_drv_name = route_pin_names[route_pin_idx]
        native_py_pin = mapping.pin_names.get(native_drv_name)
        if native_py_pin == py_drv_pin:
            continue
        if py_pin_id_to_name is None:
            py_pin_id_to_name = {pid: pname for pname, pid in mapping.pin_names.items()}
        py_drv_name = py_pin_id_to_name.get(py_drv_pin, "")
        if (":" not in native_drv_name) or (":" not in py_drv_name):
            eligible[py_net_id] = False
            excluded_names.append(net_name)
    if not excluded_names:
        return mapping, []
    return replace(mapping, eligible_nets=eligible), excluded_names


def prepare_gr_sizing(params, placedb):
    started = time.perf_counter()
    lefs = list(params.lef_input)
    if not lefs:
        inputs = params.design_inputs
        lefs = [inputs["tech_lef"], *inputs["lef"]]
        params.lef_input = lefs
    result_dir = Path(params.result_dir) / "gr_parasitics"
    router = XplaceGPUGR(params, placedb)
    route_xsize, route_ysize = compute_route_grid_like_xplace(params, placedb)
    routed = router.run_gpugr(
        input_def=params.def_input,
        out_dir=str(result_dir),
        design_name=params.design_name(),
        threads=params.num_threads,
        route_xsize=route_xsize,
        route_ysize=route_ysize,
        rrr_iters=int(getattr(params, "gr_sizing_rrr_iters", 0)),
        backend=params.gpugr_backend,
        keep_temp_def=True,
        include_timing_route_pack=True,
        profile_enabled=True,
    )
    routing_seconds = time.perf_counter() - started
    pack = routed["timing_route_pack"]
    mapping = build_signal_pin_mapping(params, placedb)
    mapping, excluded_inout_nets = exclude_bidirectional_inout_driver_conflicts(pack, mapping)
    if excluded_inout_nets:
        logger.info(
            "GR sizing excluded %d bidirectional IO driver-conflict net(s) to fallback RC: %s",
            len(excluded_inout_nets),
            ", ".join(excluded_inout_nets[:8]),
        )
    identity = RouteIdentity(
        _file_hash(params.def_input),
        compute_placedb_geometry_sha256(placedb),
        1,
    )
    rc = RCParameters.from_lefs(lefs, pack["layer_names"])
    # Native prepare validates routing, estimates local access and records the
    # electrical loop reduction. Missing connectivity/RC still fails.
    try:
        op = GRParasiticsOp.prepare(pack, rc, mapping, identity, dtype=getattr(torch, params.dtype))
    except RuntimeError as exc:
        np.savez(
            result_dir / "unsupported-route.npz",
            **{key: value for key, value in pack.items() if isinstance(value, np.ndarray)},
        )
        (result_dir / "unsupported-route.json").write_text(
            json.dumps(
                {
                    "reason": str(exc),
                    **{
                        key: value
                        for key, value in pack.items()
                        if not isinstance(value, np.ndarray)
                    },
                },
                indent=2,
            )
            + "\n"
        )
        raise
    tree = op.snapshot
    report = {
        "timing_rc_mode": "gr",
        **tree.model_report,
        "native_pin_access_model": pack["pin_access_model"],
        "via_cap_model": rc.via_cap_model,
        "rc_sources": rc.sources,
        "input_sha256": identity.input_sha256,
        "geometry_sha256": identity.geometry_sha256,
        "router_calls": 1,
        "routing_seconds": routing_seconds,
        "prepare_seconds": time.perf_counter() - started,
        "native_route_stats": routed["metrics"].get("native_route_stats", {}),
        "vertices": tree.parent.numel(),
        "edges": tree.edge_parent.numel(),
        "covered_pins": tree.valid_pin_ids.numel(),
        "eligible_nets": tree.net_ids.numel(),
        "filtered_nets": tree.filtered_net_count,
        "filtered_inout_driver_conflict_net_count": len(excluded_inout_nets),
        "wire_cap_pf": float(tree.wire_cap.sum()),
        "parser_cache_hit": bool(routed["metrics"]["parser_cache_hit"]),
        "threads": params.num_threads,
        "backend": routed["metrics"]["gpugr_backend"],
    }
    (result_dir / "snapshot.json").write_text(json.dumps(report, indent=2) + "\n")
    placedb.gr_sizing = GRSizingSession(op, report, mapping.pin_names)


def finalize_gr_sizing(engine, result):
    """Evaluate the final legal native output using a fresh PyDB and GR parse."""
    if result["status"] != "ok":
        return result
    params = engine.params
    session = engine.placedb.gr_sizing
    output_dir = Path(params.result_dir) / "gr_parasitics"
    final_def, final_verilog = output_dir / "final.def", output_dir / "final.v"
    engine.write_back(str(final_def))
    engine.write_verilog(str(final_verilog))
    from dreamplace.flows.config.resolver import apply_flow_defaults

    final_params = copy.deepcopy(params)
    final_params.flow_kind = "sta"
    final_params.def_input = str(final_def)
    final_params.verilog_input = str(final_verilog)
    final_params.result_dir = str(output_dir / "terminal_sta")
    final_params.design_inputs["def"] = str(final_def)
    final_params.design_inputs["verilog"] = str(final_verilog)
    # A materialized S50 config can carry an explicit dynamics flag that was
    # changed by warmup. Normalize the read-only lane before generic validation.
    from dreamplace.flows.config.specs import configure_gr_sizing

    configure_gr_sizing(final_params)
    apply_flow_defaults(final_params)
    terminal = type(engine)(final_params)
    terminal.setup_rawdb(engine.data_manager)
    terminal_result = terminal.run_sta_only()
    terminal_session = terminal.placedb.gr_sizing
    timing = terminal.metrics["timing_stage_summary"]["sta"]
    # Use the fresh native master/arc state for both LUT reports, remapping
    # physical pin IDs by name. Share the frozen graph; do not reroute again.
    order = torch.tensor(
        [session.pin_names[name] for name in _names(terminal.placedb.pin_names)],
        dtype=torch.int64,
    )
    tree = session.op.snapshot
    pin_vertex = tree.pin_to_vertex[order]
    valid = pin_vertex >= 0
    valid_ids = valid.nonzero().flatten()
    frozen_op = GRParasiticsOp(
        replace(
            tree,
            pin_to_vertex=pin_vertex,
            pin_grid_vertex=tree.pin_grid_vertex[order],
            valid_pin_mask=valid,
            valid_pin_ids=valid_ids,
            valid_vertex_ids=pin_vertex[valid_ids],
        )
    )
    model = terminal.placer.last_global_place_model
    model.op_collections.elmore_delay_op = frozen_op
    try:
        with torch.no_grad():
            wns, tns, _, _ = model.timing_obj(terminal.placer.pos[0], surrogate_mode="lut_only")
        timing_op = model.op_collections.timing_propagation_op
        frozen_timing = {
            "wns": float(wns),
            "tns": float(tns),
            "slew_violation": float(timing_op.last_total_slew_violation),
            "cap_violation": float(timing_op.last_total_cap_violation),
            "master_state": "fresh_native_final",
        }
    finally:
        model.op_collections.elmore_delay_op = terminal_session.op
    report = {
        "status": terminal_result["status"],
        "initial_snapshot": session.report,
        "terminal_snapshot": terminal_session.report,
        "router_calls": session.report["router_calls"] + terminal_session.report["router_calls"],
        "optimization_rc_calls": session.op.forward_calls,
        "optimization_rc_seconds": session.op.forward_seconds,
        "terminal_timing": timing,
        "frozen_snapshot_lut_timing": frozen_timing,
        "def": str(final_def),
        "verilog": str(final_verilog),
        "def_sha256": _file_hash(final_def),
        "verilog_sha256": _file_hash(final_verilog),
        "backend_caps": engine.placedb.rawdb.backend_caps.to_dict(),
    }
    report_path = output_dir / "sizing.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return {**result, "gr_sizing": report, "gr_sizing_artifact": str(report_path)}


def resolve_spef_input(params) -> str:
    direct = str(getattr(params, "spef_input", "") or "").strip()
    if direct:
        return direct
    design_inputs = dict(getattr(params, "design_inputs", {}) or {})
    for key in ("spef_input", "spef", "spef_path"):
        candidate = str(design_inputs.get(key) or "").strip()
        if candidate:
            return candidate
    return ""


def prepare_spef_sizing(params, placedb) -> None:
    started = time.perf_counter()
    spef_raw = resolve_spef_input(params)
    if not spef_raw:
        raise ValueError("timing_rc_mode=spef requires spef_input")
    spef_path = Path(spef_raw)
    if not spef_path.is_file():
        raise FileNotFoundError(f"SPEF file does not exist: {spef_path}")

    coupling_cap_scale = float(getattr(params, "spef_coupling_cap_scale", 1.0))
    reconcile_lumped_cap = bool(getattr(params, "spef_reconcile_lumped_cap", 0))
    result_dir = Path(params.result_dir) / "spef_parasitics"
    result_dir.mkdir(parents=True, exist_ok=True)

    mapping = build_signal_pin_mapping(params, placedb)
    identity = RouteIdentity(
        _file_hash(spef_path),
        compute_placedb_geometry_sha256(placedb),
        1,
    )
    op = GRParasiticsOp.prepare_spef(
        spef_path,
        mapping,
        identity,
        coupling_cap_scale=coupling_cap_scale,
        reconcile_lumped_cap=reconcile_lumped_cap,
        dtype=getattr(torch, params.dtype),
    )
    tree = op.snapshot
    report = {
        "timing_rc_mode": "spef",
        "spef_input": str(spef_path),
        **tree.model_report,
        "input_sha256": identity.input_sha256,
        "geometry_sha256": identity.geometry_sha256,
        "router_calls": 0,
        "prepare_seconds": time.perf_counter() - started,
        "vertices": tree.parent.numel(),
        "edges": tree.edge_parent.numel(),
        "covered_pins": tree.valid_pin_ids.numel(),
        "eligible_nets": tree.net_ids.numel(),
        "filtered_nets": tree.filtered_net_count,
        "wire_cap_pf": float(tree.wire_cap.sum()),
        "threads": params.num_threads,
    }
    (result_dir / "snapshot.json").write_text(json.dumps(report, indent=2) + "\n")
    placedb.gr_sizing = GRSizingSession(op, report, mapping.pin_names)
