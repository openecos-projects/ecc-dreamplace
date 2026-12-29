# SPDX-License-Identifier: Apache-2.0
"""Project the native timing view onto the physical repair planner's inputs."""

import numpy as np


def _pin_ids(values, count, field):
    """Reject sentinels before NumPy can reinterpret them as valid pin IDs."""
    pins = np.asarray(values, dtype=np.intp)
    if np.any(pins < 0) or np.any(pins >= count):
        raise ValueError(f"{field} contains an out-of-range pin ID")
    return pins


def physical_clock_drivers(table):
    """Recover filtered clock sources, excluding the CSR fallback on undriven nets."""
    empty = np.empty(0, dtype=np.int32)
    if table.timing is None or len(table.clock_net_names) == 0:
        return empty, empty
    clocks = set(table.clock_net_names)
    excluded = np.flatnonzero(table.net2driver_pin_map == -1)
    nets = np.asarray(
        [net for net in excluded if table.net_names[net] in clocks], dtype=np.int32
    )
    starts = table.flat_net2pin_start_map
    nets = nets[starts[nets + 1] > starts[nets]]
    if not len(nets):
        return empty, empty
    pins = table.flat_net2pin_map[starts[nets]]
    arcs = np.asarray(table.flat_inst_arcs_by_level, dtype=np.int32).reshape(-1, 8)
    outputs = np.zeros(len(table.pin2node_map), dtype=bool)
    # Clock launch arcs use clock indices only in the source column.
    outputs[arcs[:, 1]] = True
    launch_pins = _pin_ids(
        getattr(table, "start_points", ()), len(outputs), "start_points"
    )
    outputs[launch_pins] = True
    valid = outputs[pins]
    return nets[valid], pins[valid]


def _cell_depths(table):
    """Count cell hops in the existing STA schedule. Wires add no cell depth."""
    arcs = np.asarray(table.flat_inst_arcs_by_level, dtype=np.int32).reshape(-1, 8)
    starts = table.flat_inst_arcs_by_level_start
    # Level zero holds clock launch arcs indexed in the clock-pin namespace.
    # Reserve a zero-depth slot for inputs with no incoming data driver (-1).
    input_drivers = np.full(len(table.pin2node_map), -1, dtype=np.int32)
    connected = table.pin2net_map >= 0
    input_drivers[connected] = table.net2driver_pin_map[table.pin2net_map[connected]]
    depth = np.zeros(len(input_drivers) + 1, dtype=np.int32)
    for begin, end in zip(starts[1:-1], starts[2:]):
        if end == begin:
            continue
        sources, sinks = arcs[begin:end, :2].T
        np.maximum.at(depth, sinks, depth[input_drivers[sources]] + 1)
    return depth[:-1]


def repair_inputs(table, design, timing, repair_net_tree):
    """Leave STA, cached timing payloads and other repair consumers unchanged."""
    if "pin_rank" in timing:
        timing = dict(timing, pin_rank=_cell_depths(table))
    if repair_net_tree:
        # Only expose drivers on nets explicitly protected by the planner's
        # clock-pin check. Clock arcs stay absent from data propagation.
        nets, pins = table._clock_drivers
        if len(nets):
            clock_pins = _pin_ids(
                timing["clock_pins"], len(table.pin2net_map), "clock_pins"
            )
            protected = np.isin(nets, table.pin2net_map[clock_pins])
            drivers = design["net2driver_pin_map"].copy()
            drivers[nets[protected]] = pins[protected]
            design = dict(design, net2driver_pin_map=drivers)
    return design, timing
