"""Identify nets unsuitable for single-driver operations without changing STA."""

import torch


def decode_name(name):
    return name.decode("utf-8") if isinstance(name, bytes) else str(name)


_decode_name = decode_name


def bidirectional_port_nets(db):
    """Find top-level ports with both launch and capture roles in PyDB.

    A rebuilt placement carrier can keep only one direction in net_flat_arcs.
    Both timing roles survive the rebuild. Only terminal NIs are ports.
    """
    ports = getattr(db, "num_terminal_NIs", 0)
    if not ports:
        return set()
    both = set(db.start_points).intersection(db.end_points)
    if not both:
        return set()
    first_port = len(db.node_names) - ports
    nodes, nets = db.pin2node_map, db.pin2net_map
    return {int(nets[pin]) for pin in both if nodes[pin] >= first_port and nets[pin] >= 0}


def clock_net_ids(*owners):
    """Use native net types and STA clock pins, never a net-name heuristic."""
    excluded = set()
    for owner in owners:
        names = getattr(owner, "clock_net_names", None)
        if names is not None and len(names) > 0:
            clock_names = {_decode_name(name) for name in names}
            net_names = getattr(owner, "net_names", None)
            if net_names is not None:
                excluded.update(
                    index for index, name in enumerate(net_names)
                    if _decode_name(name) in clock_names
                )
        pins = getattr(owner, "clock_pins", None)
        pin2net = getattr(owner, "pin2net_map", None)
        if pins is not None and pin2net is not None:
            pins = torch.as_tensor(pins, dtype=torch.long)
            pin2net = torch.as_tensor(pin2net, device=pins.device)
            excluded.update(int(net) for net in pin2net[pins].detach().cpu().tolist())
    return excluded
