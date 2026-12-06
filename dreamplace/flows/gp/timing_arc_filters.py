"""Pure-tensor timing-arc normalization helpers for StarPinPair TDP."""

import logging
import torch


def filter_non_authoritative_timing_arcs(
    net2driver,
    net_arcs,
    net_arcs_start,
):
    """Drop non-authoritative multi-driver/INOUT arcs so StarPinPair sees one driver per net."""
    if net2driver is None or net_arcs is None or net_arcs_start is None:
        return net_arcs, net_arcs_start
    starts = torch.as_tensor(net_arcs_start).reshape(-1)
    arcs = torch.as_tensor(net_arcs)
    if starts.numel() < 2 or arcs.ndim != 2 or arcs.shape[0] == 0:
        return net_arcs, net_arcs_start

    starts_cpu = starts.detach().cpu().long()
    arcs_cpu = arcs.detach().cpu().long()
    drv_cpu = torch.as_tensor(net2driver).reshape(-1).detach().cpu().long()
    t_deg = starts_cpu[1:] - starts_cpu[:-1]
    num_tnets = int(t_deg.numel())
    if num_tnets <= 0 or drv_cpu.numel() != num_tnets:
        return net_arcs, net_arcs_start

    net_ids = torch.repeat_interleave(
        torch.arange(num_tnets, dtype=torch.long), t_deg
    )
    expected_drv = drv_cpu[net_ids]
    sources = arcs_cpu[:, 0]
    sinks = arcs_cpu[:, 1]
    valid = (sources == expected_drv) & (sinks != expected_drv)
    if bool(valid.all().item()):
        return net_arcs, net_arcs_start

    # Deduplicate (net_id, sink) among kept rows in case multi-driver arcs repeated a sink.
    keep_mask = valid.clone()
    seen_pairs = set()
    kept_indices = torch.nonzero(valid, as_tuple=False).reshape(-1).tolist()
    for idx in kept_indices:
        pair = (int(net_ids[idx].item()), int(sinks[idx].item()))
        if pair in seen_pairs:
            keep_mask[idx] = False
        else:
            seen_pairs.add(pair)

    kept_net_ids = net_ids[keep_mask]
    new_t_deg = torch.bincount(kept_net_ids, minlength=num_tnets)
    new_starts = torch.zeros_like(starts_cpu)
    new_starts[1:] = torch.cumsum(new_t_deg, dim=0)
    filtered_arcs = arcs[keep_mask.to(device=arcs.device)].contiguous()
    filtered_starts = new_starts.to(
        device=starts.device, dtype=starts.dtype
    ).contiguous()
    logging.info(
        "StarTdp filtered %d non-authoritative multi-driver/INOUT timing arcs (%d -> %d pairs)",
        int(arcs.shape[0]) - int(filtered_arcs.shape[0]),
        int(arcs.shape[0]),
        int(filtered_arcs.shape[0]),
    )
    return filtered_arcs, filtered_starts
