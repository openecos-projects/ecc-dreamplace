"""Canonical horizontal cell-padding geometry helpers.

DreamPlace supports two horizontal cell-padding conventions controlled by
``single_side_cell_padding_flag``:
  - ``0`` (symmetric, legacy default): inflates each movable cell by
    ``2 * cell_padding_x`` (left + right), shifting cell origins by
    ``-cell_padding_x`` and pin x-offsets by ``+cell_padding_x``.
  - ``1`` (single-sided right reserve): inflates each movable cell by
    ``1 * cell_padding_x`` on the right only, leaving cell origins and
    pin x-offsets on their exact physical coordinates while guaranteeing at
    least a ``cell_padding_x`` gap between adjacent cells in a row.
"""

import numpy as np
import torch


def is_single_side_cell_padding(params) -> bool:
    """Return True when single-sided (right-hand) cell padding is enabled."""
    return bool(int(getattr(params, "single_side_cell_padding_flag", 0) or 0))


def cell_padding_sides(params) -> float:
    """Horizontal width multiplier per cell for ``cell_padding_x`` (1.0 or 2.0)."""
    return 1.0 if is_single_side_cell_padding(params) else 2.0


def total_cell_padding_width(params) -> float:
    """Total horizontal width added to each movable cell by ``cell_padding_x``."""
    pad = float(getattr(params, "cell_padding_x", 0.0) or 0.0)
    if pad <= 0.0:
        return 0.0
    return pad * cell_padding_sides(params)


def left_cell_padding_offset(params) -> float:
    """Left-hand origin / pin-offset shift caused by ``cell_padding_x``."""
    if is_single_side_cell_padding(params):
        return 0.0
    pad = float(getattr(params, "cell_padding_x", 0.0) or 0.0)
    return pad if pad > 0.0 else 0.0


def set_active_cell_padding(
    params,
    placedb,
    data_collections,
    pos: torch.Tensor,
    target_padding_x: float,
) -> float:
    """Adjust active horizontal cell padding in place to ``target_padding_x``.

    Synchronizes ``data_collections`` (including optional ``original_*``,
    ``node_areas``, ``fp_info``, and ``row_gap_blockages`` views), ``placedb``,
    and ``pos``. Returns the horizontal width *removed* per movable cell
    (positive when shrinking or stripping padding, ``0.0`` when unchanged).
    """
    current_pad = float(getattr(params, "cell_padding_x", 0.0) or 0.0)
    if current_pad < 0.0:
        return 0.0
    next_pad = max(0.0, float(target_padding_x or 0.0))
    if abs(next_pad - current_pad) <= 1e-12:
        params.cell_padding_x = 0 if next_pad == 0.0 else next_pad
        return 0.0

    sides = cell_padding_sides(params)
    delta_pad = next_pad - current_pad
    delta_width = sides * delta_pad
    delta_left = 0.0 if is_single_side_cell_padding(params) else delta_pad
    num_movable = int(getattr(placedb, "num_movable_nodes", 0) or 0)

    with torch.no_grad():
        if num_movable > 0 and delta_width != 0.0:
            data_collections.node_size_x[:num_movable] += delta_width
            orig_size_x = getattr(data_collections, "original_node_size_x", None)
            if orig_size_x is not None:
                orig_size_x[:num_movable] += delta_width
            node_areas = getattr(data_collections, "node_areas", None)
            node_size_y = getattr(data_collections, "node_size_y", None)
            if node_areas is not None and node_size_y is not None:
                node_areas[:num_movable] = (
                    data_collections.node_size_x[:num_movable] * node_size_y[:num_movable]
                )
            gaps = getattr(data_collections, "row_gap_blockages", None)
            if gaps is not None and hasattr(gaps, "sync_movable_sizes"):
                gaps.sync_movable_sizes(data_collections)
            if getattr(placedb, "node_size_x", None) is not None:
                placedb.node_size_x[:num_movable] = (
                    data_collections.node_size_x[:num_movable].detach().cpu().numpy()
                )
                if getattr(placedb, "node_size_y", None) is not None:
                    placedb.total_movable_node_area = float(
                        np.sum(
                            placedb.node_size_x[:num_movable]
                            * placedb.node_size_y[:num_movable]
                        )
                    )

        if num_movable > 0 and delta_left != 0.0:
            movable_cell_tensor = np.arange(0, num_movable, dtype=placedb.pin2node_map.dtype)
            movable_cell_pins = np.isin(placedb.pin2node_map, movable_cell_tensor)
            data_collections.pin_offset_x[movable_cell_pins] += delta_left
            orig_pin_x = getattr(data_collections, "original_pin_offset_x", None)
            if orig_pin_x is not None:
                orig_pin_x[movable_cell_pins] += delta_left
            if getattr(placedb, "pin_offset_x", None) is not None:
                placedb.pin_offset_x[movable_cell_pins] = (
                    data_collections.pin_offset_x[movable_cell_pins]
                    .detach()
                    .cpu()
                    .numpy()
                )
            pos[:num_movable] -= delta_left

        params.cell_padding_x = 0 if next_pad == 0.0 else next_pad
        if hasattr(placedb, "cell_padding_x"):
            placedb.cell_padding_x = float(next_pad)
        fp_info = getattr(data_collections, "fp_info", None)
        if fp_info is not None and hasattr(fp_info, "cell_padding_x"):
            fp_info.cell_padding_x = float(next_pad)

    return -delta_width


def recover_active_cell_padding(params, placedb, data_collections, pos: torch.Tensor) -> float:
    """Strip active horizontal cell padding from ``data_collections`` and ``pos``.

    Safe to call at most once (resets ``params.cell_padding_x = 0``); becomes a
    no-op when ``params.cell_padding_x <= 0``.
    """
    return set_active_cell_padding(params, placedb, data_collections, pos, 0.0)
