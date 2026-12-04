"""Typed CSR container and scaling helpers for detailed-placement StarTdp pairs."""

from typing import NamedTuple

import torch


class StarPairCSR(NamedTuple):
    """Node-indexed CSR of active (driver, sink) timing pairs for detailed placement.

    For each movable node ``u``, entries ``[node_start[u], node_start[u + 1])``
    encode pairs ``(self_pin, other_pin)`` contributing
    ``coeff_a * L + coeff_b * L^2`` to the detailed-placement objective, where
    ``L`` is the Manhattan distance between ``self_pin`` and ``other_pin`` in
    the current placement coordinate system.
    """

    node_start: torch.Tensor
    self_pin: torch.Tensor
    other_pin: torch.Tensor
    coeff_a: torch.Tensor
    coeff_b: torch.Tensor


StarPairsLike = (
    StarPairCSR | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
)


def scale_star_pairs(
    star_pairs: StarPairsLike | None,
    scale_factor: float,
) -> StarPairCSR | None:
    """Scale 2nd-order pair coefficients when DP rescales coordinates by ``1 / scale_factor``.

    When positions are multiplied by ``1 / s``, linear terms ``w * HPWL`` and
    ``a * L`` scale by ``1 / s``. Scaling ``b`` by ``s`` preserves exact
    proportionality: ``(b * s) * (L / s)^2 = (1 / s) * (b * L^2)``.
    """
    if star_pairs is None:
        return None
    pairs = StarPairCSR(*star_pairs)
    if scale_factor == 1.0:
        return pairs
    return StarPairCSR(
        node_start=pairs.node_start,
        self_pin=pairs.self_pin,
        other_pin=pairs.other_pin,
        coeff_a=pairs.coeff_a,
        coeff_b=pairs.coeff_b * scale_factor,
    )


def unpack_star_pairs_for_cpp(
    pos: torch.Tensor,
    star_pairs: StarPairsLike | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert optional ``star_pairs`` into 5 contiguous tensors for C++ DP ops."""
    if star_pairs is None:
        empty_i32 = pos.new_empty(0, dtype=torch.int32)
        empty_f = pos.new_empty(0)
        return empty_i32, empty_i32, empty_i32, empty_f, empty_f
    if pos.is_cuda:
        raise NotImplementedError(
            "StarTdp 1st+2nd-order star_pairs detailed placement is only implemented on CPU; "
            "pass CPU tensors or disable star_tdp DP mode on CUDA."
        )
    pairs = StarPairCSR(*star_pairs)
    return (
        pairs.node_start.to(dtype=torch.int32, device=pos.device).contiguous(),
        pairs.self_pin.to(dtype=torch.int32, device=pos.device).contiguous(),
        pairs.other_pin.to(dtype=torch.int32, device=pos.device).contiguous(),
        pairs.coeff_a.to(dtype=pos.dtype, device=pos.device).contiguous(),
        pairs.coeff_b.to(dtype=pos.dtype, device=pos.device).contiguous(),
    )
