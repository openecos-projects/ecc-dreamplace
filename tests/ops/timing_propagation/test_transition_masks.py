"""Legal arrival branches must not restrict the shared electrical slew."""

from types import SimpleNamespace

import pytest
import torch
from dreamplace.ops.timing_propagation import lut_entry_2d_op
from dreamplace.ops.timing_propagation.action_cell_aat import apply_action_cell_aat
from dreamplace.ops.timing_propagation.cell_aat_native import _CellAat


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("sense", [-1, 0, 1])
@pytest.mark.parametrize("mask", [1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 15])
def test_masked_values_and_six_adjoints_match_affine_branches(device, early, smooth, sense, mask):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime is unavailable")

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64, device=device)

    coefficients = ((1, 2, 3), (2, 3, 2), (0.5, 0.3, 0.2), (0.8, 0.2, 0.4))
    tables = []
    for bias, ds, dc in coefficients:
        tables.extend(
            (
                tensor([[bias, bias + dc, bias + 4 * ds, bias + 4 * ds + dc]]),
                tensor([[0, 4]]),
                tensor([[0, 1]]),
                torch.tensor([2], device=device),
                torch.tensor([2], device=device),
            )
        )
    pins = [
        tensor(values).requires_grad_()
        for values in (
            [10, 0],
            [20, 0],
            [1, 0],
            [2, 0],
            [0, 0.4],
            [0, 0.6],
        )
    ]
    arcs = torch.tensor([[0, 1, 0, 0, sense, 0, 0, 0, mask]], device=device)
    actual = _CellAat.apply(arcs, *pins, tables, smooth, 0.5, early)[0, :4]
    zero = sum(pin.sum() for pin in pins) * 0
    arrivals, slews = [], []

    def reduce(values, *, electrical=False):
        values = torch.stack(values)
        if early:
            return (
                values.amin() if electrical or not smooth else -2 * torch.logsumexp(-values / 2, 0)
            )
        return values.amax() if not smooth else 2 * torch.logsumexp(values / 2, 0)

    for output in range(2):
        delay_candidates, slew_candidates = [], []
        for source in range(2):
            if sense and sense != (1 if source == output else -1):
                continue
            transition, load = pins[source + 2][0], pins[output + 4][1]
            bias, ds, dc = coefficients[output]
            if mask & (1 << (2 * source + output)):
                delay_candidates.append(pins[source][0] + bias + ds * transition + dc * load)
            bias, ds, dc = coefficients[output + 2]
            slew_candidates.append(bias + ds * transition + dc * load)
        arrivals.append(
            reduce(delay_candidates) if delay_candidates else zero + (torch.inf if early else -2e8)
        )
        slews.append(reduce(slew_candidates, electrical=True))
    expected = torch.stack((*arrivals, *slews))
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    weights = tensor([1, 2, 3, 4])
    losses = [
        (torch.where(torch.isfinite(values), values, 0) * weights).sum()
        for values in (actual, expected)
    ]
    gradients = [
        torch.autograd.grad(loss, pins, allow_unused=True, materialize_grads=True)
        for loss in losses
    ]
    torch.testing.assert_close(
        torch.stack(gradients[0]), torch.stack(gradients[1]), atol=1e-10, rtol=1e-10
    )
    if not early:
        values = lut_entry_2d_op._select_module(pins[0]).cell_aat_values(
            arcs, *pins, tables, smooth, 0.5
        )
        torch.testing.assert_close(values[0, :4], expected.detach(), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sense", [-1, 0, 1])
@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("mask", [1, 2, 4, 8, 6, 9, 15])
def test_four_action_partials_obey_masked_affine_branches(device, sense, smooth, mask):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime is unavailable")

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64, device=device)

    coefficients = tensor(
        [
            [[10, 2, 3], [8, -4, 1], [20, 1, 2], [5, 3, 2], [30, -1, 4]],
            [[12, 3, 2], [9, -2, 3], [22, 2, 1], [6, 4, 1], [32, -3, 2]],
            [[0.5, 0.3, 0.2], [0.4, 0.1, 0.1], [0.7, 0.5, 0.3], [0.3, 0.2, 0.1], [0.9, 0.4, 0.4]],
            [[0.8, 0.2, 0.4], [0.5, 0.1, 0.2], [0.9, 0.4, 0.5], [0.4, 0.3, 0.1], [1.1, 0.5, 0.3]],
        ]
    )
    tables = []
    for group in coefficients:
        bias, ds, dc = group.unbind(1)
        tables.extend(
            (
                torch.stack((bias, bias + dc, bias + 4 * ds, bias + 4 * ds + dc), dim=1),
                tensor([[0, 4]] * 5),
                tensor([[0, 1]] * 5),
                torch.full((5,), 2, device=device),
                torch.full((5,), 2, device=device),
            )
        )
    pins = tuple(
        tensor(value) for value in ([0, 0], [0, 0], [0.1, 0], [0.8, 0], [0, 0.4], [0, 0.6])
    )
    beta = tensor([[0, 0, 0, 0]]).requires_grad_()
    arcs = torch.tensor([[0, 1, 0, 0, sense, 0, 0, 0, mask]], device=device)
    valid = torch.ones((1, 4), dtype=torch.bool, device=device)
    context = SimpleNamespace(
        action_cell_aat_calls=0, evaluate_targets=False, valid_arcs=valid.clone()
    )
    actual = apply_action_cell_aat(
        arcs,
        pins,
        tables,
        smooth,
        0.5,
        target_arc_ids=torch.tensor([[1, 2, 3, 4]], device=device),
        target_senses=torch.full((1, 4), sense, device=device),
        valid_arcs=valid,
        inst_ids=torch.tensor([0], device=device),
        beta=beta,
        context=context,
        global_rows=torch.tensor([0], device=device),
        defer_target_queries=True,
    )[0, :4]
    expected = []
    for lane in range(4):
        output = lane % 2
        candidates = []
        for source in range(2):
            if sense and sense != (1 if source == output else -1):
                continue
            if lane < 2 and not mask & (1 << (2 * source + output)):
                continue
            values = coefficients[lane] @ torch.stack(
                (tensor(1), pins[source + 2][0], pins[output + 4][1])
            )
            value = values[0] + (beta[0] * (values[1:] - values[0])).sum()
            candidates.append(value)
        if not candidates:
            expected.append(beta.sum() * 0 - 2e8)
        else:
            values = torch.stack(candidates)
            expected.append(2 * torch.logsumexp(values / 2, 0) if smooth else values.amax())
    expected = torch.stack(expected)
    weights = tensor([1, 2, 3, 4])
    actual_gradient = torch.autograd.grad((actual * weights).sum(), beta)[0]
    expected_gradient = torch.autograd.grad((expected * weights).sum(), beta)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("trigger", [1, -1])
@pytest.mark.parametrize("smooth", [False, True])
def test_edge_triggered_clk2q_masks_inactive_clock_slew_and_action_partials(
    device, trigger, smooth
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime is unavailable")

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64, device=device)

    coefficients = tensor(
        [
            [[10, 2, 3], [7, 1, 2], [14, 3, 1], [6, 2, 2], [20, 4, 3]],
            [[12, 3, 2], [8, 2, 1], [16, 4, 2], [5, 1, 3], [22, 2, 4]],
            [[0.5, 0.3, 0.2], [0.3, 0.1, 0.1], [0.7, 0.4, 0.2], [0.25, 0.2, 0.1], [0.9, 0.5, 0.3]],
            [[0.8, 0.2, 0.4], [0.4, 0.1, 0.2], [0.95, 0.3, 0.4], [0.35, 0.15, 0.1], [1.1, 0.4, 0.5]],
        ]
    )
    tables = []
    for group in coefficients:
        bias, ds, dc = group.unbind(1)
        tables.extend(
            (
                torch.stack((bias, bias + dc, bias + 4 * ds, bias + 4 * ds + dc), dim=1),
                tensor([[0, 4]] * 5),
                tensor([[0, 1]] * 5),
                torch.full((5,), 2, device=device),
                torch.full((5,), 2, device=device),
            )
        )
    # Deliberately give inactive clock edge a huge slew (3.5) so any leakage into
    # Q slew or d(slew)/d(beta) fails immediately.
    active_slew = 0.25
    inactive_slew = 3.5
    rs_val = active_slew if trigger == 1 else inactive_slew
    fs_val = inactive_slew if trigger == 1 else active_slew
    ra_val = 4.0 if trigger == 1 else 99.0
    fa_val = 99.0 if trigger == 1 else 6.0
    pins = tuple(
        tensor(value).requires_grad_()
        for value in ([ra_val, 0], [fa_val, 0], [rs_val, 0], [fs_val, 0], [0, 0.4], [0, 0.6])
    )
    mask = 3 if trigger == 1 else 12
    arcs = torch.tensor([[0, 1, 0, 0, 0, trigger, 0, 0, mask]], device=device)

    forward_out = _CellAat.apply(arcs, *pins, tables, smooth, 0.5, False)[0, :4]
    clk_at = ra_val if trigger == 1 else fa_val
    loads = (0.4, 0.6, 0.4, 0.6)
    expected_base = tensor(
        [
            (clk_at if lane < 2 else 0.0)
            + float(coefficients[lane, 0, 0] + coefficients[lane, 0, 1] * active_slew + coefficients[lane, 0, 2] * loads[lane])
            for lane in range(4)
        ]
    )
    torch.testing.assert_close(forward_out, expected_base, atol=1e-10, rtol=1e-10)
    pin_grads = torch.autograd.grad(forward_out.sum(), pins, materialize_grads=True)
    inactive_slew_grad = pin_grads[3][0] if trigger == 1 else pin_grads[2][0]
    torch.testing.assert_close(inactive_slew_grad, tensor(0.0), atol=1e-12, rtol=0)

    beta = tensor([[0, 0, 0, 0]]).requires_grad_()
    valid = torch.ones((1, 4), dtype=torch.bool, device=device)
    context = SimpleNamespace(
        action_cell_aat_calls=0, evaluate_targets=False, valid_arcs=valid.clone()
    )
    detached_pins = tuple(pin.detach() for pin in pins)
    action_out = apply_action_cell_aat(
        arcs,
        detached_pins,
        tables,
        smooth,
        0.5,
        target_arc_ids=torch.tensor([[1, 2, 3, 4]], device=device),
        target_senses=torch.zeros((1, 4), dtype=torch.long, device=device),
        valid_arcs=valid,
        inst_ids=torch.tensor([0], device=device),
        beta=beta,
        context=context,
        global_rows=torch.tensor([0], device=device),
        defer_target_queries=True,
    )[0, :4]
    weights = tensor([1.0, 2.0, 5.0, 7.0])
    actual_grad = torch.autograd.grad((action_out * weights).sum(), beta)[0]
    expected_action = []
    for lane in range(4):
        vals = coefficients[lane] @ tensor([1.0, active_slew, loads[lane]])
        expected_action.append(vals[0] + (beta[0] * (vals[1:] - vals[0])).sum())
    expected_grad = torch.autograd.grad((torch.stack(expected_action) * weights).sum(), beta)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-10, rtol=1e-10)


def test_calculate_clk2q_aat_propagates_discrete_action_gradients():
    from torch import nn
    from dreamplace.ops.timing_propagation.timing_propagation import TimingPropagation

    dtype = torch.float64
    coefficients = torch.tensor(
        [
            [[10.0, 2.0, 3.0], [6.0, 1.0, 2.0]],
            [[12.0, 3.0, 2.0], [7.0, 2.0, 1.0]],
            [[0.5, 0.3, 0.2], [0.25, 0.1, 0.1]],
            [[0.8, 0.2, 0.4], [0.35, 0.1, 0.2]],
        ],
        dtype=dtype,
    )

    def make_lut_info(group):
        bias, ds, dc = group.unbind(1)
        return SimpleNamespace(
            use_2d_coeff_cache=False,
            use_2d_coeff_op=False,
            flat_luts_values=torch.stack(
                (bias, bias + dc, bias + 4.0 * ds, bias + 4.0 * ds + dc), dim=1
            ),
            flat_luts_trans_table=torch.tensor([[0.0, 4.0], [0.0, 4.0]], dtype=dtype),
            flat_luts_cap_table=torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=dtype),
            trans_dims_actual=torch.tensor([2, 2], dtype=torch.long),
            cap_dims_actual=torch.tensor([2, 2], dtype=torch.long),
        )

    tp = TimingPropagation.__new__(TimingPropagation)
    nn.Module.__init__(tp)
    tp.device = torch.device("cpu")
    tp.dtype = dtype
    tp.timing_aggregation_mode = "hard"
    tp.timing_aggregation_tau_ps = 1.0
    tp.FF_ids = torch.tensor([0], dtype=torch.long)
    tp.clock_pins = torch.tensor([2], dtype=torch.long)
    tp.pin_net = torch.tensor([0, 1, 2], dtype=torch.long)
    # Level-0 arc: clock_row=0 (design pin 2) -> Q=1, cell=0, lut_row=0, non_unate, rising_edge, offset=0, inst=0
    tp.flat_inst_arcs_by_level_start = torch.tensor([0, 1], dtype=torch.long)
    tp.flat_inst_arcs_by_level = torch.tensor([[0, 1, 0, 0, 0, 1, 0, 0]], dtype=torch.long)
    tp.clk_pin_rtran = torch.tensor([0.5], dtype=dtype)
    tp.clk_pin_ftran = torch.tensor([3.0], dtype=dtype)
    tp.arcs_info = SimpleNamespace(
        r_delay_luts=make_lut_info(coefficients[0]),
        f_delay_luts=make_lut_info(coefficients[1]),
        r_trans_luts=make_lut_info(coefficients[2]),
        f_trans_luts=make_lut_info(coefficients[3]),
    )

    beta = torch.zeros((1, 4), dtype=dtype, requires_grad=True)
    valid = torch.tensor([[True, False, False, False]])
    tp._active_discrete_action_context = SimpleNamespace(
        beta=beta,
        target_arc_ids=torch.tensor([[1, 0, 0, 0]], dtype=torch.long),
        target_senses=torch.zeros((1, 4), dtype=torch.long),
        valid_arcs=valid.clone(),
        inst_ids=torch.tensor([0], dtype=torch.long),
        output_rcap_delta=None,
        output_fcap_delta=None,
        evaluate_targets=False,
        action_cell_aat_calls=0,
    )

    pin_rAAT = torch.full((3,), -100.0, dtype=dtype)
    pin_fAAT = torch.full((3,), -100.0, dtype=dtype)
    pin_rtran = torch.zeros(3, dtype=dtype)
    pin_ftran = torch.zeros(3, dtype=dtype)
    cap_r = torch.tensor([0.0, 0.4, 0.0], dtype=dtype)
    cap_f = torch.tensor([0.0, 0.6, 0.0], dtype=dtype)

    _, out_ra, out_fa, out_rs, out_fs = tp.calculate_clk2q_aat(
        pin_rAAT, pin_fAAT, pin_rtran, pin_ftran, cap_r, cap_f
    )
    loss = out_ra[1] + 2.0 * out_fa[1] + 3.0 * out_rs[1] + 4.0 * out_fs[1]
    grad = torch.autograd.grad(loss, beta)[0]

    loads = (0.4, 0.6, 0.4, 0.6)
    weights = (1.0, 2.0, 3.0, 4.0)
    expected_delta = sum(
        weights[lane]
        * float(
            (coefficients[lane, 1] - coefficients[lane, 0])
            @ torch.tensor([1.0, 0.5, loads[lane]], dtype=dtype)
        )
        for lane in range(4)
    )
    torch.testing.assert_close(
        grad, torch.tensor([[expected_delta, 0.0, 0.0, 0.0]], dtype=dtype), atol=1e-10, rtol=1e-10
    )
