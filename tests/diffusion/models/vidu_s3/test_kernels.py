# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_ASCEND = [
    pytest.param("a2", marks=hardware_marks(res={"npu": "A2"}, num_cards=1)),
    pytest.param("a5", marks=hardware_marks(res={"npu": "A5"}, num_cards=1)),
]
_CUDA = pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))
_shared_devices = pytest.mark.parametrize("device", [*_ASCEND, _CUDA], indirect=True)


@pytest.fixture
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param in ("a2", "a5"):
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Requires an Ascend NPU")
        from vllm_omni.platforms.npu import is_a5

        device = torch.device("npu", 0)
        if is_a5(device) != (request.param == "a5"):
            pytest.skip(f"Requires {request.param.upper()} hardware")
        return device
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("Requires NVIDIA CUDA")
    return torch.device(request.param, 0)


@pytest.mark.parametrize(("rows", "groups", "group_size"), [(17, 3, 64), (5, 9, 128), (1, 1, 128)])
@_shared_devices
def test_vidu_int8_group_scales(device: torch.device, rows: int, groups: int, group_size: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    generator = torch.Generator().manual_seed(9)
    columns = 128
    x = torch.randn(rows, groups * group_size, generator=generator, dtype=torch.bfloat16)
    weights = torch.randint(-127, 128, (columns, groups * group_size), generator=generator, dtype=torch.int8)
    scales = torch.rand(columns, groups, generator=generator) * 0.01
    grouped = x.float().view(rows, groups, group_size)
    row_scales = grouped.abs().amax(-1).clamp_min(1.0e-6) * (1.0 / 127.0)
    quantized = (grouped / row_scales[..., None]).round().clamp(-127, 127)
    dots = torch.einsum("mgk,ngk->mng", quantized, weights.view(columns, groups, group_size).float())
    expected = (dots * row_scales[:, None, :] * scales[None, :, :]).sum(-1).bfloat16()

    actual = int8_linear(x.to(device), weights.to(device), scales.to(device)).cpu()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.008)


@_shared_devices
def test_vidu_attention_noncausal(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.layers import vidu_attention

    generator = torch.Generator().manual_seed(9)
    q = torch.randn((1, 4, 13, 128), generator=generator, dtype=torch.bfloat16)
    k = torch.randn((1, 4, 23, 128), generator=generator, dtype=torch.bfloat16)
    v = torch.randn(k.shape, generator=generator, dtype=k.dtype)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    actual = vidu_attention(q.to(device), k.to(device), v.to(device)).cpu()
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_int8_rounds_values_next_to_half_integer(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    x[0, :3] = torch.tensor([2.328125, 1.1640625, -1.1640625])
    weight = torch.zeros(16, 128, dtype=torch.int8)
    weight[0, :3] = torch.tensor([-126, 127, -127], dtype=torch.int8)
    scales = torch.ones(16, 1)

    output = int8_linear(x.to(device), weight.to(device), scales.to(device))
    torch.testing.assert_close(output.cpu(), torch.zeros_like(output, device="cpu"), rtol=0, atol=0)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_int8_saturates_large_finite_activations(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    x = torch.zeros(2, 128, dtype=torch.float32)
    large = torch.finfo(x.dtype).max * 0.999
    x[:, 0] = torch.tensor([large, -large])
    weight = torch.zeros(16, 128, dtype=torch.int8)
    weight[0, 0] = 1
    scales = torch.full((16, 1), 1.0 / 256.0)
    expected = torch.zeros(2, 16)
    expected[:, 0] = x[:, 0] * scales[0, 0]

    output = int8_linear(x.to(device), weight.to(device), scales.to(device))
    torch.testing.assert_close(output.cpu(), expected, rtol=1e-6, atol=0)


@_shared_devices
def test_vidu_rotary_tables(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, temporal_rotary, video_rotary

    generator = torch.Generator().manual_seed(9)
    data = torch.randn((6, 4, 128), generator=generator, dtype=torch.bfloat16)
    rope = temporal_rotary(4, 6, 128, device, mode="exp2", interpolation=2)
    frequency = torch.exp2(torch.arange(64).float() * (-16.0 / 128))
    angle = torch.arange(4, 10).float()[:, None, None] * frequency / 2
    left, right = data.float().chunk(2, dim=-1)
    expected = torch.cat((left * angle.cos() - right * angle.sin(), right * angle.cos() + left * angle.sin()), dim=-1)
    actual = apply_rotary(data.to(device), rope).cpu()
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0.01, rtol=0.01)

    phases = video_rotary([(1, 2, 3), (1, 2, 3)], 2, 128, device, mode="pow", pinned=True)
    assert phases.cos.shape == (12, 64)
    torch.testing.assert_close(phases.cos.cpu()[:6], phases.cos.cpu()[6:])

    phases = video_rotary([(1, 2, 2), (2, 1, 1)], 2, 128, device, mode="exp")
    positions = torch.tensor([[2, 0, 0], [2, 0, 1], [2, 1, 0], [2, 1, 1], [3, 0, 0], [4, 0, 0]])
    widths = (32, 48, 48)
    angles = torch.cat(
        [
            axis[:, None] * 256.0 ** (-2.0 * torch.arange(width // 2) / width)
            for axis, width in zip(positions.unbind(1), widths)
        ],
        dim=-1,
    )
    assert phases.widths == widths
    torch.testing.assert_close(phases.cos.cpu(), angles.cos(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(phases.sin.cpu(), angles.sin(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", _ASCEND[1:], indirect=True)
def test_vidu_fused_rms_norm_preserves_cast_order(device: torch.device) -> None:
    from unittest.mock import patch

    import torch_npu

    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import refiner_affine
    from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import RMSNorm as ProRMSNorm
    from vllm_omni.platforms.npu.models import vidu_s3

    generator = torch.Generator().manual_seed(19)
    x = torch.randn(1, 25, 4096, generator=generator, dtype=torch.bfloat16).to(device)
    scale = torch.rand((4096,), generator=generator, dtype=torch.bfloat16).to(device) + 0.5
    mini = RMSNorm(4096, dtype=torch.bfloat16).to(device)
    pro = ProRMSNorm(4096).to(device)
    with torch.no_grad():
        mini.weight.copy_(scale)
        pro.weight.copy_(scale)
        with patch.object(vidu_s3, "is_a5", return_value=False):
            reference = (mini(x), pro(x), mini(x.float()), refiner_affine(x, scale, x))
        with patch.object(torch_npu, "npu_rms_norm", wraps=torch_npu.npu_rms_norm) as op:
            actual = (mini(x), pro(x), mini(x.float()), refiner_affine(x, scale, x))
        assert op.call_count == len(reference)
    for got, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(got, expected, atol=2e-6, rtol=0.008 if got.dtype == torch.bfloat16 else 2e-6)


@pytest.mark.parametrize("device", _ASCEND[1:], indirect=True)
@pytest.mark.parametrize(
    ("widths", "snd", "singleton", "low_precision"),
    [
        ((32, 48, 48), True, False, False),
        ((32, 48, 48), False, False, False),
        ((32,), False, False, False),
        ((128,), True, True, False),
        ((128,), True, True, True),
    ],
)
def test_vidu_fused_rope_preserves_channel_groups(
    device: torch.device,
    widths: tuple[int, ...],
    snd: bool,
    singleton: bool,
    low_precision: bool,
) -> None:
    from unittest.mock import patch

    import torch_npu

    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases, apply_rotary
    from vllm_omni.platforms.npu.models import vidu_s3

    generator = torch.Generator().manual_seed(27)
    packed = torch.randn((25, 8, 3, 128), generator=generator, dtype=torch.bfloat16).to(device)
    x = packed.unbind(-2)[0]
    if not snd:
        x = x.transpose(0, 1).unsqueeze(0).float()
    angle = torch.randn(1 if singleton else 25, sum(widths) // 2, generator=generator).to(device)
    phases = RotaryPhases(angle.cos(), angle.sin(), widths)
    with patch.object(vidu_s3, "is_a5", return_value=False):
        reference = apply_rotary(x, phases, fused=snd, low_precision=low_precision)
    with patch.object(torch_npu, "npu_rotary_mul", wraps=torch_npu.npu_rotary_mul) as op:
        actual = apply_rotary(x, phases, fused=snd, low_precision=low_precision)
    assert op.call_count == (0 if low_precision else len(widths))
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def _pro_weights(columns: int, width: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    padded = (width + 127) // 128 * 128
    signed = torch.randint(-7, 8, (columns, padded), generator=generator, dtype=torch.int32)
    groups = torch.randint(1, 19, (columns, padded // 16), generator=generator, dtype=torch.uint8)
    nibbles = (signed.abs() + 8 * (signed < 0)).reshape(columns, -1, 128)
    packed = (nibbles[..., :64] + 16 * nibbles[..., 64:]).reshape(columns, -1).to(torch.uint8)
    channel = torch.rand(columns, generator=generator) * 0.02
    smooth = torch.rand(padded, generator=generator) + 0.25
    expanded = signed[:, :width] * groups.repeat_interleave(16, dim=1)[:, :width]
    return packed, groups, channel, smooth, expanded


def _pro_reference(x: torch.Tensor, weight: torch.Tensor, channel: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    values = x.float() * smooth[: x.shape[-1]]
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) * (1.0 / 127.0)
    quantized = (values / scale).round().clamp(-127, 127).int()
    return ((quantized @ weight.T).float() * scale * channel).to(x.dtype)


@pytest.mark.parametrize(("width", "columns"), [(128, 128), (153, 29)])
@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_pro_w4a8_linear(device: torch.device, width: int, columns: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import w4a8_linear

    generator = torch.Generator().manual_seed(42)
    x = torch.randn(19, width, generator=generator)
    x[0].zero_()
    packed, groups, channel, smooth, expanded = _pro_weights(columns, width, generator)
    expected = _pro_reference(x, expanded, channel, smooth)

    actual = w4a8_linear(*(value.to(device) for value in (x, packed, groups, channel, smooth)))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_pro_routed_w4a8(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
    from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum

    generator = torch.Generator().manual_seed(17)
    x = torch.randn(9, 135, generator=generator, dtype=torch.bfloat16)
    packed, groups, channel, smooth, expanded = (
        torch.stack(parts) for parts in zip(*[_pro_weights(128, x.shape[-1], generator) for _ in range(12)])
    )
    indices = torch.tensor([[3, 1], [0, -1], [1, 0], [2**32, -1], [3, 3], [4, 5], [6, 7], [8, 8], [9, 10]])
    weights = torch.rand(indices.shape, generator=generator)
    expected = torch.zeros(x.shape[0], packed.shape[1])
    for token, experts in enumerate(indices.tolist()):
        for slot, expert in enumerate(experts):
            if 0 <= expert < len(packed):
                values = _pro_reference(x[token : token + 1], expanded[expert], channel[expert], smooth[expert])
                expected[token] += values[0].float() * weights[token, slot]

    routing = dispatch(indices.to(device), len(packed))
    assert routing.row_offsets.cpu().tolist() == [0, 5, 7, 7, 10, 11, 12, 13, 14, 16, 17, 18, 18]
    assert routing.reverse_indices[3].cpu().tolist() == [-1, -1]
    x_npu, packed_npu, groups_npu, channel_npu, smooth_npu = (
        value.to(device) for value in (x, packed, groups, channel, smooth)
    )
    routed = grouped_w4a8_linear(x_npu, packed_npu, groups_npu, channel_npu, smooth_npu, routing, gather=True)
    gathered = x_npu.index_select(0, routing.token_indices.long())
    already_routed = grouped_w4a8_linear(gathered, packed_npu, groups_npu, channel_npu, smooth_npu, routing)
    torch.testing.assert_close(already_routed.cpu(), routed.cpu(), rtol=0, atol=0)

    actual = torch.empty(expected.shape, dtype=x.dtype, device=device)
    shuffle_weighted_sum(routed, actual, routing.reverse_indices, weights.to(device))
    torch.testing.assert_close(actual.cpu(), expected.to(x.dtype), rtol=0.008, atol=0.004)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_bf16_expert_projections(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import GroupedBF16Linear

    generator = torch.Generator().manual_seed(17)
    x = torch.randn(4, 128, generator=generator, dtype=torch.bfloat16)
    weights = torch.randn(4, 128, 96, generator=generator, dtype=torch.bfloat16)
    indices = torch.tensor([[2, 0], [0, 3], [3, 2], [2, 3]])
    routing = dispatch(indices.to(device), len(weights))
    module = GroupedBF16Linear(4, 128, 96).to(device)
    with torch.no_grad():
        module.weight.copy_(weights)
        out = module(x.to(device), routing, gather=True)
        routed = x.index_select(0, routing.token_indices.cpu().long())
        torch.testing.assert_close(module(routed.to(device), routing), out, rtol=0, atol=0)
    expected = torch.stack(
        [
            row.float() @ weights[expert].float()
            for row, expert in zip(routed, routing.expert_indices.cpu(), strict=True)
        ]
    )
    torch.testing.assert_close(out.cpu(), expected.bfloat16(), rtol=0.01, atol=0.063)
