# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""NPU numerical smoke tests for MiniMax H3 VAE fused operators."""

from inspect import signature
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.ops.vae import _npu_eagle_attention
from vllm_omni.diffusion.models.minimax_h3.ops.vae.qk_norm_rope import try_rms_norm_npu, try_rotary_npu
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu import is_a5

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture
def a5_device():
    if not current_omni_platform.is_npu():
        pytest.skip("requires an NPU")
    device = current_omni_platform.get_torch_device()
    if not is_a5(device):
        pytest.skip("requires an Ascend A5")
    return device


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_npu_rms_norm_matches_reference(a5_device, dtype):
    generator = torch.Generator().manual_seed(17)
    # Q and K are strided views of the packed QKV tensor.
    x = torch.randn(1, 195, 2, 192, generator=generator, dtype=dtype).to(a5_device).chunk(3, dim=-1)[0]
    gamma = torch.ones(64, device=a5_device, dtype=torch.float32)
    with torch.inference_mode():
        expected = F.rms_norm(x, (64,), None, 1e-6)
        actual = try_rms_norm_npu(x, gamma, 1e-6, unit_gamma=True)
    assert actual is not None
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.01)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_npu_rotary_matches_reference_and_preserves_suffix(a5_device, dtype):
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(1, 195, 2, 192, generator=generator, dtype=dtype).to(a5_device).chunk(3, dim=-1)[0]
    angles = torch.randn(1, 195, 1, 24, generator=generator, dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1).to(a5_device)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    first, second = x[..., :48].chunk(2, dim=-1)
    expected = x[..., :48] * cos + torch.cat((-second, first), dim=-1) * sin
    with torch.inference_mode():
        actual = try_rotary_npu(x, (cos, sin))
    assert actual is not None
    assert actual.dtype == dtype
    torch.testing.assert_close(actual[..., :48], expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(actual[..., 48:], x[..., 48:], rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
def test_mxfp8_attention_unaligned_batch_matches_reference(a5_device):
    pytest.importorskip("mindiesd")
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
    from vllm_omni.diffusion.models.minimax_h3.vae_mxfp8 import _run_mxfp8_fa

    torch.manual_seed(37)
    query, key, value = (torch.randn(2, 195, 32, 64, device=a5_device, dtype=torch.float16) for _ in range(3))
    backend = FlashAttentionImpl(num_heads=32, head_size=64, softmax_scale=64**-0.5, qkv_layout="BSND")
    with torch.inference_mode():
        actual = _run_mxfp8_fa(backend, query, key, value)
        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).abs()
    # A smoke bound for this fixed random input, not a full-video quality limit.
    assert error.max().item() < 0.3
    assert error.mean().item() < 0.03


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_eagle_attention_preserves_packed_head_order(a5_device, dtype):
    op = getattr(pytest.importorskip("mindiesd.fused_ops"), "eagle_split_norm_rope_concat", None)
    if op is None or "norm_out_fp32" not in signature(op).parameters:
        pytest.skip("requires MindIE-SD with 64-wide Eagle heads")

    batch, tokens, heads = 2, 195, 3
    generator = torch.Generator().manual_seed(31)
    hidden = torch.randn(batch, tokens, heads * 3 * 64, generator=generator).to(a5_device, dtype)
    theta = torch.randn(1, tokens, 1, 24, generator=generator).repeat(1, 1, 1, 2)
    rotary = tuple(t.to(a5_device, dtype) for t in (theta.cos(), theta.sin()))
    eps = 1e-6
    inputs = {}

    def capture_qkv(q, k, v, pack_info):
        inputs.update(q=q, k=k, v=v, pack_info=pack_info)
        return v

    attn = SimpleNamespace(
        training=False,
        spatial_parallel=False,
        heads=heads,
        to_qkv=torch.nn.Identity(),
        to_out=torch.nn.Identity(),
        norm_q=torch.nn.RMSNorm(64, eps=eps, elementwise_affine=False),
        perform_attention=capture_qkv,
        _omni_eagle_op=op,
    )
    pack_info = {"tile": 1}
    with torch.inference_mode():
        output = _npu_eagle_attention(attn, hidden, rotary, pack_info)
        q, k, v = hidden.view(batch, tokens, heads, 3, 64).unbind(3)
        gamma = torch.ones(64, device=a5_device)
        for name, x in (("q", q), ("k", k)):
            normalized = try_rms_norm_npu(x.float(), gamma, eps)
            expected = try_rotary_npu(normalized.to(dtype), rotary)
            torch.testing.assert_close(inputs[name], expected, rtol=0.01, atol=0.01)
        assert torch.equal(inputs["v"], v)
        assert torch.equal(output, v.reshape(batch, tokens, -1))
        assert inputs["pack_info"] is pack_info
