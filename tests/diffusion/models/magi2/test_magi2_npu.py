# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU parity tests for MAGI-2. No checkpoint required."""

import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2 import modeling as model
from vllm_omni.diffusion.models.magi2.configuration import Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe, norm_rope
from vllm_omni.diffusion.models.magi2.sparse import get_sparse_attention

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _npu(monkeypatch):
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    torch.manual_seed(42)


def test_base_npu_kernel_selection(monkeypatch):
    x = torch.ones(1, dtype=torch.bfloat16, device="npu")
    assert model._use_npu_kernels(x)
    assert not model._use_npu_kernels(x.cpu())
    assert not model._use_npu_kernels(x.float())
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not model._use_npu_kernels(x)


@pytest.mark.parametrize("window", [0, 31])
@torch.inference_mode()
def test_base_attention(monkeypatch, window):
    q = torch.randn(139, 8, 128).bfloat16()
    k, v = torch.randn(2, 139, 1, 128).bfloat16()
    sinks = torch.linspace(-5, 9, 8)

    def attend(q, k, v, sinks):
        if window:
            return get_sparse_attention(q, k, v, sinks, 133, window=window, video_rows=118)
        return model.attention_with_sinks(q, k, v, sinks, 133)

    expected = attend(q, k, v, sinks)
    tensors = [t.npu() for t in (q, k, v, sinks)]
    with monkeypatch.context() as patch:
        patch.setattr(model, "_torch_attention_with_lse", lambda *args: pytest.fail("unexpected reference path"))
        actual = attend(*tensors).cpu()
    torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.02)
    assert not actual[133:].count_nonzero()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not model._use_npu_kernels(tensors[0])


@torch.inference_mode()
def test_base_local_experts(monkeypatch):
    config = Magi2MoEConfig(num_heads=2, num_experts=16, top_k=8, expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(1024, config).npu()
    for param in moe.parameters():
        param.normal_(0, 0.02)
    x = torch.randn(33, 2, 512, device="npu").bfloat16()
    expected = moe._experts_reference(x, *moe._route(x)).float()
    monkeypatch.setattr(moe, "_experts_reference", lambda *args: pytest.fail("unexpected reference path"))
    actual = moe(x.flatten(1)).view_as(x)
    assert (actual.float() - expected).norm() / expected.norm() < 0.015


@torch.inference_mode()
def test_base_swiglu7_layout():
    x = torch.randn(129, 4096, device="npu", dtype=torch.bfloat16) * 5
    torch.testing.assert_close(mh_moe._swiglu7(x), model.swiglu7(x).to(x.dtype), rtol=0.008, atol=1e-5)


@torch.inference_mode()
def test_base_packed_experts_use_current_dlo_weights(mocker):
    import torch_npu

    config = Magi2MoEConfig(num_heads=2, num_experts=16, top_k=8, expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(1024, config).npu()
    for param in moe.parameters():
        param.normal_(0, 0.02)
    x = torch.randn(33, 1024, device="npu", dtype=torch.bfloat16)
    forward = mocker.spy(mh_moe, "npu_mh_moe_forward")
    grouped_matmul = mocker.spy(torch_npu, "npu_grouped_matmul")
    clipped = mocker.spy(torch_npu, "npu_clipped_swiglu")
    assert moe(x).count_nonzero()
    forward.assert_called_once()
    weights = forward.call_args.kwargs
    assert weights["w_up"] is None
    assert weights["w_gate"].data_ptr() == moe.W_gate_up.data_ptr()
    assert weights["w_down"].data_ptr() == moe.W_down.data_ptr()
    assert grouped_matmul.call_count == 2
    clipped.assert_called_once()

    # Simulate DLO rebinding the same module to a different weight buffer.
    moe.W_down.data = torch.zeros_like(moe.W_down)
    assert not moe(x).count_nonzero()


@torch.inference_mode()
def test_routed_experts_chunking(monkeypatch):
    config = Magi2MoEConfig(num_heads=2, num_experts=16, top_k=8, expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(1024, config).npu()
    for param in moe.parameters():
        param.normal_(0, 0.02)
    x = torch.randn(257, 2, 512, device="npu", dtype=torch.bfloat16)
    expected = mh_moe.routed_experts(moe, x)
    route = moe._route
    sizes = []

    def checked(rows):
        sizes.append(rows.shape[0])
        return route(rows)

    monkeypatch.setattr(moe, "_route", checked)
    monkeypatch.setattr(moe, "chunk_rows", 128)
    for length, chunks in [(0, []), (128, [128]), (129, [65, 64]), (256, [128, 128]), (257, [86, 86, 85])]:
        sizes.clear()
        actual = mh_moe.routed_experts(moe, x[:length])
        assert sizes == chunks
        torch.testing.assert_close(actual, expected[:length], rtol=0.016, atol=1e-3)


@pytest.mark.parametrize("groups", [1, 3])
@torch.inference_mode()
def test_base_qkv_modality_order(groups, monkeypatch):
    # Audio is empty. Both ends of the sequence contain text.
    modalities = torch.tensor([2, 0, 2, 0, 0, 0, 2], device="npu")
    ctx = model.ForwardContext(modalities, 7, [7])
    rope = torch.randn(7, 96, device="npu")
    attention = model.Magi2Attention(model.Magi2Config(), groups).npu()
    for p in attention.parameters():
        p.normal_(mean=1 if p.ndim == 1 else 0, std=0.02)
    x = torch.randn(7, 6144, device="npu").bfloat16()
    with monkeypatch.context() as patch:
        patch.setattr(model, "_npu_kernels_enabled", lambda: False)
        expected = attention._inputs(x, rope, ctx)
    monkeypatch.setattr(model, "rms_norm", lambda *args: pytest.fail("unexpected reference norm"))
    actual = attention._inputs(x, rope, ctx)
    assert [t.shape[1] for t in actual[:3]] == [64, 8, 8]
    for result, ref in zip(actual, expected, strict=True):
        assert (result.float() - ref.float()).norm() / ref.float().norm() < 0.01

    with monkeypatch.context() as patch:
        patch.setattr(norm_rope, "npu_fused_norm_rope_supported", lambda *args: False)
        fallback = attention._inputs(x, rope, ctx)

    # Bypass only the packed QKV branch so the original order still uses NPU RMSNorm.
    packed_width = attention.q_size + 2 * attention.kv_size
    use_npu = model._use_npu_kernels
    monkeypatch.setattr(model, "_use_npu_kernels", lambda t: t.shape[-1] != packed_width and use_npu(t))
    original = attention._inputs(x, rope, ctx)
    for outputs in (actual, fallback):
        for result, ref in zip(outputs, original, strict=True):
            assert torch.equal(result.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))


@torch.inference_mode()
def test_base_rank_local_dlo():
    from tests.diffusion.models.magi2.test_magi2_model import _inputs, _oracle
    from tests.diffusion.models.magi2.test_magi2_weights import _pipeline
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _Magi2StagedComponent
    from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend

    device = torch.device("npu", torch.npu.current_device())
    args = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in _inputs())
    transformer = _oracle().to(device)
    expected = transformer(*args)
    pipeline = _pipeline(transformer.cpu())
    for name in pipeline._offload_plan.on_demand_component_paths:
        setattr(pipeline, name, _Magi2StagedComponent(torch.nn.Identity(), device, pin_memory=False))
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, dlo_use_allgather=False, dlo_resident_layers=0
    )
    backend = DistributedLayerwiseOffloadBackend(config, device)
    backend.enable(pipeline)
    try:
        # Cross the last-to-first prefetch boundary twice.
        for _ in range(3):
            torch.testing.assert_close(transformer(*args), expected, rtol=0, atol=0)
    finally:
        backend.shutdown()


@torch.inference_mode()
def test_pinned_cache_with_zero_residency(tmp_path, monkeypatch):
    from tests.diffusion.offloader.test_dlo_mmap_cache import _build_backend

    device = torch.device("npu", torch.npu.current_device())
    pipeline, backend, expected = _build_backend(tmp_path, 36, 0, device)
    try:
        (hooks,) = backend._all_hook_groups
        assert sum(bool(h.cpu_shards) for h in hooks) == 2
        for hook in hooks[:2]:
            assert all(t.is_pinned() for t in hook.cpu_shards.values())
            monkeypatch.setattr(hook, "_stage_mmap_sources", lambda slot: pytest.fail("cache miss"))
        outputs = []
        for _ in range(3):
            for block in pipeline.transformer.blocks:
                outputs.append(block())
        for (bank, bias), (ref, ref_bias) in zip(outputs, expected * 3, strict=True):
            assert torch.equal(bank.cpu(), ref)
            assert torch.equal(bias.cpu(), ref_bias)
    finally:
        backend.shutdown()


def _peer_vote(mode, available):
    """Simulate the peer's precision votes followed by one kernel availability vote."""
    choices = (*mh_moe._MHMOE_D512_OPS, "online_fp8")
    votes = iter(choices)

    def agree(group, enabled):
        nonlocal votes
        if group.world_size == 1:
            return enabled
        if votes is None:
            votes = iter(choices)
            return enabled and available
        if next(votes) == mode and enabled:
            votes = None
            return True
        return False

    return agree


@pytest.mark.parametrize(
    ("hp", "local", "peer", "quantization", "expected"),
    [
        (8, True, True, None, True),
        (8, False, True, None, False),
        (8, True, False, None, False),
        (2, True, True, None, True),  # 2048 local experts
        (1, True, True, None, False),  # 16 heads exceed the D512 kernel limit
        (2, True, True, "fp8", False),
        (2, True, True, "mxfp8", False),
    ],
)
def test_mhmoe_auto_selection(monkeypatch, hp, local, peer, quantization, expected):
    from vllm_omni.diffusion.models.magi2 import attention_parallel

    moe = Magi2MoEConfig(online_fp8=quantization == "fp8", online_mxfp8=quantization == "mxfp8")
    config = model.Magi2Config(moe=moe)
    group = model.Magi2ParallelGroup(None, hp, 0)
    layout = attention_parallel.BaseParallel(group, group)
    with torch.device("meta"):
        layers = [SimpleNamespace(mlp=model.Magi2MoELayer(config, layout)) for _ in range(2)]
    assert layers[0].mlp.moe_mlp.supports_npu_experts()
    dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: hp, get_rank=lambda: 0)
    monkeypatch.setattr(mh_moe, "dist", dist)
    monkeypatch.setattr(mh_moe, "_mhmoe_available", lambda bits: local and bits is None)
    monkeypatch.setattr(attention_parallel, "agree_enabled", _peer_vote("online_fp8" if quantization else None, peer))
    mh_moe.enable_mhmoe_if_available(SimpleNamespace(layers=layers))
    assert all(block.mlp.use_mhmoe == expected for block in layers)
    if expected:
        for limit, fused in ((hp - 1, False), (hp, True), (0, True)):
            for block in layers:
                block.mlp.moe_mlp.chunk_rows = limit
            mh_moe.enable_mhmoe_if_available(SimpleNamespace(layers=layers))
            assert all(block.mlp.use_mhmoe == fused for block in layers)
        # SD derives the local bank from the global rank, so a reordered group must fall back.
        dist.get_rank = lambda: 1
        mh_moe.enable_mhmoe_if_available(SimpleNamespace(layers=layers))
        assert not any(block.mlp.use_mhmoe for block in layers)


def test_mhmoe_requires_compatible_sd(monkeypatch):
    monkeypatch.setattr(mh_moe, "is_a5", lambda: True)
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    assert not mh_moe._mhmoe_available()
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_mhmoe=lambda: None))
    assert not mh_moe._mhmoe_available()


@torch.no_grad()
def test_mhmoe_projection_routing_and_chunk_parity(monkeypatch):
    if not mh_moe._mhmoe_available():
        pytest.skip("Requires Ascend 950 and MindIE-SD with D512 BF16 support")
    from mindiesd import fused_mhmoe, prepare_mhmoe_weights

    config = model.Magi2Config(
        hidden_size=768,
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=16,
            split_merge_intermediate_size=1024,
            shared_expert_intermediate_size=256,
            modality_specific_expert_intermediate_size=256,
        ),
    )
    layer = model.Magi2MoELayer(config).npu()
    for name, param in layer.named_parameters():
        if not name.startswith("pre_norm."):
            param.normal_(0, param.shape[-1] ** -0.5)
    moe = layer.moe_mlp
    moe.router.expert_bias.normal_(0, 0.1)
    x = torch.randn(129, 768, dtype=torch.bfloat16, device="npu")
    ctx = model.ForwardContext(torch.tensor([0] * 64 + [1] * 12 + [2] * 53, device="npu"), len(x), [len(x)])
    transformer = SimpleNamespace(layers=[SimpleNamespace(mlp=layer)])
    expected = layer(x, ctx)
    calls = []
    prepared = []

    def prepare(**kwargs):
        weights = prepare_mhmoe_weights(**kwargs)
        prepared.append(weights)
        return weights

    def checked(rows, weights, *, modality_group_sizes, token_state):
        assert weights is prepared[-1]
        assert weights.config.hidden_size == 768
        assert weights.config.route_scale == moe.route_scale
        assert token_state is None
        calls.append(modality_group_sizes)
        return fused_mhmoe(rows, weights, modality_group_sizes=modality_group_sizes, token_state=token_state)

    monkeypatch.setattr("mindiesd.prepare_mhmoe_weights", prepare)
    monkeypatch.setattr("mindiesd.fused_mhmoe", checked)
    mh_moe.enable_mhmoe_if_available(transformer)
    monkeypatch.setattr(moe, "chunk_rows", 64)
    actual = layer(x, ctx)
    assert len(prepared) == 1
    assert calls == [(43, 0, 0), (21, 12, 10), (0, 0, 43)]
    assert torch.isfinite(actual).all()
    assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.015
    # DLO can refill the slot through a different tensor with its own version.
    weight = moe.router.weight
    torch.empty(0, device=weight.device).set_(weight.untyped_storage(), 0, weight.size()).neg_()
    actual = layer(x, ctx)
    assert len(prepared) == 2
    assert calls[3:] == calls[:3]
    monkeypatch.setattr(mh_moe, "_mhmoe_available", lambda bits: False)
    mh_moe.enable_mhmoe_if_available(transformer)
    refilled = layer(x, ctx)
    assert not torch.equal(expected, refilled)
    assert (actual.float() - refilled.float()).norm() / refilled.float().norm() < 0.015


@pytest.mark.parametrize(
    ("bits", "op", "symbol"),
    [
        (4, "local_moe_ffn_mixed_w4a4_w8a8", "aclnnLocalMoeFfnMixedW4a4W8a8D512"),
        (8, "local_moe_ffn_w8a8", "aclnnLocalMoeFfnW8a8D512"),
    ],
)
def test_mhmoe_offline_requires_matching_kernel_on_all_ranks(monkeypatch, bits, op, symbol):
    from vllm_omni.diffusion.models.magi2 import attention_parallel

    config = model.Magi2Config(moe=Magi2MoEConfig(offline_mx_bits=bits))
    group = model.Magi2ParallelGroup(None, 8, 0)
    with torch.device("meta"):
        layer = model.Magi2MoELayer(config, attention_parallel.BaseParallel(group, group))
    transformer = SimpleNamespace(layers=[SimpleNamespace(mlp=layer)])
    dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 8, get_rank=lambda: 0)
    monkeypatch.setattr(mh_moe, "dist", dist)
    monkeypatch.setattr(mh_moe, "is_a5", lambda: True)
    sd = SimpleNamespace(prepare_mhmoe_weights=lambda: None, fused_mhmoe=lambda: None)
    monkeypatch.setitem(sys.modules, "mindiesd", sd)
    backend = SimpleNamespace(is_op_backend_available=lambda *args: local and args == (op, symbol))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.mhmoe.mhmoe_common", backend)
    for local, peer in [(False, True), (True, False)]:
        monkeypatch.setattr(attention_parallel, "agree_enabled", _peer_vote(bits, peer))
        with pytest.raises(RuntimeError, match=f"offline MXFP{bits}"):
            mh_moe.enable_mhmoe_if_available(transformer)
    local = True
    monkeypatch.setattr(attention_parallel, "agree_enabled", _peer_vote(bits, True))
    mh_moe.enable_mhmoe_if_available(transformer)
    assert layer.use_mhmoe


@pytest.mark.parametrize("left,right", [(4, 8), (4, None), (8, None)])
def test_mhmoe_mixed_precision_fails_on_both_ranks(monkeypatch, left, right):
    from vllm_omni.diffusion.models.magi2 import attention_parallel

    for rank, (local, peer) in enumerate(((left, right), (right, left))):
        config = model.Magi2Config(moe=Magi2MoEConfig(offline_mx_bits=local))
        group = model.Magi2ParallelGroup(None, 2, rank)
        with torch.device("meta"):
            layer = model.Magi2MoELayer(config, attention_parallel.BaseParallel(group, group))
        transformer = SimpleNamespace(layers=[SimpleNamespace(mlp=layer)])
        monkeypatch.setattr(attention_parallel, "agree_enabled", _peer_vote(peer, True))
        with pytest.raises(ValueError, match="HP ranks disagree"):
            mh_moe.enable_mhmoe_if_available(transformer)
        assert not layer.use_mhmoe


@pytest.mark.parametrize("bits", [4, 8])
def test_mhmoe_offline_preserves_gate_up_bytes_and_scales(bits):
    dtype = torch.uint8 if bits == 4 else torch.float8_e4m3fn
    gate_up = torch.randint(256, (2, 3, 64, 64 * bits // 8), dtype=torch.uint8)
    scales = torch.randint(256, (2, 3, 64, 2), dtype=torch.uint8)
    moe = SimpleNamespace(
        offline_mx_bits=bits,
        W_gate_up=gate_up.view(dtype),
        W_gate_up_scale=scales,
        W_down=torch.empty_like(gate_up[0], dtype=dtype),
        W_down_scale=torch.empty_like(scales[0]),
    )
    gate, up, down = mh_moe._routed_weights(moe)
    for i, (weight, scale) in enumerate((gate, up)):
        assert weight.is_contiguous() and weight.data_ptr() == gate_up[i].data_ptr()
        assert scale.is_contiguous() and scale.data_ptr() == scales[i].data_ptr()
        torch.testing.assert_close(weight, gate_up[i])
        torch.testing.assert_close(scale, scales[i])
    assert down[0].data_ptr() == moe.W_down.data_ptr()
    assert down[1].data_ptr() == moe.W_down_scale.data_ptr()


@pytest.mark.parametrize("bits", [4, 8])
def test_mhmoe_offline_sd_weight_layout(monkeypatch, bits):
    from vllm_omni.diffusion.models.magi2 import attention_parallel

    config = model.Magi2Config(moe=Magi2MoEConfig(offline_mx_bits=bits))
    group = model.Magi2ParallelGroup(None, 8, 3)
    with torch.device("meta"):
        layer = model.Magi2MoELayer(config, attention_parallel.BaseParallel(group, group))
        x = torch.empty(3, config.hidden_size, dtype=torch.bfloat16)
    prepared = []

    def prepare(**kwargs):
        prepared.append(kwargs)
        return kwargs

    sd = SimpleNamespace(prepare_mhmoe_weights=prepare, fused_mhmoe=lambda rows, weights, **kwargs: rows)
    monkeypatch.setitem(sys.modules, "mindiesd", sd)
    mh_moe.fused_mhmoe(layer, x, SimpleNamespace(sizes=[1, 1, 1], split_sizes=[3] * 8))
    (args,) = prepared
    assert args["split_weight"].dtype == args["merge_weight"].dtype == torch.bfloat16
    assert args["router_weight"].dtype == args["expert_bias"].dtype == torch.float32
    assert args["router_weight"].shape == (512, 512)
    assert args["router_weight"].storage_offset() == 3 * 512 * 512
    for name, n, k in [("gate_weight", 2048, 512), ("up_weight", 2048, 512), ("down_weight", 512, 2048)]:
        weight, scale = args[name]
        assert weight.shape == (512, n, k * bits // 8)
        assert scale.shape == (512, n, k // 32)
        assert all(t.dtype == torch.uint8 and t.is_contiguous() for t in (weight, scale))
    for name, prefix in [("shared_expert", ()), ("modality_expert", (3,))]:
        fc1, fc2, scale1, scale2 = args[name]
        assert fc1.shape == (*prefix, 4096, 6144)
        assert fc2.shape == (*prefix, 6144, 2048)
        assert scale1.shape == (*prefix, 4096, 192)
        assert scale2.shape == (*prefix, 6144, 64)
        assert all(t.dtype == torch.uint8 and t.is_contiguous() for t in args[name])
    for shared, modality in zip(args["shared_expert"], args["modality_expert"], strict=True):
        assert shared.untyped_storage() is modality.untyped_storage()
        assert shared.storage_offset() + shared.numel() == modality.storage_offset()
