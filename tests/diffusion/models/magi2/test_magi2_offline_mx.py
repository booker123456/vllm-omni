# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.magi2.weight_loading import load_mxfp_weights

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_ATTN = "block.layers.0.attention"
_MOE = "block.layers.2.mlp.moe_mlp"


def _model(bits):
    model = nn.Module()
    model.block = nn.Module()
    model.block.layers = nn.ModuleList(nn.Module() for _ in range(3))
    qkv = nn.Module()
    model.block.layers[0].attention = nn.ModuleDict({"linear_qkv": qkv})
    qkv.qkv_splits, qkv.num_modality = (4, 2, 2), 3
    qkv.weight = nn.Parameter(torch.empty(24, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
    qkv.weight_scale = nn.Parameter(torch.empty(24, 2, dtype=torch.uint8), requires_grad=False)

    moe = nn.Module()
    dense, down = nn.Module(), nn.Module()
    model.block.layers[2].mlp = nn.ModuleDict({"moe_mlp": moe, "shared_gate_up_proj": dense, "shared_down_proj": down})
    for proj, rows in ((dense, 8), (down, 4)):
        proj.num_modality = 4
        proj.weight = nn.Parameter(torch.empty(4 * rows, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
        proj.weight_scale = nn.Parameter(torch.empty(4 * rows, 2, dtype=torch.uint8), requires_grad=False)
    moe.checkpoint_rows = lambda key: (2, 4)
    dtype = torch.uint8 if bits == 4 else torch.float8_e4m3fn
    for key, shape, cols in (("W_gate_up", (2, 2, 128), 64), ("W_down", (2, 64), 128)):
        data = torch.empty(*shape, cols * bits // 8, dtype=dtype)
        moe.register_parameter(key, nn.Parameter(data, requires_grad=False))
        scale = torch.empty(*shape, cols // 32, dtype=torch.uint8)
        moe.register_parameter(key + "_scale", nn.Parameter(scale, requires_grad=False))
    return model


def _export(state):
    tensors = {}
    for suffix in ("", "_scale"):
        qkv = state[f"{_ATTN}.linear_qkv.weight{suffix}"].reshape(3, 8, -1)
        for part, rows in zip("qkv", qkv.split((4, 2, 2), dim=1)):
            tensors[f"{_ATTN}.{part}_proj.weight{suffix}"] = rows.flatten(0, 1)
        dense = state[f"block.layers.2.mlp.shared_gate_up_proj.weight{suffix}"].reshape(4, 8, -1)
        fc2 = state[f"block.layers.2.mlp.shared_down_proj.weight{suffix}"].reshape(4, 4, -1)
        for kind, span in (("shared", slice(1)), ("modality", slice(1, 4))):
            for part, rows in zip(("gate", "up"), dense[span].chunk(2, dim=1)):
                tensors[f"block.layers.2.mlp.{kind}_{part}_proj.weight{suffix}"] = rows.flatten(0, 1).clone()
            tensors[f"block.layers.2.mlp.{kind}_down_proj.weight{suffix}"] = fc2[span].flatten(0, 1).clone()
        for i, expert in enumerate((2, 3)):
            gate, up = state[f"{_MOE}.W_gate_up{suffix}"][:, i]
            down = state[f"{_MOE}.W_down{suffix}"][i]
            for part, data in (("gate", gate), ("up", up), ("down", down)):
                tensors[f"{_MOE}.{expert}.{part}_proj.weight{suffix}"] = data.clone()
    return tensors


def _write_checkpoint(root, bits, tensors):
    # Split gate and up as well as each weight and its scale across files.
    shards = {"a.safetensors": {}, "b.safetensors": {}}
    for name, data in tensors.items():
        first = name.endswith("_scale") != ("gate_proj." in name or ".k_proj." in name)
        shards["a.safetensors" if first else "b.safetensors"][name] = data
    index = {}
    for filename, shard in shards.items():
        save_file(shard, root / filename)
        index.update(dict.fromkeys(shard, filename))
    # Other ranks' files are deliberately absent. Opening them would fail.
    for name in tensors:
        if name.startswith(f"{_MOE}.2."):
            for i in range(2):
                index[name.replace(f"{_MOE}.2.", f"{_MOE}.{i}.")] = "other.safetensors"
    quant_type = f"W{bits}A{bits}_MXFP{bits}"
    desc = {name: quant_type if name.startswith(_MOE) else "W8A8_MXFP8" for name in index}
    desc.update(group_size=32, model_quant_type=quant_type)
    (root / "quant_model_description.json").write_text(json.dumps(desc))
    (root / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


@pytest.mark.parametrize("bits", [4, 8])
def test_mxfp_rank_local_experts_and_modality_qkv(tmp_path, bits):
    model = _model(bits)
    generator = torch.Generator().manual_seed(123)
    expected = {
        name: torch.randint(256, tensor.shape, dtype=torch.uint8, generator=generator).view(tensor.dtype)
        for name, tensor in model.state_dict().items()
    }
    from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline

    base = tmp_path / "base"
    base.mkdir()
    _write_checkpoint(base, bits, _export(expected))
    pipeline = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline.checkpoint_root = str(tmp_path)
    pipeline._offline_mx_bits = bits
    pipeline._parallel_group = SimpleNamespace(rank=1)
    pipeline._moe_precision = None

    # The first item would raise if the pipeline consumed the BF16 reader.
    reader = iter([("unexpected", torch.empty(0))])
    assert pipeline.load_weights(reader) == {f"transformer.{key}" for key in expected}
    assert next(reader)[0] == "unexpected"
    for name, tensor in model.state_dict().items():
        assert tensor.dtype == expected[name].dtype
        torch.testing.assert_close(tensor.view(torch.uint8), expected[name].view(torch.uint8), msg=name)


@pytest.mark.parametrize("key", [f"{_ATTN}.k_proj.weight", f"{_MOE}.2.up_proj.weight_scale"])
@pytest.mark.parametrize("bad_dtype", [True, False])
def test_mxfp_rejects_invalid_storage(tmp_path, key, bad_dtype):
    model = _model(4)
    tensors = _export(model.state_dict())
    value = tensors[key]
    tensors[key] = value.view(torch.int8) if bad_dtype else value.t().contiguous()
    _write_checkpoint(tmp_path, 4, tensors)
    with pytest.raises(ValueError, match="expected") as exc:
        load_mxfp_weights(model, tmp_path, 4)
    assert key in str(exc.value)


def test_mxfp8_projection_uses_shared_layout_and_skips_empty_rows(monkeypatch):
    from vllm_omni.diffusion.models.magi2.weight_loading import mxfp8_linear
    from vllm_omni.quantization import npu_mx

    x = torch.ones(2, 96, dtype=torch.bfloat16)
    weight = torch.arange(96).repeat(16, 1).to(torch.float8_e4m3fn)
    scale = torch.arange(48, dtype=torch.uint8).reshape(16, 3)

    def apply(inputs, packed, scales, bits, bias):
        assert inputs is x and bias is None and bits == 8
        assert packed.shape == (16, 128) and scales.shape == (16, 2, 2)
        torch.testing.assert_close(packed[:, :96], weight.view(torch.uint8))
        assert not packed[:, 96:].count_nonzero()
        unpacked = scales.flatten(1)
        torch.testing.assert_close(unpacked[:, :3], scale)
        assert not unpacked[:, 3].count_nonzero()
        return inputs[:, :16]

    monkeypatch.setattr(npu_mx, "native_mx_linear", apply)
    assert mxfp8_linear(x, weight, scale).shape == (2, 16)
    assert mxfp8_linear(x[:0], weight, scale).shape == (0, 16)


@pytest.mark.parametrize("bits", [4, 8])
def test_offline_mx_selects_export_and_validates_component_overrides(tmp_path, bits):
    from vllm_omni.diffusion.models.magi2.weight_loading import resolve_mxfp_bits
    from vllm_omni.quantization.factory import build_quant_config

    base = tmp_path / "base"
    base.mkdir()
    _write_checkpoint(base, bits, _export(_model(bits).state_dict()))
    components = {"transformer": {"method": f"mxfp{bits}"}, "transformer.shared_experts": {"method": "mxfp8"}}
    assert resolve_mxfp_bits(base, build_quant_config(components)) == bits
    components["transformer.shared_experts"] = {"method": "mxfp4"}
    with pytest.raises(ValueError, match="quant_method"):
        resolve_mxfp_bits(base, build_quant_config(components))


@pytest.mark.parametrize("bad", ["scale", "shard", "scheme"])
def test_offline_mx_rejects_invalid_index_and_scales(tmp_path, bad):
    model = _model(4)
    _write_checkpoint(tmp_path, 4, _export(model.state_dict()))
    key = f"{_MOE}.3.gate_proj.weight_scale"
    index = tmp_path / "quant_model_weights.safetensors.index.json"
    description = tmp_path / "quant_model_description.json"
    if bad == "scheme":
        metadata = json.loads(description.read_text())
        metadata[key] = "W8A8_MXFP8"
        description.write_text(json.dumps(metadata))
    else:
        mapping = json.loads(index.read_text())["weight_map"]
        if bad == "scale":
            del mapping[key]
        else:
            mapping[key] = "../unexpected.safetensors"
        index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError) as exc:
        load_mxfp_weights(model, tmp_path, 4)
    assert key in str(exc.value)


def test_mxfp8_loaded_projection_matches_independent_modalities(monkeypatch, tmp_path):
    from vllm_omni.diffusion.models.magi2.modeling import Magi2GroupedLinear
    from vllm_omni.quantization import npu_mx

    model = _model(8)
    qkv = Magi2GroupedLinear(64, 8, 3, parallel_mode="column", splits=(4, 2, 2), mxfp8=True)
    model.block.layers[0].attention.linear_qkv = qkv
    # Different weights and scales on both sides of each Q/K/V and modality boundary.
    rows = torch.arange(24).reshape(-1, 1)
    weight = ((rows + torch.arange(64)) % 7 - 3).to(torch.float8_e4m3fn)
    scale = torch.cat((126 + rows % 3, 128 - rows % 3), dim=1).to(torch.uint8)
    state = model.state_dict()
    state[f"{_ATTN}.linear_qkv.weight"] = weight
    state[f"{_ATTN}.linear_qkv.weight_scale"] = scale
    _write_checkpoint(tmp_path, 8, _export(state))
    load_mxfp_weights(model, tmp_path, 8)

    def reference_gemm(x, packed, scales, bits, bias):
        assert bits == 8 and bias is None
        coeff = torch.exp2(scales.flatten(1).float() - 127).repeat_interleave(32, dim=1)
        return x @ (packed.view(torch.float8_e4m3fn).float() * coeff).T

    monkeypatch.setattr(npu_mx, "native_mx_linear", reference_gemm)
    x = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64) % 5
    w = torch.ldexp(weight.float().reshape(24, 2, 32), scale.int().unsqueeze(-1) - 127).reshape(3, 8, 64)
    expected = torch.cat((x[:1] @ w[0].T, x[1:] @ w[2].T))
    torch.testing.assert_close(qkv(x, [1, 0, 2]), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("npu", "tp", "text_tp", "broadcast", "hsdp", "error"),
    [
        (False, 1, 1, False, False, "NPU"),
        (True, 2, 1, False, False, "TP1"),
        (True, 1, 8, False, False, "text encoder TP1"),
        (True, 1, 1, True, False, "broadcast"),
        (True, 1, 1, False, True, "HSDP"),
        (True, 1, 1, False, False, None),
    ],
)
def test_offline_mx_placement(tmp_path, monkeypatch, npu, tp, text_tp, broadcast, hsdp, error):
    from vllm_omni.diffusion.models.magi2 import weight_loading

    for component in ("base", "text_encoder"):
        (tmp_path / component).mkdir()
        (tmp_path / component / weight_loading.MX_DESCRIPTION).touch()
    monkeypatch.setattr(weight_loading.current_omni_platform, "is_npu", lambda: npu)
    monkeypatch.setattr(weight_loading, "execution_offload_facts", lambda _: SimpleNamespace(enabled=False))
    config = SimpleNamespace(
        model=str(tmp_path),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, text_encoder_tp_size=text_tp, use_hsdp=hsdp),
        enable_broadcast_weight_load=broadcast,
        quantization_config=None,
    )
    if error:
        with pytest.raises(ValueError, match=error):
            weight_loading.validate_base_weights(config)
    else:
        weight_loading.validate_base_weights(config)
