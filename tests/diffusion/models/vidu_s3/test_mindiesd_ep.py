# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.platforms.npu.models.vidu_s3_ep import run_ep_moe

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("nz", [False, True])
def test_ep_uses_existing_routes_and_leaves_reduction_to_caller(monkeypatch, nz):
    fused_moe = Mock()
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_moe=fused_moe))
    if nz:
        monkeypatch.setitem(sys.modules, "mindiesd.quantization.config", SimpleNamespace(QuantConfig=dict))
        monkeypatch.setitem(
            sys.modules, "mindiesd.quantization.mode", SimpleNamespace(QuantAlgorithm=SimpleNamespace(W8A8_MXFP8="mx"))
        )
    dtype = torch.float8_e4m3fn if nz else torch.bfloat16
    up = SimpleNamespace(weight=torch.empty(2, 8, 4, dtype=dtype), scale=object(), gelu_nz=nz)
    down = SimpleNamespace(weight=torch.empty(2, 4, 8, dtype=dtype), scale=object())
    layer = SimpleNamespace(
        experts=SimpleNamespace(linear_fc1=up, linear_fc2=down),
        router=SimpleNamespace(gate=SimpleNamespace(out_features=8)),
        tp_group=object(),
    )
    weights, indices = torch.rand(3, 2), torch.tensor([[0, 4], [7, 1], [3, 5]])
    run_ep_moe(layer, torch.zeros(3, 8, dtype=torch.bfloat16), weights, indices)
    args = fused_moe.call_args.kwargs
    routed_weights, routed_ids = args["custom_routing_function"]()
    assert routed_weights is weights and routed_ids is indices
    assert args["router_logits"].shape == (3, 8)
    assert args["ep_group"] is layer.tp_group
    assert args["reduce_routed_out"] is False
    assert args["activation"] == ("gelu_tanh" if nz else "gelu")
    assert args["use_fused_op"] is nz
    if nz:
        assert args["w13_weight_scale"] is up.scale and args["w2_weight_scale"] is down.scale
    else:
        assert "quant_config" not in args
