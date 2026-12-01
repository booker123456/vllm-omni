# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.quantization import npu_quantmm_swiglu as fusion

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("is_npu", "tp_size", "offload", "nz_ready", "expect_prepare"),
    [
        pytest.param(True, 1, False, True, True, id="nz-ready"),
        pytest.param(True, 1, False, False, True, id="nz-unavailable"),
        pytest.param(True, 2, False, False, False, id="tp-sharded"),
        pytest.param(True, 1, True, False, False, id="offloaded"),
        pytest.param(False, 1, False, False, False, id="non-npu"),
    ],
)
def test_dit_quantmm_swiglu_dispatches_when_ready(mocker, is_npu, tp_size, offload, nz_ready, expect_prepare):
    config = SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(use_hsdp=False),
        enable_cpu_offload=offload,
    )
    mocker.patch.object(blocks, "get_current_diffusion_config_or_none", return_value=config)
    mocker.patch.object(blocks, "current_omni_platform", SimpleNamespace(is_npu=lambda: is_npu))
    fc1 = mocker.Mock(spec=["tp_size"], tp_size=tp_size, return_value=(mocker.sentinel.projected, None))
    fc2 = mocker.Mock(tp_size=tp_size, return_value=(mocker.sentinel.original_output, None))
    mocker.patch.object(blocks, "MergedColumnParallelLinear", return_value=fc1)
    mocker.patch.object(blocks, "RowParallelLinear", return_value=fc2)
    mocker.patch.object(blocks, "SiluAndMul", return_value=mocker.Mock(return_value=mocker.sentinel.activated))

    arch = blocks.MiniMaxH3DiTArchConfig(hidden_size=64, ffn_hidden_size=128)
    mlp = blocks.MiniMaxH3MLP(arch, quant_config=None, prefix="mlp")
    assert getattr(fc1, "_prepare_nz_for_quantmm_swiglu", False) is expect_prepare
    if nz_ready:
        fc1._quantmm_swiglu_nz_ready = True

    fused = mocker.patch.object(mlp, "_try_quantmm_swiglu", return_value=mocker.sentinel.fused_output)
    result = mlp(mocker.sentinel.input)
    if nz_ready:
        fused.assert_called_once_with(mocker.sentinel.input)
        fc1.assert_not_called()
        assert result is mocker.sentinel.fused_output
    else:
        fused.assert_not_called()
        fc1.assert_called_once_with(mocker.sentinel.input)
        fc2.assert_called_once_with(mocker.sentinel.activated)
        assert result is mocker.sentinel.original_output


def test_optional_package_missing_keeps_existing_kernel(monkeypatch):
    fusion._runtime.cache_clear()
    monkeypatch.setattr(fusion, "is_a5", lambda: True)
    monkeypatch.setitem(sys.modules, "cann_ops_nn", None)
    try:
        assert fusion._runtime() is None
    finally:
        fusion._runtime.cache_clear()


@pytest.mark.parametrize("format_after_cast", [2, 29])
def test_prepare_dit_weight_checks_the_actual_format(monkeypatch, mocker, format_after_cast):
    device = mocker.Mock(spec=torch.device, type="npu")
    weight = mocker.Mock(spec=torch.Tensor, device=device, dtype=torch.float8_e4m3fn)
    npu = mocker.Mock()
    npu.get_npu_format.side_effect = (2, format_after_cast)
    monkeypatch.setattr(fusion, "_runtime", lambda: (mocker.Mock(), npu))

    result = fusion.prepare_quantmm_swiglu_nz(weight)

    npu.npu_format_cast.assert_called_once_with(weight, 29, customize_dtype=torch.float8_e4m3fn)
    assert result is (npu.npu_format_cast.return_value if format_after_cast == 29 else None)


@pytest.mark.parametrize(
    ("failure", "fallback"),
    [
        pytest.param(RuntimeError("activationType swiglu is not supported"), True, id="unsupported-activation"),
        pytest.param(
            TypeError("got an unexpected keyword argument 'activation_type'"), True, id="old-activation-keyword"
        ),
        pytest.param(TypeError("got an unexpected keyword argument 'x2scale_dtype'"), True, id="old-scale-keyword"),
        pytest.param(RuntimeError("undefined symbol: aclnnQuantMatmulActivationQuant"), True, id="missing-symbol"),
        pytest.param(
            RuntimeError(
                "ninja is required to JIT compile operator 'quant_matmul_activation_quant', please install it"
            ),
            True,
            id="missing-ninja",
        ),
        pytest.param(
            RuntimeError("Failed to JIT compile operator 'quant_matmul_activation_quant': missing compiler header"),
            True,
            id="unavailable-extension",
        ),
        pytest.param(
            RuntimeError("Failed to JIT compile operator 'other_operator': error"), False, id="other-operator"
        ),
        pytest.param(RuntimeError("out of memory"), False, id="oom"),
        pytest.param(None, False, id="available"),
    ],
)
def test_fused_dispatch_only_recovers_unavailable_runtime(monkeypatch, mocker, failure, fallback):
    dev = mocker.Mock(spec=torch.device, type="npu")
    x = mocker.Mock(spec=torch.Tensor, device=dev, dtype=torch.bfloat16, ndim=2, shape=(8, 64))
    x.numel.return_value = 512
    weight = mocker.Mock(spec=torch.Tensor, device=dev, dtype=torch.float8_e4m3fn, ndim=2, shape=(64, 128))
    e8m0_code = 293
    scales = mocker.Mock(spec=torch.Tensor, device=dev, dtype=torch.uint8, shape=(1, 128, 2))
    npu = mocker.Mock(float8_e4m3fn=292, float8_e8m0fnu=e8m0_code)
    op = mocker.Mock(return_value=(object(), object()))
    quantize = mocker.Mock(return_value=(object(), object()))
    monkeypatch.setattr(fusion, "_runtime_unavailable", False)
    monkeypatch.setattr(fusion, "_runtime", lambda: None)
    x.dtype = torch.float32
    assert fusion.try_quantmm_swiglu(x, weight, scales, quantize, activation_dtype=torch.bfloat16) is None
    x.to.assert_not_called()
    x.reshape.assert_not_called()
    quantize.assert_not_called()
    x.dtype = torch.bfloat16
    monkeypatch.setattr(fusion, "_runtime", lambda: (op, npu))

    op.side_effect = failure
    if failure is None:
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) == op.return_value
        assert op.call_args.kwargs["activation_type"] == "swiglu"
        assert op.call_args.kwargs["x2scale_dtype"] == e8m0_code
    elif not fallback:
        with pytest.raises(type(failure)) as exc:
            fusion.try_quantmm_swiglu(x, weight, scales, quantize)
        assert exc.value is failure
        assert not fusion._runtime_unavailable
    else:
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) is None
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) is None
        assert op.call_count == 1
        assert quantize.call_count == 1
