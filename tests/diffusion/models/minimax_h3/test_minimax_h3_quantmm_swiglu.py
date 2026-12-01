# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest
import torch

from vllm_omni.quantization import npu_quantmm_swiglu as fusion

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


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
    "failure",
    [
        RuntimeError("activationType swiglu is not supported"),
        TypeError("got an unexpected keyword argument 'activation_type'"),
        TypeError("got an unexpected keyword argument 'x2scale_dtype'"),
        RuntimeError("undefined symbol: aclnnQuantMatmulActivationQuant"),
        RuntimeError("out of memory"),
        None,
    ],
    ids=["unsupported-activation", "old-activation-keyword", "old-scale-keyword", "missing-symbol", "oom", "available"],
)
def test_fused_dispatch_only_recovers_unavailable_runtime(monkeypatch, mocker, failure):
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
    elif str(failure) == "out of memory":
        with pytest.raises(RuntimeError, match="out of memory"):
            fusion.try_quantmm_swiglu(x, weight, scales, quantize)
        assert not fusion._runtime_unavailable
    else:
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) is None
        assert fusion.try_quantmm_swiglu(x, weight, scales, quantize) is None
        assert op.call_count == 1
        assert quantize.call_count == 1
