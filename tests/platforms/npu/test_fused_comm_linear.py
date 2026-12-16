# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise token layout and fallback without an Ascend device."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.platforms.npu.layers import fused_comm_linear as ops

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def kernels(monkeypatch):
    mock = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", mock)
    monkeypatch.setattr(ops, "_comm_name", lambda *args: "tp")
    return mock


@pytest.mark.parametrize("counts", [(7, 6, 6, 6), (4, 4, 4, 4)])
def test_gather_projection_removes_padding_at_every_rank(kernels, counts):
    layer = nn.Linear(8, 4, bias=False)
    x = torch.randn(sum(counts), 8)
    shards = x.split(counts)
    padded = nn.utils.rnn.pad_sequence(shards, batch_first=True)
    kernels.npu_all_gather_base_mm.return_value = (layer(padded.flatten(0, 1)), None)
    out = ops.try_all_gather_linear(shards[2], layer, counts, Mock())
    torch.testing.assert_close(out, layer(x))
    args = kernels.npu_all_gather_base_mm.call_args
    torch.testing.assert_close(args.args[0], padded[2])
    torch.testing.assert_close(args.args[1], layer.weight.t())
    assert args.args[2:] == ("tp", 4)
    assert not args.kwargs["gather_output"]


@pytest.mark.parametrize("rank", range(4))
def test_reduce_scatter_pads_shards_before_matmul(kernels, rank):
    counts = (7, 6, 6, 6)
    x = torch.randn(25, 8)
    layer = nn.Linear(8, 4, bias=False)
    padded = nn.utils.rnn.pad_sequence(x.split(counts), batch_first=True)
    kernels.npu_mm_reduce_scatter_base.return_value = layer(padded[rank])
    out = ops.try_linear_reduce_scatter(x, layer, counts, SimpleNamespace(rank=lambda: rank))
    torch.testing.assert_close(out, layer(x.split(counts)[rank]))
    args = kernels.npu_mm_reduce_scatter_base.call_args
    torch.testing.assert_close(args.args[0], padded.flatten(0, 1))
    assert args.kwargs["reduce_op"] == "sum"


def test_all_to_all_requires_even_token_split(kernels):
    x = torch.randn(28, 64)
    layer = nn.Linear(256, 16, bias=False)
    group = Mock()
    assert ops.try_all_to_all_linear(x[:25], layer, (7, 6, 6, 6), group) is None
    kernels.npu_all_to_all_matmul.assert_not_called()
    expected = torch.randn(7, 16)
    kernels.npu_all_to_all_matmul.return_value = (expected, None)
    assert ops.try_all_to_all_linear(x, layer, (7,) * 4, group) is expected
    assert kernels.npu_all_to_all_matmul.call_args.kwargs["all2all_out_flag"] is False
    kernels.npu_all_to_all_matmul.side_effect = RuntimeError("HCCL failure")
    with pytest.raises(RuntimeError, match="HCCL failure"):
        ops.try_all_to_all_linear(x, layer, (7,) * 4, group)


def test_cpu_skips_all_collectives():
    x = torch.randn(7, 8, dtype=torch.bfloat16)
    layer = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    group = Mock()
    with torch.inference_mode():
        assert ops.try_all_gather_linear(x, layer, (7,) * 4, group) is None
        assert ops.try_linear_reduce_scatter(x, layer, (2, 2, 2, 1), group) is None
        assert ops.try_all_to_all_linear(x[:4], layer, (1,) * 4, group) is None
    assert not group.mock_calls


@pytest.mark.parametrize(("mode", "expected"), [("CCU_SCHED", "ccu"), ("AI_CPU", "ai_cpu"), ("", "ai_cpu")])
def test_comm_mode(monkeypatch, mode, expected):
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", mode)
    assert ops._comm_mode() == expected
