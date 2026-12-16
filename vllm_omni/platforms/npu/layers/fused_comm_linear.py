# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional A5 BF16 communication and projection kernels for token-sharded inference.

Return None before dispatch when the caller must use its ordinary collectives.
All ranks must pass the same token counts and matching projection types. Never
retry a failed collective locally: peers may already have advanced.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from vllm_omni.platforms.npu import is_a5


def _comm_mode() -> str:
    return "ccu" if os.environ.get("HCCL_OP_EXPANSION_MODE", "").upper() == "CCU_SCHED" else "ai_cpu"


def _comm_name(x: Tensor, layer: nn.Module, counts: Sequence[int], group: dist.ProcessGroup, op: str) -> str | None:
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or len(counts) != 4
        or min(counts) <= 0
        or type(layer) is not nn.Linear
        or layer.bias is not None
        or layer.weight.dtype != x.dtype
        or layer.weight.device != x.device
        or not layer.weight.is_contiguous()
        or min(layer.in_features, layer.out_features) < 256
        or layer.in_features % 64
        or layer.out_features % 64
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or torch.is_grad_enabled()
        or not is_a5(x.device)
        or os.environ.get("HCCL_DETERMINISTIC", "").lower() == "strict"
        or os.environ.get("HCCL_ALGO")
    ):
        return None
    import torch_npu

    if not callable(getattr(torch_npu, op, None)) or group.size() != len(counts):
        return None
    backend = group._get_backend(x.device)
    return backend.get_hccl_comm_name(group.rank())


def try_all_gather_linear(
    x: Tensor, layer: nn.Module, counts: Sequence[int], group: dist.ProcessGroup
) -> Tensor | None:
    """Gather local token shards and apply a column projection."""
    name = _comm_name(x, layer, counts, group, "npu_all_gather_base_mm")
    if not name:
        return None
    import torch_npu

    width = max(counts)
    if x.size(0) < width:
        x = F.pad(x, (0, 0, 0, width - x.size(0)))
    out, _ = torch_npu.npu_all_gather_base_mm(
        x.contiguous(), layer.weight.t(), name, len(counts), gather_output=False, comm_mode=_comm_mode()
    )
    if min(counts) == width:
        return out
    # Padding occurs at each rank boundary, not only at the end of the sequence.
    return torch.cat([part[:n] for part, n in zip(out.split(width), counts)])


def try_all_to_all_linear(
    x: Tensor, layer: nn.Module, counts: Sequence[int], group: dist.ProcessGroup
) -> Tensor | None:
    """Exchange [all tokens, local channels] for [local tokens, all channels], then project."""
    if len(set(counts)) != 1 or x.size(-1) % 64:
        return None
    name = _comm_name(x, layer, counts, group, "npu_all_to_all_matmul")
    if not name:
        return None
    import torch_npu

    out, _ = torch_npu.npu_all_to_all_matmul(
        x.contiguous(), layer.weight.t(), name, len(counts), all2all_out_flag=False, comm_mode=_comm_mode()
    )
    return out


def try_linear_reduce_scatter(
    x: Tensor, layer: nn.Module, counts: Sequence[int], group: dist.ProcessGroup
) -> Tensor | None:
    """Apply a row projection, sum partial outputs and return the local token shard."""
    name = _comm_name(x, layer, counts, group, "npu_mm_reduce_scatter_base")
    if not name:
        return None
    import torch_npu

    width = max(counts)
    if min(counts) != width:
        x = torch.cat([F.pad(part, (0, 0, 0, width - part.size(0))) for part in x.split(list(counts))])
    out = torch_npu.npu_mm_reduce_scatter_base(
        x.contiguous(), layer.weight.t(), name, len(counts), reduce_op="sum", comm_mode=_comm_mode()
    )
    return out[: counts[group.rank()]]
