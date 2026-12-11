# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE
from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_merge_attention_projection_and_slice_expert_owners(tmp_path):
    model = nn.Module()
    model.qkv = nn.Linear(2, 12, bias=False)
    model.qkv.tp_partition = "column"
    model.qkv.checkpoint_merge_tp = True
    model.experts = nn.ModuleList(nn.Module() for _ in range(2))
    model.experts.checkpoint_expert_slice = (2, 4)
    for shard in model.experts:
        shard.linear_fc1 = nn.Module()
        shard.linear_fc1.register_buffer("weight", torch.empty(2, 3, 2, dtype=torch.int8))
        shard.linear_fc1.register_buffer("inv_smooth", torch.empty(2, 2))
        shard.linear_fc2 = nn.Module()
        shard.linear_fc2.register_buffer("weight", torch.empty(2, 2, 3, dtype=torch.int8))

    qkv = torch.arange(24, dtype=torch.float32).view(2, 6, 2)
    fc1 = torch.arange(48, dtype=torch.int8).view(2, 4, 3, 2)
    fc2 = torch.arange(48, 96, dtype=torch.int8).view(2, 4, 2, 3)
    smooth = torch.arange(8, dtype=torch.float32).view(4, 2)
    checkpoint = tmp_path / "weights.safetensors"
    save_file(
        {
            "qkv.weight": qkv,
            "experts.linear_fc1.weight": fc1,
            "experts.linear_fc1.inv_smooth": smooth,
            "experts.linear_fc2.weight": fc2,
        },
        checkpoint,
    )
    load_weights(model, checkpoint, tp_rank=1, tp_size=2)
    torch.testing.assert_close(model.qkv.weight, qkv.flatten(0, 1))
    for rank, shard in enumerate(model.experts):
        torch.testing.assert_close(shard.linear_fc1.weight, fc1[rank, 2:])
        torch.testing.assert_close(shard.linear_fc1.inv_smooth, smooth[2:])
        torch.testing.assert_close(shard.linear_fc2.weight, fc2[rank, 2:])


def test_merge_bf16_experts_along_ffn_dimension(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 1)
    model = nn.Module()
    model.experts = MoE(4, 8, 8, 2, object(), quantized=False, parallel_mode="ep").experts
    fc1 = torch.arange(256).reshape(4, 8, 4, 2).bfloat16()
    fc2 = -torch.arange(256).reshape(4, 8, 2, 4).bfloat16()
    checkpoint = tmp_path / "weights.safetensors"
    save_file({"experts.linear_fc1.weight": fc1, "experts.linear_fc2.weight": fc2}, checkpoint)
    load_weights(model, checkpoint, tp_rank=1, tp_size=4)
    for owner_index, expert in enumerate((2, 3)):
        expected_fc1 = fc1[:, expert].transpose(0, 1).reshape(4, 8)
        torch.testing.assert_close(model.experts.linear_fc1.weight[owner_index], expected_fc1)
        torch.testing.assert_close(model.experts.linear_fc2.weight[owner_index], fc2[:, expert].reshape(8, 4))
