# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Execute the local expert bank through MindIE-SD static EP."""

import torch


def run_ep_moe(layer, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    import mindiesd

    up, down = layer.experts.linear_fc1, layer.experts.linear_fc2
    w1, w2 = up.weight, down.weight
    if w1.dtype != w2.dtype or w1.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"Unsupported expert precision pair: {w1.dtype}, {w2.dtype}")
    kwargs = {}
    if w1.dtype == torch.float8_e4m3fn:
        from mindiesd.quantization.config import QuantConfig
        from mindiesd.quantization.mode import QuantAlgorithm

        kwargs.update(
            quant_config=QuantConfig(quant_algo=QuantAlgorithm.W8A8_MXFP8),
            w13_weight_scale=up.scale,
            w2_weight_scale=down.scale,
        )
    nz = getattr(up, "gelu_nz", False)
    n = layer.router.gate.out_features
    return mindiesd.fused_moe(
        hidden_states=x,
        router_logits=weights[:, :1].expand(-1, n),
        num_experts=n,
        top_k=indices.shape[1],
        w13_weight=w1,
        w2_weight=w2,
        activation="gelu_tanh" if nz else "gelu",
        use_fused_op=nz,
        custom_routing_function=lambda **_: (weights, indices),
        ep_group=layer.tp_group,
        inputs_sharded=False,
        dispatcher_type="static",
        reduce_routed_out=False,
        **kwargs,
    )
