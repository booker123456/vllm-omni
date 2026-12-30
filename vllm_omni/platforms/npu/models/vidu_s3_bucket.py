# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact-length NPUGraph buckets for serialized Vidu S3 Pro Avatar on Ascend 950DT."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner


def _pack_caption(caption, capacity):
    # Pack once per window, rather than issuing a separate pad and replay copy
    # for both K and V at every layer. Original request caches stay unmodified.
    packed = torch.stack([t for pair in caption for t in pair])
    length = packed.size(1)
    if length < capacity:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, 0, 0, capacity - length))
    keep = torch.arange(capacity, device=packed.device) < length
    return packed, keep


def _caption_masks(keep, lengths, video_tokens, audio_tokens, reference_tokens):
    # Caption is the suffix in both branches. The video branch also sees
    # reference images and video history. Build only two masks per replay.
    audio_prefix = audio_tokens + sum(a for _, a in lengths)
    video_prefix = audio_prefix + video_tokens + sum(v for v, _ in lengths) + reference_tokens

    def mask(prefix, queries):
        # The native attention kernel expects True for blocked positions.
        row = torch.cat((keep.new_zeros(prefix), ~keep))
        return row.expand(1, 1, queries, -1).contiguous()

    return mask(video_prefix, video_tokens), mask(audio_prefix, audio_tokens)


def masked_graph_attention(q, k, v, mask):
    """Join the FA mask stream before ending capture (Ascend error 107025)."""
    import torch_npu

    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        head_num=q.size(2),
        input_layout="BSND",
        atten_mask=mask,
        scale=q.size(-1) ** -0.5,
        gen_mask_parallel=False,
        sync=True,
    )[0]


class AvatarWindowBuckets:
    """Capture all Euler evaluations of a body window together.

    The caller owns noise generation and exactly one commit, including on a
    capture miss. Each rank must see the same signature sequence.
    """

    def __init__(self, forward_step, timesteps, *, minimum_chunks=7, max_graphs=1, caption_capacity=128):
        self.caption_capacity = caption_capacity
        self.forward_step = forward_step
        self.minimum_chunks = minimum_chunks
        self.schedule = tuple((i, timesteps[i - 1] - timesteps[i]) for i in range(len(timesteps) - 1, 0, -1))
        self.runner = NPUExactGraphRunner(
            max_graphs=max_graphs,
            use_shared_pool=False,
            component_name="Vidu S3 Avatar denoising window",
            disable_config_hint="set avatar_npu_graph to off",
        )

    def __call__(self, video, prompt, *, audio, paged, caption, references, reference_cache):
        # None signals that the caller must use its original loop, including
        # special sink steps and any updates to prompt/reference caches.
        if (
            video.device.type != "npu"
            or video.size(2) != 3
            or paged is None
            or not paged.layers
            or len(paged.layers[0]) < self.minimum_chunks
            or not caption
            or prompt is None
            or not 0 < len(prompt) <= self.caption_capacity
            or audio is None
            or (references and not reference_cache)
            or (reference_cache is not None and not reference_cache)
        ):
            return None
        lengths = tuple((len(k), len(a)) for k, _, a, _ in paged.layers[0])
        views = paged.cache.retained_layer_views()
        depth = len(views)
        if len(caption) != depth or (reference_cache and len(reference_cache) != depth):
            return None

        # Only one copy of the dynamic inputs per window, including the
        # two prepared history slabs per layer. No session pointers in the graph.
        if any(len(t) != len(prompt) for pair in caption for t in pair):
            return None
        packed, keep = _pack_caption(caption, self.caption_capacity)
        pairs = (*(reference_cache or ()), *views)
        inputs = (video, audio.to(video.device), packed, keep, *(tensor for pair in pairs for tensor in pair))
        has_reference = bool(reference_cache)
        constants = (self.schedule, lengths, depth, has_reference)

        def compute(x, a, caption_data, padding, *flat):
            kv_rows = iter(caption_data.unbind(0))
            caption_kv = tuple(zip(kv_rows, kv_rows, strict=True))
            chunks = iter(flat)
            kv = tuple(zip(chunks, chunks, strict=True))
            counts = [v + u for v, u in lengths]
            layers = []
            for keys, values in kv[-depth:]:
                layers.append(
                    tuple(
                        (k[:-u], v[:-u], k[-u:], v[-u:])
                        for k, v, (_, u) in zip(keys.split(counts), values.split(counts), lengths, strict=True)
                    )
                )
            history = SimpleNamespace(layers=layers)
            masks = _caption_masks(
                padding, lengths, x.size(2) * x.size(3) * x.size(4), a.size(-1), len(kv[0][0]) if has_reference else 0
            )
            for step, dt in self.schedule:
                velocity, pending = self.forward_step(
                    x,
                    None,
                    step,
                    audio=a,
                    source=None,
                    references=(),
                    save_kv=step == 1,
                    paged=history,
                    caption_kv=caption_kv,
                    caption_masks=masks,
                    reference_kv=kv[:depth] if has_reference else None,
                )
                x = x + dt * velocity
            return (x, *(tensor for layer in pending for tensor in layer))

        result = self.runner.run("avatar_window", inputs, constants, compute)
        outputs = iter(result[1:])
        return result[0], tuple(zip(outputs, outputs, outputs, outputs, strict=True))
