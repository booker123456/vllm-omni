# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact-length NPUGraph buckets for serialized Vidu S3 Avatar on Ascend 950DT."""

from __future__ import annotations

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


def _caption_mask(keep, prefix, queries):
    # The native attention kernel expects True for blocked positions.
    row = torch.cat((keep.new_zeros(prefix), ~keep))
    return row.expand(1, 1, queries, -1).contiguous()


def _caption_masks(keep, lengths, video_tokens, audio_tokens, reference_tokens):
    # Caption is the suffix in both branches. The video branch also sees
    # reference images and video history. Build only two masks per replay.
    audio_prefix = audio_tokens + sum(a for _, a in lengths)
    video_prefix = audio_prefix + video_tokens + sum(v for v, _ in lengths) + reference_tokens

    return _caption_mask(keep, video_prefix, video_tokens), _caption_mask(keep, audio_prefix, audio_tokens)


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


class _AvatarBuckets:
    """Capture all Euler evaluations of a body window together.

    The caller owns noise generation and exactly one commit, including on a
    capture miss. Each rank must see the same signature sequence.
    """

    def __init__(self, target, timesteps, *, minimum_chunks=7, max_graphs=1, caption_capacity=128):
        self.caption_capacity = caption_capacity
        self.target = target
        self.minimum_chunks = minimum_chunks
        self.schedule = tuple((i, timesteps[i - 1] - timesteps[i]) for i in range(len(timesteps) - 1, 0, -1))
        self.max_graphs = max_graphs
        self.runner = self._new_runner()
        self._storage_key = None
        self._storage = None
        self._pending = None

    def _bind_history(self, bases, current):
        # The sink starts at the base of each contiguous segmented KV slab.
        # Keep those allocations alive and invalidate captured addresses if
        # the framework reallocates its staging area or we change canvas.
        key = (tuple(t.data_ptr() for t in bases), current)
        if self._storage_key != key:
            if self._storage_key is not None:
                self.runner = self._new_runner()
            self._storage = bases
            self._storage_key = key
            self._pending = None

    def _outputs(self, x, pending):
        # The runner always primes eagerly before capture. Reuse this single
        # allocation across all buckets, then publish before the next window.
        tensors = tuple(t for pair in pending for t in pair)
        if self._pending is None:
            self._pending = tuple(torch.empty_like(t) for t in tensors)
        for dest, src in zip(self._pending, tensors, strict=True):
            dest.copy_(src)
        return (x, *self._pending)

    def _new_runner(self):
        return NPUExactGraphRunner(
            max_graphs=self.max_graphs,
            use_shared_pool=False,
            component_name="Vidu S3 Avatar denoising window",
            disable_config_hint="set avatar_npu_graph to off",
        )


class AvatarWindowBuckets(_AvatarBuckets):
    """Pro captures video and audio together, including history preparation."""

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
        depth = len(paged.layers)
        if len(caption) != depth or (reference_cache and len(reference_cache) != depth):
            return None

        if any(len(t) != len(prompt) for pair in caption for t in pair):
            return None
        packed, keep = _pack_caption(caption, self.caption_capacity)
        pairs = reference_cache or ()
        inputs = (video, audio.to(video.device), packed, keep, *(tensor for pair in pairs for tensor in pair))
        bases = tuple(t for layer in paged.layers for t in layer[0][:2])
        self._bind_history(bases, (video.size(2), video.size(3), video.size(4), inputs[1].size(-1)))
        has_reference = bool(reference_cache)
        constants = (self.schedule, lengths, depth, has_reference)

        def compute(x, a, caption_data, padding, *flat):
            kv_rows = iter(caption_data.unbind(0))
            caption_kv = tuple(zip(kv_rows, kv_rows, strict=True))
            chunks = iter(flat)
            kv = tuple(zip(chunks, chunks, strict=True))
            masks = _caption_masks(
                padding, lengths, x.size(2) * x.size(3) * x.size(4), a.size(-1), len(kv[0][0]) if has_reference else 0
            )
            for step, dt in self.schedule:
                velocity, pending = self.target(
                    x,
                    None,
                    step,
                    audio=a,
                    source=None,
                    references=(),
                    save_kv=step == 1,
                    paged=paged,
                    caption_kv=caption_kv,
                    caption_masks=masks,
                    reference_kv=kv if has_reference else None,
                )
                x = x + dt * velocity
            return self._outputs(x, pending)

        result = self.runner.run("avatar_window", inputs, constants, compute)
        outputs = iter(result[1:])
        return result[0], tuple(zip(outputs, outputs, outputs, outputs, strict=True))


class AvatarMiniWindowBuckets(_AvatarBuckets):
    """Borrow segmented history and share one pending video KV across Mini graphs.

    Mini computes audio and references once outside the graph at their actual
    lengths. Only video attention needs a caption mask. The caller serializes
    windows and publishes the pending video KV before the next invocation.
    """

    def __call__(self, video, *, conditions, cache, video_rope, history_rope):
        if len(cache) < self.minimum_chunks or not conditions:
            return None
        caption = [condition.caption for condition in conditions]
        length = len(caption[0].key)
        if not 0 < length <= self.caption_capacity or any(len(t) != length for pair in caption for t in pair):
            return None

        current = len(video_rope.cos)
        self._bind_history(tuple(t for pair in cache[0].video for t in pair), current)
        lengths = tuple((len(part.video[0].key), len(part.audio[0].key)) for part in cache)
        ref = conditions[0].reference
        ref_len = 0 if ref is None else len(ref.key)
        prefix = ref_len + sum(v for v, _ in lengths) + current + len(conditions[0].audio.key)
        packed, keep = _pack_caption(caption, self.caption_capacity)
        audio = torch.stack([t for condition in conditions for t in condition.audio])
        refs = tuple(t for condition in conditions for t in (condition.reference or ()))
        inputs = (video, video_rope.cos, video_rope.sin, history_rope.cos, history_rope.sin, packed, keep, audio, *refs)
        constants = (self.schedule, lengths, ref_len, video_rope.widths, history_rope.widths)

        def compute(x, cos, sin, hcos, hsin, captions, valid, sounds, *images):
            rope = video_rope._replace(cos=cos, sin=sin)
            history = history_rope._replace(cos=hcos, sin=hsin)
            mask = _caption_mask(valid, prefix, current)
            layers = []
            for i, condition in enumerate(conditions):
                j = 2 * i
                layers.append(
                    condition._replace(
                        caption=condition.caption._replace(key=captions[j], value=captions[j + 1]),
                        audio=condition.audio._replace(key=sounds[j], value=sounds[j + 1]),
                        reference=condition.reference._replace(key=images[j], value=images[j + 1]) if images else None,
                        caption_mask=mask,
                    )
                )
            for step, dt in self.schedule:
                velocity, pending = self.target(
                    x.to(self.target.dtype), step, layers, cache, rope, history, write=step == 1
                )
                x = x + velocity * dt
            return self._outputs(x, pending)

        result = self.runner.run("avatar_mini_window", inputs, constants, compute)
        outputs = iter(result[1:])
        return result[0], [kv._replace(key=k, value=v) for kv, k, v in zip(caption, outputs, outputs, strict=True)]
