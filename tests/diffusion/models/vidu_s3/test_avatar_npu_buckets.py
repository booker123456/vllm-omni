# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shape, fallback and attention contracts for the Avatar Pro NPU graph."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.platforms.npu.models.vidu_s3_bucket import AvatarWindowBuckets, _caption_masks, _pack_caption

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("history", range(2, 8))
@pytest.mark.parametrize("reference_tokens", [0, 5])
def test_caption_padding(history, reference_tokens):
    gen = torch.Generator().manual_seed(1234)
    lengths = [(2, 1)] + [(6, 3)] * (history - 1)
    for length in (14, 128, 1):
        caption = [(torch.randn(length, 2, 8, generator=gen), torch.randn(length, 2, 8, generator=gen))]
        packed, keep = _pack_caption(caption, 128)
        assert packed.shape == (2, 128, 2, 8)
        assert not packed[:, length:].count_nonzero()
        torch.testing.assert_close(packed[:, :length], torch.stack(caption[0]))
        masks = _caption_masks(keep, lengths, 6, 3, reference_tokens)
        video_prefix = sum(v + a for v, a in lengths) + reference_tokens + 6 + 3
        audio_prefix = sum(a for _, a in lengths) + 3
        for rows, prefix, mask in zip((6, 3), (video_prefix, audio_prefix), masks, strict=True):
            assert mask.shape == (1, 1, rows, prefix + 128)
            assert mask.is_contiguous()
            assert not mask[..., : prefix + length].any()
            assert mask[..., prefix + length :].all()
            q = torch.randn(1, 2, rows, 8, generator=gen)
            # Poison the padding to ensure zeros alone cannot make this pass.
            k, v = torch.randn(2, 1, 2, prefix + 128, 8, generator=gen).unbind(0)
            end = prefix + length
            expected = F.scaled_dot_product_attention(q, k[:, :, :end], v[:, :, :end])
            actual = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
            torch.testing.assert_close(actual, expected)


def test_overflow_falls_back_without_consuming_bucket():
    runner = AvatarWindowBuckets(None, (0, 0.75, 0.953125, 1), minimum_chunks=2, max_graphs=6)
    video = SimpleNamespace(device=SimpleNamespace(type="npu"), size=lambda _: 3)
    result = runner(
        video,
        torch.empty(129, 1),
        audio=torch.empty(1),
        paged=SimpleNamespace(layers=[[None, None]]),
        caption=[(torch.empty(129, 2, 8), torch.empty(129, 2, 8))],
        references=(),
        reference_cache=None,
    )
    assert result is None
    assert runner.runner.stats["captures"] == 0


def test_reuse_window_with_new_caption(monkeypatch):
    # Exercise the same closure with fresh tensors, as on a signature hit.
    calls = []
    signatures: dict[tuple, Callable] = {}

    def step(x, prompt, index, *, caption_kv, caption_masks, paged, save_kv, **kwargs):
        calls.append((index, save_kv))
        assert len(paged.layers[0]) == 2
        assert [len(t) for t in paged.layers[0][1]] == [6, 6, 3, 3]
        k, v = caption_kv[0]
        video_mask, audio_mask = caption_masks
        torch.testing.assert_close(video_mask[0, 0, 0, -128:], audio_mask[0, 0, 0, -128:])
        velocity = (v[:, 0, 0] * ~video_mask[0, 0, 0, -128:]).sum()
        return velocity, [(k, v, k, v)] if save_kv else []

    def run(name, inputs, constants, compute):
        signature = (name, constants, tuple(t.shape for t in inputs[1:]))
        return signatures.setdefault(signature, compute)(inputs[0].value, *inputs[1:])

    buckets = AvatarWindowBuckets(step, (0, 0.75, 0.953125, 1), minimum_chunks=2, max_graphs=6)
    monkeypatch.setattr(buckets.runner, "run", run)
    x = torch.zeros(1, 8, 3, 1, 2)
    video = SimpleNamespace(device=SimpleNamespace(type="npu"), size=x.size, value=x)
    audio = SimpleNamespace(to=lambda _: torch.zeros(1, 5, 3))
    history = [tuple(torch.zeros(r, 1, 8) for r in rows) for rows in ((2, 2, 1, 1), (6, 6, 3, 3))]
    slab = (torch.zeros(12, 1, 8), torch.zeros(12, 1, 8))
    paged = SimpleNamespace(layers=[history], cache=SimpleNamespace(retained_layer_views=lambda: [slab]))
    for length in (14, 128, 1):
        caption = [(torch.zeros(length, 1, 8), torch.ones(length, 1, 8))]
        out, pending = buckets(
            video,
            torch.empty(length, 8),
            audio=audio,
            paged=paged,
            caption=caption,
            references=(),
            reference_cache=None,
        )
        torch.testing.assert_close(out, x - length)
        assert len(pending) == 1 and len(pending[0]) == 4
        assert calls == [(3, False), (2, False), (1, True)]
        calls.clear()
    assert len(signatures) == 1
