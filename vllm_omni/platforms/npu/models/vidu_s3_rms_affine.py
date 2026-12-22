# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend 950 vector kernel for Vidu S3 block modulation and gated residuals."""

import ctypes
import logging
from functools import lru_cache

import cannbotdsl as cbd
import torch
from cannbotdsl import Buffer, MemLoc, TensorSpec, dtypes, make_layout, mem_copy, reg, tile_slice
from torch import Tensor


@cbd.kernel
def _vidu_rms_mul_add(
    x,
    scale,
    residual,
    out,
    block,
    grid: cbd.Constexpr[int],
    width: cbd.Constexpr[int],
    add: cbd.Constexpr[int],
    per_row: cbd.Constexpr[int],
):
    layout = make_layout((1, width))
    src = Buffer(MemLoc.UB, x.dtype, layout)
    gain = Buffer(MemLoc.UB, scale.dtype, layout)
    skip = Buffer(MemLoc.UB, x.dtype, layout)
    dst = Buffer(MemLoc.UB, x.dtype, layout)
    if cbd.const_expr(per_row == 0):
        mem_copy(gain, scale)
    if cbd.const_expr(grid == 0):
        first = cbd.get_block_idx()
        step = cbd.get_block_num()
    else:
        first = block
        step = grid
    for row in range(first, x.shape[0], step):
        mem_copy(src, tile_slice(x, (1, width), (row, 0)))
        if cbd.const_expr(add == 1):
            mem_copy(skip, tile_slice(residual, (1, width), (row, 0)))
        if cbd.const_expr(per_row == 1):
            mem_copy(gain, tile_slice(scale, (1, width), (row, 0)))
        with cbd.vf(mode="simd"):
            m = reg.create_mask("all", elem_bits=32)
            acc = reg.vdups(0.0, dtypes.float32, mask=m)
            for j in range(width // 64):
                a = reg.vload_unpack(src, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                v = reg.vcast(a, dtypes.float32, mask=m)
                acc = reg.vadd(acc, reg.vmul(v, v, mask=m), mask=m)
            total = reg.vdup(reg.vreduce_sum(acc, mask=m), mask=m)
            mean = reg.vmuls(total, 1.0 / width, mask=m)
            rms = reg.vsqrt(reg.vadds(mean, 1e-6, mask=m), mask=m)
            inv = reg.vdiv(reg.vdups(1.0, dtypes.float32, mask=m), rms, mask=m)
            for j in range(width // 64):
                index = j * 64
                a = reg.vload_unpack(src, index, unpack_mode=reg.UnpackMode.B16_TO_B32)
                norm = reg.vmul(reg.vcast(a, dtypes.float32, mask=m), inv, mask=m)
                if cbd.const_expr(scale.dtype == dtypes.bfloat16):
                    # Backbone rounds the norm before applying the BF16 modulation.
                    rounded = reg.vcast(norm, x.dtype, mask=m, rounding=reg.RoundingMode.RN)
                    norm = reg.vcast(rounded, dtypes.float32, mask=m)
                    g = reg.vload_unpack(gain, index, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    factor = reg.vcast(g, dtypes.float32, mask=m)
                else:
                    # Refiner keeps both normalization and modulation in FP32.
                    factor = reg.vload(gain, index)
                delta = reg.vcast(reg.vmul(norm, factor, mask=m), x.dtype, mask=m, rounding=reg.RoundingMode.RN)
                if cbd.const_expr(add == 1):
                    r = reg.vload_unpack(skip, index, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    val = reg.vadd(
                        reg.vcast(r, dtypes.float32, mask=m), reg.vcast(delta, dtypes.float32, mask=m), mask=m
                    )
                    delta = reg.vcast(val, x.dtype, mask=m, rounding=reg.RoundingMode.RN)
                reg.vstore_pack(dst, index, delta, m, pack_mode=reg.PackMode.B32_TO_B16)
        mem_copy(tile_slice(out, (1, width), (row, 0)), dst)


@cbd.host
def _launch(
    x,
    scale,
    residual,
    out,
    width: cbd.Constexpr[int],
    add: cbd.Constexpr[int],
    per_row: cbd.Constexpr[int],
    blocks: cbd.Constexpr[int],
):
    _vidu_rms_mul_add[blocks](x, scale, residual, out, 0, 0, width, add, per_row)


@lru_cache(maxsize=32)
def _program(width, fp32, add, per_row):
    rows = cbd.Dim("rows", min=1)
    x = TensorSpec((rows, width), dtypes.bfloat16)
    scale = TensorSpec((rows if per_row else 1, width), dtypes.float32 if fp32 else dtypes.bfloat16)
    return cbd.compile(_launch, x, scale, x, x, width, int(add), int(per_row), cbd.get_platform_info().vector_core_num)


_WRAPPER = r"""
#include "kernel_operator.h"
#include "device_callable.hpp"
#include <acl/acl_rt.h>

extern "C" __global__ __aicore__ void vidu_rms_mul_add(
    GM_ADDR x, GM_ADDR scale, GM_ADDR residual, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using bf = __gm__ bfloat16_t*;
    DSL_ENTRY({(bf)x}, {(__gm__ GAIN_TYPE*)scale}, {(bf)residual}, {(bf)y},
              (int32_t)AscendC::GetBlockIdx());
}

extern "C" int launch_vidu(void* stream, uint32_t blocks, uint8_t* x, uint8_t* scale,
                           uint8_t* residual, uint8_t* y) {
    vidu_rms_mul_add<<<blocks, nullptr, stream>>>(x, scale, residual, y);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
"""


@lru_cache(maxsize=64)
def _direct(rows, width, fp32, add, per_row, blocks):
    from .vidu_s3_norm_rope_launch import build_launcher

    x = TensorSpec((rows, width), dtypes.bfloat16)
    gain = TensorSpec((rows if per_row else 1, width), dtypes.float32 if fp32 else dtypes.bfloat16)
    try:
        exported = cbd.export_device(
            _vidu_rms_mul_add, x, gain, x, x, dtypes.int32, blocks, width, int(add), int(per_row)
        )
        wrapper = _WRAPPER.replace("GAIN_TYPE", "float" if fp32 else "bfloat16_t")
        return build_launcher(exported, wrapper=wrapper, pointers=4)
    except Exception:
        logging.getLogger(__name__).warning("Using the CANNBot provider for RMS modulation", exc_info=True)
        return None


@lru_cache(maxsize=64)
def _queued(rows, width, fp32, add, per_row, blocks):
    from .vidu_s3_norm_rope_launch import _plain_formats
    from .vidu_s3_rms_launch import queue_adapter

    launch = _direct(rows, width, fp32, add, per_row, blocks)
    if launch is None:
        return None
    address = ctypes.cast(launch, ctypes.c_void_p).value
    submit = queue_adapter().bind(address, rows, width, fp32, per_row, blocks, list(map(int, _plain_formats())))
    return submit, launch


def rms_mul_add(x: Tensor, scale: Tensor, residual: Tensor | None = None, *, per_row: bool = False) -> Tensor:
    """Run contiguous BF16 rows with either broadcast or preselected gains."""
    width = x.shape[-1]
    if (
        hasattr(cbd, "export_device")
        and x.device.index == torch.npu.current_device()
        and not torch.npu.is_current_stream_capturing()
    ):
        from .vidu_s3_norm_rope_launch import try_launch
        from .vidu_s3_rms_launch import queue_adapter

        adapter = queue_adapter()
        if adapter is not None and all(
            type(t) is torch.Tensor for t in (x, scale, residual if residual is not None else x)
        ):
            handle = adapter.current(x.device.index)
            if handle:
                # Query the live stream quota even when the executable is cached.
                blocks = cbd.get_platform_info(stream=handle).vector_core_num
                op = _queued(
                    x.numel() // width, width, scale.dtype == torch.float32, residual is not None, per_row, blocks
                )
                if op is not None:
                    out = op[0](x, scale, x if residual is None else residual, handle)
                    if out is not None:
                        return out
        owner = torch.npu.current_stream(x.device.index)
        blocks = cbd.get_platform_info(stream=owner).vector_core_num
        launch = _direct(x.numel() // width, width, scale.dtype == torch.float32, residual is not None, per_row, blocks)
        y = torch.empty_like(x)
        inputs = (x, scale, x if residual is None else residual)
        if launch is not None and try_launch(launch, blocks, owner, inputs, (y,)):
            return y
    else:
        y = torch.empty_like(x)
    flat = x.view(-1, width)
    _program(width, scale.dtype == torch.float32, residual is not None, per_row)(
        flat, scale.view(-1, width), flat if residual is None else residual.view(-1, width), y.view(-1, width)
    )
    return y
