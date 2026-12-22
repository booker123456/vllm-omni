# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional queued host adapter for the Vidu RMS modulation device export."""

import importlib.util
import logging
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu

_SOURCE = r"""
#include <torch/csrc/utils/pybind.h>
#include <ATen/ops/empty_like.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <algorithm>

namespace py = pybind11;
using Launch = int (*)(void*, uint32_t, uint8_t*, uint8_t*, uint8_t*, uint8_t*);
using Tensor = at::Tensor;

static uintptr_t current(int device) {
    return reinterpret_cast<uintptr_t>(c10_npu::getCurrentNPUStream(device).stream(false));
}

PYBIND11_MODULE(_vidu_rms_queue, m) {
    m.def("current", &current);
    m.def("bind", [](uintptr_t addr, int rows, int width, bool fp32, bool per_row,
                     uint32_t blocks, std::vector<int64_t> formats) {
        auto launch = reinterpret_cast<Launch>(addr);
        return py::cpp_function([=](const Tensor& x, const Tensor& scale,
                                    const Tensor& skip, uintptr_t expected) -> Tensor {
            // Recheck the export ABI before submitting any pointers.
            auto device = x.device();
            if (!device.is_privateuseone() || x.numel() != int64_t(rows)*width ||
                scale.numel() != int64_t(per_row ? rows : 1)*width ||
                skip.numel() != x.numel() || x.scalar_type() != at::kBFloat16 ||
                skip.scalar_type() != at::kBFloat16 ||
                scale.scalar_type() != (fp32 ? at::kFloat : at::kBFloat16))
                return {};
            auto owner = c10_npu::getCurrentNPUStream(device.index());
            auto stream = owner.stream(false);
            if (!stream || reinterpret_cast<uintptr_t>(stream) != expected)
                return {};
            const Tensor* in[] = {&x, &scale, &skip};
            std::array<uint8_t*, 4> ptr;
            for (int i=0; i<3; ++i) {
                const Tensor& t = *in[i];
                if (t.device()!=device || !t.is_contiguous() || t.is_neg()) return {};
                auto fmt = at_npu::native::get_npu_format(t);
                if (std::find(formats.begin(), formats.end(), fmt)==formats.end()) return {};
                ptr[i] = static_cast<uint8_t*>(t.data_ptr());
                if (reinterpret_cast<uintptr_t>(ptr[i]) % 32) return {};
            }
            auto out = at::empty_like(x);
            ptr[3] = static_cast<uint8_t*>(out.data_ptr());
            if (reinterpret_cast<uintptr_t>(ptr[3]) % 32) return {};
            for (auto t: in) {
                c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), owner);
            }
            // Use the same task queue as adjacent PyTorch ops, without draining producers.
            at_npu::native::OpCommand::RunOpApi("vidu_rms_mul_add", [=]() -> int {
                return launch(stream, blocks, ptr[0], ptr[1], ptr[2], ptr[3]);
            });
            return out;
        });
    });
}
"""


@lru_cache(maxsize=1)
def queue_adapter():
    """Build once per worker. Fall back to the synchronous host path on unsupported installations."""
    torch_dir = Path(torch.__file__).parent
    npu_dir = Path(torch_npu.__file__).parent
    inc = npu_dir / "include"
    try:
        with TemporaryDirectory(prefix="vidu_rms_queue_") as tmp:
            source = Path(tmp) / "queue.cpp"
            source.write_text(_SOURCE)
            so = Path(tmp) / "_vidu_rms_queue.so"
            includes = (
                sysconfig.get_path("include"),
                torch_dir / "include",
                torch_dir / "include/torch/csrc/api/include",
                inc,
                inc / "third_party/acl/inc",
                inc / "third_party/hccl/inc",
            )
            cmd = [
                "c++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-fvisibility=hidden",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                *(f"-I{p}" for p in includes),
                str(source),
                f"-L{torch_dir / 'lib'}",
                f"-L{npu_dir / 'lib'}",
                "-ltorch_npu",
                "-ltorch_python",
                "-ltorch_cpu",
                "-lc10",
                "-o",
                str(so),
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=180)
            spec = importlib.util.spec_from_file_location("_vidu_rms_queue", so)
            if spec is None or spec.loader is None:
                raise ImportError("Cannot load the compiled Vidu RMS queue adapter")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    except (OSError, ImportError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning(
            "RMS queue adapter unavailable: %s %s", exc, (getattr(exc, "stderr", None) or b"")[:600]
        )
        return None
