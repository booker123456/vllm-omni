"""Compare Vidu S3 Pro TP4 and EP4 experts on four Ascend devices. Use torchrun --nproc-per-node=4."""

import datetime
import hashlib
import inspect
import json
import os
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from safetensors import safe_open

rank = int(os.environ["LOCAL_RANK"])
device = torch.device("npu", rank)
torch.npu.set_device(device)
dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=200))
from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE
from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

assert Path(inspect.getfile(MoE)).is_relative_to(Path.cwd())
from types import SimpleNamespace
from unittest.mock import patch

from mindiesd import fused_moe
from vllm.config import VllmConfig, set_current_vllm_config
from vllm_omni.platforms.npu import npu_runtime_settings
from vllm_omni.platforms.npu.models.vidu_s3 import pack_mxfp8_weights_nz

root = Path(os.environ["VIDU_PRO_BACKBONE"])


def report(**kw):
    if rank == 0:
        print("NZTEST", json.dumps(kw), flush=True)


def compare(n, name, fn, loops):
    results = {}
    for fmt in ("nd", "nz"):
        for _ in range(4):
            y = fn(fmt)
        results[fmt] = y.cpu()
    a, b = results.values()
    if rank == 0:
        folder = Path(__file__).parent / "samples"
        folder.mkdir(exist_ok=True)
        for fmt, val in results.items():
            (folder / f"{name}-{fmt}-{n}.bf16").write_bytes(
                val.view(torch.uint8).contiguous().view(-1)[:512].numpy().tobytes()
            )
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d = a.float() - b.float()
    stats = torch.tensor(
        [
            float((a.view(torch.int16) != b.view(torch.int16)).sum()),
            float(d.square().sum()),
            float(a.float().square().sum()),
            a.numel(),
        ],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(stats)
    count, d2, a2, num = stats.cpu().tolist()
    times = {"nd": [], "nz": []}
    for i in range(12):
        for fmt in ("nd", "nz") if i % 2 == 0 else ("nz", "nd"):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(loops):
                y = fn(fmt)
            torch.npu.synchronize()
            dur = torch.tensor(
                [(time.perf_counter() - start) * 1000 / loops], dtype=torch.float32, device=device
            )
            dist.all_reduce(dur, op=dist.ReduceOp.MAX)
            times[fmt].append(round(dur.item(), 6))
    nd, nz = map(statistics.median, times.values())
    report(
        name=name,
        n=n,
        nd=nd,
        nz=nz,
        percent=100 * (1 - nz / nd),
        mismatch=int(count),
        total=int(num),
        relative_l2=(d2 / a2) ** 0.5,
        samples=times,
    )


def audit(fn, fmt):
    from contextlib import ExitStack

    ops = []

    def wrapped(name, op):
        def run(*args, **kwargs):
            w = args[1] if len(args) > 1 else kwargs.get("weight", kwargs.get("w"))
            if isinstance(w, (list, tuple)):
                w = w[0]
            f = torch_npu.get_npu_format(w)
            ops.append((name, tuple(w.shape), f))
            assert (f == 29) == (fmt == "nz"), ops
            return op(*args, **kwargs)

        return run

    with ExitStack() as stack:
        for name in ["npu_quant_matmul", "npu_grouped_matmul", "npu_grouped_matmul_finalize_routing"]:
            stack.enter_context(patch.object(torch_npu, name, wrapped(name, getattr(torch_npu, name))))
        fn()
    report(fmt=fmt, ops=ops)
    assert ops


@torch.no_grad()
def bench():
    report(
        hardware=torch.npu.get_device_name(0),
        torch=torch.__version__,
        npu=torch_npu.__version__,
        mindie_sha=hashlib.sha256(Path(inspect.getfile(fused_moe)).read_bytes()).hexdigest(),
        mlp_sha=hashlib.sha256(
            (Path(inspect.getfile(fused_moe)).parent / "moe/moe_mlp.py").read_bytes()
        ).hexdigest(),
        vllm=version("vllm"),
    )
    report(
        checkpoint={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("*.json"))
            if p.name == "config.json"
        }
    )
    ckpt = {}
    for fn in sorted(root.glob("*.safetensors"))[:2]:
        with safe_open(str(fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("vidu_blocks.1."):
                    continue
                part = k[len("vidu_blocks.1.") :]
                if part.startswith("x_mlp.") or part in [
                    "self_attention.x_qkv.weight",
                    "self_attention.x_proj.weight",
                ]:
                    ckpt[part] = (fn, k)
    assert len(ckpt) == 7, ckpt
    for mode in ["tp", "ep"]:
        nets = {}
        for fmt in ["nd", "nz"]:
            p = ViduProjections(DiffusionMXFP8Config(), device, "transformer.vidu_blocks.1")
            net = torch.nn.Module()
            with torch.device(device):
                net.x_mlp = MoE(
                    4096,
                    256,
                    1920,
                    8,
                    dist.group.WORLD,
                    quantized=False,
                    parallel_mode=mode,
                    moe_backend="fused",
                    projections=p.child("x_mlp"),
                ).eval()
            net.self_attention = torch.nn.Module()
            for key, width in [("x_qkv", 3072), ("x_proj", 4096)]:
                setattr(
                    net.self_attention,
                    key,
                    p.child("self_attention").linear(
                        key, torch.nn.Linear, 4096, width, dtype=torch.bfloat16
                    ),
                )
            nets[fmt] = net
        for part, (fn, k) in ckpt.items():
            with safe_open(str(fn), framework="pt", device="cpu") as f:
                layer = nets["nd"].get_submodule(part.rsplit(".", 1)[0])
                if hasattr(layer, "ep_merge_axis"):
                    view = f.get_slice(k)
                    value = torch.cat(
                        [view[i, rank * 64 : (rank + 1) * 64] for i in range(4)], dim=layer.ep_merge_axis
                    )
                else:
                    value = (
                        f.get_tensor(k)
                        if part.endswith(("expert_bias", "x_proj.weight"))
                        else f.get_slice(k)[rank]
                    )
                for net in nets.values():
                    layer = net.get_submodule(part.rsplit(".", 1)[0])
                    dest = getattr(layer, part.split(".")[-1])
                    assert dest.shape == value.shape, (part, dest.shape, value.shape)
                    if hasattr(dest, "weight_loader") and (
                        "experts." in part or part.startswith("self_attention.")
                    ):
                        dest.weight_loader(dest, value)
                    else:
                        dest.copy_(value)
                del value
        pack_mxfp8_weights_nz(nets["nz"])
        runners = {k: m.x_mlp.runner for k, m in nets.items()}
        for n in (4128, 16512):
            full = torch.randn(
                n, 4096, dtype=torch.bfloat16, generator=torch.Generator(device="cpu").manual_seed(42)
            ).to(device)
            local = full.chunk(4)[rank].contiguous()
            if mode == "tp":
                for key, x in [("x_qkv", full), ("x_proj", local)]:

                    def run(fmt):
                        return getattr(nets[fmt].self_attention, key)(x)

                    for fmt in nets:
                        audit(lambda: run(fmt), fmt)
                    compare(n, key, run, 30)
            for backend in ["native", "fused"] if mode == "tp" else ["fused"]:
                for fmt, net in nets.items():
                    net.x_mlp.runner = runners[fmt] if backend == "fused" else None

                def run(fmt):
                    return nets[fmt].x_mlp(local, (n // 4,) * 4)

                for fmt in nets:
                    audit(lambda: run(fmt), fmt)
                compare(n, mode + "_" + backend, run, 5)
    report(done=True)


try:
    with (
        set_current_vllm_config(VllmConfig()),
        npu_runtime_settings(disable_internal_format=True, disable_jit_compile=True),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=rank, world_size=4),
        ),
    ):
        bench()
finally:
    dist.destroy_process_group()
