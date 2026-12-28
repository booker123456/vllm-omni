"""Compare the full Avatar Pro backbone with TP4 and EP4 on four Ascend devices. Use torchrun --nproc-per-node=4."""

import datetime
import inspect
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

rank = int(os.environ["LOCAL_RANK"])
device = torch.device("npu", rank)
torch.npu.set_device(device)
dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=200))
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE
from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

assert Path(inspect.getfile(MoE)).is_relative_to(Path.cwd())
from types import SimpleNamespace
from unittest.mock import patch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import ViduS3MoEBackbone
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline
from vllm_omni.platforms.npu import npu_runtime_settings


def report(**kw):
    if rank == 0:
        print("NZFULL", json.dumps(kw), flush=True)


def sync():
    dist.barrier()
    torch.npu.synchronize()


def slowest(n):
    v = torch.tensor([n], device=device, dtype=torch.float32)
    dist.all_reduce(v, op=dist.ReduceOp.MAX)
    return v.item()


import itertools
from contextlib import ExitStack


def count_valid(groups, kind):
    assert kind in (0, 1), kind
    return int(groups[-1] if kind == 0 else groups.sum())


def pair(a, b):
    a, b = a.float(), b.float()
    diff = a - b
    return torch.stack([(a != b).float().sum(), diff.square().sum(), a.square().sum(), diff.abs().max()])


def diagnostic(net, go, mode, n):
    rows = []

    def wrap(name, op):
        def run(*args, **kwargs):
            w = args[1] if len(args) > 1 else kwargs["weight"]
            many = isinstance(w, (list, tuple))
            wt = w[0] if many else w
            nz = op(*args, **kwargs)
            assert torch_npu.get_npu_format(wt) == 29, (name, tuple(wt.shape))
            ndw = torch_npu.npu_format_cast(wt, 2)
            assert torch_npu.get_npu_format(ndw) != 29

            def call_nd():
                if len(args) > 1:
                    return op(args[0], ndw, *args[2:], **kwargs)
                return op(**dict(kwargs, weight=[ndw] if many else ndw))

            nd = call_nd()
            if name == "finalize":
                nd2 = call_nd()
                nz2 = op(*args, **kwargs)
                for tag, a, b in [("nd_nd", nd, nd2), ("nz_nz", nz, nz2), ("nd_nz", nd, nz)]:
                    rows.append((tag, pair(a, b)))
                    rows.append((tag + "_bf16", pair(a.bfloat16(), b.bfloat16())))
            elif name == "gmm":
                v = count_valid(kwargs["group_list"], kwargs["group_list_type"])
                assert 0 < v <= len(nd[0])
                rows.append((name, pair(nd[0][:v], nz[0][:v])))
            else:
                rows.append((name, pair(nd, nz)))
            return nz

        return run

    with ExitStack() as stack:
        for tag, fn in [
            ("linear", "npu_quant_matmul"),
            ("gmm", "npu_grouped_matmul"),
            ("finalize", "npu_grouped_matmul_finalize_routing"),
        ]:
            stack.enter_context(patch.object(torch_npu, fn, wrap(tag, getattr(torch_npu, fn))))
        go()
    measurements = {}
    for (tag, _), (count, dsq, ref, amax) in zip(rows, torch.stack([r[1] for r in rows]).cpu().tolist()):
        assert ref > 0 and dsq >= 0 and amax < 1e10
        measurements.setdefault(tag, []).append([int(count), (dsq / ref) ** 0.5, amax])
    gathered = [None] * 4
    dist.all_gather_object(gathered, measurements)
    summary = {}
    for key in measurements:
        values = [v for row in gathered for v in row[key]]
        summary[key] = dict(
            calls=len(values),
            mismatch=sum(v[0] for v in values),
            max_l2=max(v[1] for v in values),
            absmax=max(v[2] for v in values),
        )
    report(mode=mode, tokens=n, operator_control=summary)
    assert summary["linear"]["mismatch"] == summary["gmm"]["mismatch"] == 0
    assert summary["nd_nz"]["max_l2"] < 1.0e-6


def control(go):
    def fixed_combine(x, weight, groups, **kw):
        v = count_valid(groups, kw["group_list_type"])
        y = torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            scale=[kw["scale"]],
            per_token_scale=[kw["pertoken_scale"]],
            split_item=2,
            group_list_type=kw["group_list_type"],
            group_type=0,
            group_list=groups,
            output_dtype=torch.bfloat16,
            scale_dtype=kw["scale_dtype"],
            per_token_scale_dtype=kw["pertoken_scale_dtype"],
        )[0]
        index = kw["row_index"][:v].cpu()
        rows = kw["output_bs"]
        counts = torch.bincount(index, minlength=rows)
        assert len(counts) == rows and int(counts.max()) <= 8
        start = counts.cumsum(0) - counts
        slots = torch.arange(v) - start.repeat_interleave(counts)
        order = torch.zeros((rows, 8), dtype=torch.long)
        order[index.sort().values, slots] = torch.argsort(index, stable=True) + 1
        contrib = y[:v].float() * kw["logit"][:v, None]
        padded = torch.cat((contrib.new_zeros(1, y.size(-1)), contrib))
        return padded.index_select(0, order.flatten().to(device)).view(rows, 8, -1).sum(1)

    with patch.object(torch_npu, "npu_grouped_matmul_finalize_routing", fixed_combine):
        return go().cpu()


def summary(a, b=None):
    vals = []
    for x, y in itertools.combinations(a, 2) if b is None else itertools.product(a, b):
        vals.append(float((x - y).norm() / x.norm()))
    return [min(vals), statistics.median(vals), max(vals)]


def trace(go, mlps, mode):
    refs = []
    for i in range(4):
        records = []

        def hook(m, inp, out):
            records.append((inp[0].detach().cpu(), out[1].cpu()))

        hooks = [m.router.register_forward_hook(hook) for m in mlps]
        try:
            y = go().cpu()
        finally:
            for h in hooks:
                h.remove()
        assert len(records) == 28
        if i == 0:
            refs = records
            y0 = y
        else:
            counts = [
                (idx.sort(1).values != j.sort(1).values).any(1).sum().item()
                for (_, idx), (_, j) in zip(refs, records)
            ]
            l2s = [
                float((a.float() - b.float()).norm() / a.float().norm())
                for (a, _), (b, _) in zip(refs, records)
            ]
            report(
                nd_rerun=i,
                mode=mode,
                router_input_l2=l2s,
                route_tokens_changed=counts,
                output_l2=float((y0 - y).norm() / y0.norm()),
            )
            if any(counts):
                break


@torch.no_grad()
def full(mode):
    od = OmniDiffusionConfig(model_class_name="ViduS3Pipeline")
    start = time.monotonic()
    report(mode=mode, start=True, device=torch.npu.get_device_name(0))
    with set_current_diffusion_config(od):
        net = ViduS3MoEBackbone(
            path=os.environ["VIDU_PRO_BACKBONE"],
            device=device,
            quant_config=DiffusionMXFP8Config(),
            tp_group=dist.group.WORLD,
            moe_parallel_mode=mode,
            moe_backend="fused",
        )
        sync()
        targets = [
            m.weight
            for m in net.modules()
            if hasattr(m, "weight")
            and isinstance(m.weight, torch.Tensor)
            and m.weight.dtype == torch.float8_e4m3fn
        ]
        report(
            loaded=time.monotonic() - start,
            weights=len(targets),
            linear=sum(w.ndim == 2 for w in targets),
            moe=sum(w.ndim == 3 for w in targets),
        )
        assert len(targets) == 345
        gen = torch.Generator(device="cpu").manual_seed(42)

        def rand(*shape):
            return torch.randn(shape, generator=gen, dtype=torch.bfloat16).to(device)

        prompt = rand(128, 3584)
        audio = rand(1, 832, 32)
        videos = [rand(1, 48, 3, h, w) for h, w in [(32, 43), (64, 86)]]
        mlps = [b.x_mlp for b in net.vidu_blocks if isinstance(b.x_mlp, MoE)]
        runners = [m.runner for m in mlps]
        assert len(runners) == 28 and all(r is not None for r in runners)
        refs = {}
        stable = {}
        for fmt in ["nd", "nz"]:
            sync()
            start = time.monotonic()
            ViduS3Pipeline._prepare_mxfp8_weights(
                SimpleNamespace(mxfp8_weight_format=fmt, od_config=od), net
            )
            sync()
            elapsed = slowest(time.monotonic() - start)
            report(
                mode=mode,
                fmt=fmt,
                pack_s=elapsed,
                nz_count=sum(torch_npu.get_npu_format(w) == 29 for w in targets),
            )
            assert all((torch_npu.get_npu_format(w) == 29) == (fmt == "nz") for w in targets)
            for backend in ["fused", "native"] if mode == "tp" else ["fused"]:
                for m, r in zip(mlps, runners):
                    m.runner = r if backend == "fused" else None
                for video in videos:
                    n = video.numel() // 48

                    def go():
                        return net(video, prompt, 0.75, audio=audio)

                    for _ in range(3):
                        y = go()
                    sync()
                    torch.npu.reset_peak_memory_stats(device)
                    times = []
                    outputs = []
                    for _ in range(12):
                        sync()
                        st = time.perf_counter()
                        y = go()
                        torch.npu.synchronize()
                        times.append(round(slowest((time.perf_counter() - st) * 1000), 4))
                        outputs.append(y.cpu().float())
                    peak = slowest(torch.npu.max_memory_allocated(device) / 2**30)
                    assert all(torch.isfinite(r).all() for r in outputs)
                    if rank == 0:
                        folder = Path(__file__).parent / "samples"
                        folder.mkdir(exist_ok=True)
                        for j in [0, 11]:
                            values = outputs[j].contiguous().view(-1)
                            (folder / f"{mode}-{backend}-{fmt}-{n}-{j}.f32").write_bytes(
                                values[:256].numpy().tobytes()
                            )
                    if fmt == "nd":
                        refs[backend, n] = outputs
                    ref = refs[backend, n]
                    rpt = summary(outputs)
                    cross = summary(ref, outputs) if fmt == "nz" else None
                    report(
                        mode=mode,
                        backend=backend,
                        fmt=fmt,
                        tokens=n,
                        peak=peak,
                        median=statistics.median(times),
                        times=times,
                        repeat_l2=rpt,
                        cross_l2=cross,
                        mismatch=int((ref[-1] != outputs[-1]).sum()),
                        last_l2=float((ref[-1] - outputs[-1]).norm() / ref[-1].norm()),
                    )
                    if backend == "native":
                        assert rpt[-1] == 0 and (not cross or cross[-1] == 0)
                    sync()
            for m, r in zip(mlps, runners):
                m.runner = r
            for video in videos:
                n = video.numel() // 48

                def go():
                    return net(video, prompt, 0.75, audio=audio)

                if n == 4128 and fmt == "nd":
                    trace(go, mlps, mode)
                ctrl = control(go)
                if rank == 0:
                    (folder / f"{mode}-control-{fmt}-{n}.f32").write_bytes(
                        ctrl.float().contiguous().view(-1)[:256].numpy().tobytes()
                    )
                if fmt == "nd":
                    stable[n] = ctrl
                report(
                    mode=mode,
                    tokens=n,
                    fmt=fmt,
                    stable_mismatch=int((stable[n] != ctrl).sum()),
                    stable_l2=float((stable[n] - ctrl).norm() / stable[n].norm()),
                )
                assert torch.isfinite(ctrl).all() and torch.equal(ctrl, stable[n])
                sync()
                if fmt == "nz":
                    diagnostic(net, go, mode, n)
                sync()
        report(mode=mode, done=True)


try:
    with (
        set_current_vllm_config(VllmConfig()),
        npu_runtime_settings(disable_internal_format=True, disable_jit_compile=True),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=rank, world_size=4),
        ),
    ):
        import gc

        for mode in ("tp", "ep"):
            full(mode)
            gc.collect()
            torch.npu.empty_cache()
            sync()
finally:
    dist.destroy_process_group()
