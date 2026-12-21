import torch, torch_npu
import sys, os, json, contextlib, inspect, gc, time, datetime, statistics
from pathlib import Path
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
dev = torch.device("npu", rank)
torch.npu.set_device(dev)
dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=420))
from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as dr
from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear, ViduOnlineLinear
from vllm_omni.diffusion.models.vidu_s3.utils import (
    ViduS3AvatarRefinerRequest,
    ViduS3EditingRefinerRequest,
)
from vllm_omni.quantization import build_quant_config, resolve_component_quant_config
from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config
from vllm_omni.platforms.npu import is_a5
from vllm.config import VllmConfig, set_current_vllm_config
import vllm.distributed.parallel_state as ps

vc = VllmConfig()
ctx = set_current_vllm_config(vc)
ctx.__enter__()
from vllm_ascend.ascend_config import init_ascend_config

init_ascend_config(vc)
ps.init_distributed_environment(
    world_size=dist.get_world_size(),
    rank=rank,
    local_rank=rank,
    backend="hccl",
    distributed_init_method="env://",
)
ps.initialize_model_parallel(
    tensor_model_parallel_size=dist.get_world_size(), backend="hccl"
)
assert is_a5(dev)
assert Path(inspect.getfile(dr)).is_relative_to(Path.cwd())
cfg = resolve_component_quant_config(
    build_quant_config({"refiner": {"method": "mxfp8"}}), "refiner"
)
assert isinstance(cfg, DiffusionMXFP8Config)
root = Path(os.environ["RESULT_DIR"])
native = dr.load_weights
convert = dr.ViduS3DenseRefiner._convert_int8_projections
sync = torch.npu.synchronize
now = time.perf_counter


def log(*args):
    if rank == 0:
        print(time.ctime(), *args, flush=True)


def synchronize():
    sync()
    dist.barrier()
    sync()


def ms(start):
    sync()
    return (now() - start) * 1000


def quantize(model, projections):
    sync()
    t = now()
    convert(model, projections)
    stats["convert_ms"] = ms(t)


def load(model, *args, **kwargs):
    sync()
    t = now()
    native(model, *args, **kwargs)
    stats["read_ms"] = ms(t)
    if mode == "bf16":
        t = now()
        for name, mod in model.named_modules():
            if isinstance(mod, Int8Linear):
                n, k = mod.weight.shape
                fc = nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="meta")
                fc.weight = nn.Parameter(
                    mod.dequantize_weight(dev).bfloat16(), requires_grad=False
                )
                model.set_submodule(name, fc)
        stats["convert_ms"] = ms(t)


dr.load_weights = load
dr.ViduS3DenseRefiner._convert_int8_projections = quantize


def requests(task):
    gen = torch.Generator().manual_seed(42)

    def x(*dims):
        return torch.randn(*dims, generator=gen, dtype=torch.float32).to(dev)

    if task == "avatar":
        return [
            ViduS3AvatarRefinerRequest(
                x(1, 48, n, 24, 43), x(1, 64, 25), x(1, 48, 1, 48, 86), start, 42
            )
            for n, start in [(4, 0), (3, 4), (3, 7)]
        ]
    return [
        ViduS3EditingRefinerRequest(
            x(1, 48, 1, 26, 39), x(1, 48, 1, 52, 78) if i else None, i, 42
        )
        for i in range(2)
    ]


@torch.no_grad()
def test(task, mode_, seq, warmup, runs):
    global stats, mode
    mode = mode_
    stats = dict(task=task, mode=mode, rank=rank, seq=seq, convert_ms=0)
    gc.collect()
    torch.npu.empty_cache()
    synchronize()
    torch.npu.reset_peak_memory_stats()
    log("LOAD", task, seq, mode)
    start = now()
    m = dr.ViduS3DenseRefiner(
        path=os.environ["VIDU_ROOT"] + "/refiner/" + task + "/quantized",
        device=dev,
        cp_group=dist.group.WORLD,
        task=task,
        quant_config=cfg if mode == "mx" else None,
    )
    stats["load_ms"] = ms(start)
    stats["peak_gib"] = torch.npu.max_memory_allocated() / 2**30
    stats["allocated_gib"] = torch.npu.memory_allocated() / 2**30
    stats["mx_layers"] = sum(
        isinstance(a, ViduOnlineLinear) and a.weight.dtype == torch.float8_e4m3fn
        for a in m.modules()
    )
    stats["int8_layers"] = sum(isinstance(a, Int8Linear) for a in m.modules())
    log("LOADED", stats)
    n = 192 if task == "avatar" else 96
    assert stats["mx_layers"] == (n if mode == "mx" else 0)
    assert stats["int8_layers"] == (n if mode == "int8" else 0)
    reqs = requests(task)
    results = []
    for i in range(-warmup, runs):
        m.reset()
        synchronize()
        out = []
        start = now()
        for req in reqs:
            out.append(m.infer(req))
        dur = ms(start)
        if i >= 0:
            results.append(dur)
        log("ITER", task, mode, i, round(dur, 2))
        if i == 0:
            y = torch.cat(out, dim=2).float().cpu()
            assert torch.isfinite(y).all() and y.std().item() > 0
            if rank == 0:
                torch.save(y, root / (task + "-" + mode + ".pt"))
                if mode == "mx":
                    for tag in ("bf16", "int8"):
                        ref = torch.load(
                            root / (task + "-" + tag + ".pt"), weights_only=True
                        )
                        diff = (
                            (ref.view(torch.int32) != y.view(torch.int32)).sum().item()
                        )
                        log(
                            "COMPARE",
                            tag,
                            mode,
                            diff,
                            ref.numel(),
                            F.cosine_similarity(
                                ref.double().flatten(), y.double().flatten(), dim=0
                            ).item(),
                            float((y - ref).norm() / ref.norm()),
                            float((y - ref).abs().max()),
                        )
        del out
    stats["forward_ms"] = results
    with open(os.environ["RUN"] + str(rank) + ".jsonl", "a") as fp:
        fp.write(json.dumps(stats) + "\n")
    synchronize()
    del m


try:
    synchronize()
    log("INIT", torch.__version__, torch_npu.__version__)
    for seq, arg in enumerate(sys.argv[1:]):
        task, mode_, w, r = arg.split(":")
        test(task, mode_, seq, int(w), int(r))
    log("COMPLETE")
finally:
    ps.destroy_model_parallel()
    ctx.__exit__(None, None, None)
    dist.destroy_process_group()
