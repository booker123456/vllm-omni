"""Compare Vidu S3 Pro TP4 and EP4 experts on four Ascend devices. Use torchrun --nproc-per-node=4."""

import os, json, hashlib, sys, time, statistics, datetime, inspect
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist
from safetensors import safe_open
from importlib.metadata import version

rank = int(os.environ["LOCAL_RANK"])
device = torch.device("npu", rank)
torch.npu.set_device(device)
dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=200))
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE
from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

assert Path(inspect.getfile(MoE)).is_relative_to(Path.cwd())
case = "fused"
folder = Path(__file__).parent
root = Path(os.environ.get("VIDU_BF16", "/path/to/Vidu-S3/avatar-pro/backbone/bf16"))


def report(**kw):
    if rank == 0:
        print(json.dumps(kw), flush=True)


def sha(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def bench():
    assert dist.get_world_size() == 4
    report(
        case=case,
        vllm=version("vllm"),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        hardware=torch.npu.get_device_name(0),
    )
    models = {}
    for mode in ("bf16", "mx", "bf16_ep", "mx_ep"):
        ep = mode.endswith("_ep")
        opts = (
            dict(
                projections=ViduProjections(
                    config=DiffusionMXFP8Config(),
                    device=device,
                    prefix="transformer.vidu_blocks.1.x_mlp",
                    experts_only=ep,
                )
            )
            if mode.startswith("mx")
            else {}
        )
        with torch.device(device):
            models[mode] = MoE(
                4096,
                256,
                1920,
                8,
                dist.group.WORLD,
                quantized=False,
                parallel_mode="ep" if ep else "tp",
                **opts,
            ).eval()
    prefix = "vidu_blocks.1.x_mlp."
    loaded = []
    for fn in sorted(root.glob("*.safetensors"))[:2]:
        with safe_open(str(fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith(prefix):
                    continue
                part = k[len(prefix) :]
                value = (
                    f.get_tensor(k)
                    if part.endswith("expert_bias")
                    else f.get_slice(k)[rank]
                )
                for mode, model in models.items():
                    layer = model.get_submodule(part.rsplit(".", 1)[0])
                    dest = getattr(layer, part.split(".")[-1])
                    if hasattr(layer, "ep_merge_axis"):
                        view = f.get_slice(k)
                        value = torch.cat(
                            [view[i, rank * 64 : (rank + 1) * 64] for i in range(4)],
                            dim=layer.ep_merge_axis,
                        )
                    assert dest.shape == value.shape
                    if mode.startswith("mx") and "experts." in part:
                        layer.load_weight(dest, value)
                    else:
                        dest.copy_(value)
                loaded.append(part)
                del value
    assert len(loaded) == 5, loaded
    report(
        loaded=loaded,
        config_sha256=hashlib.sha256((root / "config.json").read_bytes()).hexdigest(),
    )
    from vllm_omni.platforms.npu.models import vidu_s3_moe

    api = vidu_s3_moe.get_fused_moe()
    report(
        activation="gelu",
        mindie_source=hashlib.sha256(
            Path(inspect.getfile(api)).read_bytes()
        ).hexdigest(),
    )
    modes = ["bf16", "bf16_sd", "bf16_ep", "mx", "mx_sd", "mx_ep"]
    assert models["mx"].experts.linear_fc1.weight.dtype == torch.float8_e4m3fn
    for n in (4128, 16512):
        full = torch.randn(
            n,
            4096,
            dtype=torch.bfloat16,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
        x = full.chunk(4)[rank].contiguous().to(device)
        counts = (n // 4,) * 4
        scores, ids = models["bf16"].router(full.to(device))
        scores2, ids2 = models["mx"].router(full.to(device))
        assert torch.equal(ids, ids2) and torch.equal(scores, scores2)
        for m in ("mx_ep", "bf16_ep"):
            s, i = models[m].router(full.to(device))
            assert torch.equal(ids, i) and torch.equal(scores, s)
            assert models[m].experts.linear_fc1.weight.dtype == (
                torch.float8_e4m3fn if m == "mx_ep" else torch.bfloat16
            )
        report(
            tokens=n,
            input_sha=sha(full),
            routes_sha=sha(ids.cpu()),
            scores_sha=sha(scores.cpu()),
            unique=int(ids.cpu().unique().numel()),
            min=float(scores.min()),
            max=float(scores.max()),
        )

        def call(mode):
            model = models[mode.removesuffix("_sd")]
            model.use_mindiesd = mode.endswith(("_sd", "_ep"))
            return model(x, counts)

        def collect(out):
            parts = [torch.empty_like(out) for _ in range(4)]
            dist.all_gather(parts, out.contiguous())
            return torch.cat(parts).cpu()

        outputs = {}
        for m in modes:
            for _ in range(3):
                y = call(m)
            outputs[m] = collect(y)
            assert torch.isfinite(outputs[m]).all()
            report(tokens=n, mode=m, sha=sha(outputs[m]))
        for a, b in [
            ("bf16", "mx"),
            ("bf16", "bf16_sd"),
            ("mx", "mx_sd"),
            ("bf16", "bf16_ep"),
            ("mx", "mx_ep"),
            ("bf16_sd", "bf16_ep"),
            ("mx_sd", "mx_ep"),
        ]:
            if b not in modes:
                continue
            A, B = outputs[a], outputs[b]
            u, v = A.float().flatten(), B.float().flatten()
            delta = u - v
            diff = int((A.view(torch.int16) != B.view(torch.int16)).sum())
            report(
                tokens=n,
                reference=a,
                candidate=b,
                bit_differences=diff,
                total=A.numel(),
                max_abs=float(delta.abs().max()),
                rel_l2=float(delta.norm() / u.norm()),
                cos=float(
                    torch.nn.functional.cosine_similarity(u.double(), v.double(), dim=0)
                ),
            )
        times = {m: [] for m in modes}
        for it in range(12):
            for m in modes if it % 2 == 0 else modes[::-1]:
                dist.barrier()
                torch.npu.synchronize()
                start = time.perf_counter()
                for j in range(5):
                    y = call(m)
                torch.npu.synchronize()
                dt = (time.perf_counter() - start) * 200
                ms = torch.tensor([dt], device=device, dtype=torch.float32)
                dist.all_reduce(ms, op=dist.ReduceOp.MAX)
                times[m].append(round(ms.item(), 5))
        for m in modes:
            again = collect(call(m))
            report(
                tokens=n,
                mode=m,
                stable=sha(again) == sha(outputs[m]),
                times_ms=times[m],
                median_ms=statistics.median(times[m]),
            )
            if rank == 0:
                (folder / f"{n}-{m}.bf16").write_bytes(
                    outputs[m].contiguous().view(torch.uint8).numpy().tobytes()
                )
        dist.barrier()
    report(done=case)


try:
    bench()
finally:
    dist.destroy_process_group()
