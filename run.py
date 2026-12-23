import hashlib
import json
import os
import sys
import time
import inspect
from pathlib import Path
import torch
import torch_npu as torch_npu
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
assert world == 4
device = torch.device("npu", rank)
torch.npu.set_device(device)
from vllm.config import set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
    destroy_distributed_env,
)
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline
from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu import is_a5
from vllm_omni.platforms.npu.models.vidu_s3 import ViduGroupedMXFP8Linear
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.mxfp8_config import NPUMxfp8OnlineLinearMethod

job = sys.argv[1]
assert job in ("mx_on", "mx_off", "base_on", "base_off")
out = Path(os.environ["OUTPUT_DIR"]) / job
out.mkdir(parents=True, exist_ok=True)
if (out / f"{rank}.jsonl").exists():
    raise FileExistsError("Use a new OUTPUT_DIR for each run.")
assets = Path(os.environ["VIDU_ASSETS"])
assert (
    Path(inspect.getfile(ViduS3Pipeline))
    .resolve()
    .is_relative_to(Path(os.environ["OMNI_SRC"]).resolve())
)
assert is_a5(device)
resident = job.endswith("on")
mx = job.startswith("mx")
pc = DiffusionParallelConfig(tensor_parallel_size=world)
cfg = OmniDiffusionConfig(
    model=os.environ["VIDU_MODEL"],
    model_class_name="ViduS3Pipeline",
    task_type="avatar",
    dtype=torch.bfloat16,
    enforce_eager=True,
    parallel_config=pc,
    model_config=dict(
        model_variant="avatar-pro",
        backbone_precision="bf16",
        refiner_precision="int8",
        keep_models_resident=resident,
    ),
)
if mx:
    cfg.quantization_config = build_quant_config(
        {stage: {"method": "mxfp8"} for stage in ["transformer", "refiner"]}
    )
assert not cfg.step_execution
vc = create_diffusion_vllm_config(device, cfg)
current_omni_platform.init_diffusion_worker_vllm_config(vc)
sync = torch.npu.synchronize
now = time.perf_counter


def log(*args):
    if rank == 0:
        print(time.ctime(), *args, flush=True)


def barrier():
    sync()
    dist.barrier()
    sync()


def timer(cls, method, key):
    fn = getattr(cls, method)

    def wrapped(*args, **kwargs):
        sync()
        t = now()
        result = fn(*args, **kwargs)
        sync()
        row[key] = round(row.get(key, 0) + now() - t, 4)
        row[key + "_calls"] = row.get(key + "_calls", 0) + 1
        log(key, row[key])
        return result

    setattr(cls, method, wrapped)


def count(cls, method, key):
    fn = getattr(cls, method)

    def wrapped(*args, **kwargs):
        if not getattr(args[1], "_already_called_process_weights_after_loading", False):
            row[key] += 1
        return fn(*args, **kwargs)

    setattr(cls, method, wrapped)


with (
    set_forward_context(vllm_config=vc, omni_diffusion_config=cfg),
    set_current_vllm_config(vc),
    torch.inference_mode(),
):
    with torch.inference_mode(False):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method="env://",
            local_rank=rank,
        )
        initialize_model_parallel(
            data_parallel_size=1, sequence_parallel_size=1, tensor_parallel_size=world
        )
    log("ready", job, torch.npu.get_device_name(device))
    pipe = ViduS3Pipeline(od_config=cfg)
    assert pipe.device.index == rank
    pipe.load_weights([])
    for stage in ("backbone", "refiner", "vae"):
        timer(ViduS3Pipeline, "load_" + stage, stage)
    timer(ViduS3DenseRefiner, "_convert_int8_projections", "refiner_convert")
    count(NPUMxfp8OnlineLinearMethod, "process_weights_after_loading", "dense")
    count(ViduGroupedMXFP8Linear, "load_weight", "grouped")
    for idx in range(1, 4):
        row = dict(
            job=job,
            rank=rank,
            index=idx,
            dense=0,
            grouped=0,
            backbone=0,
            refiner=0,
            refiner_convert=0,
            vae=0,
        )
        sp = OmniDiffusionSamplingParams(
            num_frames=241,
            seed=42,
            extra_args=dict(
                image_path=str(assets / "avatar_example_image.png"),
                audio_path=str(assets / "avatar_example_audio.wav"),
                backbone_resolution="512",
            ),
        )
        req = OmniDiffusionRequest(
            prompt="The person looks toward the camera and speaks naturally with small head movements.",
            sampling_params=sp,
            request_id=f"{job}-{idx}",
        )
        batch = DiffusionRequestBatch(requests=[req])
        barrier()
        torch.npu.reset_peak_memory_stats()
        t = now()
        result = pipe(batch)
        barrier()
        row.update(
            total=round(now() - t, 4),
            peak_gib=round(torch.npu.max_memory_allocated() / 2**30, 3),
            resident=sorted(pipe.resident_models),
        )
        if rank == 0:
            mp4, sr = result.output
            assert len(mp4) > 1024 and sr == 48000
            (out / f"{idx}.mp4").write_bytes(mp4)
            row.update(sha256=hashlib.sha256(mp4).hexdigest(), size=len(mp4))
        with (out / f"{rank}.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        log("RESULT", json.dumps(row))
        del result
    barrier()
    destroy_distributed_env()
