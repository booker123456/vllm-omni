import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import torch
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as mod
from vllm_omni.platforms.npu import is_a5

P = mod.ViduS3Pipeline
model = Path(os.environ["MODEL_DIR"])
audio = os.environ["AVATAR_AUDIO"]
wave = mod.load_request_audio({"audio_path": audio}, 10.0)
device = torch.device("npu:0")
assert is_a5(device)
saved = torch.npu.conv.allow_hf32
root = Path(__file__).parent
info = {}


class Probe:
    _avatar_dac_device = P._avatar_dac_device
    _load_avatar_dac = P._load_avatar_dac
    _encode_avatar_audio = P._encode_avatar_audio

    def __init__(self):
        self.device = self.text_encoder_device = device
        self.model_root = model
        self.ascend_avatar_fast = False
        self._audio_stage_lock = threading.Lock()
        self.speech_encoder = self.speech

    def speech(self, x):
        assert torch.npu.conv.allow_hf32 == saved
        return torch.zeros((1, 508, 768), device=device)


p = Probe()


def run(n):
    times = []
    for _ in range(n):
        torch.npu.synchronize()
        start = time.perf_counter()
        output = p._encode_avatar_audio(wave, 10.0)[:, :64]
        torch.npu.synchronize()
        times.append(round(1000 * (time.perf_counter() - start), 4))
        assert output.shape == (1, 64, 508) and torch.isfinite(output).all()
        assert torch.npu.conv.allow_hf32 == saved
    return output.double(), times


with torch.inference_mode():
    p.audio_vae = p._load_avatar_dac()
    assert p.audio_vae.device.type == "npu"

    def check(layer, args):
        assert args[0].device.type == "npu" and not torch.npu.conv.allow_hf32

    hook = p.audio_vae.encoder.register_forward_pre_hook(check)
    npu, info["npu_ms"] = run(4)
    hook.remove()
    triggered = []

    def fail(layer, args):
        triggered.append(args[0].device.type)
        if args[0].device.type == "npu":
            assert not torch.npu.conv.allow_hf32
            raise torch.OutOfMemoryError("test injection during DAC encoding")

    hook = p.audio_vae.encoder.register_forward_pre_hook(fail)
    retry, info["injected_encode_ms"] = run(1)
    hook.remove()
    assert (
        p.audio_vae.device.type == "cpu"
        and triggered[0] == "npu"
        and set(triggered[1:]) == {"cpu"}
    )
    assert next(p.audio_vae.parameters()).device.type == "cpu"
    ctor = mod.DacAudioVAE
    attempts = []

    def load(path, device):
        attempts.append(device.type)
        if device.type == "npu":
            raise torch.OutOfMemoryError("test injection during loading")
        return ctor(path, device=device)

    with patch.object(mod, "DacAudioVAE", load):
        p.audio_vae = p._load_avatar_dac()
    assert attempts == ["npu", "cpu"] and p.audio_vae.device.type == "cpu"
    cpu, info["cpu_ms"] = run(4)
    torch.testing.assert_close(cpu, retry, atol=0, rtol=0)
    delta = npu - cpu
    info.update(
        threads=torch.get_num_threads(),
        shape=list(cpu.shape),
        hf32_initial=saved,
        hf32_restored=torch.npu.conv.allow_hf32 == saved,
        finite=True,
        load_attempts=attempts,
        encoder_input_devices=triggered,
        encode_retry_equal_to_cpu=True,
        max_abs=delta.abs().max().item(),
        relative_l2=(delta.norm() / cpu.norm()).item(),
        cosine=torch.nn.functional.cosine_similarity(
            npu.flatten(), cpu.flatten(), dim=0
        ).item(),
    )
    print(json.dumps(info, indent=2))
    (root / "dac-check.json").write_text(json.dumps(info, indent=2))
