"""Test fixture for the fallback service only. Add its directory to PYTHONPATH."""
import sys
from importlib.machinery import PathFinder


def legacy_quantmm(x1, x2, x2_scale, *, x1_scale, bias):
    raise AssertionError("Expected Python to reject the new keywords")


class InjectLegacySignature:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm_omni.diffusion.models.minimax_h3.ops.vae.quantmm_swiglu":
            return None
        spec = PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module

        def install(module):
            execute(module)
            runtime = module._runtime

            def legacy_runtime():
                op, npu = runtime()
                assert callable(op)
                return legacy_quantmm, npu

            module._runtime = legacy_runtime

        spec.loader.exec_module = install
        return spec


sys.meta_path.insert(0, InjectLegacySignature())
