import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import torch


@lru_cache(maxsize=1)
def _library():
    import fcntl

    compiler = shutil.which("hipcc")
    if compiler is None:
        return None
    source = Path(__file__).with_name("csrc") / "flux2_adaln.hip"
    flags = ("-std=c++17", "-O3", "-fPIC", "-shared", "--offload-arch=gfx938", "-ffp-contract=off")
    identity = source.read_bytes() + repr((str(Path(compiler).resolve()), torch.version.hip, flags)).encode()
    cache = Path.home() / ".cache/hcu_sglang/flux2_adaln" / hashlib.sha256(identity).hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / "flux2_adaln.so"
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not binary.is_file():
            temporary = cache / ("flux2_adaln." + str(os.getpid()) + ".so")
            command = [compiler, *flags, str(source), "-o", str(temporary)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            (cache / "build.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError("FLUX.2 LayerNorm HIP build failed: " + result.stderr[-2000:])
            os.replace(temporary, binary)
    lib = ctypes.CDLL(str(binary))
    lib.launch.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_float, ctypes.c_void_p]
    lib.launch.restype = ctypes.c_int
    return lib


def gated_resnorm_hcu(residual, update, gate, scale, shift, eps):
    lib = _library()
    if lib is None:
        raise RuntimeError("hipcc is unavailable")
    rows = residual.numel() // 4096
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    stream = torch.cuda.current_stream(residual.device).cuda_stream
    pointer = lambda x: ctypes.c_void_p(x.data_ptr())
    error = lib.launch(
        rows,
        *map(pointer, (residual, update, gate, scale, shift, output, residual_out)),
        ctypes.c_float(eps), ctypes.c_void_p(stream),
    )
    if error:
        raise RuntimeError(f"FLUX.2 LayerNorm HIP launch failed: {error}")
    return output, residual_out


def layernorm_modulate_hcu(x, scale, shift, eps):
    lib = _library()
    if lib is None:
        raise RuntimeError("hipcc is unavailable")
    output = torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    error = lib.launch(
        x.numel() // 4096, x.data_ptr(), None, None,
        scale.data_ptr(), shift.data_ptr(), output.data_ptr(), None,
        eps, stream,
    )
    if error:
        raise RuntimeError(f"FLUX.2 LayerNorm modulation HIP launch failed: {error}")
    return output
