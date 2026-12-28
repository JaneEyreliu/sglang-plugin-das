import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_silu(x, mean, rstd, weight, bias, out, elements, spatial: tl.constexpr, CPG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < elements
    c = pid // (spatial // BLOCK)
    g = c // CPG
    m = tl.load(mean + g)
    r = tl.load(rstd + g)
    w = tl.load(weight + c).to(tl.float32)
    b = tl.load(bias + c).to(tl.float32)
    scale = r * w
    shift = tl.fma(-m, scale, b)
    xv = tl.load(x + i, mask, 0).to(tl.float32)
    norm = tl.fma(xv, scale, shift).to(tl.bfloat16).to(tl.float32)
    y = norm * tl.sigmoid(norm)
    tl.store(out + i, y, mask)


@lru_cache(maxsize=1)
def _library():
    import fcntl

    compiler = shutil.which("hipcc")
    if compiler is None:
        return None
    source = Path(__file__).with_name("csrc") / "flux2_gn_silu.hip"
    torch_include = Path(torch.__file__).resolve().parent / "include"
    flags = (
        "-std=c++17", "-O3", "-fPIC", "-shared", "--offload-arch=gfx938",
        "-DUSE_ROCM", "-I" + str(torch_include),
    )
    identity = source.read_bytes() + repr((str(Path(compiler).resolve()), torch.__version__, flags)).encode()
    folder = Path.home() / ".cache/hcu_sglang/flux2_gn_silu" / hashlib.sha256(identity).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / "flux2_gn_silu.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not binary.is_file():
            temporary = folder / ("flux2_gn_silu." + str(os.getpid()) + ".so")
            command = [compiler, *flags, str(source), "-o", str(temporary)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            (folder / "build.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError("FLUX.2 GroupNorm HIP build failed: " + result.stderr[-2000:])
            os.replace(temporary, binary)
    lib = ctypes.CDLL(str(binary))
    lib.launch.argtypes = [ctypes.c_int, ctypes.c_int64] + [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_void_p]
    lib.launch.restype = ctypes.c_int
    return lib


def group_norm_silu_hcu(x, weight, bias, groups, eps):
    lib = _library()
    if lib is None:
        raise RuntimeError("hipcc is unavailable")
    batch, channels, height, width = x.shape
    count = batch * groups
    partial = torch.empty((count, 8, 24), device=x.device, dtype=torch.uint8)
    mean_fp32 = torch.empty(count, device=x.device, dtype=torch.float32)
    rstd_fp32 = torch.empty_like(mean_fp32)
    output = torch.empty_like(x)
    with torch.cuda.device(x.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        pointer = lambda tensor: ctypes.c_void_p(tensor.data_ptr())
        error = lib.launch(
            count, ctypes.c_int64(channels // groups * height * width),
            *map(pointer, (x, partial, mean_fp32, rstd_fp32)),
            ctypes.c_float(eps), stream,
        )
        if error:
            raise RuntimeError(f"FLUX.2 GroupNorm HIP launch failed: {error}")
        _apply_silu[(triton.cdiv(x.numel(), 8192),)](
            x, mean_fp32, rstd_fp32, weight, bias, output,
            x.numel(), height * width, channels // groups, 8192, num_warps=8
        )
    return output
