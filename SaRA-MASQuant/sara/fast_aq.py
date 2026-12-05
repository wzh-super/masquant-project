"""Optional NVRTC implementation of the upstream BF16 per-token fake quantizer."""
import ctypes as ct
import ctypes.util
import os
from functools import lru_cache
from pathlib import Path

import torch


def check(status, name):
    if status:
        raise RuntimeError(f"{name} failed with CUDA status {status}")


@lru_cache(maxsize=1)
def kernel():
    import sys
    if os.name == "nt":
        driver = ct.WinDLL("nvcuda.dll")
        candidates = sorted((Path(torch.__file__).parent / "lib").glob("nvrtc64*.dll"))
    else:
        driver = ct.CDLL("libcuda.so.1")
        candidates = [ctypes_path for root in sys.path if root for ctypes_path in
                      Path(root).glob("nvidia/cuda_nvrtc/lib/libnvrtc.so*")]
    name = ct.util.find_library("nvrtc") or next((str(p) for p in candidates if ".alt." not in str(p)), None)
    if not name:
        raise RuntimeError("NVRTC shared library missing")
    rtc = ct.CDLL(name)
    prog = ct.c_void_p()
    source = Path(__file__).with_name("activation.cu").read_bytes()
    check(rtc.nvrtcCreateProgram(ct.byref(prog), source, b"activation.cu", 0, None, None), "nvrtcCreateProgram")
    major, minor = torch.cuda.get_device_capability()
    arch = f"--gpu-architecture=compute_{major}{minor}".encode()
    options = (ct.c_char_p * 2)(arch, b"--fmad=false")
    status = rtc.nvrtcCompileProgram(prog, 2, options)
    if status:
        size = ct.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
        log = ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode())
    size = ct.c_size_t()
    check(rtc.nvrtcGetPTXSize(prog, ct.byref(size)), "nvrtcGetPTXSize")
    code = ct.create_string_buffer(size.value)
    check(rtc.nvrtcGetPTX(prog, code), "nvrtcGetPTX")
    check(rtc.nvrtcDestroyProgram(ct.byref(prog)), "nvrtcDestroyProgram")
    mod, fn = ct.c_void_p(), ct.c_void_p()
    check(driver.cuModuleLoadData(ct.byref(mod), code), "cuModuleLoadData")
    check(driver.cuModuleGetFunction(ct.byref(fn), mod, b"fake_quant"), "cuModuleGetFunction")
    return driver, mod, fn


def fake_quant(x, bits):
    if not x.is_cuda or x.dtype != torch.bfloat16 or bits not in (6, 8):
        raise ValueError("expected a BF16 CUDA tensor and 6 or 8 bits")
    x = x.contiguous()
    y = torch.empty_like(x)
    if not x.numel():
        return y
    driver, _, fn = kernel()
    args = (ct.c_void_p(x.data_ptr()), ct.c_void_p(y.data_ptr()),
            ct.c_int(x.shape[-1]), ct.c_int(2**(bits-1)-1))
    pointers = (ct.c_void_p * 4)(*(ct.addressof(arg) for arg in args))
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    check(driver.cuLaunchKernel(fn, x.numel() // x.shape[-1], 1, 1, 256, 1, 1, 0,
                                stream, pointers, None), "cuLaunchKernel")
    return y


def verify():
    from sara.core import quantizer
    random = torch.Generator(device="cuda").manual_seed(1031)
    checked = 0
    for width in (256, 2048, 11008):
        x = torch.randn((77, width), generator=random, device="cuda", dtype=torch.bfloat16)
        x *= torch.logspace(-8, 3, 77, device="cuda")[:, None]
        x[0].zero_()
        for bits in (6, 8):
            y = fake_quant(x, bits)
            ref = quantizer(bits)(x)
            wrong = (y != ref).sum().item()
            if wrong:
                raise ValueError(f"{wrong} mismatches for width {width}, A{bits}")
            checked += x.numel()
    return checked
