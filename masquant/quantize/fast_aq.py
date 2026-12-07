"""Linux NVRTC implementation of inference-time BF16 per-token activation quantization."""
import ctypes as ct
import ctypes.util
from functools import lru_cache
from pathlib import Path
import sys

import torch

from .quantizer import CLIPMIN, CLIPMAX, FAST_AQ_BITS, UniformAffineQuantizer


def _check(status, operation):
    if status:
        raise RuntimeError(f"FAST_AQ {operation} failed with CUDA status {status}")


def _compile(device):
    candidates = (str(path) for root in sys.path for path in
                  Path(root).glob("nvidia/cuda_nvrtc/lib/libnvrtc.so*") if ".alt." not in path.name)
    library = next(candidates, None) or ct.util.find_library("nvrtc")
    if not library:
        raise RuntimeError("FAST_AQ requires libnvrtc")
    rtc = ct.CDLL(library)
    program = ct.c_void_p()
    source = Path(__file__).with_name("activation.cu").read_bytes()
    _check(rtc.nvrtcCreateProgram(ct.byref(program), source, b"activation.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        major, minor = torch.cuda.get_device_capability(device)
        flags = [f"--gpu-architecture=compute_{major}{minor}", "--fmad=false",
                 f"-DCLIPMIN={CLIPMIN}f", f"-DCLIPMAX={CLIPMAX}f"]
        options = (ct.c_char_p * len(flags))(*(flag.encode() for flag in flags))
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(program, len(options), options):
            _check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
            log = ct.create_string_buffer(size.value)
            _check(rtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(f"FAST_AQ compilation failed: {log.value.decode()}")
        _check(rtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
        ptx = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
        return ptx
    finally:
        _check(rtc.nvrtcDestroyProgram(ct.byref(program)), "nvrtcDestroyProgram")


def _launch(driver, function, x, bits):
    x = x.contiguous()
    y = torch.empty_like(x)
    if x.numel():
        args = (ct.c_void_p(x.data_ptr()), ct.c_void_p(y.data_ptr()),
                ct.c_int(x.shape[-1]), ct.c_int(2**(bits - 1) - 1))
        pointers = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        stream = ct.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        threads = 256
        _check(driver.cuLaunchKernel(function, x.numel() // x.shape[-1], 1, 1,
                                     threads, 1, 1, threads * ct.sizeof(ct.c_uint),
                                     stream, pointers, None), "cuLaunchKernel")
    return y


@lru_cache(maxsize=None)
def _verified_kernel(device):
    driver = ct.CDLL("libcuda.so.1")
    module, function = ct.c_void_p(), ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), _compile(device)), "cuModuleLoadData")
    _check(driver.cuModuleGetFunction(ct.byref(function), module, b"fake_quant"), "cuModuleGetFunction")
    rng = torch.Generator(device=device).manual_seed(1031)
    # 3B prefill and MLP input, and a single 7B decoder token.
    for rows, width in ((743, 2048), (17, 11008), (1, 3584)):
        x = torch.randn((1, rows, width), device=device, dtype=torch.bfloat16, generator=rng)
        if rows > 1:
            x *= torch.logspace(-8, 7, rows, device=device)[:, None]
            x[:, 0].zero_()
        for bits in FAST_AQ_BITS:
            ref = UniformAffineQuantizer(n_bits=bits, symmetric=True, dynamic_method="per_token")
            ref.per_token_dynamic_calibration(x)
            expected = ref.fake_quant(x, ref.scale, ref.round_zero_point)
            actual = _launch(driver, function, x, bits)
            wrong = (actual.view(torch.int16) != expected.view(torch.int16)).sum().item()
            if wrong:
                raise RuntimeError(f"FAST_AQ A{bits} differs from PyTorch at {wrong} elements of {tuple(x.shape)}")
    return driver, function


def fake_quant(x, bits):
    if not x.is_cuda or x.dtype != torch.bfloat16 or bits not in FAST_AQ_BITS:
        raise ValueError("FAST_AQ requires BF16 CUDA activations and 6 or 8 bits")
    with torch.cuda.device(x.device):
        return _launch(*_verified_kernel(x.device), x, bits)
