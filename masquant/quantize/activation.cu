// Forward-only BF16 fake quantization with the release's rounding after each operation.
__device__ __forceinline__ unsigned short pack(float x) {
    unsigned u = __float_as_uint(x);
    return (unsigned short)((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
__device__ __forceinline__ float unpack(unsigned short x) {
    return __uint_as_float(((unsigned)x) << 16);
}
__device__ __forceinline__ float bf(float x) { return unpack(pack(x)); }

extern "C" __global__ void fake_quant(const unsigned short* x, unsigned short* y,
                                      int width, int top) {
    const long long row = (long long)blockIdx.x * width;
    extern __shared__ unsigned maxima[];
    unsigned mx = 0;
    // BF16 magnitude bits sort in numeric order, with NaNs above infinity.
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        mx = max(mx, x[row + i] & 0x7fffU);
    maxima[threadIdx.x] = mx;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step >>= 1) {
        if (threadIdx.x < step)
            maxima[threadIdx.x] = max(maxima[threadIdx.x], maxima[threadIdx.x + step]);
        __syncthreads();
    }
    const float scale = fminf(bf(CLIPMAX), fmaxf(bf(CLIPMIN), bf(unpack(maxima[0]) / (float)top)));
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        if (maxima[0] > 0x7f80U || (x[row + i] & 0x7fffU) == 0x7f80U) {
            y[row + i] = 0x7fffU;
            continue;
        }
        float z = bf(unpack(x[row + i]) / scale);
        float q = bf(bf(rintf(z) - z) + z);
        q = fmaxf(0.f, fminf(2.f * top + 1.f, bf(q + (float)top)));
        y[row + i] = pack(bf(q - (float)top) * scale);
    }
}
