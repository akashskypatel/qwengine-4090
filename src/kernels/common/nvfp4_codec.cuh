#pragma once

// Shared NVFP4 (E2M1) and FP8 (E4M3) device encode/decode primitives across CUDA architectures:
//   - Blackwell (sm_100+ / sm_120a): native hardware cvt.rn.{bf16x2,f16x2}.e2m1x2 and
//     cvt.rn.satfinite.e2m1x2.f32 instructions.
//   - Ada (sm_89): native hardware cvt.rn.f16x2.e4m3x2 + bit-exact SWAR E2M1 codecs.
//   - Ampere (sm_80 / sm_86, e.g. RTX 3090): bit-exact SWAR E2M1 codecs (zero memory, zero
//     divergence, zero subnormal FTZ hazards) + CUDA FP8 software decode.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace qwengine::kernels {

// ------------------------------------------------------------------ E4M3x2 -> FP16x2 (packed u32)

__device__ __forceinline__ std::uint32_t f16x2_from_e4m3x2_sw(std::uint16_t v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    return static_cast<std::uint32_t>(h.x) | (static_cast<std::uint32_t>(h.y) << 16);
}

__device__ __forceinline__ std::uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    std::uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
#else
    return f16x2_from_e4m3x2_sw(v);
#endif
}

// ------------------------------------------------------------------ E2M1x2 -> BF16x2 (packed u32)
// Bit-exact SWAR decode of two 4-bit E2M1 nibbles (low nibble -> low BF16, high nibble -> high BF16).
// Magnitude mapping (mag = nib & 7):
//   0 -> 0x0000 (0.0)
//   1 -> 0x3F00 (0.5)
//   2..7 -> 0x3F00 + (mag << 6)  (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
// Sign bit (nib & 8) -> bit 15 (0x8000), preserving -0.0 (nibble 0x8 -> 0x8000).
// Max lane 0 output is 0x40C0 (bit 15 = 0), so both 16-bit lanes never carry into each other.

__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2_sw(std::uint32_t byte_val) {
    const std::uint32_t u       = (byte_val & 0x0Fu) | ((byte_val & 0xF0u) << 12);
    const std::uint32_t sign    = (u & 0x00080008u) << 12;
    const std::uint32_t mag     = u & 0x00070007u;
    const std::uint32_t nz      = (mag + 0x00070007u) & 0x00080008u;
    const std::uint32_t ge2     = ((mag >> 1) | (mag >> 2)) & 0x00010001u;
    const std::uint32_t mag_adj = (mag & 0x00060006u) | (mag & ge2);
    return sign | (nz * 0x07E0u + (mag_adj << 6));
}

__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2(std::uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t r;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.u8.u32 b0, %1;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(r)
        : "r"(byte_val));
    return r;
#else
    return bf16x2_from_e2m1x2_sw(byte_val);
#endif
}

__device__ __forceinline__ void bf16x2_from_e2m1x4(std::uint32_t w, std::uint32_t (&b)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
#else
    b[0] = bf16x2_from_e2m1x2_sw(w & 0xFFu);
    b[1] = bf16x2_from_e2m1x2_sw((w >> 8) & 0xFFu);
    b[2] = bf16x2_from_e2m1x2_sw((w >> 16) & 0xFFu);
    b[3] = bf16x2_from_e2m1x2_sw((w >> 24) & 0xFFu);
#endif
}

// ------------------------------------------------------------------ E2M1x2 -> FP16x2 (packed u32)
// Identical SWAR decode targeting IEEE FP16 (bias 15):
//   0 -> 0x0000 (0.0)
//   1 -> 0x3800 (0.5)
//   2..7 -> 0x3800 + (mag << 9)  (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
// Max lane 0 output is 0x4600 (bit 15 = 0), so no carry occurs between lanes.

__device__ __forceinline__ std::uint32_t f16x2_from_e2m1x2_sw(std::uint32_t byte_val) {
    const std::uint32_t u       = (byte_val & 0x0Fu) | ((byte_val & 0xF0u) << 12);
    const std::uint32_t sign    = (u & 0x00080008u) << 12;
    const std::uint32_t mag     = u & 0x00070007u;
    const std::uint32_t nz      = (mag + 0x00070007u) & 0x00080008u;
    const std::uint32_t ge2     = ((mag >> 1) | (mag >> 2)) & 0x00010001u;
    const std::uint32_t mag_adj = (mag & 0x00060006u) | (mag & ge2);
    return sign | (nz * 0x0700u + (mag_adj << 9));
}

__device__ __forceinline__ __half2 half2_from_e2m1x2(std::uint8_t byte_val) {
    std::uint32_t bits;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.u8.u32 b0, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(bits)
        : "r"(static_cast<std::uint32_t>(byte_val)));
#else
    bits = f16x2_from_e2m1x2_sw(static_cast<std::uint32_t>(byte_val));
#endif
    return *reinterpret_cast<const __half2*>(&bits);
}

// ------------------------------------------------------------------ FP32x2 -> E2M1x2 (RN, satfinite)
// Exact round-to-nearest-even saturated quantization to E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
//   midpoints: 0.25 (tie->0), 0.75 (tie->2), 1.25 (tie->2), 1.75 (tie->4),
//              2.5  (tie->4), 3.5  (tie->6), 5.0  (tie->6).

__device__ __forceinline__ std::uint8_t quant_e2m1_scalar_sw(float x) {
    const std::uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a            = fabsf(x);
    const std::uint32_t mag  = static_cast<std::uint32_t>(a > 0.25f) +
                               static_cast<std::uint32_t>(a >= 0.75f) +
                               static_cast<std::uint32_t>(a > 1.25f) +
                               static_cast<std::uint32_t>(a >= 1.75f) +
                               static_cast<std::uint32_t>(a > 2.5f) +
                               static_cast<std::uint32_t>(a >= 3.5f) +
                               static_cast<std::uint32_t>(a > 5.0f);
    return static_cast<std::uint8_t>(sign | mag);
}

__device__ __forceinline__ std::uint8_t quant_e2m1_pair_sw(float lo, float hi) {
    return static_cast<std::uint8_t>(quant_e2m1_scalar_sw(lo) | (quant_e2m1_scalar_sw(hi) << 4));
}

__device__ __forceinline__ std::uint8_t quant_e2m1_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(packed & 0xffu);
#else
    return quant_e2m1_pair_sw(lo, hi);
#endif
}

} // namespace qwengine::kernels
