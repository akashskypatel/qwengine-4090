#pragma once

// Shared NVFP4 (E2M1) and FP8 (E4M3) device encode/decode primitives across CUDA architectures:
//   - Blackwell (sm_100+ / sm_120a): native hardware cvt.rn.{bf16x2,f16x2}.e2m1x2 and
//     cvt.rn.satfinite.e2m1x2.f32 instructions.
//   - Ada (sm_89): native hardware cvt.rn.f16x2.e4m3x2 + PRMT-based E2M1 LUT codecs.
//   - Ampere (sm_80 / sm_86, e.g. RTX 3090): bit-exact PRMT hardware-byte-permute E2M1 LUT codecs
//     (~1.75 insts/weight for BF16, ~1.25 insts/weight for FP16; zero memory, zero divergence,
//     zero subnormal FTZ hazards) + CUDA FP8 software decode.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace qwengine::kernels {

namespace detail {

__device__ __forceinline__ std::uint32_t prmt_b32(std::uint32_t a, std::uint32_t b,
                                                  std::uint32_t sel) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

} // namespace detail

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

// ------------------------------------------------------------------ E2M1 -> BF16x2 (packed u32)
// Hardware PRMT byte-table decode of 4 E2M1 nibbles (two bytes in low 16 bits of `two_bytes`):
//   mag 0..7 -> BF16 hex:
//     hi bytes: {0x00, 0x3F, 0x3F, 0x3F} (0x3F3F3F00), {0x40, 0x40, 0x40, 0x40} (0x40404040)
//     lo bytes: {0x00, 0x00, 0x80, 0xC0} (0xC0800000), {0x00, 0x40, 0x80, 0xC0} (0xC0804000)
//   sign bit (bit 3 of each selector nibble): prmt(0x80808080, 0x80808080, two_bytes) emits
//     0x80 when sign==0 and 0xFF (sign-extended bit 7) when sign==1; ((s << 7) & 0x80808080)
//     places each sign bit directly into bit 7 of its high byte with zero cross-byte bleed.

__device__ __forceinline__ void bf16x2_from_e2m1x2_pair_sw(std::uint32_t two_bytes,
                                                           std::uint32_t& h0, std::uint32_t& h1) {
    const std::uint32_t sel  = two_bytes & 0x7777u;
    const std::uint32_t lo4  = detail::prmt_b32(0xC0800000u, 0xC0804000u, sel);
    const std::uint32_t hi4m = detail::prmt_b32(0x3F3F3F00u, 0x40404040u, sel);
    const std::uint32_t s4   = detail::prmt_b32(0x80808080u, 0x80808080u, two_bytes);
    const std::uint32_t hi4  = hi4m | ((s4 << 7) & 0x80808080u);
    h0                       = detail::prmt_b32(lo4, hi4, 0x5140u);
    h1                       = detail::prmt_b32(lo4, hi4, 0x7362u);
}

__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2_sw(std::uint32_t byte_val) {
    const std::uint32_t sel = byte_val & 0x77u;
    const std::uint32_t lo  = detail::prmt_b32(0xC0800000u, 0xC0804000u, sel);
    const std::uint32_t him = detail::prmt_b32(0x3F3F3F00u, 0x40404040u, sel);
    const std::uint32_t s   = detail::prmt_b32(0x80808080u, 0x80808080u, byte_val);
    const std::uint32_t hi  = him | ((s << 7) & 0x8080u);
    return detail::prmt_b32(lo, hi, 0x5140u);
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

__device__ __forceinline__ void bf16x2_from_e2m1x2_pair(std::uint32_t b0, std::uint32_t b1,
                                                        std::uint32_t& h0, std::uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    h0 = bf16x2_from_e2m1x2(b0);
    h1 = bf16x2_from_e2m1x2(b1);
#else
    bf16x2_from_e2m1x2_pair_sw((b0 & 0xFFu) | ((b1 & 0xFFu) << 8), h0, h1);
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
    bf16x2_from_e2m1x2_pair_sw(w, b[0], b[1]);
    bf16x2_from_e2m1x2_pair_sw(w >> 16, b[2], b[3]);
#endif
}

// ------------------------------------------------------------------ E2M1 -> FP16x2 (packed u32)
// All 8 IEEE FP16 E2M1 magnitudes have low byte 0x00:
//   hi bytes: {0x00, 0x38, 0x3C, 0x3E} (0x3E3C3800), {0x40, 0x42, 0x44, 0x46} (0x46444240).

__device__ __forceinline__ void f16x2_from_e2m1x2_pair_sw(std::uint32_t two_bytes,
                                                          std::uint32_t& h0, std::uint32_t& h1) {
    const std::uint32_t sel = two_bytes & 0x7777u;
    const std::uint32_t him = detail::prmt_b32(0x3E3C3800u, 0x46444240u, sel);
    const std::uint32_t s   = detail::prmt_b32(0x80808080u, 0x80808080u, two_bytes);
    const std::uint32_t hi  = him | ((s << 7) & 0x80808080u);
    h0                      = detail::prmt_b32(0u, hi, 0x5040u);
    h1                      = detail::prmt_b32(0u, hi, 0x7060u);
}

__device__ __forceinline__ std::uint32_t f16x2_from_e2m1x2_sw(std::uint32_t byte_val) {
    const std::uint32_t sel = byte_val & 0x77u;
    const std::uint32_t him = detail::prmt_b32(0x3E3C3800u, 0x46444240u, sel);
    const std::uint32_t s   = detail::prmt_b32(0x80808080u, 0x80808080u, byte_val);
    const std::uint32_t hi  = him | ((s << 7) & 0x8080u);
    return detail::prmt_b32(0u, hi, 0x5040u);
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
