#pragma once

// Minimal native ARM64 NEON shim for libobs inline vec3/vec4 headers.
// Avoids bundling external simde while preserving exact 16-byte __m128 layout.
#include <arm_neon.h>
#include <cstdint>

typedef float32x4_t __m128;

#ifndef _MM_SHUFFLE
#define _MM_SHUFFLE(z, y, x, w) (((z) << 6) | ((y) << 4) | ((x) << 2) | (w))
#endif

static inline __m128 _mm_setzero_ps(void) {
    return vdupq_n_f32(0.0f);
}

static inline __m128 _mm_set1_ps(float x) {
    return vdupq_n_f32(x);
}

static inline __m128 _mm_set_ps(float w, float z, float y, float x) {
    float arr[4] = {x, y, z, w};
    return vld1q_f32(arr);
}

static inline __m128 _mm_add_ps(__m128 a, __m128 b) {
    return vaddq_f32(a, b);
}

static inline __m128 _mm_sub_ps(__m128 a, __m128 b) {
    return vsubq_f32(a, b);
}

static inline __m128 _mm_mul_ps(__m128 a, __m128 b) {
    return vmulq_f32(a, b);
}

static inline __m128 _mm_div_ps(__m128 a, __m128 b) {
    return vdivq_f32(a, b);
}

static inline __m128 _mm_min_ps(__m128 a, __m128 b) {
    return vminq_f32(a, b);
}

static inline __m128 _mm_max_ps(__m128 a, __m128 b) {
    return vmaxq_f32(a, b);
}

static inline __m128 _mm_movehl_ps(__m128 a, __m128 b) {
    float32x2_t lo = vget_high_f32(b);
    float32x2_t hi = vget_high_f32(a);
    return vcombine_f32(lo, hi);
}

static inline __m128 _mm_shuffle_ps(__m128 a, __m128 b, int imm) {
    float af[4];
    float bf[4];
    vst1q_f32(af, a);
    vst1q_f32(bf, b);
    float out[4] = {
        af[(imm >> 0) & 3],
        af[(imm >> 2) & 3],
        bf[(imm >> 4) & 3],
        bf[(imm >> 6) & 3],
    };
    return vld1q_f32(out);
}
