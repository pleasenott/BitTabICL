// Track C (v3): Zero-Spill 2-Row Tiled AVX2 2-bit-Packed Ternary ({-1, 0, +1}) LUT BitLinear Kernel.
//
// Engineering optimizations vs v1/v2:
//   1. Exact 2-bit-per-weight packing (4 weights/byte -> 16x smaller than FP32, 8x smaller than FP16).
//   2. Zero heap allocation per forward pass via thread-safe reusable scratch buffer.
//   3. Zero-spill 2-row M-tiling tuned strictly for AVX2's 16 YMM registers (cuts packed weight bandwidth 2x
//      without spilling accumulators to stack).
//   4. Multiply-free inner loop: pure AVX2 vpshufb + int16/int32 adds.
//
// Compile:
//   g++ -O3 -mavx2 -mfma -fopenmp -shared -fPIC bitlinear_avx2.cpp -o libbitlinear_avx2.so

#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

void pack_ternary_avx2(
    const int8_t* w_ternary,
    uint8_t* w_packed,
    int N,
    int K
) {
    auto encode = [](int8_t v) -> uint8_t {
        if (v > 0) return 1;
        if (v < 0) return 2;
        return 0;
    };
    const int n_tiles = N / 32;
    const int k_groups = K / 4;
    #pragma omp parallel for schedule(static)
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int n_base = nt * 32;
        uint8_t* tile_dst = w_packed + static_cast<size_t>(nt) * k_groups * 32;
        for (int kg = 0; kg < k_groups; ++kg) {
            const int k_base = kg * 4;
            uint8_t* dst = tile_dst + static_cast<size_t>(kg) * 32;
            for (int i = 0; i < 32; ++i) {
                const int8_t* row = w_ternary + static_cast<size_t>(n_base + i) * K + k_base;
                uint8_t lo = encode(row[0]) | (encode(row[1]) << 2);
                uint8_t hi = encode(row[2]) | (encode(row[3]) << 2);
                dst[i] = lo | (hi << 4);
            }
        }
    }
}

static inline void build_pair_lut_int16(int16_t x0, int16_t x1, uint8_t* lut_lo, uint8_t* lut_hi) {
    const int16_t vals[16] = {
        0,
        x0,
        static_cast<int16_t>(-x0),
        0,
        x1,
        static_cast<int16_t>(x0 + x1),
        static_cast<int16_t>(-x0 + x1),
        0,
        static_cast<int16_t>(-x1),
        static_cast<int16_t>(x0 - x1),
        static_cast<int16_t>(-x0 - x1),
        0,
        0, 0, 0, 0
    };
    for (int i = 0; i < 16; ++i) {
        uint16_t u = static_cast<uint16_t>(vals[i]);
        lut_lo[i] = static_cast<uint8_t>(u & 0xFF);
        lut_hi[i] = static_cast<uint8_t>((u >> 8) & 0xFF);
    }
}

static inline void store_32_outputs(
    __m256i acc0, __m256i acc1, __m256i acc2, __m256i acc3,
    float x_scale, const float* w_scales, const float* bias, float* y_dst
) {
    const __m256 xs = _mm256_set1_ps(x_scale);
    __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(xs, _mm256_loadu_ps(w_scales + 0)));
    __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(xs, _mm256_loadu_ps(w_scales + 8)));
    __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc2), _mm256_mul_ps(xs, _mm256_loadu_ps(w_scales + 16)));
    __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(acc3), _mm256_mul_ps(xs, _mm256_loadu_ps(w_scales + 24)));
    if (bias != nullptr) {
        f0 = _mm256_add_ps(f0, _mm256_loadu_ps(bias + 0));
        f1 = _mm256_add_ps(f1, _mm256_loadu_ps(bias + 8));
        f2 = _mm256_add_ps(f2, _mm256_loadu_ps(bias + 16));
        f3 = _mm256_add_ps(f3, _mm256_loadu_ps(bias + 24));
    }
    _mm256_storeu_ps(y_dst + 0, f0);
    _mm256_storeu_ps(y_dst + 8, f1);
    _mm256_storeu_ps(y_dst + 16, f2);
    _mm256_storeu_ps(y_dst + 24, f3);
}

#define ACCUM_PAIR(IDX, ROW_LO, ROW_HI, PAIR_IDX, S16_LO, S16_HI)                          \
    do {                                                                                   \
        __m256i _tlo = _mm256_broadcastsi128_si256(                                        \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>((ROW_LO) + (PAIR_IDX) * 16)));\
        __m256i _thi = _mm256_broadcastsi128_si256(                                        \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>((ROW_HI) + (PAIR_IDX) * 16)));\
        __m256i _rlo = _mm256_shuffle_epi8(_tlo, (IDX));                                   \
        __m256i _rhi = _mm256_shuffle_epi8(_thi, (IDX));                                   \
        (S16_LO) = _mm256_add_epi16((S16_LO), _mm256_unpacklo_epi8(_rlo, _rhi));           \
        (S16_HI) = _mm256_add_epi16((S16_HI), _mm256_unpackhi_epi8(_rlo, _rhi));           \
    } while (0)

#define FLUSH_S16_TO_I32(S16_LO, S16_HI, A0, A1, A2, A3)                                   \
    do {                                                                                   \
        (A0) = _mm256_add_epi32((A0), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(S16_LO)));      \
        (A1) = _mm256_add_epi32((A1), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(S16_HI)));      \
        (A2) = _mm256_add_epi32((A2), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(S16_LO, 1))); \
        (A3) = _mm256_add_epi32((A3), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(S16_HI, 1))); \
    } while (0)

void bitlinear_avx2_forward(
    const float* X_fp32,
    const uint8_t* w_packed,
    const float* w_scales,
    const float* bias,
    float* Y_fp32,
    int M,
    int N,
    int K,
    float fixed_x_absmax
) {
    const int n_tiles = N / 32;
    const int k_groups = K / 4;
    const int k_pairs = K / 2;
    const size_t row_lut_stride = static_cast<size_t>(k_pairs) * 16;

    // Reusable scratch buffers on calling thread (pass raw pointers into OpenMP regions!)
    static thread_local std::vector<float> x_scales;
    static thread_local std::vector<uint8_t> all_lut_lo;
    static thread_local std::vector<uint8_t> all_lut_hi;
    if (x_scales.size() < static_cast<size_t>(M)) x_scales.resize(M);
    const size_t need_lut = static_cast<size_t>(M) * row_lut_stride;
    if (all_lut_lo.size() < need_lut) {
        all_lut_lo.resize(need_lut);
        all_lut_hi.resize(need_lut);
    }
    float* xs_ptr = x_scales.data();
    uint8_t* lo_ptr = all_lut_lo.data();
    uint8_t* hi_ptr = all_lut_hi.data();

    #pragma omp parallel for schedule(static) if(M >= 16)
    for (int m = 0; m < M; ++m) {
        const float* x_row = X_fp32 + static_cast<size_t>(m) * K;
        float absmax = fixed_x_absmax;
        if (absmax <= 0.0f) {
            absmax = 1e-5f;
            for (int k = 0; k < K; ++k) {
                float a = std::fabs(x_row[k]);
                if (a > absmax) absmax = a;
            }
        }
        const float scale = absmax / 127.0f;
        const float inv_scale = 127.0f / absmax;
        xs_ptr[m] = scale;

        uint8_t* row_lo = lo_ptr + static_cast<size_t>(m) * row_lut_stride;
        uint8_t* row_hi = hi_ptr + static_cast<size_t>(m) * row_lut_stride;
        for (int p = 0; p < k_pairs; ++p) {
            float v0 = x_row[2 * p] * inv_scale;
            float v1 = x_row[2 * p + 1] * inv_scale;
            int16_t q0 = static_cast<int16_t>(std::nearbyint(std::fmax(-127.0f, std::fmin(127.0f, v0))));
            int16_t q1 = static_cast<int16_t>(std::nearbyint(std::fmax(-127.0f, std::fmin(127.0f, v1))));
            build_pair_lut_int16(q0, q1, row_lo + p * 16, row_hi + p * 16);
        }
    }

    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const int m_pairs = M / 2;

    // Zero-spill 2-row M-tiled main loop (fits cleanly in 16 AVX2 YMM registers)
    if (m_pairs > 0) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int mp = 0; mp < m_pairs; ++mp) {
            for (int nt = 0; nt < n_tiles; ++nt) {
                const int m0 = mp * 2;
                const uint8_t* rlo0 = lo_ptr + static_cast<size_t>(m0) * row_lut_stride;
                const uint8_t* rhi0 = hi_ptr + static_cast<size_t>(m0) * row_lut_stride;
                const uint8_t* rlo1 = lo_ptr + static_cast<size_t>(m0 + 1) * row_lut_stride;
                const uint8_t* rhi1 = hi_ptr + static_cast<size_t>(m0 + 1) * row_lut_stride;
                const uint8_t* tile_w = w_packed + static_cast<size_t>(nt) * k_groups * 32;

                __m256i a0_0 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256(), a0_2 = _mm256_setzero_si256(), a0_3 = _mm256_setzero_si256();
                __m256i a1_0 = _mm256_setzero_si256(), a1_1 = _mm256_setzero_si256(), a1_2 = _mm256_setzero_si256(), a1_3 = _mm256_setzero_si256();

                for (int kg_outer = 0; kg_outer < k_groups; kg_outer += 32) {
                    const int kg_end = (kg_outer + 32 < k_groups) ? (kg_outer + 32) : k_groups;
                    __m256i s0_lo = _mm256_setzero_si256(), s0_hi = _mm256_setzero_si256();
                    __m256i s1_lo = _mm256_setzero_si256(), s1_hi = _mm256_setzero_si256();

                    for (int kg = kg_outer; kg < kg_end; ++kg) {
                        __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_w + kg * 32));
                        __m256i idx0 = _mm256_and_si256(wb, mask_lo);
                        __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);
                        const int p0 = kg * 2;
                        const int p1 = p0 + 1;

                        ACCUM_PAIR(idx0, rlo0, rhi0, p0, s0_lo, s0_hi);
                        ACCUM_PAIR(idx1, rlo0, rhi0, p1, s0_lo, s0_hi);
                        ACCUM_PAIR(idx0, rlo1, rhi1, p0, s1_lo, s1_hi);
                        ACCUM_PAIR(idx1, rlo1, rhi1, p1, s1_lo, s1_hi);
                    }
                    FLUSH_S16_TO_I32(s0_lo, s0_hi, a0_0, a0_1, a0_2, a0_3);
                    FLUSH_S16_TO_I32(s1_lo, s1_hi, a1_0, a1_1, a1_2, a1_3);
                }

                const int n_base = nt * 32;
                const float* ws = w_scales + n_base;
                const float* bp = (bias != nullptr) ? (bias + n_base) : nullptr;
                store_32_outputs(a0_0, a0_1, a0_2, a0_3, xs_ptr[m0], ws, bp, Y_fp32 + static_cast<size_t>(m0) * N + n_base);
                store_32_outputs(a1_0, a1_1, a1_2, a1_3, xs_ptr[m0 + 1], ws, bp, Y_fp32 + static_cast<size_t>(m0 + 1) * N + n_base);
            }
        }
    }

    // Odd tail row (if M is odd, including M=1)
    if (M & 1) {
        const int m = M - 1;
        const uint8_t* row_lo = lo_ptr + static_cast<size_t>(m) * row_lut_stride;
        const uint8_t* row_hi = hi_ptr + static_cast<size_t>(m) * row_lut_stride;
        #pragma omp parallel for schedule(static) if(n_tiles >= 16)
        for (int nt = 0; nt < n_tiles; ++nt) {
            const uint8_t* tile_w = w_packed + static_cast<size_t>(nt) * k_groups * 32;
            __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
            for (int kg_outer = 0; kg_outer < k_groups; kg_outer += 32) {
                const int kg_end = (kg_outer + 32 < k_groups) ? (kg_outer + 32) : k_groups;
                __m256i s16_lo = _mm256_setzero_si256(), s16_hi = _mm256_setzero_si256();
                for (int kg = kg_outer; kg < kg_end; ++kg) {
                    __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile_w + kg * 32));
                    __m256i idx0 = _mm256_and_si256(wb, mask_lo);
                    __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);
                    ACCUM_PAIR(idx0, row_lo, row_hi, kg * 2, s16_lo, s16_hi);
                    ACCUM_PAIR(idx1, row_lo, row_hi, kg * 2 + 1, s16_lo, s16_hi);
                }
                FLUSH_S16_TO_I32(s16_lo, s16_hi, acc0, acc1, acc2, acc3);
            }
            const int n_base = nt * 32;
            const float* ws = w_scales + n_base;
            const float* bp = (bias != nullptr) ? (bias + n_base) : nullptr;
            store_32_outputs(acc0, acc1, acc2, acc3, xs_ptr[m], ws, bp, Y_fp32 + static_cast<size_t>(m) * N + n_base);
        }
    }
}

}  // extern "C"
