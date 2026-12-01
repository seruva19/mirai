// Block-scaled E4M3 weights and BF16 inputs, inspired by
// https://arxiv.org/abs/2606.10493. The result uses FP32 accumulation.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MIRAI_AVX512 __attribute__((target("avx512f,fma")))
#else
#define MIRAI_AVX512
#endif

namespace {
float lookup[256];
std::once_flag initialized;

void init_lookup() {
    for (int c = 0; c < 256; ++c) {
        const int magnitude = c & 127, exponent = magnitude >> 3, mantissa = magnitude & 7;
        float value = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
            : exponent == 15 && mantissa == 7 ? std::numeric_limits<float>::quiet_NaN()
            : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
        lookup[c] = (c & 128) ? -value : value;
    }
}

float bf16(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float round_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    bits &= 0xffff0000U;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
}

extern "C" int mirai_fp8_avx512_supported() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

// The caller validates contiguous [M,K] BF16, [K,N] bytes, and
// [ceil(K/128),ceil(N/128)] FP32 scale buffers.
extern "C" MIRAI_AVX512 int mirai_fp8_avx512_matmul(
    const uint16_t* x, const uint8_t* codes, const float* scales, float* out,
    int64_t m, int64_t k_size, int64_t n_size) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    std::call_once(initialized, init_lookup);
    const int64_t scale_cols = (n_size + 127) / 128;
    for (int64_t row = 0; row < m; ++row) {
        int64_t col = 0;
        for (; col + 16 <= n_size; col += 16) {
            __m512 sum = _mm512_setzero_ps();
            for (int64_t k = 0; k < k_size; ++k) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + k * n_size + col));
                const __m512i indices = _mm512_cvtepu8_epi32(raw);
                const __m512 values = _mm512_i32gather_ps(indices, lookup, 4);
                const float scale = scales[(k / 128) * scale_cols + col / 128];
                const __m512 weight = _mm512_mul_ps(values, _mm512_set1_ps(scale));
                const __m512i bits = _mm512_castps_si512(weight);
                const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
                const __m512i rounded = _mm512_and_si512(
                    _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb)),
                    _mm512_set1_epi32(static_cast<int>(0xffff0000U)));
                sum = _mm512_fmadd_ps(_mm512_set1_ps(bf16(x[row * k_size + k])),
                                      _mm512_castsi512_ps(rounded), sum);
            }
            _mm512_storeu_ps(out + row * n_size + col, sum);
        }
        for (; col < n_size; ++col) {
            float sum = 0.0f;
            for (int64_t k = 0; k < k_size; ++k) {
                sum = std::fma(bf16(x[row * k_size + k]),
                               round_bf16(lookup[codes[k * n_size + col]] *
                                          scales[(k / 128) * scale_cols + col / 128]), sum);
            }
            out[row * n_size + col] = sum;
        }
    }
    return 0;
#else
    (void)x; (void)codes; (void)scales; (void)out; (void)m; (void)k_size; (void)n_size;
    return -1;
#endif
}
