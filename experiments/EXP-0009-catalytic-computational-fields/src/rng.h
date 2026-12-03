#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "c3f_shared_types.h"

namespace c3f {

// Exact upstream cubff@f212e849 SplitMix64 (common_language.h:131-136)
inline uint64_t splitmix64(uint64_t seed) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Exact upstream cubff@f212e849 seed_fn(x) (common_language.h:367-369)
inline uint64_t cubff_seed_fn(uint64_t base_seed, uint64_t x) {
    return splitmix64(splitmix64(base_seed) ^ splitmix64(x));
}

// Exact Philox-4x32-10 (Salmon et al. 2011)
struct Philox4x32Out {
    uint32_t v[4];
};

inline Philox4x32Out philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                   uint32_t k0, uint32_t k1) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
        uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += W0;
        k1 += W1;
    }
    return {{c0, c1, c2, c3}};
}

inline Philox4x32Out philox_domain(uint64_t seed, uint64_t epoch, uint32_t phase,
                                   uint32_t cell_or_pair_id, uint32_t purpose,
                                   uint32_t op_or_byte_idx) {
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(epoch & 0xFFFFFFFFULL);
    uint32_t c1 = (static_cast<uint32_t>((epoch >> 32) & 0xFFFFFFULL) << 8) | (phase & 0xFFu);
    uint32_t c2 = cell_or_pair_id;
    uint32_t c3 = ((purpose & 0xFFFFu) << 16) | (op_or_byte_idx & 0xFFFFu);
    return philox4x32_10(c0, c1, c2, c3, k0, k1);
}

inline float u32_to_unit_float(uint32_t x) {
    // [0, 1) with 24-bit precision
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

inline float u32_to_signed_float(uint32_t x) {
    // [-1, 1)
    return u32_to_unit_float(x) * 2.0f - 1.0f;
}

// IEEE-754 float32 <-> float16 deterministic conversion (round-to-nearest-even)
inline uint16_t float32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;

    if (exp == 128) { // Inf or NaN
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (exp < -14) {
        // Subnormal
        uint32_t shift = static_cast<uint32_t>(-14 - exp);
        uint32_t m = (mant | 0x800000u) >> (shift + 13);
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp += 0x400u;
        }
    }
    return static_cast<uint16_t>(sign | h_exp | h_mant);
}

inline float fp16_to_float32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // Subnormal
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Compute spectral norm ||U V^T||_2 via power iteration (exact for rank-4 16x16)
inline double spectral_norm_uvt(const double U[16][4], const double V[16][4]) {
    double M[16][16] = {};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            double s = 0.0;
            for (int r = 0; r < 4; ++r) s += U[i][r] * V[j][r];
            M[i][j] = s;
        }
    }
    double x[16];
    for (int i = 0; i < 16; ++i) x[i] = 1.0 / 4.0;
    double norm = 0.0;
    for (int iter = 0; iter < 60; ++iter) {
        double y[16] = {};
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) y[i] += M[i][j] * x[j];
        }
        double z[16] = {};
        for (int j = 0; j < 16; ++j) {
            for (int i = 0; i < 16; ++i) z[j] += M[i][j] * y[i];
        }
        double n2 = 0.0;
        for (int i = 0; i < 16; ++i) n2 += z[i] * z[i];
        if (n2 < 1e-30) return 0.0;
        double n = std::sqrt(n2);
        for (int i = 0; i < 16; ++i) x[i] = z[i] / n;
        double yn2 = 0.0;
        for (int i = 0; i < 16; ++i) yn2 += y[i] * y[i];
        norm = std::sqrt(yn2);
    }
    return norm;
}

// Generate deterministic FP16 operator bank (8 ops, QR-orthonormalized, ||UV^T||_2 <= 0.5 post-FP16)
inline void generate_f3_operator_bank(uint64_t root_seed,
                                      std::array<F3BankOpFP16, kF3BankOps>& bank_fp16,
                                      std::vector<float>& bank_fp32,
                                      std::array<double, kF3BankOps>* out_post_quant_sigma = nullptr) {
    bank_fp32.resize(kF3BankOps * kF3OpFloats, 0.0f);
    constexpr double kTwoPi = 6.28318530717958647692;

    for (uint32_t b = 0; b < kF3BankOps; ++b) {
        double U[16][4];
        double V[16][4];
        auto fill_normal = [&](double mat[16][4], uint32_t mat_tag) {
            uint32_t idx = 0;
            for (int i = 0; i < 16; ++i) {
                for (int r = 0; r < 4; r += 2) {
                    auto o = philox_domain(root_seed, 0, b, mat_tag, PURPOSE_BANK_GEN, idx++);
                    double u1 = (static_cast<double>(o.v[0]) + 0.5) / 4294967296.0;
                    double u2 = (static_cast<double>(o.v[1]) + 0.5) / 4294967296.0;
                    double rad = std::sqrt(-2.0 * std::log(u1));
                    mat[i][r] = rad * std::cos(kTwoPi * u2);
                    mat[i][r + 1] = rad * std::sin(kTwoPi * u2);
                }
            }
            // Modified Gram-Schmidt QR on columns
            for (int c = 0; c < 4; ++c) {
                for (int prev = 0; prev < c; ++prev) {
                    double dot = 0.0;
                    for (int i = 0; i < 16; ++i) dot += mat[i][c] * mat[i][prev];
                    for (int i = 0; i < 16; ++i) mat[i][c] -= dot * mat[i][prev];
                }
                double n2 = 0.0;
                for (int i = 0; i < 16; ++i) n2 += mat[i][c] * mat[i][c];
                double inv_n = (n2 > 1e-18) ? (1.0 / std::sqrt(n2)) : 0.0;
                for (int i = 0; i < 16; ++i) mat[i][c] *= inv_n;
            }
        };

        fill_normal(U, 0);
        fill_normal(V, 1);

        // Scale to spectral norm <= 0.5 after FP16 quantization
        double scale = std::sqrt(0.4995);
        double sigma = 1.0;
        for (int attempt = 0; attempt < 8; ++attempt) {
            double Uq[16][4], Vq[16][4];
            for (int i = 0; i < 16; ++i) {
                for (int r = 0; r < 4; ++r) {
                    uint16_t hu = float32_to_fp16(static_cast<float>(U[i][r] * scale));
                    uint16_t hv = float32_to_fp16(static_cast<float>(V[i][r] * scale));
                    bank_fp16[b].U[i * 4 + r] = hu;
                    bank_fp16[b].V[i * 4 + r] = hv;
                    Uq[i][r] = static_cast<double>(fp16_to_float32(hu));
                    Vq[i][r] = static_cast<double>(fp16_to_float32(hv));
                }
            }
            sigma = spectral_norm_uvt(Uq, Vq);
            if (sigma <= 0.5) break;
            scale *= std::sqrt(0.499 / sigma);
        }

        for (int i = 0; i < 16; ++i) bank_fp16[b].b[i] = 0;
        bank_fp16[b].meta[0] = b;
        bank_fp16[b].meta[1] = static_cast<uint32_t>(root_seed & 0xFFFFFFFFULL);
        bank_fp16[b].meta[2] = static_cast<uint32_t>(sigma * 1e6);
        bank_fp16[b].meta[3] = 0;

        if (out_post_quant_sigma) (*out_post_quant_sigma)[b] = sigma;

        // Decode to FP32 flat layout: [U(64), V(64), b(16)]
        float* dst = bank_fp32.data() + b * kF3OpFloats;
        for (int k = 0; k < 64; ++k) dst[k] = fp16_to_float32(bank_fp16[b].U[k]);
        for (int k = 0; k < 64; ++k) dst[64 + k] = fp16_to_float32(bank_fp16[b].V[k]);
        for (int k = 0; k < 16; ++k) dst[128 + k] = fp16_to_float32(bank_fp16[b].b[k]);
    }
}

// FNV-1a 64-bit hash for fast deterministic state comparison
inline uint64_t fnv1a_64(const void* ptr, size_t len) {
    const uint8_t* data = static_cast<const uint8_t*>(ptr);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace c3f
