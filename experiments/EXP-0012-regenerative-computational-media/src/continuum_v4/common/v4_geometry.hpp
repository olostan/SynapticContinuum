#pragma once
// SynapticContinuum V4 — GeometryProfile (C4), fixture loaders, and SHA-256 helper.
// Host-only file/IO helpers; pure C++17/20, ZERO external deps (no zlib/OpenSSL).

#include "v4_types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace v4 {

// ---------------------------------------------------------------------------
// Minimal portable SHA-256 (RFC 6234) — no OpenSSL/zlib dependency
// ---------------------------------------------------------------------------
namespace detail {

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

inline void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

}  // namespace detail

inline void v4_sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint8_t buf[64];
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        detail::sha256_transform(state, p + i);
    }
    size_t rem = len - i;
    std::memset(buf, 0, sizeof(buf));
    if (rem > 0) std::memcpy(buf, p + i, rem);
    buf[rem++] = 0x80u;
    if (rem > 56) {
        detail::sha256_transform(state, buf);
        std::memset(buf, 0, sizeof(buf));
    }
    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int j = 0; j < 8; ++j) {
        buf[63 - j] = static_cast<uint8_t>((bit_len >> (j * 8)) & 0xFFu);
    }
    detail::sha256_transform(state, buf);
    for (int j = 0; j < 8; ++j) {
        out[j * 4]     = static_cast<uint8_t>((state[j] >> 24) & 0xFFu);
        out[j * 4 + 1] = static_cast<uint8_t>((state[j] >> 16) & 0xFFu);
        out[j * 4 + 2] = static_cast<uint8_t>((state[j] >> 8) & 0xFFu);
        out[j * 4 + 3] = static_cast<uint8_t>(state[j] & 0xFFu);
    }
}

inline std::string v4_sha256_hex(const void* data, size_t len) {
    uint8_t digest[32];
    v4_sha256_bytes(data, len, digest);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = hex[(digest[i] >> 4) & 0xFu];
        out[i * 2 + 1] = hex[digest[i] & 0xFu];
    }
    return out;
}

inline bool v4_sha256_file(const std::string& path, std::string& out_hex) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
    out_hex = v4_sha256_hex(bytes.data(), bytes.size());
    return true;
}

// ---------------------------------------------------------------------------
// GeometryProfile (C4 projection contract)
// ---------------------------------------------------------------------------
struct GeometryProfile {
    GeometryKey key;
    Proj32Mode  proj32_mode    = Proj32Mode::UNSET;
    uint32_t    proj32_version = 1;
    uint32_t    src_dim        = 768;
    uint32_t    native_dim     = V4_DIM;
    bool        is_matryoshka  = false;

    std::string model_id;
    std::string snapshot_rev;
    std::string prompt_profile;
    std::string fixture_sha256;

    // Persisted linear projection matrices (row-major)
    float proj32_mat[V4_PROJ32_DIM * V4_DIM];  // [32][256]
    float q16_mat[V4_Q16_DIM * V4_DIM];        // [16][256] (scaled by 4.0f for F0)

    GeometryProfile() {
        std::memset(proj32_mat, 0, sizeof(proj32_mat));
        std::memset(q16_mat, 0, sizeof(q16_mat));
    }

    // Enforce C4: IDENTITY_SLICE_SCALED allowed ONLY when is_matryoshka == true.
    bool validate(std::string* err = nullptr) const {
        if (native_dim != V4_DIM || key.dim != V4_DIM) {
            if (err) *err = "native_dim mismatch (expected 256)";
            return false;
        }
        if (proj32_mode == Proj32Mode::UNSET) {
            if (err) *err = "proj32_mode is UNSET";
            return false;
        }
        if (proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED && !is_matryoshka) {
            if (err) *err = "C4 violation: IDENTITY_SLICE_SCALED forbidden for non-Matryoshka profile";
            return false;
        }
        if (proj32_mode == Proj32Mode::LINEAR_MATRIX) {
            for (uint32_t i = 0; i < V4_PROJ32_DIM * V4_DIM; ++i) {
                if (!v4_isfinite(proj32_mat[i])) {
                    if (err) *err = "non-finite value in proj32_mat";
                    return false;
                }
            }
        }
        for (uint32_t i = 0; i < V4_Q16_DIM * V4_DIM; ++i) {
            if (!v4_isfinite(q16_mat[i])) {
                if (err) *err = "non-finite value in q16_mat";
                return false;
            }
        }
        return true;
    }

    void init_matryoshka_identity_scaled(uint64_t space_id = 1, uint32_t version = 1) {
        is_matryoshka  = true;
        proj32_mode    = Proj32Mode::IDENTITY_SLICE_SCALED;
        proj32_version = version;
        native_dim     = V4_DIM;
        key.space_id   = space_id;
        key.version    = version;
        key.dim        = V4_DIM;
        std::memset(proj32_mat, 0, sizeof(proj32_mat));
        std::memset(q16_mat, 0, sizeof(q16_mat));
        const float p32_scale = std::sqrt(static_cast<float>(V4_DIM) / static_cast<float>(V4_PROJ32_DIM));
        for (uint32_t r = 0; r < V4_PROJ32_DIM; ++r) {
            proj32_mat[r * V4_DIM + r] = p32_scale;
        }
        for (uint32_t r = 0; r < V4_Q16_DIM; ++r) {
            q16_mat[r * V4_DIM + r] = V4_Q16_SCALE;
        }
    }

    // Deterministic seeded orthogonal-ish random projection for non-Matryoshka encoders.
    void init_seeded_linear_projection(uint64_t seed, uint64_t space_id = 2, uint32_t version = 1) {
        is_matryoshka  = false;
        proj32_mode    = Proj32Mode::LINEAR_MATRIX;
        proj32_version = version;
        native_dim     = V4_DIM;
        key.space_id   = space_id;
        key.version    = version;
        key.dim        = V4_DIM;
        auto next_u64 = [&]() {
            seed += 0x9E3779B97F4A7C15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto next_sym = [&]() {
            double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
            return static_cast<float>(u * 2.0 - 1.0);
        };
        // Fill proj32 rows normalized to unit L2 then scaled by sqrt(256/32)
        const float p32_scale = std::sqrt(static_cast<float>(V4_DIM) / static_cast<float>(V4_PROJ32_DIM));
        for (uint32_t r = 0; r < V4_PROJ32_DIM; ++r) {
            float n2 = 0.0f;
            for (uint32_t c = 0; c < V4_DIM; ++c) {
                float v = next_sym();
                proj32_mat[r * V4_DIM + c] = v;
                n2 += v * v;
            }
            float inv = p32_scale / std::sqrt(n2 > 1e-12f ? n2 : 1.0f);
            for (uint32_t c = 0; c < V4_DIM; ++c) proj32_mat[r * V4_DIM + c] *= inv;
        }
        // Fill q16 rows scaled by 4.0f
        for (uint32_t r = 0; r < V4_Q16_DIM; ++r) {
            float n2 = 0.0f;
            for (uint32_t c = 0; c < V4_DIM; ++c) {
                float v = next_sym();
                q16_mat[r * V4_DIM + c] = v;
                n2 += v * v;
            }
            float inv = V4_Q16_SCALE / std::sqrt(n2 > 1e-12f ? n2 : 1.0f);
            for (uint32_t c = 0; c < V4_DIM; ++c) q16_mat[r * V4_DIM + c] *= inv;
        }
    }

    void project_to_proj32(const float z[V4_DIM], float out[V4_PROJ32_DIM]) const {
        if (proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED) {
            const float s = std::sqrt(static_cast<float>(V4_DIM) / static_cast<float>(V4_PROJ32_DIM));
            for (uint32_t r = 0; r < V4_PROJ32_DIM; ++r) out[r] = z[r] * s;
            return;
        }
        for (uint32_t r = 0; r < V4_PROJ32_DIM; ++r) {
            float acc = 0.0f;
            const float* row = proj32_mat + r * V4_DIM;
            for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * z[c];
            out[r] = acc;
        }
    }

    void project_to_q16(const float z[V4_DIM], float out[V4_Q16_DIM]) const {
        for (uint32_t r = 0; r < V4_Q16_DIM; ++r) {
            float acc = 0.0f;
            const float* row = q16_mat + r * V4_DIM;
            for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * z[c];
            out[r] = acc;
        }
    }
};

// ---------------------------------------------------------------------------
// Loaded geometry fixture (eg2_fixture.bin or v4_world_eg2.bin)
// ---------------------------------------------------------------------------
struct GeometryFixture {
    uint32_t n_items = 0;
    uint32_t src_dim = 0;
    std::vector<float>    vectors_256;  // [n_items * 256] L2-normalized
    std::vector<uint32_t> modality;     // [n_items]
    std::string sha256_hex;
};

inline bool load_geometry_fixture(const std::string& path,
                                  const GeometryProfile& profile,
                                  GeometryFixture& out,
                                  std::string* err = nullptr) {
    if (!profile.validate(err)) return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open fixture: " + path;
        return false;
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    if (raw.size() < 8) {
        if (err) *err = "fixture too small";
        return false;
    }

    size_t offset = 0;
    uint32_t n = 0, d = 0;
    // Support optional "V4WG" magic header for versioned v4_world_eg2.bin:
    //   char[4] "V4WG", uint32 version, uint32 n_items, uint32 src_dim
    // Otherwise raw legacy format (eg2_fixture.bin):
    //   uint32 n_items, uint32 src_dim, float32[n*d], uint32 mod[n]
    if (std::memcmp(raw.data(), "V4WG", 4) == 0) {
        if (raw.size() < 16) {
            if (err) *err = "truncated V4WG header";
            return false;
        }
        uint32_t ver = 0;
        std::memcpy(&ver, raw.data() + 4, 4);
        std::memcpy(&n,   raw.data() + 8, 4);
        std::memcpy(&d,   raw.data() + 12, 4);
        offset = 16;
        (void)ver;
    } else {
        std::memcpy(&n, raw.data(), 4);
        std::memcpy(&d, raw.data() + 4, 4);
        offset = 8;
    }

    if (n == 0 || d < V4_DIM || d > 8192u) {
        if (err) *err = "invalid fixture dimensions";
        return false;
    }
    const size_t vec_bytes = static_cast<size_t>(n) * static_cast<size_t>(d) * sizeof(float);
    const size_t mod_bytes = static_cast<size_t>(n) * sizeof(uint32_t);
    if (raw.size() < offset + vec_bytes + mod_bytes) {
        if (err) *err = "fixture file truncated relative to header";
        return false;
    }

    out.n_items = n;
    out.src_dim = d;
    out.vectors_256.assign(static_cast<size_t>(n) * V4_DIM, 0.0f);
    out.modality.assign(n, 0u);
    out.sha256_hex = v4_sha256_hex(raw.data(), raw.size());

    const uint8_t* vec_ptr = raw.data() + offset;
    const uint8_t* mod_ptr = vec_ptr + vec_bytes;

    for (uint32_t i = 0; i < n; ++i) {
        float tmp[V4_DIM];
        float norm2 = 0.0f;
        for (uint32_t c = 0; c < V4_DIM; ++c) {
            float v = 0.0f;
            std::memcpy(&v, vec_ptr + (static_cast<size_t>(i) * d + c) * sizeof(float), sizeof(float));
            if (!v4_isfinite(v)) {
                if (err) *err = "non-finite value in fixture vector";
                return false;
            }
            tmp[c] = v;
            norm2 += v * v;
        }
        float norm = std::sqrt(norm2);
        if (norm < V4_NORM_EPS || !v4_isfinite(norm)) {
            if (err) *err = "zero or non-finite norm in fixture vector";
            return false;
        }
        float inv = 1.0f / norm;
        for (uint32_t c = 0; c < V4_DIM; ++c) {
            out.vectors_256[static_cast<size_t>(i) * V4_DIM + c] = tmp[c] * inv;
        }
        uint32_t mod = 0;
        std::memcpy(&mod, mod_ptr + static_cast<size_t>(i) * sizeof(uint32_t), sizeof(uint32_t));
        out.modality[i] = mod;
    }
    return true;
}

}  // namespace v4
