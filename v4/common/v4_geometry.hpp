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
    std::vector<uint32_t> modality;              // [n_items]
    std::vector<float>    retained_src_anchors;  // <= 128 full src_dim anchors (AUD-V4-007)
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
    const uint32_t keep_src = (n < 128u) ? n : 128u;
    out.retained_src_anchors.assign(static_cast<size_t>(keep_src) * d, 0.0f);
    out.sha256_hex = v4_sha256_hex(raw.data(), raw.size());

    const uint8_t* vec_ptr = raw.data() + offset;
    const uint8_t* mod_ptr = vec_ptr + vec_bytes;

    for (uint32_t i = 0; i < n; ++i) {
        if (i < keep_src) {
            std::memcpy(out.retained_src_anchors.data() + static_cast<size_t>(i) * d,
                        vec_ptr + static_cast<size_t>(i) * d * sizeof(float),
                        static_cast<size_t>(d) * sizeof(float));
        }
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

// ---------------------------------------------------------------------------
// D98 GeometryBridge & GeometryRegistry (versioned migration + ridge bridge)
// ---------------------------------------------------------------------------
struct GeometryBridge {
    GeometryKey src_key;
    GeometryKey dst_key;
    uint32_t    version            = 1;
    uint32_t    anchor_count       = 0;
    float       heldout_mean_cos   = 0.0f;
    float       heldout_margin     = 0.0f;
    float       heldout_top1_acc   = 0.0f;
    bool        commissioned       = false;
    float       mu_x[V4_DIM];
    float       mu_y[V4_DIM];
    float       bias[V4_DIM];
    float       W[V4_DIM * V4_DIM];  // row-major [dst][src]

    GeometryBridge() {
        std::memset(mu_x, 0, sizeof(mu_x));
        std::memset(mu_y, 0, sizeof(mu_y));
        std::memset(bias, 0, sizeof(bias));
        std::memset(W, 0, sizeof(W));
    }
};

class GeometryRegistry {
public:
    bool register_profile(const GeometryProfile& profile, std::string* err = nullptr) {
        if (!profile.validate(err)) return false;
        for (const auto& p : profiles_) {
            if (p.key == profile.key) {
                if (err) *err = "duplicate GeometryKey in registry";
                return false;
            }
        }
        profiles_.push_back(profile);
        return true;
    }

    const GeometryProfile* find_profile(const GeometryKey& key) const {
        for (const auto& p : profiles_) {
            if (p.key == key) return &p;
        }
        return nullptr;
    }

    bool validate_incoming(const GeometryKey& key,
                           const float vec[V4_DIM],
                           std::string* err = nullptr) const {
        if (!find_profile(key)) {
            if (err) *err = "unregistered GeometryKey";
            return false;
        }
        float n2 = 0.0f;
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            if (!v4_isfinite(vec[i])) {
                if (err) *err = "non-finite component in incoming vector";
                return false;
            }
            n2 += vec[i] * vec[i];
        }
        if (!v4_isfinite(n2) || std::sqrt(n2) < V4_NORM_EPS) {
            if (err) *err = "zero or non-finite norm in incoming vector";
            return false;
        }
        return true;
    }

    // Fit centered regularized linear ridge bridge on first 75% paired anchors:
    //   y_hat = normalize(mu_y + W * (x - mu_x))
    // Commissions ONLY if held-out mean cosine >= min_heldout_cos,
    // held-out paired margin >= min_margin, AND top-1 accuracy > 1/n_val.
    bool commission_bridge(const GeometryKey& src_key,
                           const GeometryKey& dst_key,
                           const float* paired_src,
                           const float* paired_dst,
                           size_t n_pairs,
                           float min_heldout_cos,
                           GeometryBridge& out_bridge,
                           std::string* err = nullptr,
                           float min_margin = 0.03f) {
        if (!paired_src || !paired_dst || n_pairs < 4u) {
            if (err) *err = "commission_bridge requires >= 4 valid paired anchors";
            return false;
        }
        for (size_t i = 0; i < n_pairs * V4_DIM; ++i) {
            if (!v4_isfinite(paired_src[i]) || !v4_isfinite(paired_dst[i])) {
                if (err) *err = "non-finite value in paired anchors";
                return false;
            }
        }
        size_t n_train = (n_pairs * 3u) / 4u;
        if (n_train < 2u) n_train = 2u;
        if (n_train >= n_pairs) n_train = n_pairs - 1u;
        const size_t n_val = n_pairs - n_train;
        const float lambda = 1e-2f;

        out_bridge = GeometryBridge{};
        out_bridge.src_key = src_key;
        out_bridge.dst_key = dst_key;
        out_bridge.anchor_count = static_cast<uint32_t>(n_pairs);

        // Compute training means mu_x, mu_y
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            double sx = 0.0, sy = 0.0;
            for (size_t i = 0; i < n_train; ++i) {
                sx += paired_src[i * V4_DIM + d];
                sy += paired_dst[i * V4_DIM + d];
            }
            out_bridge.mu_x[d] = static_cast<float>(sx / double(n_train));
            out_bridge.mu_y[d] = static_cast<float>(sy / double(n_train));
        }
        std::vector<float> Xc(n_train * V4_DIM), Yc(n_train * V4_DIM);
        for (size_t i = 0; i < n_train; ++i) {
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                Xc[i * V4_DIM + d] = paired_src[i * V4_DIM + d] - out_bridge.mu_x[d];
                Yc[i * V4_DIM + d] = paired_dst[i * V4_DIM + d] - out_bridge.mu_y[d];
            }
        }

        // Dual ridge: K = Xc Xc^T + lambda I
        std::vector<double> K(n_train * n_train, 0.0);
        for (size_t i = 0; i < n_train; ++i) {
            for (size_t j = i; j < n_train; ++j) {
                double s = 0.0;
                const float* xi = Xc.data() + i * V4_DIM;
                const float* xj = Xc.data() + j * V4_DIM;
                for (uint32_t d = 0; d < V4_DIM; ++d) s += double(xi[d]) * double(xj[d]);
                if (i == j) s += lambda;
                K[i * n_train + j] = s;
                K[j * n_train + i] = s;
            }
        }
        std::vector<double> L(n_train * n_train, 0.0);
        for (size_t i = 0; i < n_train; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = K[i * n_train + j];
                for (size_t k = 0; k < j; ++k) sum -= L[i * n_train + k] * L[j * n_train + k];
                if (i == j) {
                    if (sum <= 1e-12) {
                        if (err) *err = "Cholesky failed (ill-conditioned anchors)";
                        return false;
                    }
                    L[i * n_train + j] = std::sqrt(sum);
                } else {
                    L[i * n_train + j] = sum / L[j * n_train + j];
                }
            }
        }
        std::vector<double> zcol(n_train), acol(n_train);
        for (uint32_t od = 0; od < V4_DIM; ++od) {
            for (size_t i = 0; i < n_train; ++i) {
                double sum = Yc[i * V4_DIM + od];
                for (size_t k = 0; k < i; ++k) sum -= L[i * n_train + k] * zcol[k];
                zcol[i] = sum / L[i * n_train + i];
            }
            for (size_t ii = n_train; ii > 0; --ii) {
                size_t i = ii - 1u;
                double sum = zcol[i];
                for (size_t k = i + 1u; k < n_train; ++k) sum -= L[k * n_train + i] * acol[k];
                acol[i] = sum / L[i * n_train + i];
            }
            float* wrow = out_bridge.W + od * V4_DIM;
            for (uint32_t id = 0; id < V4_DIM; ++id) {
                double s = 0.0;
                for (size_t i = 0; i < n_train; ++i) s += Xc[i * V4_DIM + id] * acol[i];
                wrow[id] = static_cast<float>(s);
            }
        }

        // Held-out validation: cosine, paired margin vs distractors, and top-1 accuracy
        std::vector<float> preds(n_val * V4_DIM, 0.0f);
        for (size_t vi = 0; vi < n_val; ++vi) {
            const float* xs = paired_src + (n_train + vi) * V4_DIM;
            float* pv = preds.data() + vi * V4_DIM;
            double pn2 = 0.0;
            for (uint32_t od = 0; od < V4_DIM; ++od) {
                double p = out_bridge.mu_y[od];
                const float* wrow = out_bridge.W + od * V4_DIM;
                for (uint32_t id = 0; id < V4_DIM; ++id) {
                    p += double(wrow[id]) * double(xs[id] - out_bridge.mu_x[id]);
                }
                pv[od] = static_cast<float>(p);
                pn2 += p * p;
            }
            float inv = (pn2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(pn2)) : 0.0f;
            for (uint32_t od = 0; od < V4_DIM; ++od) pv[od] *= inv;
        }
        double cos_sum = 0.0, margin_sum = 0.0;
        size_t top1_hits = 0;
        for (size_t i = 0; i < n_val; ++i) {
            const float* pv = preds.data() + i * V4_DIM;
            double self_cos = 0.0, other_sum = 0.0, best_cos = -2.0;
            size_t best_j = 0;
            for (size_t j = 0; j < n_val; ++j) {
                const float* yj = paired_dst + (n_train + j) * V4_DIM;
                double dot = 0.0, yn2 = 0.0;
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    dot += double(pv[d]) * double(yj[d]);
                    yn2 += double(yj[d]) * double(yj[d]);
                }
                double c = (yn2 > 1e-12) ? (dot / std::sqrt(yn2)) : 0.0;
                if (c > best_cos) { best_cos = c; best_j = j; }
                if (j == i) self_cos = c; else other_sum += c;
            }
            cos_sum += self_cos;
            if (n_val > 1u) margin_sum += (self_cos - (other_sum / double(n_val - 1u)));
            if (best_j == i) ++top1_hits;
        }
        out_bridge.heldout_mean_cos = static_cast<float>(cos_sum / double(n_val));
        out_bridge.heldout_margin   = (n_val > 1u) ? static_cast<float>(margin_sum / double(n_val)) : 0.0f;
        out_bridge.heldout_top1_acc = static_cast<float>(double(top1_hits) / double(n_val));
        const float chance = 1.0f / static_cast<float>(n_val);
        if (!v4_isfinite(out_bridge.heldout_mean_cos) ||
            out_bridge.heldout_mean_cos < min_heldout_cos ||
            (n_val > 1u && out_bridge.heldout_margin < min_margin) ||
            (n_val > 1u && out_bridge.heldout_top1_acc <= chance)) {
            out_bridge.commissioned = false;
            if (err) *err = "bridge failed held-out cosine/margin/top1 gate";
            return false;
        }
        out_bridge.commissioned = true;
        bridges_.push_back(out_bridge);
        return true;
    }

    bool map_to_native(const GeometryKey& src_key,
                       const float src_vec[V4_DIM],
                       float out_native_vec[V4_DIM],
                       bool* out_used_bridge = nullptr,
                       std::string* err = nullptr) const {
        if (out_used_bridge) *out_used_bridge = false;
        if (profiles_.empty()) {
            if (err) *err = "no native profile registered";
            return false;
        }
        const GeometryKey& native_key = profiles_[0].key;
        if (src_key == native_key) {
            std::memcpy(out_native_vec, src_vec, V4_DIM * sizeof(float));
            return true;
        }
        return apply_bridge(src_key, native_key, src_vec, out_native_vec, out_used_bridge, err);
    }

    bool migrate_vector_versioned(const GeometryKey& old_key,
                                  const GeometryKey& new_key,
                                  const float old_vec[V4_DIM],
                                  float out_vec[V4_DIM],
                                  std::string* err = nullptr) const {
        if (old_key == new_key) {
            std::memcpy(out_vec, old_vec, V4_DIM * sizeof(float));
            return true;
        }
        return apply_bridge(old_key, new_key, old_vec, out_vec, nullptr, err);
    }

private:
    bool apply_bridge(const GeometryKey& src_key,
                      const GeometryKey& dst_key,
                      const float src_vec[V4_DIM],
                      float out_vec[V4_DIM],
                      bool* out_used_bridge,
                      std::string* err) const {
        for (const auto& b : bridges_) {
            if (b.commissioned && b.src_key == src_key && b.dst_key == dst_key) {
                float n2 = 0.0f;
                for (uint32_t od = 0; od < V4_DIM; ++od) {
                    float s = b.mu_y[od];
                    const float* wrow = b.W + od * V4_DIM;
                    for (uint32_t id = 0; id < V4_DIM; ++id) {
                        s += wrow[id] * (src_vec[id] - b.mu_x[id]);
                    }
                    if (!v4_isfinite(s)) {
                        if (err) *err = "non-finite bridge output";
                        return false;
                    }
                    out_vec[od] = s;
                    n2 += s * s;
                }
                float norm = std::sqrt(n2);
                if (!v4_isfinite(norm) || norm < V4_NORM_EPS) {
                    if (err) *err = "zero-norm bridge output";
                    return false;
                }
                float inv = 1.0f / norm;
                for (uint32_t od = 0; od < V4_DIM; ++od) out_vec[od] *= inv;
                if (out_used_bridge) *out_used_bridge = true;
                return true;
            }
        }
        if (err) *err = "no commissioned bridge for GeometryKey pair";
        return false;
    }

    std::vector<GeometryProfile> profiles_;
    std::vector<GeometryBridge>  bridges_;
};

}  // namespace v4
