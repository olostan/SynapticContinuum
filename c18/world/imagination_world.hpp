#pragma once
// Campaign 18 — Imagination World Generator (D = 64)
// Combines coordinate-free rotated structured locales (including zero-peer superposed rules,
// orthogonal-truth wrong-imagination locales, false-analogy locales, identifiable locales,
// and incompressible NoisyTV) with real cached D=256 prose streams projected orthogonally to D=64.

#include "../core/ci_types.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace c18 {

struct ProseStream64 {
    std::string name;
    std::vector<std::vector<float>> prev;
    std::vector<std::vector<float>> curr;
};

inline bool load_prose_stream_64(const std::string& name,
                                 const std::string& prev_path,
                                 const std::string& curr_path,
                                 const std::vector<float>& proj_64x256,
                                 ProseStream64& out) {
    auto load_raw = [](const std::string& p, std::vector<std::vector<float>>& dst) -> bool {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return false;
        uint32_t n = 0, d = 0;
        ifs.read(reinterpret_cast<char*>(&n), 4);
        ifs.read(reinterpret_cast<char*>(&d), 4);
        if (d != 256 || n == 0) return false;
        dst.assign(n, std::vector<float>(256));
        for (uint32_t i = 0; i < n; ++i)
            ifs.read(reinterpret_cast<char*>(dst[i].data()), 256 * sizeof(float));
        return (bool)ifs;
    };
    std::vector<std::vector<float>> p256, c256;
    if (!load_raw(prev_path, p256) || !load_raw(curr_path, c256)) return false;
    size_t n = std::min(p256.size(), c256.size());
    out.name = name;
    out.prev.assign(n, std::vector<float>(CI_D, 0.0f));
    out.curr.assign(n, std::vector<float>(CI_D, 0.0f));
    for (size_t t = 0; t < n; ++t) {
        for (int i = 0; i < CI_D; ++i) {
            float sp = 0.0f, sc = 0.0f;
            const float* row = &proj_64x256[i * 256];
            for (int j = 0; j < 256; ++j) {
                sp += row[j] * p256[t][j];
                sc += row[j] * c256[t][j];
            }
            out.prev[t][i] = sp;
            out.curr[t][i] = sc;
        }
    }
    return true;
}

inline std::vector<float> make_fixed_ortho_proj_64x256(uint32_t seed = 18099) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> rows(CI_D, std::vector<float>(256));
    for (int i = 0; i < CI_D; ++i) {
        for (int j = 0; j < 256; ++j) rows[i][j] = nd(rng);
        for (int k = 0; k < i; ++k) {
            float dp = 0.0f;
            for (int j = 0; j < 256; ++j) dp += rows[i][j] * rows[k][j];
            for (int j = 0; j < 256; ++j) rows[i][j] -= dp * rows[k][j];
        }
        float n2 = 0.0f;
        for (int j = 0; j < 256; ++j) n2 += rows[i][j] * rows[i][j];
        n2 = std::sqrt(n2 + 1e-12f);
        for (int j = 0; j < 256; ++j) rows[i][j] /= n2;
    }
    std::vector<float> P(CI_D * 256);
    for (int i = 0; i < CI_D; ++i)
        for (int j = 0; j < 256; ++j) P[i * 256 + j] = rows[i][j];
    return P;
}

struct ImaginationWorld {
    // Orthonormal basis vectors U[0..15] (input subspaces) & V[0..15] (output subspaces)
    // and locale centers C[0..9] (well-separated so natural cosine routing works cleanly!)
    std::vector<std::vector<float>> U, V, C;
    std::mt19937 rng;

    explicit ImaginationWorld(uint32_t seed = 18001) : rng(seed) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto make_ortho = [&](int count) {
            std::vector<std::vector<float>> B(count, std::vector<float>(CI_D));
            for (int k = 0; k < count; ++k) {
                for (int i = 0; i < CI_D; ++i) B[k][i] = nd(rng);
                for (int j = 0; j < k; ++j) {
                    float dp = 0.0f;
                    for (int i = 0; i < CI_D; ++i) dp += B[k][i] * B[j][i];
                    for (int i = 0; i < CI_D; ++i) B[k][i] -= dp * B[j][i];
                }
                float n = 0.0f;
                for (int i = 0; i < CI_D; ++i) n += B[k][i] * B[k][i];
                n = std::sqrt(n + 1e-12f);
                for (int i = 0; i < CI_D; ++i) B[k][i] /= n;
            }
            return B;
        };
        // 28 mutually orthogonal unit vectors in R^64:
        // [0..9]: locale centers C[0..9] (scaled by 2.5 so each locale has distinct cosine neighborhood!)
        // [10..17]: shared variation directions U[0..7]
        // [18..25]: output sensitivity directions V[0..7]
        auto B = make_ortho(26);
        C.assign(B.begin(), B.begin() + 10);
        U.assign(B.begin() + 10, B.begin() + 18);
        V.assign(B.begin() + 18, B.begin() + 26);
    }

    // Locale roles:
    //   0 (P1): Peer 1 — active on U[0], U[2], U[3]; rule = V[0]*a0 + V[1]*a2
    //   1 (P2): Peer 2 — active on U[1], U[2], U[3]; rule = V[2]*a1 + V[2]*a2
    //   2 (M_SUP): Zero-Peer Superposed Locale — routine active on U[0], U[1], U[3] (U[2] is NULLSPACE!);
    //              true rule = V[0]*a0 + 0.7071*(V[1] + V[2])*a2 (neither P1 nor P2 alone matches!)
    //   3 (M_WRONG): Productive WRONG-Imagination Locale — routine active on U[0], U[1], U[3] (U[2] is NULLSPACE!);
    //                true rule = V[0]*a0 + V[5]*a2 (V[5] is ORTHOGONAL to P1's V[1] & P2's V[2] -> ALL initial imaginations are WRONG!)
    //   4 (M_FALSE): False Analogy Locale — routine active on U[0], U[1], U[3];
    //                true rule = V[0]*a0 (ZERO effect along U[2]!)
    //   5 (M_IDENT): Identifiable Settled Locale — active on ALL U[0], U[1], U[2], U[3];
    //                true rule = V[0]*a0 + V[1]*a2 (must stay 0 Hz quiet!)
    //   6 (M_NOISY): NoisyTV Locale — pure i.i.d. random y (must stay 0 Hz quiet!)
    //   7 (M_Q2): Secondary Dependent Locale (Q2) — routine active on U[1], U[3] (U[4] is NULLSPACE!);
    //             true rule = V[2]*a1 + V[4]*a4; awakened by M_Q1 resolving U[4]!
    //   8 (M_Q1): Primary Awakening Locale (Q1) — initially U[4] missing, later resolves V[4]*a4!
    void sample(int locale, bool include_nullspace_event, std::vector<float>& x, std::vector<float>& y,
                float noise_std = 0.015f) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        x.assign(CI_D, 0.0f);
        y.assign(CI_D, 0.0f);

        // Locale anchor center (ensures natural cosine routing without forced IDs!)
        for (int d = 0; d < CI_D; ++d) x[d] = 2.6f * C[locale][d];

        float a0 = nd(rng) * 0.7f, a1 = nd(rng) * 0.7f, a2 = 0.0f, a3 = nd(rng) * 0.7f, a4 = 0.0f;

        if (locale == 0) { // P1
            a2 = nd(rng) * 0.75f;
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a2 * U[2][d] + a3 * U[3][d];
                y[d] += a0 * V[0][d] + a2 * V[1][d];
            }
        } else if (locale == 1) { // P2
            a2 = nd(rng) * 0.75f;
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a1 * U[1][d] + a2 * U[2][d] + a3 * U[3][d];
                y[d] += a1 * V[2][d] + a2 * V[2][d];
            }
        } else if (locale == 2) { // M_SUP (Zero-Peer Superposed)
            if (include_nullspace_event) a2 = (nd(rng) >= 0.0f ? 1.1f : -1.1f);
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a1 * U[1][d] + a3 * U[3][d] + a2 * U[2][d];
                y[d] += a0 * V[0][d] + a2 * 0.70710678f * (V[1][d] + V[2][d]);
            }
        } else if (locale == 3) { // M_WRONG (All peer imaginations WRONG! True is orthogonal V[5]!)
            if (include_nullspace_event) a2 = (nd(rng) >= 0.0f ? 1.1f : -1.1f);
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a1 * U[1][d] + a3 * U[3][d] + a2 * U[2][d];
                y[d] += a0 * V[0][d] + a2 * V[5][d];
            }
        } else if (locale == 4) { // M_FALSE (False analogy: zero effect along U[2]!)
            if (include_nullspace_event) a2 = (nd(rng) >= 0.0f ? 1.1f : -1.1f);
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a1 * U[1][d] + a3 * U[3][d] + a2 * U[2][d];
                y[d] += a0 * V[0][d];
            }
        } else if (locale == 5) { // M_IDENT (Identifiable: full support on U[0..3])
            a2 = nd(rng) * 0.75f;
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a1 * U[1][d] + a2 * U[2][d] + a3 * U[3][d];
                y[d] += a0 * V[0][d] + a2 * V[1][d];
            }
        } else if (locale == 6) { // M_NOISY (NoisyTV: pure random y)
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a1 * U[1][d] + a3 * U[3][d];
                y[d] = nd(rng) * 0.8f;
            }
            return;
        } else if (locale == 7) { // M_Q2 (Dependent on U[4])
            if (include_nullspace_event) a4 = (nd(rng) >= 0.0f ? 1.1f : -1.1f);
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a1 * U[1][d] + a3 * U[3][d] + a4 * U[4][d];
                y[d] += a1 * V[2][d] + a4 * V[4][d];
            }
        } else if (locale == 8) { // M_Q1 (Resolves U[4] -> awakens M_Q2!)
            if (include_nullspace_event) a4 = (nd(rng) >= 0.0f ? 1.1f : -1.1f);
            for (int d = 0; d < CI_D; ++d) {
                x[d] += a0 * U[0][d] + a3 * U[3][d] + a4 * U[4][d];
                y[d] += a0 * V[0][d] + a4 * V[4][d];
            }
        }

        for (int d = 0; d < CI_D; ++d) {
            x[d] += nd(rng) * noise_std;
            y[d] += nd(rng) * noise_std;
        }
    }
};

inline float vec_mse(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0.0f;
    for (int d = 0; d < CI_D; ++d) { float dd = a[d] - b[d]; s += dd * dd; }
    return s / CI_D;
}

} // namespace c18
