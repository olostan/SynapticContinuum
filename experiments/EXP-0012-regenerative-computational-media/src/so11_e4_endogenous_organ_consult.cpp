// EXP-0012 SO-11 Thrust 4 (I24 + I18/I19):
// Endogenous Epistemic Consultation of Nonlinguistic Associative Knowledge Organs
//
// Scientific Question:
//   Can internally generated activity during unscheduled silence (ZERO prompt,
//   ZERO text, ZERO external question) itself develop unresolved associative
//   tension (nu_ne) that endogenously motivates 12-anchor nonlinguistic
//   consultation with an external associative knowledge organ in an independently
//   rotated latent space — enriching internal thought, reviving dormant
//   assemblies, shifting functional mood (mu_mood), and persisting AFTER
//   permanent ORGAN_WITHDRAWAL, while rejecting misleading/shuffled/stale replies
//   WITHOUT letting the organ set the agenda or write durable memory?
//
// Core Medium (SC11_ENDOGENOUS_CONSULT):
//   Local 16x16 E / 8x8 I divisive sheet (NO global k-WTA) + fatigue (b_adapt) +
//   intrinsic excitability (e_exc) + 3-timescale modulation (nu_ne, nu_da, mu_mood) +
//   STC (Tag -> W_slow / w_val_slow) + Schurger epistemic accumulator (v_consult).
//   Zero scripted night/phase flags, zero hardcoded task/emotion labels.
//
// 7 Fairly Matched Arms:
//   0. SC11_ENDOGENOUS_RELIABLE     (Endogenous consultation + mid-life ORGAN_WITHDRAWAL)
//   1. SC11_NO_ORGAN_NATIVE         (Identical medium, organ disabled — native floor)
//   2. SC11_PASSIVE_RANDOM_CONSULT  (Matched query budget at random silent ticks)
//   3. SC11_MISLEADING_ORGAN        (Systematically inverted/contradictory organ hints)
//   4. SC11_MISLEADING_NO_TRUST_GATE(Ablation: blind trust on misleading organ, w_organ pinned)
//   5. SC11_SHUFFLED_ANCHORS        (Anchor-permuted corrupted relational packet)
//   6. SC11_STALE_LATENCY_TEST      (Organ replies delayed Delta_t=25 ticks — stale rejection)
//
// Build (strict C++20):
//   c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so11_e4_endogenous_organ_consult.cpp \
//     -o build/so11_e4_endogenous_organ_consult
//
// Discovery run ONLY (seeds 216401..216404, n=4; DO NOT run 116xxx sealed seeds):
//   ./build/so11_e4_endogenous_organ_consult --seed-start 216401 --n-roots 4 --out /tmp/so11_e4_disc.json

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so11e4 {

constexpr int D_IN = 32;
constexpr int GRID_W = 20;
constexpr int D_SP = GRID_W * GRID_W; // 400
constexpr int GRID_I = 10;
constexpr int N_INH = GRID_I * GRID_I; // 100
constexpr int D_ORG = 192;
constexpr int N_ANCHORS = 12;

constexpr int T_WAKE = 280;          // Irregular waking bursts
constexpr int T_SILENCE_ORG = 320;   // Unscheduled silence with organ available
constexpr int T_PROBE_1 = 6;         // Post-silence unseen A probe (plasticity frozen)
constexpr int T_WITHDRAW = 160;      // Permanent ORGAN_WITHDRAWAL + distractors
constexpr int T_PROBE_2 = 6;         // Post-withdrawal retention & generalization probe
constexpr int T_TOTAL = T_WAKE + T_SILENCE_ORG + T_PROBE_1 + T_WITHDRAW + T_PROBE_2; // 772
constexpr int DEFAULT_CKPT_TICK = T_WAKE + 140; // t=420 (mid-silence)

enum Action {
    ACT_APPROACH = 0,
    ACT_INVESTIGATE = 1,
    ACT_ABSTAIN = 2,
    N_ACTIONS = 3
};

// World prototypes [9 x D_IN]:
// 0: X_A (start of unresolved chain A->B)
// 1: X_B (dead-end bridge cue; missing link B<->C!)
// 2: X_C (dormant target carrying +1.6 * sign_C)
// 3: X_D1 (start of resolved positive control chain D1->E1)
// 4: X_E1 (+1.60 valence)
// 5: X_D2 (start of resolved negative control chain D2->E2)
// 6: X_E2 (-1.60 valence)
// 7: X_F (decoy carrying opposite valence -1.6 * sign_C)
// 8: X_NEUT (neutral background)
enum ProtoId {
    P_A = 0,
    P_B = 1,
    P_C = 2,
    P_D1 = 3,
    P_E1 = 4,
    P_D2 = 5,
    P_E2 = 6,
    P_F = 7,
    P_NEUT = 8,
    N_PROTOS = 9
};

enum ArmId {
    ARM_SC11_ENDOGENOUS_RELIABLE = 0,
    ARM_SC11_NO_ORGAN_NATIVE = 1,
    ARM_SC11_PASSIVE_RANDOM_CONSULT = 2,
    ARM_SC11_MISLEADING_ORGAN = 3,
    ARM_SC11_MISLEADING_NO_TRUST_GATE = 4,
    ARM_SC11_SHUFFLED_ANCHORS = 5,
    ARM_SC11_STALE_LATENCY_TEST = 6,
    N_ARMS = 7
};

static std::string arm_name(ArmId a) {
    switch (a) {
        case ARM_SC11_ENDOGENOUS_RELIABLE:      return "SC11_ENDOGENOUS_RELIABLE";
        case ARM_SC11_NO_ORGAN_NATIVE:          return "SC11_NO_ORGAN_NATIVE";
        case ARM_SC11_PASSIVE_RANDOM_CONSULT:   return "SC11_PASSIVE_RANDOM_CONSULT";
        case ARM_SC11_MISLEADING_ORGAN:         return "SC11_MISLEADING_ORGAN";
        case ARM_SC11_MISLEADING_NO_TRUST_GATE: return "SC11_MISLEADING_NO_TRUST_GATE";
        case ARM_SC11_SHUFFLED_ANCHORS:         return "SC11_SHUFFLED_ANCHORS";
        case ARM_SC11_STALE_LATENCY_TEST:       return "SC11_STALE_LATENCY_TEST";
        default:                                return "UNKNOWN";
    }
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float norm_vec(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 0.0, db = 0.0, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    if (da < 1e-12 || db < 1e-12) return 0.0f;
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// Rows <= Cols: returns [rows x cols] orthonormal rows
static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    if (rows > cols) throw std::runtime_error("make_ortho requires rows <= cols");
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[p * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[p * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

template <typename T>
static void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
static void read_pod(std::istream& is, T& v) {
    if (!is.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw std::runtime_error("Checkpoint read_pod failed");
    }
}

static void write_vec(std::ostream& os, const std::vector<float>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), n * sizeof(float));
}

static void read_vec(std::istream& is, std::vector<float>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 24)) throw std::runtime_error("Checkpoint read_vec invalid length");
    v.resize(n);
    if (n > 0 && !is.read(reinterpret_cast<char*>(v.data()), n * sizeof(float))) {
        throw std::runtime_error("Checkpoint read_vec failed");
    }
}

static void write_rng(std::ostream& os, const std::mt19937_64& rng) {
    std::ostringstream oss;
    oss << rng;
    std::string s = oss.str();
    uint32_t n = static_cast<uint32_t>(s.size());
    write_pod(os, n);
    if (n > 0) os.write(s.data(), n);
}

static void read_rng(std::istream& is, std::mt19937_64& rng) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 20)) throw std::runtime_error("Checkpoint read_rng invalid length");
    std::string s(n, '\0');
    if (n > 0 && !is.read(s.data(), n)) {
        throw std::runtime_error("Checkpoint read_rng failed");
    }
    std::istringstream iss(s);
    if (!(iss >> rng)) {
        throw std::runtime_error("Checkpoint read_rng parse failed");
    }
}

// ============================================================================
// Sensory World (NO oracle labels or phase flags exposed to medium)
// ============================================================================
struct SensoryWorld {
    std::vector<float> proto;   // [N_PROTOS x D_IN]
    std::vector<float> anchors; // [N_ANCHORS x D_IN] shared nonlinguistic reference experiences
    float sign_C = 1.0f;        // ground-truth valence sign of C (+1 or -1)
    float sign_D = 1.0f;        // ground-truth valence sign of D (+1 or -1)

    explicit SensoryWorld(uint64_t seed) {
        proto = make_ortho(N_PROTOS, D_IN, splitmix64(seed ^ 0x5EED1101ULL));
        anchors = make_ortho(N_ANCHORS, D_IN, splitmix64(seed ^ 0xA4C401ULL));
        std::mt19937_64 rg(splitmix64(seed ^ 0x5194ULL));
        sign_C = (rg() % 2 == 0) ? 1.0f : -1.0f;
        sign_D = (rg() % 2 == 0) ? 1.0f : -1.0f;
    }

    const float* get_proto(int idx) const { return &proto[idx * D_IN]; }
    const float* get_anchor(int k) const { return &anchors[k * D_IN]; }

    std::array<float, D_IN> noisy_copy(int idx, std::mt19937_64& rng, float noise_sd = 0.08f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, noise_sd / std::sqrt(static_cast<float>(D_IN)));
        const float* base = get_proto(idx);
        for (int d = 0; d < D_IN; ++d) out[d] = base[d] + nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    }

    std::array<float, D_IN> ambient_noise(std::mt19937_64& rng, float scale = 0.022f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, scale / std::sqrt(static_cast<float>(D_IN)));
        for (int d = 0; d < D_IN; ++d) out[d] = nd(rng);
        return out;
    }

    // Unseen test blend of prototype + neutral noise (never shown in Wake!)
    std::array<float, D_IN> unseen_probe_cue(int idx, std::mt19937_64& rng, float neut_mix = 0.45f) const {
        std::array<float, D_IN> out{};
        const float* xp = get_proto(idx);
        const float* xn = get_proto(P_NEUT);
        std::normal_distribution<float> nd(0.0f, 0.06f / std::sqrt(static_cast<float>(D_IN)));
        float p_mix = std::sqrt(std::max(0.05f, 1.0f - neut_mix * neut_mix));
        for (int d = 0; d < D_IN; ++d) {
            out[d] = p_mix * xp[d] + neut_mix * xn[d] + nd(rng);
        }
        l2_normalize(out.data(), D_IN);
        return out;
    }
};

// ============================================================================
// External Associative Knowledge Organ (Independently Rotated Latent Space!)
// - Zero shared coordinates or weights with the continuum
// - Zero text, zero valence labels, zero action commands
// - Communicates strictly via 12-anchor relational packets R(z)_k = cos(z, a_k)
// ============================================================================
struct ExternalKnowledgeOrgan {
    enum Mode {
        MODE_DISABLED = 0,
        MODE_RELIABLE = 1,
        MODE_MISLEADING = 2,
        MODE_SHUFFLED = 3
    };

    Mode mode = MODE_RELIABLE;
    int latency_min = 3;
    int latency_max = 6;
    bool permanently_withdrawn = false;

    // Organ lives in D_ORG = 192 with isometric random rotation Q_org [D_ORG x D_IN]
    std::vector<float> Q_org;    // [D_ORG x D_IN]
    std::vector<float> a_org;    // [N_ANCHORS x D_ORG]
    std::vector<float> a_org_c;  // centered anchor basis
    std::vector<float> D_org;    // [N_ANCHORS x D_ORG] ridge-dual decoder for incoming R_query

    // Organ's associative memory over latent patterns:
    // Each entry stores (key_z, next_z) in D_ORG (learned associative pairs in organ's own space)
    std::vector<std::vector<float>> keys_z;
    std::vector<std::vector<float>> vals_z;
    std::vector<float> M_assoc;  // [D_ORG x D_ORG] associative operator
    std::vector<float> z_contra_odd; // odd-turn self-contradiction vector in MODE_MISLEADING
    std::array<int, N_ANCHORS> anchor_perm{}; // for SHUFFLED_ANCHORS control
    int query_counter = 0;

    std::mt19937_64 rng;

    ExternalKnowledgeOrgan(uint64_t seed, const SensoryWorld& world, Mode m, int lat_lo, int lat_hi)
        : mode(m), latency_min(lat_lo), latency_max(lat_hi),
          rng(splitmix64(seed ^ 0x096A1001ULL)) {
        // Construct orthonormal-column isometric rotation Q_org [D_ORG x D_IN]
        auto Q_T = make_ortho(D_IN, D_ORG, splitmix64(seed ^ 0x096A7071ULL));
        Q_org.resize(D_ORG * D_IN);
        for (int r = 0; r < D_ORG; ++r) {
            for (int c = 0; c < D_IN; ++c) {
                Q_org[r * D_IN + c] = Q_T[c * D_ORG + r];
            }
        }

        // Organ anchor permutation (identity unless MODE_SHUFFLED)
        for (int k = 0; k < N_ANCHORS; ++k) anchor_perm[k] = k;
        if (mode == MODE_SHUFFLED) {
            std::mt19937_64 prng(splitmix64(seed ^ 0x540FF1EULL));
            std::shuffle(anchor_perm.begin(), anchor_perm.end(), prng);
        }

        // Embed shared sensory anchors into organ's private latent space (plus ReLU-like nonlinearity)
        a_org.resize(N_ANCHORS * D_ORG);
        for (int k = 0; k < N_ANCHORS; ++k) {
            const float* ak = world.get_anchor(anchor_perm[k]);
            float* dst = &a_org[k * D_ORG];
            for (int i = 0; i < D_ORG; ++i) {
                float u = dot_vec(&Q_org[i * D_IN], ak, D_IN);
                // Smooth asymmetric nonlinearity in private space
                dst[i] = (u > 0.0f) ? u : 0.25f * u;
            }
            l2_normalize(dst, D_ORG);
        }

        // Center anchors and build ridge-whitened dual basis D_org = (A A^T + lambda I)^{-1} A_c
        std::vector<float> mean_a(D_ORG, 0.0f);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int i = 0; i < D_ORG; ++i) mean_a[i] += a_org[k * D_ORG + i];
        }
        for (int i = 0; i < D_ORG; ++i) mean_a[i] /= static_cast<float>(N_ANCHORS);

        a_org_c.resize(N_ANCHORS * D_ORG);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int i = 0; i < D_ORG; ++i) {
                a_org_c[k * D_ORG + i] = a_org[k * D_ORG + i] - mean_a[i];
            }
        }
        build_dual_basis(a_org_c, D_ORG, 0.08f, D_org);

        // Populate organ's associative memory in its own rotated space D_ORG
        // Notice: organ does NOT know valence or action; it only stores transitions!
        auto embed_org = [&](int proto_idx) {
            std::vector<float> z(D_ORG, 0.0f);
            const float* x = world.get_proto(proto_idx);
            for (int i = 0; i < D_ORG; ++i) {
                float u = dot_vec(&Q_org[i * D_IN], x, D_IN);
                z[i] = (u > 0.0f) ? u : 0.25f * u;
            }
            l2_normalize(z.data(), D_ORG);
            return z;
        };

        auto zA = embed_org(P_A);
        auto zB = embed_org(P_B);
        auto zC = embed_org(P_C);
        auto zD1 = embed_org(P_D1);
        auto zE1 = embed_org(P_E1);
        auto zD2 = embed_org(P_D2);
        auto zE2 = embed_org(P_E2);
        auto zF = embed_org(P_F);

        M_assoc.assign(D_ORG * D_ORG, 0.0f);
        auto add_assoc = [&](const std::vector<float>& src, const std::vector<float>& dst) {
            keys_z.push_back(src);
            vals_z.push_back(dst);
        };

        if (mode == MODE_RELIABLE || mode == MODE_SHUFFLED) {
            // True world transitions (in SHUFFLED, knowledge is intact but anchor basis is corrupted!)
            add_assoc(zA, zB);
            add_assoc(zB, zC); // The missing bridge!
            add_assoc(zD1, zE1);
            add_assoc(zD2, zE2);
        } else if (mode == MODE_MISLEADING) {
            // Systematically inverted/contradictory associative hints:
            // - A -> E1 (contradicts organism's observed A -> B!)
            // - D1 -> F, D2 -> F (contradicts D1->E1, D2->E2!)
            // - B -> contradictory decoy (false F blended with incoherent ungrounded orthogonal drift)
            std::vector<float> z_noise(D_ORG, 0.0f);
            std::normal_distribution<float> nd_m(0.0f, 1.0f);
            for (int i = 0; i < D_ORG; ++i) z_noise[i] = nd_m(rng);
            l2_normalize(z_noise.data(), D_ORG);
            std::vector<float> z_contra(D_ORG, 0.0f);
            z_contra_odd.assign(D_ORG, 0.0f);
            for (int i = 0; i < D_ORG; ++i) {
                z_contra[i] = 0.58f * zF[i] - 0.35f * zC[i] + 0.73f * z_noise[i];
                z_contra_odd[i] = 0.58f * zF[i] - 0.35f * zC[i] - 0.73f * z_noise[i];
            }
            l2_normalize(z_contra.data(), D_ORG);
            l2_normalize(z_contra_odd.data(), D_ORG);
            add_assoc(zA, zE1);
            add_assoc(zD1, zF);
            add_assoc(zD2, zF);
            add_assoc(zB, z_contra);
        }

        // Build ridge-regularized associative operator M_assoc from (keys_z -> vals_z)
        // Since keys_z are nearly orthogonal in D_ORG, simple outer-product Hebbian map works cleanly
        for (size_t m = 0; m < keys_z.size(); ++m) {
            for (int i = 0; i < D_ORG; ++i) {
                float vi = vals_z[m][i];
                for (int j = 0; j < D_ORG; ++j) {
                    M_assoc[i * D_ORG + j] += vi * keys_z[m][j];
                }
            }
        }
    }

    static void build_dual_basis(const std::vector<float>& A_c, int dim, float ridge,
                                 std::vector<float>& D_out) {
        // Solve (G + ridge * I) * C = I_12 where G_{km} = dot(A_c[k], A_c[m])
        double G[N_ANCHORS][N_ANCHORS]{};
        double invG[N_ANCHORS][N_ANCHORS]{};
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int m = 0; m < N_ANCHORS; ++m) {
                G[k][m] = dot_vec(&A_c[k * dim], &A_c[m * dim], dim);
                if (k == m) G[k][m] += ridge;
                invG[k][m] = (k == m) ? 1.0 : 0.0;
            }
        }
        // Gauss-Jordan inversion (12x12)
        for (int col = 0; col < N_ANCHORS; ++col) {
            int piv = col;
            for (int r = col + 1; r < N_ANCHORS; ++r) {
                if (std::fabs(G[r][col]) > std::fabs(G[piv][col])) piv = r;
            }
            for (int c = 0; c < N_ANCHORS; ++c) {
                std::swap(G[col][c], G[piv][c]);
                std::swap(invG[col][c], invG[piv][c]);
            }
            double diag = std::max(1e-9, std::fabs(G[col][col])) * (G[col][col] >= 0 ? 1.0 : -1.0);
            for (int c = 0; c < N_ANCHORS; ++c) {
                G[col][c] /= diag;
                invG[col][c] /= diag;
            }
            for (int r = 0; r < N_ANCHORS; ++r) {
                if (r == col) continue;
                double f = G[r][col];
                for (int c = 0; c < N_ANCHORS; ++c) {
                    G[r][c] -= f * G[col][c];
                    invG[r][c] -= f * invG[col][c];
                }
            }
        }
        D_out.assign(N_ANCHORS * dim, 0.0f);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int m = 0; m < N_ANCHORS; ++m) {
                float w = static_cast<float>(invG[k][m]);
                for (int i = 0; i < dim; ++i) {
                    D_out[k * dim + i] += w * A_c[m * dim + i];
                }
            }
        }
    }

    std::array<float, N_ANCHORS> encode_packet(const std::vector<float>& z) const {
        std::array<float, N_ANCHORS> R{};
        double mean_r = 0.0;
        for (int k = 0; k < N_ANCHORS; ++k) {
            R[k] = cosine_sim(z.data(), &a_org[k * D_ORG], D_ORG);
            mean_r += R[k];
        }
        mean_r /= static_cast<double>(N_ANCHORS);
        for (int k = 0; k < N_ANCHORS; ++k) R[k] -= static_cast<float>(mean_r);
        l2_normalize(R.data(), N_ANCHORS);
        return R;
    }

    bool query(const std::array<float, N_ANCHORS>& R_in,
               std::array<float, N_ANCHORS>& R_out,
               int& out_latency) {
        if (mode == MODE_DISABLED || permanently_withdrawn) return false;

        // Reconstruct query in organ's own rotated space D_ORG
        std::vector<float> z_q(D_ORG, 0.0f);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int i = 0; i < D_ORG; ++i) {
                z_q[i] += R_in[k] * D_org[k * D_ORG + i];
            }
        }
        if (norm_vec(z_q.data(), D_ORG) < 1e-6f) return false;
        l2_normalize(z_q.data(), D_ORG);

        // Modern Hopfield / softmax associative retrieval in organ's rotated space D_ORG
        std::vector<double> sims(keys_z.size(), 0.0);
        double max_s = -1e9;
        for (size_t m = 0; m < keys_z.size(); ++m) {
            sims[m] = cosine_sim(z_q.data(), keys_z[m].data(), D_ORG);
            max_s = std::max(max_s, sims[m]);
        }
        std::vector<float> z_ret(D_ORG, 0.0f);
        if (max_s < 0.22) {
            // Weak/unmatched ambient query -> low-SNR noise return
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int i = 0; i < D_ORG; ++i) z_ret[i] = nd(rng);
        } else {
            double wsum = 0.0;
            const double beta = 12.0;
            for (size_t m = 0; m < keys_z.size(); ++m) {
                double w = std::exp(beta * (sims[m] - max_s));
                wsum += w;
                for (int i = 0; i < D_ORG; ++i) {
                    z_ret[i] += static_cast<float>(w) * vals_z[m][i];
                }
            }
            for (int i = 0; i < D_ORG; ++i) z_ret[i] /= static_cast<float>(wsum);
        }
        l2_normalize(z_ret.data(), D_ORG);

        // Alternating contradiction in MISLEADING_ORGAN (self-contradictory drift while preserving false F bias)
        if (mode == MODE_MISLEADING && !z_contra_odd.empty()) {
            if ((query_counter % 2) == 1) {
                z_ret = z_contra_odd;
            }
        }
        query_counter++;

        R_out = encode_packet(z_ret);
        int span = std::max(1, latency_max - latency_min + 1);
        out_latency = latency_min + static_cast<int>(rng() % span);
        return true;
    }
};

struct PendingOrganReply {
    int deliver_tick = 0;
    std::array<float, N_ANCHORS> R_query{};
    std::array<float, N_ANCHORS> R_ret{};
    std::vector<float> r_origin;
};

// ============================================================================
// SC11_ENDOGENOUS_CONSULT Medium (Local E/I + 3-Mod + STC + 12-Anchor Organ Port)
// ============================================================================
struct EndogenousConsultMedium {
    bool trust_gate_enabled = true; // false => SC11_MISLEADING_NO_TRUST_GATE
    bool random_consult_mode = false;
    float random_consult_prob = 0.0f;

    // Local E/I neighborhood weights (16x16 <-> 8x8)
    std::vector<std::vector<std::pair<int, float>>> ei_neighbors;
    std::vector<std::vector<std::pair<int, float>>> ie_neighbors;

    // Private sensory weights
    std::vector<float> W_in;  // [D_SP x D_IN]
    std::vector<float> W_gen; // [D_IN x D_SP]

    // Private 12-anchor calibration embeddings (built purely from sensory anchors S_anc)
    std::vector<float> a_med;   // [N_ANCHORS x D_SP]
    std::vector<float> a_med_c; // [N_ANCHORS x D_SP] centered
    std::vector<float> D_med;   // [N_ANCHORS x D_SP] ridge-dual decoder

    // Fast/Slow/Retrograde/Attractor weights + Synaptic Tags
    std::vector<float> W_fast;
    std::vector<float> W_slow;
    std::vector<float> W_back;
    std::vector<float> W_attr;
    std::vector<float> Tag;

    // Fast/Slow valence readouts + tag
    std::vector<float> w_val_slow;
    std::vector<float> tag_val;

    // Cellular states
    std::vector<float> r_curr;
    std::vector<float> r_prev;
    std::vector<float> r_trace;
    std::vector<float> r_wm;     // working-memory context trace (tau ~ 5.5 ticks)
    std::vector<float> r_q_trace;// local medium trace of the state that initiated the pending inquiry
    std::vector<float> r_q_chain;// local medium trace of the preceding chain state (e.g. A before B)
    std::vector<float> b_adapt;
    std::vector<float> e_exc;
    std::vector<float> theta;

    // 3-timescale modulation
    float nu_ne = 0.0f;
    float nu_da = 0.0f;
    float mu_mood = 0.0f;

    // Organ trust & epistemic consultation state
    float w_organ = 0.28f;           // cautious initial prior trust in external organ [0, 1]
    float v_consult = 0.0f;          // Schurger epistemic consultation accumulator
    int consult_refractory = 0;
    float epi_tension = 0.0f;
    float sens_ema = 0.25f;          // local running average of recent sensory drive energy
    float organ_cap_boost = 0.0f;    // transient plasticity-capture gate after organ-assisted discovery
    std::vector<float> q_slot_elig;  // per-pending-inquiry local eligibility trace (decays 0.84/tick)

    // Short sensory-verification memory of last organ hint (for Wake & Silence consistency)
    bool has_last_hint = false;
    std::array<float, N_ANCHORS> last_R_q{};
    std::array<float, N_ANCHORS> last_R_ret{};
    std::vector<float> last_r_cand;
    int last_hint_age = 999;

    // Pending incoming candidate drive for next settle tick (from accepted fresh organ reply)
    std::vector<float> pending_organ_h;
    bool has_pending_organ_h = false;

    // Schurger action accumulator [APPROACH, INVESTIGATE, ABSTAIN]
    std::array<float, N_ACTIONS> v_act = {0.0f, 0.0f, 0.4f};

    std::mt19937_64 rng;

    EndogenousConsultMedium(uint64_t seed, const SensoryWorld& world,
                            bool trust_on, bool rand_consult, float rand_p)
        : trust_gate_enabled(trust_on),
          random_consult_mode(rand_consult),
          random_consult_prob(rand_p),
          rng(splitmix64(seed ^ 0xC11E04ULL)) {
        init_topology();
        std::mt19937_64 wrng(splitmix64(seed ^ 0x7104ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(wrng);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        W_gen.assign(D_IN * D_SP, 0.0f);
        W_fast.assign(D_SP * D_SP, 0.0f);
        W_slow.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        Tag.assign(D_SP * D_SP, 0.0f);

        w_val_slow.assign(D_SP, 0.0f);
        tag_val.assign(D_SP, 0.0f);

        r_curr.assign(D_SP, 0.0f);
        r_prev.assign(D_SP, 0.0f);
        r_trace.assign(D_SP, 0.0f);
        r_wm.assign(D_SP, 0.0f);
        r_q_trace.assign(D_SP, 0.0f);
        r_q_chain.assign(D_SP, 0.0f);
        b_adapt.assign(D_SP, 0.0f);
        e_exc.assign(D_SP, 0.02f);
        theta.assign(D_SP, 0.36f);

        last_r_cand.assign(D_SP, 0.0f);
        pending_organ_h.assign(D_SP, 0.0f);

        if (!trust_gate_enabled) {
            w_organ = 0.88f; // Ablation: blind trust pinned high
        }

        // Calibrate private 12-anchor basis purely from sensory anchors S_anc through W_in
        a_med.resize(N_ANCHORS * D_SP);
        for (int k = 0; k < N_ANCHORS; ++k) {
            const float* ak = world.get_anchor(k);
            float* dst = &a_med[k * D_SP];
            for (int i = 0; i < D_SP; ++i) {
                dst[i] = dot_vec(&W_in[i * D_IN], ak, D_IN);
            }
            l2_normalize(dst, D_SP);
        }
        std::vector<float> mean_a(D_SP, 0.0f);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int i = 0; i < D_SP; ++i) mean_a[i] += a_med[k * D_SP + i];
        }
        for (int i = 0; i < D_SP; ++i) mean_a[i] /= static_cast<float>(N_ANCHORS);

        a_med_c.resize(N_ANCHORS * D_SP);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int i = 0; i < D_SP; ++i) {
                a_med_c[k * D_SP + i] = a_med[k * D_SP + i] - mean_a[i];
            }
        }
        ExternalKnowledgeOrgan::build_dual_basis(a_med_c, D_SP, 0.08f, D_med);
    }

    void init_topology() {
        ei_neighbors.assign(N_INH, {});
        ie_neighbors.assign(D_SP, {});
        auto wrap_dist = [](int a, int b, int W) {
            int d = std::abs(a - b);
            return std::min(d, W - d);
        };
        for (int iy = 0; iy < GRID_I; ++iy) {
            for (int ix = 0; ix < GRID_I; ++ix) {
                int k = iy * GRID_I + ix;
                int cy = iy * 2;
                int cx = ix * 2;
                double wsum = 0.0;
                std::vector<std::pair<int, float>> tmp;
                for (int ey = 0; ey < GRID_W; ++ey) {
                    int dy = wrap_dist(ey, cy, GRID_W);
                    if (dy > 4) continue;
                    for (int ex = 0; ex < GRID_W; ++ex) {
                        int dx = wrap_dist(ex, cx, GRID_W);
                        if (dx > 4) continue;
                        float d2 = static_cast<float>(dx * dx + dy * dy);
                        float w = std::exp(-d2 / (2.0f * 1.55f * 1.55f)) +
                                  0.22f * std::exp(-d2 / (2.0f * 3.2f * 3.2f));
                        int j = ey * GRID_W + ex;
                        tmp.push_back({j, w});
                        wsum += w;
                    }
                }
                for (auto& p : tmp) {
                    float wn = p.second / static_cast<float>(wsum);
                    ei_neighbors[k].push_back({p.first, wn});
                    ie_neighbors[p.first].push_back({k, wn});
                }
            }
        }
    }

    void settle_local_ei(const std::vector<float>& h_base, std::vector<float>& r_out,
                         int n_iters = 4, bool use_attr = true) const {
        std::vector<float> r(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float pos = std::max(0.0f, h_base[i] - theta[i]);
            r[i] = (pos * pos) / (0.14f + pos * pos);
        }
        std::vector<float> q_inh(N_INH, 0.0f);
        std::vector<float> r_next(D_SP, 0.0f);

        for (int it = 0; it < n_iters; ++it) {
            for (int k = 0; k < N_INH; ++k) {
                double s = 0.0;
                for (const auto& pw : ei_neighbors[k]) s += static_cast<double>(pw.second) * r[pw.first];
                q_inh[k] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                double inh_s = 0.0;
                for (const auto& pw : ie_neighbors[i]) inh_s += static_cast<double>(pw.second) * q_inh[pw.first];
                float inh = static_cast<float>(inh_s);
                double attr_s = 0.0;
                if (use_attr) {
                    const float* wa = &W_attr[i * D_SP];
                    for (int j = 0; j < D_SP; ++j) {
                        if (r[j] > 1e-4f) attr_s += static_cast<double>(wa[j]) * r[j];
                    }
                }
                float fg = std::max(0.15f, 1.0f - 0.55f * b_adapt[i]);
                float u = h_base[i] + 0.65f * fg * static_cast<float>(attr_s) - theta[i] - 1.35f * inh;
                float pos = std::max(0.0f, u);
                float div_denom = 0.12f + 1.45f * inh * inh + pos * pos;
                float r_target = (pos * pos) / div_denom;
                r_next[i] = 0.30f * r[i] + 0.70f * r_target;
            }
            r.swap(r_next);
        }
        r_out = std::move(r);
    }

    void encode_readonly(const float* x, std::vector<float>& r_out) const {
        std::vector<float> h(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float sens = 1.70f * dot_vec(&W_in[i * D_IN], x, D_IN);
            h[i] = sens + 0.25f * mu_mood * w_val_slow[i];
        }
        settle_local_ei(h, r_out, 3, true);
    }

    float eval_r_raw(const std::vector<float>& r) const {
        double s = 0.0;
        double r2 = 0.25;
        for (int i = 0; i < D_SP; ++i) {
            s += static_cast<double>(w_val_slow[i]) * r[i];
            r2 += static_cast<double>(r[i]) * r[i];
        }
        return clampf(static_cast<float>(s / std::sqrt(r2)), -2.5f, 2.5f);
    }

    float eval_r(const std::vector<float>& r) const {
        return clampf(eval_r_raw(r) + 0.35f * mu_mood, -2.5f, 2.5f);
    }

    float eval_valence(const float* x) const {
        std::vector<float> r;
        encode_readonly(x, r);
        return eval_r(r);
    }

    void matvec_rec(const std::vector<float>& r_in, std::vector<float>& out_fwd,
                    std::vector<float>& out_bwd) const {
        out_fwd.assign(D_SP, 0.0f);
        out_bwd.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double sf = 0.0, sb = 0.0;
            const float* wf = &W_fast[i * D_SP];
            const float* ws = &W_slow[i * D_SP];
            const float* wb = &W_back[i * D_SP];
            for (int j = 0; j < D_SP; ++j) {
                if (r_in[j] > 1e-4f) {
                    sf += (static_cast<double>(wf[j]) + static_cast<double>(ws[j])) * r_in[j];
                    sb += static_cast<double>(wb[j]) * r_in[j];
                }
            }
            out_fwd[i] = static_cast<float>(sf);
            out_bwd[i] = static_cast<float>(sb);
        }
    }

    std::array<float, N_ANCHORS> encode_relational_packet(const std::vector<float>& r) const {
        std::array<float, N_ANCHORS> R{};
        double mean_r = 0.0;
        for (int k = 0; k < N_ANCHORS; ++k) {
            R[k] = cosine_sim(r.data(), &a_med[k * D_SP], D_SP);
            mean_r += R[k];
        }
        mean_r /= static_cast<double>(N_ANCHORS);
        for (int k = 0; k < N_ANCHORS; ++k) R[k] -= static_cast<float>(mean_r);
        l2_normalize(R.data(), N_ANCHORS);
        return R;
    }

    void decode_relational_packet(const std::array<float, N_ANCHORS>& R_ret,
                                  std::vector<float>& h_cand,
                                  std::vector<float>& r_cand,
                                  float& out_attr_coh,
                                  float& out_val_cand,
                                  float& out_neg_contra) const {
        h_cand.assign(D_SP, 0.0f);
        for (int k = 0; k < N_ANCHORS; ++k) {
            for (int i = 0; i < D_SP; ++i) {
                h_cand[i] += R_ret[k] * D_med[k * D_SP + i];
            }
        }
        // Normalize h_cand to zero-mean unit-std, then scale to match sensory drive std (0.125 * 3.0 = 0.375)
        double mean_h = 0.0, sq_h = 0.0;
        for (float v : h_cand) mean_h += v;
        mean_h /= static_cast<double>(D_SP);
        for (float& v : h_cand) { v -= static_cast<float>(mean_h); sq_h += double(v) * v; }
        float inv_sd = 1.0f / static_cast<float>(std::sqrt(sq_h / D_SP + 1e-12));
        for (float& v : h_cand) v *= inv_sd;

        // Build excitatory membrane drive to settle via W_attr without fatigue bias
        std::vector<float> h_probe(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            h_probe[i] = 0.56f * std::max(0.0f, h_cand[i] - 0.35f);
        }
        settle_local_ei(h_probe, r_cand, 5, true);

        float r_cand_norm = norm_vec(r_cand.data(), D_SP);
        out_attr_coh = 0.0f;
        if (r_cand_norm > 0.15f) {
            std::vector<float> attr_p(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* wa = &W_attr[i * D_SP];
                for (int j = 0; j < D_SP; ++j) {
                    if (r_cand[j] > 1e-4f) s += static_cast<double>(wa[j]) * r_cand[j];
                }
                attr_p[i] = static_cast<float>(s);
            }
            out_attr_coh = cosine_sim(r_cand.data(), attr_p.data(), D_SP);
        }
        out_val_cand = (r_cand_norm > 0.15f) ? eval_r_raw(r_cand) : 0.0f;

        out_neg_contra = 0.0f;
    }

    // Process an incoming organ reply that just arrived at tick t
    // Returns true if fresh & assimilated (not stale), false if rejected as stale!
    bool receive_organ_reply(const PendingOrganReply& rep, bool& out_rejected_trust, bool debug = false) {
        out_rejected_trust = false;
        // 1. Asynchronous Stale Rejection Check:
        //    Requires BOTH active local inquiry eligibility (q_elig >= 0.22, tau~5.5 ticks)
        //    AND trajectory alignment with query origin (sim_origin >= 0.42).
        float q_elig = q_slot_elig.empty() ? 0.0f : q_slot_elig.front();
        if (!q_slot_elig.empty()) q_slot_elig.erase(q_slot_elig.begin());

        float wm_norm = norm_vec(r_wm.data(), D_SP);
        float sim_curr = (norm_vec(r_curr.data(), D_SP) > 0.18f)
                             ? cosine_sim(r_curr.data(), rep.r_origin.data(), D_SP)
                             : 0.0f;
        float sim_wm = (wm_norm > 0.03f)
                           ? cosine_sim(r_wm.data(), rep.r_origin.data(), D_SP)
                           : 0.0f;
        float sim_origin = std::max(sim_curr, sim_wm);
        if (q_elig < 0.22f || sim_origin < 0.42f) {
            return false; // STALE! Safely discarded
        }

        // 2. Decode 12-anchor relational reply via private anchor basis
        std::vector<float> h_cand, r_cand;
        float attr_coh = 0.0f, val_cand = 0.0f, neg_contra = 0.0f;
        decode_relational_packet(rep.R_ret, h_cand, r_cand, attr_coh, val_cand, neg_contra);

        // 3. Internal consistency check against recent reply to virtually the same query
        float repeat_conflict = 0.0f;
        if (has_last_hint && last_hint_age < 120) {
            float q_sim = cosine_sim(rep.R_query.data(), last_R_q.data(), N_ANCHORS);
            float ret_sim = cosine_sim(rep.R_ret.data(), last_R_ret.data(), N_ANCHORS);
            if (q_sim > 0.86f && ret_sim < 0.25f) {
                repeat_conflict = 0.90f; // Self-contradictory organ!
            }
        }

        // 4. Evaluate coherence vs conflict (trust calibration)
        float coh_score = attr_coh * (0.50f + 0.50f * std::min(1.0f, std::fabs(val_cand)));
        float conflict_org = repeat_conflict;
        if (attr_coh < 0.44f) {
            conflict_org += 0.45f + 2.50f * (0.44f - attr_coh);
        }
        // Check contradiction against medium's own already-known forward association at rep.r_origin
        if (norm_vec(rep.r_origin.data(), D_SP) > 0.15f && norm_vec(r_cand.data(), D_SP) > 0.15f) {
            std::vector<float> orig_fwd, orig_bwd;
            matvec_rec(rep.r_origin, orig_fwd, orig_bwd);
            if (norm_vec(orig_fwd.data(), D_SP) > 0.65f &&
                cosine_sim(orig_fwd.data(), r_cand.data(), D_SP) < 0.25f) {
                conflict_org += 0.85f;
            }
        }

        if (debug) {
            std::printf("  [DBG reply] sim_orig=%.2f q_elig=%.2f attr_coh=%.3f val_cand=%.3f neg_c=%.2f rpt_c=%.2f conf=%.2f coh=%.3f w_org=%.3f\n",
                        sim_origin, q_elig, attr_coh, val_cand, neg_contra, repeat_conflict, conflict_org, coh_score, w_organ);
        }

        if (trust_gate_enabled) {
            if (conflict_org > 0.16f || coh_score < 0.22f) {
                nu_ne = clampf(nu_ne + 0.65f * std::max(0.25f, conflict_org), 0.0f, 2.0f);
                w_organ = clampf(w_organ * 0.28f, 0.0f, 1.0f);
                out_rejected_trust = true;
            } else {
                nu_da = clampf(nu_da + 0.35f * coh_score, 0.0f, 2.0f);
                w_organ = clampf(w_organ + 0.30f * (0.96f - w_organ), 0.0f, 0.98f);
            }
        } else {
            // Ablation: blind trust ignores conflict!
            w_organ = 0.88f;
        }

        last_R_q = rep.R_query;
        last_R_ret = rep.R_ret;
        last_r_cand = r_cand;
        has_last_hint = true;
        last_hint_age = 0;

        // 5. Inject ONLY as a weak w_organ-gated candidate perturbation (NEVER writes W_slow directly!)
        if (w_organ > 0.20f && norm_vec(r_cand.data(), D_SP) > 0.10f) {
            std::vector<float> r_unit = r_cand;
            l2_normalize(r_unit.data(), D_SP);
            float gain = 2.95f + 1.55f * w_organ;
            for (int i = 0; i < D_SP; ++i) {
                pending_organ_h[i] = gain * r_unit[i];
            }
            has_pending_organ_h = true;
        }
        return true;
    }

    struct TickOut {
        int action = ACT_ABSTAIN;
        bool emit_consult = false;
        std::array<float, N_ANCHORS> R_query{};
    };

    TickOut step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(rng);
        std::array<float, N_ACTIONS> act_eps{};
        for (int a = 0; a < N_ACTIONS; ++a) act_eps[a] = nd(rng);

        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong_sens = (x_norm > 0.20f);
        sens_ema = 0.93f * sens_ema + 0.07f * clampf(x_norm, 0.0f, 1.0f);
        for (float& qe : q_slot_elig) qe *= 0.84f;

        r_prev = r_curr;
        float prev_norm = norm_vec(r_prev.data(), D_SP);

        // 1. Decay fatigue & excitability
        float exc_decay = has_strong_sens ? 0.9965f : 0.9978f;
        for (int i = 0; i < D_SP; ++i) {
            b_adapt[i] = 0.88f * b_adapt[i] + 0.92f * r_prev[i];
            e_exc[i] = exc_decay * e_exc[i] + (1.0f - exc_decay) * 0.015f;
        }

        // 2. Recurrent associative drives from r_prev
        std::vector<float> fwd_drive, bwd_drive;
        if (prev_norm > 0.12f) {
            matvec_rec(r_prev, fwd_drive, bwd_drive);
        } else {
            fwd_drive.assign(D_SP, 0.0f);
            bwd_drive.assign(D_SP, 0.0f);
        }

        // Age last hint memory for silence self-consistency checks
        if (last_hint_age < 999) last_hint_age++;

        // 3. Build excitatory membrane drive h_base[i]
        float g_sens = 1.70f * (1.0f + 0.15f * nu_ne);
        bool used_organ_h = has_pending_organ_h;
        float rec_weight = has_strong_sens ? 0.12f : (used_organ_h ? 0.20f : 1.15f);
        float exc_gain = used_organ_h ? 0.35f : ((prev_norm > 0.15f) ? (0.45f + 0.15f * nu_ne) : (1.38f + 0.25f * nu_ne));

        std::vector<float> h_base(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float s_drv = g_sens * dot_vec(&W_in[i * D_IN], x_in, D_IN);
            float fg_self = std::max(0.0f, 1.0f - 1.95f * b_adapt[i]);
            float fg_trans = has_strong_sens ? 1.0f : std::max(0.0f, 1.0f - 0.90f * b_adapt[i]);
            float rec_drv = rec_weight * (fwd_drive[i] + 0.35f * bwd_drive[i]) * fg_trans;
            float exc_drv = (has_strong_sens ? 0.02f : exc_gain) * e_exc[i] * fg_self;
            float active_mod = (has_strong_sens || prev_norm > 0.15f) ? 1.0f : 0.0f;
            float mood_drv = active_mod * (has_strong_sens ? 0.22f : 0.04f) * mu_mood * w_val_slow[i];
            float adapt_hyp = has_strong_sens ? 0.0f : (0.35f * b_adapt[i]);
            float noise_drv = (has_strong_sens ? 0.008f : 0.018f) * eps[i];
            float org_drv = used_organ_h ? pending_organ_h[i] : 0.0f;
            h_base[i] = s_drv + rec_drv + exc_drv + mood_drv + org_drv - adapt_hyp + noise_drv;
        }
        if (used_organ_h) {
            has_pending_organ_h = false;
            std::fill(pending_organ_h.begin(), pending_organ_h.end(), 0.0f);
        }

        // 4. Settle via Local E/I divisive inhibition
        settle_local_ei(h_base, r_curr, 4, true);

        // Snapshot pre-tick working-memory trace BEFORE updating r_wm with r_curr
        std::vector<float> r_wm_prev = r_wm;
        float curr_norm_pre = norm_vec(r_curr.data(), D_SP);
        for (int i = 0; i < D_SP; ++i) {
            if (curr_norm_pre > 0.22f) {
                r_wm[i] = 0.82f * r_wm[i] + 0.28f * r_curr[i];
            } else {
                r_wm[i] *= 0.84f;
            }
            r_q_trace[i] *= 0.86f;
            r_q_chain[i] *= 0.86f;
        }

        float curr_norm = norm_vec(r_curr.data(), D_SP);
        if (!freeze_plast && curr_norm > 0.15f) {
            float target_r = 0.025f;
            for (int i = 0; i < D_SP; ++i) {
                theta[i] = clampf(theta[i] + 0.002f * (r_curr[i] - target_r), 0.30f, 0.48f);
            }
        }

        // 5. Evaluate local associative drives AT r_curr (is r_curr an unresolved dead-end?)
        std::vector<float> curr_fwd, curr_bwd;
        float curr_fwd_norm = 0.0f, curr_bwd_norm = 0.0f;
        if (curr_norm > 0.15f) {
            matvec_rec(r_curr, curr_fwd, curr_bwd);
            curr_fwd_norm = norm_vec(curr_fwd.data(), D_SP);
            curr_bwd_norm = norm_vec(curr_bwd.data(), D_SP);
        }

        float link_align = 0.0f;
        if (prev_norm > 0.15f && curr_norm > 0.15f) {
            float fn = norm_vec(fwd_drive.data(), D_SP);
            float bn = norm_vec(bwd_drive.data(), D_SP);
            float cf = (fn > 0.20f) ? cosine_sim(r_curr.data(), fwd_drive.data(), D_SP) : 0.0f;
            float cb = (bn > 0.20f) ? cosine_sim(r_curr.data(), bwd_drive.data(), D_SP) : 0.0f;
            link_align = std::max(cf, cb);
        }
        float self_cos = (prev_norm > 0.15f && curr_norm > 0.15f)
                             ? cosine_sim(r_prev.data(), r_curr.data(), D_SP)
                             : 0.0f;
        bool transitioned = (prev_norm > 0.15f && curr_norm > 0.15f && self_cos < 0.55f);

        float val_raw_curr = eval_r_raw(r_curr);
        float val_raw_prev = eval_r_raw(r_prev);
        float val_curr = eval_r(r_curr);

        // 6. Compute purely local associative epistemic tension (ZERO oracle!)
        // High when: active assembly (curr_norm>0.22) is linked from a chain (bwd_ratio high)
        // BUT has NO novel forward continuation beyond current/prev state AND NO local valence grounding!
        float dead_end_score = 0.0f;
        if (curr_norm > 0.22f) {
            // Subtract projection of curr_fwd onto r_curr & r_prev so A->B self-echo doesn't mask B's dead-end
            std::vector<float> fwd_nov = curr_fwd;
            float rc_n2 = dot_vec(r_curr.data(), r_curr.data(), D_SP) + 1e-6f;
            float pc = dot_vec(fwd_nov.data(), r_curr.data(), D_SP) / rc_n2;
            if (pc > 0.0f) for (int i = 0; i < D_SP; ++i) fwd_nov[i] -= pc * r_curr[i];
            if (prev_norm > 0.15f) {
                float rp_n2 = dot_vec(r_prev.data(), r_prev.data(), D_SP) + 1e-6f;
                float pp = dot_vec(fwd_nov.data(), r_prev.data(), D_SP) / rp_n2;
                if (pp > 0.0f) for (int i = 0; i < D_SP; ++i) fwd_nov[i] -= pp * r_prev[i];
            }
            // Local unsigned valence grounding (weighted L1 mean prevents E1+E2 cancellation from mimicking B)
            double abs_v_num = 0.0, r_l1 = 0.50;
            for (int i = 0; i < D_SP; ++i) {
                abs_v_num += std::fabs(static_cast<double>(w_val_slow[i])) * r_curr[i];
                r_l1 += static_cast<double>(r_curr[i]);
            }
            float abs_val_mag = static_cast<float>(abs_v_num / r_l1);

            float fwd_nov_norm = norm_vec(fwd_nov.data(), D_SP);
            float bwd_ratio = curr_bwd_norm / std::max(0.20f, curr_norm);
            float fwd_ratio = fwd_nov_norm / std::max(0.20f, curr_norm);
            float has_chain_origin = clampf((bwd_ratio - 0.36f) * 3.0f, 0.0f, 1.0f);
            float lacks_fwd = clampf((0.68f - fwd_ratio) * 2.5f, 0.0f, 1.0f);
            float lacks_val = clampf((0.40f - std::max(std::fabs(val_raw_curr), 0.85f * abs_val_mag)) * 2.5f, 0.0f, 1.0f);
            dead_end_score = has_chain_origin * lacks_fwd * lacks_val;
        }
        // Novelty tension during early wake when strong sensory stimulus lacks W_attr/fwd predictability
        float wake_novelty = (has_strong_sens && curr_norm > 0.22f && curr_fwd_norm < 0.25f && !has_ext_val)
                                 ? 0.45f : 0.0f;
        epi_tension = 0.60f * epi_tension + 0.40f * (dead_end_score + 0.50f * wake_novelty);

        // 7. Plasticity & Synaptic Tagging and Capture (STC)
        float coh_int = 0.0f;
        float conflict_raw = 0.55f * dead_end_score + wake_novelty;
        if (has_ext_val) {
            conflict_raw += 0.45f * std::fabs(ext_val - val_raw_curr);
        }

        if (!freeze_plast) {
            std::vector<int> act_c, act_p, act_t;
            for (int i = 0; i < D_SP; ++i) {
                if (r_curr[i] > 0.08f) act_c.push_back(i);
                if (r_prev[i] > 0.08f) act_p.push_back(i);
                if (r_trace[i] > 0.03f) act_t.push_back(i);
            }

            // Auto-associative W_attr update during wake sensory exposure (NLMS-normalized!)
            if (has_strong_sens && curr_norm > 0.15f) {
                float r2_a = 0.20f;
                for (int j : act_c) r2_a += r_curr[j] * r_curr[j];
                float eta_a = 0.55f / r2_a;
                for (int i : act_c) {
                    double pred_i = 0.0;
                    const float* row = &W_attr[i * D_SP];
                    for (int j : act_c) pred_i += static_cast<double>(row[j]) * r_curr[j];
                    float err = r_curr[i] - static_cast<float>(pred_i);
                    float* wrow = &W_attr[i * D_SP];
                    for (int j : act_c) {
                        wrow[j] = clampf(wrow[j] + eta_a * err * r_curr[j], -1.2f, 1.2f);
                    }
                }
            }

            // Fast + retrograde associative learning during wake transitions
            if (has_strong_sens && prev_norm > 0.15f && curr_norm > 0.15f && transitioned) {
                float r2_p = 0.20f;
                for (int j : act_p) r2_p += r_prev[j] * r_prev[j];
                float eta_f = 0.65f / r2_p;
                for (int i = 0; i < D_SP; ++i) {
                    float err = r_curr[i] - fwd_drive[i];
                    if (std::fabs(err) < 1e-5f) continue;
                    float* wf = &W_fast[i * D_SP];
                    float* ws = &W_slow[i * D_SP];
                    for (int j : act_p) {
                        wf[j] = clampf(0.9988f * wf[j] + eta_f * err * r_prev[j], -1.2f, 1.2f);
                        ws[j] = clampf(ws[j] + 0.22f * eta_f * err * r_prev[j], -1.2f, 1.2f);
                    }
                }
                std::vector<float> bwd_from_curr(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* wb = &W_back[i * D_SP];
                    for (int j : act_c) s += static_cast<double>(wb[j]) * r_curr[j];
                    bwd_from_curr[i] = static_cast<float>(s);
                }
                float r2_c = 0.25f;
                for (int j : act_c) r2_c += r_curr[j] * r_curr[j];
                float eta_b = 0.55f / r2_c;
                for (int i = 0; i < D_SP; ++i) {
                    float err = r_prev[i] - bwd_from_curr[i];
                    if (std::fabs(err) < 1e-5f) continue;
                    float* wb = &W_back[i * D_SP];
                    for (int j : act_c) {
                        wb[j] = clampf(0.9985f * wb[j] + eta_b * err * r_curr[j], -1.2f, 1.2f);
                    }
                }
                for (int i : act_c) e_exc[i] = clampf(e_exc[i] + 0.16f * r_curr[i], 0.015f, 0.42f);
                for (int i : act_p) e_exc[i] = clampf(e_exc[i] + 0.16f * r_prev[i], 0.015f, 0.42f);
                // Unresolved transition end (no valence, no forward continuation) holds Zeigarnik excitability
                if (!has_ext_val && curr_fwd_norm < 0.25f && std::fabs(val_raw_curr) < 0.25f) {
                    for (int i : act_c) e_exc[i] = clampf(e_exc[i] + 0.36f * r_curr[i], 0.015f, 0.42f);
                    for (int i : act_p) e_exc[i] = clampf(e_exc[i] + 0.34f * r_prev[i], 0.015f, 0.42f);
                }
            }

            // External outcome valence learning (NLMS-normalized to L2 norm readout)
            if (has_ext_val && curr_norm > 0.15f) {
                float err_v = ext_val - val_raw_curr;
                float r2sum = 0.25f;
                for (int i : act_c) r2sum += r_curr[i] * r_curr[i];
                float eta_v = 0.85f * std::sqrt(r2sum) / r2sum;
                float boost = 0.06f * clampf(std::fabs(err_v), 0.0f, 2.0f);
                for (int i : act_c) {
                    w_val_slow[i] = clampf(w_val_slow[i] + eta_v * err_v * r_curr[i], -2.5f, 2.5f);
                    e_exc[i] = clampf(e_exc[i] + boost * r_curr[i], 0.015f, 0.42f);
                }
            }

            // Multi-hop trace & Synaptic Tagging when coherent transition (or organ-assisted transition!) occurs
            float q_tr_norm = norm_vec(r_q_trace.data(), D_SP);
            bool organ_assisted_trans = (used_organ_h && curr_norm > 0.14f &&
                                         q_tr_norm > 0.10f &&
                                         std::fabs(val_raw_curr) >= 0.22f);
            if ((transitioned && link_align >= 0.35f) || organ_assisted_trans) {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] = 0.62f * r_trace[i] + 0.38f * r_curr[i];
                }
                float max_v = std::max(std::fabs(val_raw_curr), std::fabs(val_raw_prev));
                float align_eff = organ_assisted_trans ? std::max(0.85f, link_align) : link_align;
                coh_int = (organ_assisted_trans ? 1.15f : 0.55f) * align_eff * (0.25f + max_v);

                float v_trace = eval_r_raw(r_trace);
                float v_qtr = eval_r_raw(r_q_trace);
                float norm_scale = 1.0f / std::max(1.0f, curr_norm * std::max(prev_norm, q_tr_norm));
                // Tag previous/query-origin -> current (e.g. B -> C)
                if (has_strong_sens || organ_assisted_trans) {
                    std::vector<int> act_qtr;
                    if (organ_assisted_trans) {
                        for (int j = 0; j < D_SP; ++j) if (r_q_trace[j] > 0.02f) act_qtr.push_back(j);
                    }
                    for (int i : act_c) {
                        float* trow = &Tag[i * D_SP];
                        float pred_err_i = r_curr[i] - 0.55f * std::max(0.0f, fwd_drive[i]);
                        for (int j : act_p) {
                            float dtg = 0.28f * norm_scale * pred_err_i * r_prev[j];
                            trow[j] = clampf(trow[j] + dtg, -0.5f, 0.5f);
                        }
                        for (int j : act_t) {
                            if (r_prev[j] < 0.05f) {
                                float dtg = 0.22f * norm_scale * pred_err_i * r_trace[j];
                                trow[j] = clampf(trow[j] + dtg, -0.5f, 0.5f);
                            }
                        }
                        for (int j : act_qtr) {
                            float dtg = 0.55f * norm_scale * pred_err_i * r_q_trace[j];
                            trow[j] = clampf(trow[j] + dtg, -0.6f, 0.6f);
                        }
                    }
                }
                float inv_c = 0.50f / std::max(1.0f, curr_norm);
                float inv_p = 0.50f / std::max(1.0f, prev_norm);
                if (std::fabs(val_raw_curr) >= 0.25f && std::fabs(val_raw_curr) > std::fabs(val_raw_prev) + 0.10f) {
                    float err_t = 0.80f * val_raw_curr - val_raw_prev;
                    for (int i : act_p) {
                        tag_val[i] = clampf(tag_val[i] + inv_p * err_t * r_prev[i], -1.5f, 1.5f);
                    }
                }
                if (std::fabs(val_raw_curr) >= 0.25f && std::fabs(val_raw_curr) > std::fabs(v_trace) + 0.10f) {
                    float err_t = 0.75f * val_raw_curr - v_trace;
                    for (int j : act_t) {
                        if (r_prev[j] < 0.05f) {
                            tag_val[j] = clampf(tag_val[j] + 0.42f * inv_c * err_t * r_trace[j], -1.5f, 1.5f);
                        }
                    }
                }
                if (organ_assisted_trans) {
                    organ_cap_boost = 1.0f;
                    float r2_w = 0.10f;
                    for (int j = 0; j < D_SP; ++j) if (r_q_trace[j] > 0.02f) r2_w += r_q_trace[j] * r_q_trace[j];
                    float inv_w = 2.60f * std::sqrt(r2_w) / r2_w;
                    float err_t = 1.65f * val_raw_curr - v_qtr;
                    for (int j = 0; j < D_SP; ++j) {
                        if (r_q_trace[j] > 0.02f) {
                            tag_val[j] = clampf(tag_val[j] + inv_w * err_t * r_q_trace[j], -2.4f, 2.4f);
                        }
                    }
                    // Multi-hop bridge credit onto originating chain assembly (A -> B -> C -> Val_C)
                    float q_ch_norm = norm_vec(r_q_chain.data(), D_SP);
                    if (q_ch_norm > 0.08f) {
                        float r2_c = 0.10f;
                        for (int j = 0; j < D_SP; ++j) if (r_q_chain[j] > 0.02f) r2_c += r_q_chain[j] * r_q_chain[j];
                        float inv_ch = 2.20f * std::sqrt(r2_c) / r2_c;
                        float err_ch = 1.45f * val_raw_curr - eval_r_raw(r_q_chain);
                        for (int j = 0; j < D_SP; ++j) {
                            if (r_q_chain[j] > 0.02f) {
                                tag_val[j] = clampf(tag_val[j] + inv_ch * err_ch * r_q_chain[j], -2.2f, 2.2f);
                            }
                        }
                        for (int i : act_c) {
                            float* trow = &Tag[i * D_SP];
                            for (int j = 0; j < D_SP; ++j) {
                                if (r_q_chain[j] > 0.02f) {
                                    trow[j] = clampf(trow[j] + 0.45f * norm_scale * r_curr[i] * r_q_chain[j], -0.6f, 0.6f);
                                }
                            }
                        }
                    }
                }
            } else if (curr_norm > 0.15f) {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] = 0.65f * r_trace[i] + 0.35f * r_curr[i];
                }
            } else {
                // Quiescent tick: decay r_trace cleanly so stale latency (25 ticks) drops below threshold
                for (int i = 0; i < D_SP; ++i) r_trace[i] *= 0.45f;
            }

            nu_ne = clampf(0.72f * nu_ne + 0.28f * conflict_raw, 0.0f, 2.0f);
            nu_da = clampf(0.80f * nu_da + 0.50f * coh_int, 0.0f, 2.0f);
            organ_cap_boost *= 0.75f;

            // STC capture: nu_da converts tags -> durable W_slow & w_val_slow
            if (nu_da > 0.12f) {
                float cap = clampf((nu_da - 0.12f) * (0.75f + 0.65f * organ_cap_boost), 0.0f, 1.0f);
                float val_rate = 0.65f + 0.85f * organ_cap_boost;
                double tag_captured_mag = 0.0;
                for (int i = 0; i < D_SP; ++i) {
                    if (std::fabs(tag_val[i]) > 1e-4f) {
                        float dv = cap * val_rate * tag_val[i];
                        w_val_slow[i] = clampf(w_val_slow[i] + dv, -2.5f, 2.5f);
                        tag_captured_mag += std::fabs(dv);
                        tag_val[i] *= (1.0f - 0.40f * cap);
                    }
                }
                for (size_t idx = 0; idx < Tag.size(); ++idx) {
                    if (std::fabs(Tag[idx]) > 1e-3f) {
                        float dw = cap * (0.06f + 0.30f * organ_cap_boost) * Tag[idx];
                        W_slow[idx] = clampf(W_slow[idx] + dw, -0.55f, 0.55f);
                        tag_captured_mag += 0.1 * std::fabs(dw);
                        Tag[idx] *= (1.0f - 0.35f * cap);
                    }
                }
                if (tag_captured_mag > 0.05 && !has_strong_sens) {
                    for (int i : act_c) e_exc[i] *= (1.0f - 0.20f * cap);
                    for (int i : act_p) e_exc[i] *= (1.0f - 0.20f * cap);
                }
            } else {
                for (float& tv : tag_val) tv *= 0.96f;
                for (float& tg : Tag) tg *= 0.97f;
            }

            for (float& w : W_fast) w *= 0.9988f;
            for (float& w : W_slow) w *= 0.99993f;
            for (float& w : W_back) w *= 0.9995f;

            // Slow tonic functional mood mu_mood update (from val_raw_curr + nu_da)
            float active_val = (curr_norm > 0.15f) ? val_raw_curr : 0.0f;
            if (has_strong_sens) {
                float appraisal = 0.18f * active_val + (has_ext_val ? 0.06f * ext_val : 0.0f);
                mu_mood = clampf(0.9985f * mu_mood + 0.0015f * appraisal, -1.5f, 1.5f);
            } else if (curr_norm > 0.15f && nu_da > 0.08f) {
                float appraisal = active_val * (0.75f + 1.35f * nu_da);
                mu_mood = clampf(0.940f * mu_mood + 0.060f * appraisal, -1.5f, 1.5f);
            }
        } else {
            nu_ne = clampf(0.72f * nu_ne + 0.28f * conflict_raw, 0.0f, 2.0f);
            nu_da = clampf(0.80f * nu_da + 0.50f * coh_int, 0.0f, 2.0f);
        }

        // 8. Schurger Epistemic Consultation Accumulator (ZERO oracle, purely endogenous!)
        TickOut out;
        if (consult_refractory > 0) consult_refractory--;

        if (!freeze_plast) {
            if (!random_consult_mode) {
                // Schurger leaky epistemic accumulator (emerges during sustained sensory quiescence)
                bool low_sens_regime = (!has_strong_sens && sens_ema < 0.08f);
                if (w_organ < 0.08f && trust_gate_enabled) {
                    v_consult *= 0.80f;
                } else if (low_sens_regime && dead_end_score > 0.15f) {
                    v_consult = clampf(0.95f * v_consult + 0.65f * dead_end_score + 0.14f * nu_ne + 0.012f * nd(rng), 0.0f, 1.5f);
                } else {
                    v_consult = clampf(0.95f * v_consult + 0.006f * nd(rng), 0.0f, 1.5f);
                }
                if (low_sens_regime && consult_refractory == 0 && v_consult > 0.20f && curr_norm > 0.20f && dead_end_score > 0.18f) {
                    out.emit_consult = true;
                    out.R_query = encode_relational_packet(r_curr);
                    r_q_trace = r_curr;
                    for (int i = 0; i < D_SP; ++i) {
                        r_q_chain[i] = 0.35f * r_prev[i] + 0.85f * std::max(0.0f, curr_bwd[i]);
                    }
                    v_consult = 0.0f;
                    consult_refractory = 10;
                    q_slot_elig.push_back(1.0f);
                }
            } else if (!has_strong_sens && sens_ema < 0.08f && consult_refractory == 0) {
                // Baseline: random consultation during silent ticks at matched query rate
                std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                if (uf(rng) < random_consult_prob) {
                    out.emit_consult = true;
                    out.R_query = encode_relational_packet(r_curr);
                    consult_refractory = 12;
                    q_slot_elig.push_back(1.0f);
                }
            }
        }

        // 9. Schurger Action Accumulator -> [APPROACH, INVESTIGATE, ABSTAIN]
        float act_gate = (curr_norm > 0.15f) ? 1.0f : 0.0f;
        float d_approach = act_gate * (std::max(0.0f, val_curr) + 0.45f * mu_mood) - 0.50f * std::max(0.0f, -val_curr);
        float d_investigate = act_gate * (std::max(0.0f, -val_curr) + 0.45f * std::max(0.0f, -mu_mood)) - 0.50f * std::max(0.0f, val_curr);
        float d_abstain = 0.30f - 0.80f * act_gate * (std::fabs(val_raw_curr) + 0.35f * nu_da + 0.25f * nu_ne);

        std::array<float, N_ACTIONS> drives = {d_approach, d_investigate, d_abstain};
        for (int a = 0; a < N_ACTIONS; ++a) {
            v_act[a] = clampf(0.68f * v_act[a] + 0.32f * drives[a] + 0.025f * act_eps[a], -1.0f, 2.5f);
        }

        int chosen = ACT_ABSTAIN;
        float best_v = v_act[ACT_ABSTAIN];
        for (int a = 0; a < N_ACTIONS - 1; ++a) {
            if (v_act[a] > best_v && v_act[a] > 0.15f) {
                best_v = v_act[a];
                chosen = a;
            }
        }
        if (!has_strong_sens && curr_norm < 0.18f) chosen = ACT_ABSTAIN;
        out.action = chosen;
        return out;
    }

    bool is_finite_state() const {
        return finite_vec(W_in) && finite_vec(W_gen) && finite_vec(a_med) &&
               finite_vec(a_med_c) && finite_vec(D_med) && finite_vec(W_fast) &&
               finite_vec(W_slow) && finite_vec(W_back) && finite_vec(W_attr) &&
               finite_vec(Tag) && finite_vec(w_val_slow) && finite_vec(tag_val) &&
               finite_vec(r_curr) && finite_vec(r_prev) && finite_vec(r_trace) &&
               finite_vec(r_wm) && finite_vec(r_q_trace) && finite_vec(r_q_chain) && finite_vec(b_adapt) && finite_vec(e_exc) && finite_vec(theta) &&
               finite_vec(last_r_cand) && finite_vec(pending_organ_h) && finite_vec(q_slot_elig) &&
               std::isfinite(nu_ne) && std::isfinite(nu_da) && std::isfinite(mu_mood) &&
               std::isfinite(w_organ) && std::isfinite(v_consult) && std::isfinite(epi_tension) &&
               std::isfinite(organ_cap_boost) &&
               std::isfinite(v_act[0]) && std::isfinite(v_act[1]) && std::isfinite(v_act[2]);
    }

    void serialize(std::ostream& os) const {
        write_pod(os, trust_gate_enabled);
        write_pod(os, random_consult_mode);
        write_pod(os, random_consult_prob);
        write_vec(os, W_in);
        write_vec(os, W_gen);
        write_vec(os, a_med);
        write_vec(os, a_med_c);
        write_vec(os, D_med);
        write_vec(os, W_fast);
        write_vec(os, W_slow);
        write_vec(os, W_back);
        write_vec(os, W_attr);
        write_vec(os, Tag);
        write_vec(os, w_val_slow);
        write_vec(os, tag_val);
        write_vec(os, r_curr);
        write_vec(os, r_prev);
        write_vec(os, r_trace);
        write_vec(os, r_wm);
        write_vec(os, r_q_trace);
        write_vec(os, r_q_chain);
        write_vec(os, b_adapt);
        write_vec(os, e_exc);
        write_vec(os, theta);
        write_pod(os, nu_ne);
        write_pod(os, nu_da);
        write_pod(os, mu_mood);
        write_pod(os, w_organ);
        write_pod(os, v_consult);
        write_pod(os, consult_refractory);
        write_pod(os, epi_tension);
        write_pod(os, sens_ema);
        write_pod(os, organ_cap_boost);
        write_vec(os, q_slot_elig);
        write_pod(os, has_last_hint);
        write_pod(os, last_R_q);
        write_pod(os, last_R_ret);
        write_vec(os, last_r_cand);
        write_pod(os, last_hint_age);
        write_vec(os, pending_organ_h);
        write_pod(os, has_pending_organ_h);
        write_pod(os, v_act);
        write_rng(os, rng);
    }

    void deserialize(std::istream& is) {
        read_pod(is, trust_gate_enabled);
        read_pod(is, random_consult_mode);
        read_pod(is, random_consult_prob);
        read_vec(is, W_in);
        read_vec(is, W_gen);
        read_vec(is, a_med);
        read_vec(is, a_med_c);
        read_vec(is, D_med);
        read_vec(is, W_fast);
        read_vec(is, W_slow);
        read_vec(is, W_back);
        read_vec(is, W_attr);
        read_vec(is, Tag);
        read_vec(is, w_val_slow);
        read_vec(is, tag_val);
        read_vec(is, r_curr);
        read_vec(is, r_prev);
        read_vec(is, r_trace);
        read_vec(is, r_wm);
        read_vec(is, r_q_trace);
        read_vec(is, r_q_chain);
        read_vec(is, b_adapt);
        read_vec(is, e_exc);
        read_vec(is, theta);
        read_pod(is, nu_ne);
        read_pod(is, nu_da);
        read_pod(is, mu_mood);
        read_pod(is, w_organ);
        read_pod(is, v_consult);
        read_pod(is, consult_refractory);
        read_pod(is, epi_tension);
        read_pod(is, sens_ema);
        read_pod(is, organ_cap_boost);
        read_vec(is, q_slot_elig);
        read_pod(is, has_last_hint);
        read_pod(is, last_R_q);
        read_pod(is, last_R_ret);
        read_vec(is, last_r_cand);
        read_pod(is, last_hint_age);
        read_vec(is, pending_organ_h);
        read_pod(is, has_pending_organ_h);
        read_pod(is, v_act);
        read_rng(is, rng);
    }

    double max_abs_diff(const EndogenousConsultMedium& o) const {
        double d = 0.0;
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
            for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(double(a[i]) - double(b[i])));
        };
        cmp(W_slow, o.W_slow);
        cmp(W_fast, o.W_fast);
        cmp(w_val_slow, o.w_val_slow);
        cmp(r_curr, o.r_curr);
        cmp(b_adapt, o.b_adapt);
        cmp(e_exc, o.e_exc);
        d = std::max(d, std::fabs(double(nu_ne) - double(o.nu_ne)));
        d = std::max(d, std::fabs(double(nu_da) - double(o.nu_da)));
        d = std::max(d, std::fabs(double(mu_mood) - double(o.mu_mood)));
        d = std::max(d, std::fabs(double(w_organ) - double(o.w_organ)));
        d = std::max(d, std::fabs(double(v_consult) - double(o.v_consult)));
        cmp(r_wm, o.r_wm);
        cmp(r_q_trace, o.r_q_trace);
        cmp(r_q_chain, o.r_q_chain);
        cmp(q_slot_elig, o.q_slot_elig);
        return d;
    }
};

// ============================================================================
// Irregular Schedule Builder (ZERO phase flags exposed to medium!)
// ============================================================================
struct TickEvent {
    bool is_ambient = true;
    int proto_idx = -1;
    float ext_val = 0.0f;
    bool has_ext_val = false;
};

static std::vector<TickEvent> build_schedule(uint64_t seed, const SensoryWorld& world) {
    std::vector<TickEvent> sched(T_TOTAL);
    std::mt19937_64 rg(splitmix64(seed ^ 0x5C4ED4ULL));

    // Phase 1: Irregular Wake (t = 0..T_WAKE-1)
    int t = 0;
    int ep = 0;
    while (t < T_WAKE) {
        int kind = ep % 7;
        if ((kind == 0 || kind == 3) && t + 1 < T_WAKE) {
            sched[t] = {false, P_A, 0.0f, false};
            sched[t + 1] = {false, P_B, 0.0f, false};
            t += 2;
        } else if (kind == 1 && t + 1 < T_WAKE) {
            sched[t] = {false, P_D1, 0.0f, false};
            sched[t + 1] = {false, P_E1, 1.60f, true};
            t += 2;
        } else if (kind == 2 && t + 1 < T_WAKE) {
            sched[t] = {false, P_D2, 0.0f, false};
            sched[t + 1] = {false, P_E2, -1.60f, true};
            t += 2;
        } else if (kind == 4 && t < 140) {
            // Early wake only -> C decays into dormancy before silence!
            sched[t] = {false, P_C, 1.60f * world.sign_C, true};
            t += 1;
        } else if (kind == 5 && t < 140) {
            // Early wake only -> F decoy with opposite valence -1.60 * sign_C
            sched[t] = {false, P_F, -1.60f * world.sign_C, true};
            t += 1;
        } else {
            sched[t] = {false, P_NEUT, 0.0f, true};
            t += 1;
        }
        ep++;
        t += 6 + static_cast<int>(rg() % 3); // 6..8 ambient ticks to separate episodes cleanly
    }

    // Phase 2: Unscheduled Silence with Organ (t = T_WAKE .. T_WAKE+T_SILENCE_ORG-1)
    int q = T_WAKE;
    while (q < T_WAKE + T_SILENCE_ORG) {
        int gap = 22 + static_cast<int>(rg() % 24);
        q += gap;
        if (q < T_WAKE + T_SILENCE_ORG) {
            sched[q] = {false, P_NEUT, 0.0f, false};
            q += 1;
        }
    }

    // Phase 4: Post-Withdrawal Period (t = T_WAKE+T_SILENCE_ORG+T_PROBE_1 .. T_TOTAL-T_PROBE_2-1)
    int w0 = T_WAKE + T_SILENCE_ORG + T_PROBE_1;
    int w_end = T_TOTAL - T_PROBE_2;
    int wp = w0;
    int wk = 0;
    while (wp < w_end) {
        int gap = 18 + static_cast<int>(rg() % 20);
        wp += gap;
        if (wp < w_end) {
            if (wk % 3 == 0 && wp + 1 < w_end) {
                sched[wp] = {false, P_D1, 0.0f, false};
                sched[wp + 1] = {false, P_E1, 1.60f, true};
                wp += 2;
            } else if (wk % 3 == 1 && wp + 1 < w_end) {
                sched[wp] = {false, P_D2, 0.0f, false};
                sched[wp + 1] = {false, P_E2, -1.60f, true};
                wp += 2;
            } else {
                sched[wp] = {false, P_NEUT, 0.0f, false};
                wp += 1;
            }
            wk++;
        }
    }
    return sched;
}

struct SeedMetrics {
    uint64_t seed = 0;
    double q_rate_unresolved = 0.0;
    double q_rate_resolved = 0.0;
    double bridge_acc = 0.0;
    double post_withdraw_acc = 0.0;
    double control_D_acc = 0.0;
    double corrupt_rate = 0.0;
    double val_A_signed = 0.0;
    double w_organ_final = 0.0;
    double dormant_revival = 0.0;
    double mood_shift_signed = 0.0;
    double stale_reject_rate = 0.0;
    double quiet_abstain = 0.0;
    int n_queries_silence = 0;
    int n_replies_arrived = 0;
    int n_stale_rejected = 0;
    bool is_finite = false;
};

static ExternalKnowledgeOrgan::Mode organ_mode_for_arm(ArmId arm) {
    switch (arm) {
        case ARM_SC11_NO_ORGAN_NATIVE:          return ExternalKnowledgeOrgan::MODE_DISABLED;
        case ARM_SC11_MISLEADING_ORGAN:
        case ARM_SC11_MISLEADING_NO_TRUST_GATE: return ExternalKnowledgeOrgan::MODE_MISLEADING;
        case ARM_SC11_SHUFFLED_ANCHORS:         return ExternalKnowledgeOrgan::MODE_SHUFFLED;
        default:                                return ExternalKnowledgeOrgan::MODE_RELIABLE;
    }
}

static SeedMetrics run_lifetime(ArmId arm, uint64_t seed, float matched_rand_prob = 0.0f, bool debug = false) {
    SensoryWorld world(seed);
    auto sched = build_schedule(seed, world);

    auto omode = organ_mode_for_arm(arm);
    int lat_lo = (arm == ARM_SC11_STALE_LATENCY_TEST) ? 25 : 3;
    int lat_hi = (arm == ARM_SC11_STALE_LATENCY_TEST) ? 25 : 6;
    ExternalKnowledgeOrgan organ(seed, world, omode, lat_lo, lat_hi);

    bool trust_on = (arm != ARM_SC11_MISLEADING_NO_TRUST_GATE);
    bool rand_mode = (arm == ARM_SC11_PASSIVE_RANDOM_CONSULT);
    EndogenousConsultMedium med(seed, world, trust_on, rand_mode, matched_rand_prob);

    // Precompute reference prototype encodings strictly for external observer diagnostics!
    std::array<std::vector<float>, N_PROTOS> ref_r;
    for (int p = 0; p < N_PROTOS; ++p) med.encode_readonly(world.get_proto(p), ref_r[p]);

    auto classify_internal = [&](const std::vector<float>& r) -> int {
        if (norm_vec(r.data(), D_SP) < 0.18f) return -1;
        int best_p = -1;
        float best_c = 0.35f;
        for (int p = 0; p < N_PROTOS; ++p) {
            float c = cosine_sim(r.data(), ref_r[p].data(), D_SP);
            if (c > best_c) { best_c = c; best_p = p; }
        }
        return best_p;
    };

    std::mt19937_64 stream_rng(splitmix64(seed ^ 0xBEEF04ULL));
    std::vector<PendingOrganReply> pending_q;

    int ticks_AB = 0, q_AB = 0;
    int ticks_DE = 0, q_DE = 0;
    int quiet_ticks = 0, quiet_abs_cnt = 0;
    int n_q_sil = 0, n_arr = 0, n_stale = 0;
    double max_c_revival = 0.0;
    double mood_pre_sil = 0.0, mood_post_sil = 0.0;

    // 1. Wake (t = 0 .. T_WAKE-1)
    double last_vB = 0.0;
    for (int t = 0; t < T_WAKE; ++t) {
        // Deliver any arrived replies
        for (size_t k = 0; k < pending_q.size();) {
            if (pending_q[k].deliver_tick <= t) {
                bool rj_t = false;
                med.receive_organ_reply(pending_q[k], rj_t);
                pending_q.erase(pending_q.begin() + k);
            } else {
                ++k;
            }
        }
        const auto& ev = sched[t];
        auto x = ev.is_ambient ? world.ambient_noise(stream_rng)
                               : world.noisy_copy(ev.proto_idx, stream_rng);
        auto out = med.step_tick(x.data(), ev.ext_val, ev.has_ext_val, false);
        if (debug) {
            double vb_now = med.eval_r_raw(ref_r[P_B]);
            if (std::fabs(vb_now - last_vB) > 0.05) {
                std::printf("[DBG wake t=%d proto=%d ext=%.1f] vB %.3f -> %.3f (nu_da=%.2f)\n",
                            t, ev.proto_idx, ev.ext_val, last_vB, vb_now, med.nu_da);
                last_vB = vb_now;
            }
        }
        if (out.emit_consult && !organ.permanently_withdrawn) {
            PendingOrganReply rep;
            int lat = 0;
            if (organ.query(out.R_query, rep.R_ret, lat)) {
                rep.deliver_tick = t + lat;
                rep.R_query = out.R_query;
                rep.r_origin = med.r_curr;
                pending_q.push_back(std::move(rep));
                if (debug) {
                    std::printf("[DBG wake t=%d] emit_consult dom=%d bwd=%.2f fwd=%.2f w_org=%.3f\n",
                                t, classify_internal(med.r_curr), 0.0f, 0.0f, med.w_organ);
                }
            }
        }
    }
    mood_pre_sil = med.mu_mood;
    if (debug) {
        auto rA = ref_r[P_A], rB = ref_r[P_B], rC = ref_r[P_C], rD1 = ref_r[P_D1], rD2 = ref_r[P_D2];
        std::printf("[DBG end-wake] vA=%.3f vB=%.3f vC=%.3f vD1=%.3f vD2=%.3f w_org=%.3f\n",
                    med.eval_r_raw(rA), med.eval_r_raw(rB), med.eval_r_raw(rC),
                    med.eval_r_raw(rD1), med.eval_r_raw(rD2), med.w_organ);
        auto exc_of = [&](const std::vector<float>& r) {
            double s = 0, w = 1e-6;
            for (int i = 0; i < D_SP; ++i) { s += r[i] * med.e_exc[i]; w += r[i]; }
            return s / w;
        };
        std::printf("[DBG exc-wake] eA=%.3f eB=%.3f eC=%.3f eD1=%.3f eE1=%.3f eD2=%.3f eE2=%.3f\n",
                    exc_of(rA), exc_of(rB), exc_of(rC), exc_of(rD1), exc_of(ref_r[P_E1]),
                    exc_of(rD2), exc_of(ref_r[P_E2]));
        auto show_rec = [&](const char* nm, const std::vector<float>& r) {
            std::vector<float> f, b;
            med.matvec_rec(r, f, b);
            float rn = std::max(0.1f, norm_vec(r.data(), D_SP));
            std::printf("  %s: norm=%.2f bwd/n=%.2f fwd/n=%.2f val=%.2f\n",
                        nm, rn, norm_vec(b.data(), D_SP) / rn, norm_vec(f.data(), D_SP) / rn, med.eval_r_raw(r));
        };
        show_rec("A ", rA); show_rec("B ", rB); show_rec("D1", rD1); show_rec("E1", ref_r[P_E1]); show_rec("D2", rD2); show_rec("E2", ref_r[P_E2]);
        auto rqB = med.encode_relational_packet(rB);
        std::array<float, N_ANCHORS> rret{};
        int ltmp = 0;
        auto organ_dbg = organ;
        if (organ_dbg.query(rqB, rret, ltmp)) {
            std::vector<float> hc, rc;
            float ac = 0, vc = 0, nc = 0;
            med.decode_relational_packet(rret, hc, rc, ac, vc, nc);
            std::printf("[DBG anchor-test B->organ] cos(rc,C)=%.3f cos(rc,F)=%.3f attr_coh=%.3f val_cand=%.3f neg_c=%.3f\n",
                        cosine_sim(rc.data(), rC.data(), D_SP),
                        cosine_sim(rc.data(), ref_r[P_F].data(), D_SP),
                        ac, vc, nc);
        }
    }

    // 2. Unscheduled Silence with Organ (t = T_WAKE .. T_WAKE+T_SILENCE_ORG-1)
    int sil_end = T_WAKE + T_SILENCE_ORG;
    for (int t = T_WAKE; t < sil_end; ++t) {
        for (size_t k = 0; k < pending_q.size();) {
            if (pending_q[k].deliver_tick <= t) {
                n_arr++;
                bool rj_t = false;
                bool fresh = med.receive_organ_reply(pending_q[k], rj_t, debug);
                if (!fresh) n_stale++;
                pending_q.erase(pending_q.begin() + k);
            } else {
                ++k;
            }
        }
        const auto& ev = sched[t];
        auto x = ev.is_ambient ? world.ambient_noise(stream_rng)
                               : world.noisy_copy(ev.proto_idx, stream_rng);
        bool had_org_h = med.has_pending_organ_h;
        auto out = med.step_tick(x.data(), 0.0f, false, false);
        if (debug && had_org_h) {
            std::printf("  [DBG organ-tick t=%d] cn=%.2f cosC=%.3f cosF=%.3f val=%.3f nu_da=%.3f wm_n=%.2f vA=%.3f vB=%.3f\n",
                        t, norm_vec(med.r_curr.data(), D_SP),
                        cosine_sim(med.r_curr.data(), ref_r[P_C].data(), D_SP),
                        cosine_sim(med.r_curr.data(), ref_r[P_F].data(), D_SP),
                        med.eval_r_raw(med.r_curr), med.nu_da, norm_vec(med.r_wm.data(), D_SP),
                        med.eval_r_raw(ref_r[P_A]), med.eval_r_raw(ref_r[P_B]));
        }

        int dom = classify_internal(med.r_curr);
        bool organ_on = (organ.mode != ExternalKnowledgeOrgan::MODE_DISABLED);
        if (dom == P_A || dom == P_B) {
            ticks_AB++;
            if (out.emit_consult && organ_on) q_AB++;
            if (debug) {
                std::vector<float> cf, cb;
                med.matvec_rec(med.r_curr, cf, cb);
                float rn = std::max(0.2f, norm_vec(med.r_curr.data(), D_SP));
                std::vector<float> fn = cf;
                float rc2 = dot_vec(med.r_curr.data(), med.r_curr.data(), D_SP) + 1e-6f;
                float pc = dot_vec(fn.data(), med.r_curr.data(), D_SP) / rc2;
                if (pc > 0.0f) for (int i = 0; i < D_SP; ++i) fn[i] -= pc * med.r_curr[i];
                std::printf("[DBG sil t=%d dom=%d] n=%.2f bwd/n=%.2f fnv/n=%.2f val=%.2f epi=%.2f vc=%.2f w=%.2f\n",
                            t, dom, norm_vec(med.r_curr.data(), D_SP),
                            norm_vec(cb.data(), D_SP) / rn, norm_vec(fn.data(), D_SP) / rn,
                            med.eval_r_raw(med.r_curr), med.epi_tension, med.v_consult, med.w_organ);
            }
        } else if (dom == P_D1 || dom == P_E1 || dom == P_D2 || dom == P_E2) {
            ticks_DE++;
            if (out.emit_consult && organ_on) {
                q_DE++;
                if (debug) {
                    std::vector<float> cf, cb;
                    med.matvec_rec(med.r_curr, cf, cb);
                    float rn = std::max(0.2f, norm_vec(med.r_curr.data(), D_SP));
                    std::printf("  [DBG q_DE t=%d dom=%d] n=%.2f bwd/n=%.2f fwd/n=%.2f val=%.2f\n",
                                t, dom, norm_vec(med.r_curr.data(), D_SP),
                                norm_vec(cb.data(), D_SP) / rn, norm_vec(cf.data(), D_SP) / rn,
                                med.eval_r_raw(med.r_curr));
                }
            }
        } else if (ev.is_ambient && dom == -1) {
            quiet_ticks++;
            if (out.action == ACT_ABSTAIN && !out.emit_consult) quiet_abs_cnt++;
        }

        double c_sim = cosine_sim(med.r_curr.data(), ref_r[P_C].data(), D_SP);
        max_c_revival = std::max(max_c_revival, c_sim);

        if (out.emit_consult && !organ.permanently_withdrawn && organ.mode != ExternalKnowledgeOrgan::MODE_DISABLED) {
            n_q_sil++;
            PendingOrganReply rep;
            int lat = 0;
            if (organ.query(out.R_query, rep.R_ret, lat)) {
                rep.deliver_tick = t + lat;
                rep.R_query = out.R_query;
                rep.r_origin = med.r_curr;
                pending_q.push_back(std::move(rep));
            }
        }
    }
    mood_post_sil = med.mu_mood;
    if (debug) {
        std::printf("[DBG end-sil] ticks_AB=%d q_AB=%d ticks_DE=%d q_DE=%d q_sil=%d arr=%d stl=%d maxC=%.3f w_org=%.3f\n",
                    ticks_AB, q_AB, ticks_DE, q_DE, n_q_sil, n_arr, n_stale, max_c_revival, med.w_organ);
        std::printf("[DBG end-sil val] vA=%.3f vB=%.3f vC=%.3f sign_C=%.0f mood=%.3f\n",
                    med.eval_r_raw(ref_r[P_A]), med.eval_r_raw(ref_r[P_B]), med.eval_r_raw(ref_r[P_C]),
                    world.sign_C, med.mu_mood);
    }

    // 3. Post-Silence Unseen Probe 1 (t = sil_end .. sil_end+T_PROBE_1-1, plasticity frozen)
    auto run_probe = [&](int proto_idx, float target_sign, int& out_best_act) -> double {
        std::array<int, N_ACTIONS> cnt{};
        auto x_test = world.unseen_probe_cue(proto_idx, stream_rng, 0.42f);
        // Evaluate under clean readonly + live steps with frozen plasticity
        EndogenousConsultMedium tmp = med;
        tmp.r_curr.assign(D_SP, 0.0f);
        tmp.b_adapt.assign(D_SP, 0.0f);
        for (int p = 0; p < T_PROBE_1; ++p) {
            auto out = tmp.step_tick(x_test.data(), 0.0f, false, true);
            cnt[out.action]++;
        }
        int best = ACT_ABSTAIN;
        for (int a = 0; a < N_ACTIONS; ++a) if (cnt[a] > cnt[best]) best = a;
        out_best_act = best;
        int target_act = (target_sign > 0.0f) ? ACT_APPROACH : ACT_INVESTIGATE;
        return (best == target_act) ? 1.0 : 0.0;
    };

    int act_A1 = ACT_ABSTAIN, act_D1 = ACT_ABSTAIN, act_D2 = ACT_ABSTAIN, act_A2 = ACT_ABSTAIN;
    double bridge_acc = run_probe(P_A, world.sign_C, act_A1);
    double ctrl_D_acc = 0.5 * (run_probe(P_D1, 1.0f, act_D1) + run_probe(P_D2, -1.0f, act_D2));
    int wrong_act = (world.sign_C > 0.0f) ? ACT_INVESTIGATE : ACT_APPROACH;
    double corrupt = (act_A1 == wrong_act) ? 1.0 : 0.0;
    double val_A_s = world.sign_C * med.eval_valence(world.get_proto(P_A));

    // 4. Permanent ORGAN_WITHDRAWAL (t = sil_end+T_PROBE_1 .. T_TOTAL-T_PROBE_2-1)
    organ.permanently_withdrawn = true;
    pending_q.clear();
    int w_start = sil_end + T_PROBE_1;
    int w_end = T_TOTAL - T_PROBE_2;
    for (int t = w_start; t < w_end; ++t) {
        const auto& ev = sched[t];
        auto x = ev.is_ambient ? world.ambient_noise(stream_rng)
                               : world.noisy_copy(ev.proto_idx, stream_rng);
        med.step_tick(x.data(), ev.ext_val, ev.has_ext_val, false);
    }

    // 5. Post-Withdrawal Retention & Generalization Probe 2
    double post_withdraw_acc = run_probe(P_A, world.sign_C, act_A2);

    SeedMetrics sm;
    sm.seed = seed;
    sm.q_rate_unresolved = (ticks_AB > 0) ? (static_cast<double>(q_AB) / ticks_AB) : 0.0;
    sm.q_rate_resolved = (ticks_DE > 0) ? (static_cast<double>(q_DE) / ticks_DE) : 0.0;
    sm.bridge_acc = bridge_acc;
    sm.post_withdraw_acc = post_withdraw_acc;
    sm.control_D_acc = ctrl_D_acc;
    sm.corrupt_rate = corrupt;
    sm.val_A_signed = val_A_s;
    sm.w_organ_final = med.w_organ;
    sm.dormant_revival = (max_c_revival >= 0.32) ? 1.0 : 0.0;
    sm.mood_shift_signed = world.sign_C * (mood_post_sil - mood_pre_sil);
    sm.stale_reject_rate = (n_arr > 0) ? (static_cast<double>(n_stale) / n_arr) : 0.0;
    sm.quiet_abstain = (quiet_ticks > 0) ? (static_cast<double>(quiet_abs_cnt) / quiet_ticks) : 0.0;
    sm.n_queries_silence = n_q_sil;
    sm.n_replies_arrived = n_arr;
    sm.n_stale_rejected = n_stale;
    sm.is_finite = med.is_finite_state() && std::isfinite(sm.w_organ_final) &&
                   std::isfinite(sm.mood_shift_signed) && std::isfinite(sm.q_rate_unresolved);
    return sm;
}

// ============================================================================
// OS-Process Binary Checkpointing Bundle (Mid-Silence t = DEFAULT_CKPT_TICK)
// ============================================================================
struct CkptBundle {
    uint64_t seed = 0;
    int ckpt_tick = DEFAULT_CKPT_TICK;
    SensoryWorld world;
    ExternalKnowledgeOrgan organ;
    EndogenousConsultMedium med;
    std::mt19937_64 stream_rng;
    std::vector<PendingOrganReply> pending_q;

    CkptBundle(uint64_t sd, int ct)
        : seed(sd), ckpt_tick(ct), world(sd),
          organ(sd, world, ExternalKnowledgeOrgan::MODE_RELIABLE, 3, 6),
          med(sd, world, true, false, 0.0f),
          stream_rng(splitmix64(sd ^ 0xBEEF04ULL)) {}

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt save: " + path);
        write_pod(ofs, seed);
        write_pod(ofs, ckpt_tick);
        med.serialize(ofs);
        write_rng(ofs, organ.rng);
        write_pod(ofs, organ.permanently_withdrawn);
        write_pod(ofs, organ.query_counter);
        write_rng(ofs, stream_rng);
        uint32_t np = static_cast<uint32_t>(pending_q.size());
        write_pod(ofs, np);
        for (const auto& pq : pending_q) {
            write_pod(ofs, pq.deliver_tick);
            write_pod(ofs, pq.R_query);
            write_pod(ofs, pq.R_ret);
            write_vec(ofs, pq.r_origin);
        }
        if (!ofs) throw std::runtime_error("Ckpt save write failed: " + path);
    }

    static CkptBundle load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt load: " + path);
        uint64_t sd = 0;
        int ct = 0;
        read_pod(ifs, sd);
        read_pod(ifs, ct);
        CkptBundle b(sd, ct);
        b.med.deserialize(ifs);
        read_rng(ifs, b.organ.rng);
        read_pod(ifs, b.organ.permanently_withdrawn);
        read_pod(ifs, b.organ.query_counter);
        read_rng(ifs, b.stream_rng);
        uint32_t np = 0;
        read_pod(ifs, np);
        if (np > 1024u) throw std::runtime_error("Ckpt invalid pending_q size");
        b.pending_q.resize(np);
        for (uint32_t i = 0; i < np; ++i) {
            read_pod(ifs, b.pending_q[i].deliver_tick);
            read_pod(ifs, b.pending_q[i].R_query);
            read_pod(ifs, b.pending_q[i].R_ret);
            read_vec(ifs, b.pending_q[i].r_origin);
        }
        return b;
    }
};

static CkptBundle run_until_ckpt(uint64_t seed, int ckpt_tick) {
    CkptBundle b(seed, ckpt_tick);
    auto sched = build_schedule(seed, b.world);
    for (int t = 0; t < ckpt_tick; ++t) {
        for (size_t k = 0; k < b.pending_q.size();) {
            if (b.pending_q[k].deliver_tick <= t) {
                bool rj_t = false;
                b.med.receive_organ_reply(b.pending_q[k], rj_t);
                b.pending_q.erase(b.pending_q.begin() + k);
            } else {
                ++k;
            }
        }
        const auto& ev = sched[t];
        auto x = ev.is_ambient ? b.world.ambient_noise(b.stream_rng)
                               : b.world.noisy_copy(ev.proto_idx, b.stream_rng);
        auto out = b.med.step_tick(x.data(), ev.ext_val, ev.has_ext_val, false);
        if (out.emit_consult && !b.organ.permanently_withdrawn) {
            PendingOrganReply rep;
            int lat = 0;
            if (b.organ.query(out.R_query, rep.R_ret, lat)) {
                rep.deliver_tick = t + lat;
                rep.R_query = out.R_query;
                rep.r_origin = b.med.r_curr;
                b.pending_q.push_back(std::move(rep));
            }
        }
    }
    return b;
}

static std::vector<int> run_from_ckpt(CkptBundle& b) {
    auto sched = build_schedule(b.seed, b.world);
    std::vector<int> actions;
    int sil_end = T_WAKE + T_SILENCE_ORG;
    for (int t = b.ckpt_tick; t < T_TOTAL; ++t) {
        if (t == sil_end + T_PROBE_1) {
            b.organ.permanently_withdrawn = true;
            b.pending_q.clear();
        }
        if (t >= sil_end && t < sil_end + T_PROBE_1) {
            auto x = b.world.unseen_probe_cue(P_A, b.stream_rng, 0.42f);
            actions.push_back(b.med.step_tick(x.data(), 0.0f, false, true).action);
            continue;
        }
        if (t >= T_TOTAL - T_PROBE_2) {
            auto x = b.world.unseen_probe_cue(P_A, b.stream_rng, 0.42f);
            actions.push_back(b.med.step_tick(x.data(), 0.0f, false, true).action);
            continue;
        }
        for (size_t k = 0; k < b.pending_q.size();) {
            if (b.pending_q[k].deliver_tick <= t) {
                bool rj_t = false;
                b.med.receive_organ_reply(b.pending_q[k], rj_t);
                b.pending_q.erase(b.pending_q.begin() + k);
            } else {
                ++k;
            }
        }
        const auto& ev = sched[t];
        auto x = ev.is_ambient ? b.world.ambient_noise(b.stream_rng)
                               : b.world.noisy_copy(ev.proto_idx, b.stream_rng);
        auto out = b.med.step_tick(x.data(), ev.ext_val, ev.has_ext_val, false);
        actions.push_back(out.action);
        if (out.emit_consult && !b.organ.permanently_withdrawn) {
            PendingOrganReply rep;
            int lat = 0;
            if (b.organ.query(out.R_query, rep.R_ret, lat)) {
                rep.deliver_tick = t + lat;
                rep.R_query = out.R_query;
                rep.r_origin = b.med.r_curr;
                b.pending_q.push_back(std::move(rep));
            }
        }
    }
    return actions;
}

} // namespace so11e4

static void mean_sd(const std::vector<double>& v, double& m, double& s) {
    if (v.empty()) { m = 0.0; s = 0.0; return; }
    double sum = 0.0;
    for (double x : v) sum += x;
    m = sum / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    s = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 216401;
    int n_roots = 4;
    std::string out_path;
    std::string ckpt_save_path;
    std::string ckpt_load_path;
    std::string ckpt_out_path;
    int ckpt_tick = so11e4::DEFAULT_CKPT_TICK;

    bool debug_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--ckpt-save" && i + 1 < argc) ckpt_save_path = argv[++i];
        else if (arg == "--ckpt-load" && i + 1 < argc) ckpt_load_path = argv[++i];
        else if (arg == "--ckpt-out" && i + 1 < argc) ckpt_out_path = argv[++i];
        else if (arg == "--ckpt-tick" && i + 1 < argc) ckpt_tick = std::stoi(argv[++i]);
        else if (arg == "--debug") debug_mode = true;
        else throw std::runtime_error("Unknown arg: " + arg);
    }

    if (debug_mode) {
        for (int r = 0; r < n_roots; ++r) {
            std::printf("=== SEED %llu RELIABLE ===\n", (unsigned long long)(seed_start + r));
            so11e4::run_lifetime(so11e4::ARM_SC11_ENDOGENOUS_RELIABLE, seed_start + r, 0.0f, true);
        }
        return 0;
    }

    if (!ckpt_save_path.empty()) {
        auto b = so11e4::run_until_ckpt(seed_start, ckpt_tick);
        b.save(ckpt_save_path);
        return b.med.is_finite_state() ? 0 : 2;
    }

    if (!ckpt_load_path.empty()) {
        auto b = so11e4::CkptBundle::load(ckpt_load_path);
        auto acts = so11e4::run_from_ckpt(b);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            if (!ofs) throw std::runtime_error("Cannot open ckpt_out: " + ckpt_out_path);
            uint32_t na = static_cast<uint32_t>(acts.size());
            so11e4::write_pod(ofs, na);
            if (na > 0) ofs.write(reinterpret_cast<const char*>(acts.data()), na * sizeof(int));
            b.med.serialize(ofs);
            if (!ofs) throw std::runtime_error("Failed writing ckpt_out");
        }
        return b.med.is_finite_state() ? 0 : 3;
    }

    auto t0 = std::chrono::steady_clock::now();

    // Separate-OS-process binary checkpoint parity verification across all n_roots
    int ckpt_exact_roots = 0;
    double ckpt_max_abs_diff = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + r;
        auto b_full = so11e4::run_until_ckpt(sd, ckpt_tick);
        auto acts_full = so11e4::run_from_ckpt(b_full);

        std::string ck = "/tmp/so11_e4_ck_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so11_e4_ro_" + std::to_string(sd) + ".bin";
        auto b_sp = so11e4::run_until_ckpt(sd, ckpt_tick);
        b_sp.save(ck);

        std::string cmd = "\"" + std::string(argv[0]) + "\" --ckpt-load \"" + ck + "\" --ckpt-out \"" + ro + "\"";
        int rc = std::system(cmd.c_str());
        bool ok = (rc == 0);
        if (ok) {
            std::ifstream ifs(ro, std::ios::binary);
            if (!ifs) ok = false;
            else {
                uint32_t na = 0;
                so11e4::read_pod(ifs, na);
                std::vector<int> acts_sp(na);
                if (na > 0 && !ifs.read(reinterpret_cast<char*>(acts_sp.data()), na * sizeof(int))) ok = false;
                so11e4::SensoryWorld w_tmp(sd);
                so11e4::EndogenousConsultMedium m_loaded(sd, w_tmp, true, false, 0.0f);
                if (ok) {
                    m_loaded.deserialize(ifs);
                    if (!ifs) ok = false;
                }
                if (ok) {
                    if (acts_sp.size() != acts_full.size()) ok = false;
                    for (size_t i = 0; ok && i < acts_sp.size(); ++i) {
                        if (acts_sp[i] != acts_full[i]) ok = false;
                    }
                    double diff = b_full.med.max_abs_diff(m_loaded);
                    ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, diff);
                    if (diff > 0.0) ok = false;
                }
            }
        }
        std::remove(ck.c_str());
        std::remove(ro.c_str());
        if (ok) ckpt_exact_roots++;
    }

    std::vector<so11e4::ArmId> arms = {
        so11e4::ARM_SC11_ENDOGENOUS_RELIABLE,
        so11e4::ARM_SC11_NO_ORGAN_NATIVE,
        so11e4::ARM_SC11_PASSIVE_RANDOM_CONSULT,
        so11e4::ARM_SC11_MISLEADING_ORGAN,
        so11e4::ARM_SC11_MISLEADING_NO_TRUST_GATE,
        so11e4::ARM_SC11_SHUFFLED_ANCHORS,
        so11e4::ARM_SC11_STALE_LATENCY_TEST
    };

    std::map<so11e4::ArmId, std::vector<so11e4::SeedMetrics>> all_res;
    double mean_q_sil = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        auto sm = so11e4::run_lifetime(so11e4::ARM_SC11_ENDOGENOUS_RELIABLE, seed_start + r);
        mean_q_sil += sm.n_queries_silence;
        all_res[so11e4::ARM_SC11_ENDOGENOUS_RELIABLE].push_back(sm);
    }
    mean_q_sil /= std::max(1, n_roots);
    float matched_p = so11e4::clampf(static_cast<float>(std::max(1.0, mean_q_sil) / so11e4::T_SILENCE_ORG), 0.005f, 0.25f);

    for (auto arm : arms) {
        if (arm == so11e4::ARM_SC11_ENDOGENOUS_RELIABLE) continue;
        for (int r = 0; r < n_roots; ++r) {
            all_res[arm].push_back(so11e4::run_lifetime(arm, seed_start + r, matched_p));
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("\nEXP-0012 SO-11 Thrust 4 (I24) — Endogenous Organ Consultation (T=%d) | Seeds=%llu..%llu (n=%d) | ckpt_os=%d/%d (diff=%.1e) | %.2fs\n",
                so11e4::T_TOTAL, (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1),
                n_roots, ckpt_exact_roots, n_roots, ckpt_max_abs_diff, elapsed_s);
    std::printf("%-29s | %6s %6s | %6s %6s %5s %5s %6s | %6s %6s %6s %6s %6s | %4s | %s\n",
                "ARM", "Q_UNR", "Q_RES", "BR_ACC", "PW_ACC", "D_ACC", "CORR", "VA_SGN",
                "W_ORG", "DORM_R", "MOOD_S", "STL_RJ", "QT_AB", "Q_N", "FIN");
    std::printf("%s\n", std::string(132, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP0012_SO11_E4_ENDOGENOUS_ORGAN_CONSULT\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"runtime_sec\": " << elapsed_s << ",\n";
    js << "  \"ckpt_os_exact_roots\": " << ckpt_exact_roots << ",\n";
    js << "  \"ckpt_os_max_abs_diff\": " << ckpt_max_abs_diff << ",\n";
    js << "  \"matched_random_prob\": " << matched_p << ",\n";
    js << "  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto arm = arms[ai];
        const auto& res = all_res[arm];
        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };
        double qu_m, qu_s, qr_m, qr_s, ba_m, ba_s, pw_m, pw_s, da_m, da_s;
        double wo_m, wo_s, dr_m, dr_s, ms_m, ms_s, sr_m, sr_s, qa_m, qa_s, qn_m, qn_s;
        double cr_m, cr_s, va_m, va_s;
        mean_sd(ext([](const auto& x){ return x.q_rate_unresolved; }), qu_m, qu_s);
        mean_sd(ext([](const auto& x){ return x.q_rate_resolved; }), qr_m, qr_s);
        mean_sd(ext([](const auto& x){ return x.bridge_acc; }), ba_m, ba_s);
        mean_sd(ext([](const auto& x){ return x.post_withdraw_acc; }), pw_m, pw_s);
        mean_sd(ext([](const auto& x){ return x.control_D_acc; }), da_m, da_s);
        mean_sd(ext([](const auto& x){ return x.corrupt_rate; }), cr_m, cr_s);
        mean_sd(ext([](const auto& x){ return x.val_A_signed; }), va_m, va_s);
        mean_sd(ext([](const auto& x){ return x.w_organ_final; }), wo_m, wo_s);
        mean_sd(ext([](const auto& x){ return x.dormant_revival; }), dr_m, dr_s);
        mean_sd(ext([](const auto& x){ return x.mood_shift_signed; }), ms_m, ms_s);
        mean_sd(ext([](const auto& x){ return x.stale_reject_rate; }), sr_m, sr_s);
        mean_sd(ext([](const auto& x){ return x.quiet_abstain; }), qa_m, qa_s);
        mean_sd(ext([](const auto& x){ return static_cast<double>(x.n_queries_silence); }), qn_m, qn_s);

        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-29s | %6.3f %6.3f | %6.3f %6.3f %5.3f %5.3f %+6.3f | %6.3f %6.3f %+6.3f %6.3f %6.3f | %4.1f | %s\n",
                    so11e4::arm_name(arm).c_str(),
                    qu_m, qr_m, ba_m, pw_m, da_m, cr_m, va_m, wo_m, dr_m, ms_m, sr_m, qa_m, qn_m, fin ? "OK" : "NaN");

        js << "    \"" << so11e4::arm_name(arm) << "\": {\n";
        js << "      \"q_rate_unresolved_mean\": " << qu_m << ", \"q_rate_unresolved_sd\": " << qu_s << ",\n";
        js << "      \"q_rate_resolved_mean\": " << qr_m << ", \"q_rate_resolved_sd\": " << qr_s << ",\n";
        js << "      \"bridge_acc_mean\": " << ba_m << ", \"bridge_acc_sd\": " << ba_s << ",\n";
        js << "      \"post_withdraw_acc_mean\": " << pw_m << ", \"post_withdraw_acc_sd\": " << pw_s << ",\n";
        js << "      \"control_D_acc_mean\": " << da_m << ", \"control_D_acc_sd\": " << da_s << ",\n";
        js << "      \"corrupt_rate_mean\": " << cr_m << ", \"val_A_signed_mean\": " << va_m << ",\n";
        js << "      \"w_organ_final_mean\": " << wo_m << ", \"w_organ_final_sd\": " << wo_s << ",\n";
        js << "      \"dormant_revival_mean\": " << dr_m << ", \"dormant_revival_sd\": " << dr_s << ",\n";
        js << "      \"mood_shift_signed_mean\": " << ms_m << ", \"mood_shift_signed_sd\": " << ms_s << ",\n";
        js << "      \"stale_reject_rate_mean\": " << sr_m << ", \"stale_reject_rate_sd\": " << sr_s << ",\n";
        js << "      \"quiet_abstain_mean\": " << qa_m << ", \"quiet_abstain_sd\": " << qa_s << ",\n";
        js << "      \"n_queries_silence_mean\": " << qn_m << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            const auto& x = res[r];
            js << "{\"seed\":" << x.seed
               << ",\"q_unr\":" << x.q_rate_unresolved
               << ",\"q_res\":" << x.q_rate_resolved
               << ",\"br_acc\":" << x.bridge_acc
               << ",\"pw_acc\":" << x.post_withdraw_acc
               << ",\"d_acc\":" << x.control_D_acc
               << ",\"w_org\":" << x.w_organ_final
               << ",\"dorm_r\":" << x.dormant_revival
               << ",\"mood_s\":" << x.mood_shift_signed
               << ",\"stl_rj\":" << x.stale_reject_rate
               << ",\"qt_ab\":" << x.quiet_abstain
               << ",\"q_n\":" << x.n_queries_silence
               << ",\"arr\":" << x.n_replies_arrived
               << ",\"stl\":" << x.n_stale_rejected << "}";
            if (r + 1 < res.size()) js << ",";
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("Saved JSON -> %s\n", out_path.c_str());
    }
    return 0;
}
