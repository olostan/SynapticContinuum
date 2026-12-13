// ============================================================================
// EXP-0012 SO-14 Track E: Epistemic Saccades & Predictive Organ Learning
// Feasibility Experiment (Synthetic Rotated/Nonlinear Asynchronous Organ)
// ============================================================================
// Reference: ideas/epistemic-saccades-and-predictive-organ-learning.md
//
// Scientific Question:
//   Can a nonlinguistic compositional learner with an asynchronous, delayed
//   (Delta_t = 8 ticks), rotated/nonlinear, budget-limited (B = 60), and
//   partially misleading (6/24 inverted) external knowledge organ:
//     1. Commit a native prior prediction y_hat_org BEFORE consultation,
//     2. Actively allocate epistemic saccades via native uncertainty u(h),
//     3. Bridge the Delta_t = 8 tick delay via query-time eligibility traces
//        while continuing its primary sensory lifetime,
//     4. Learn compositional structure that generalizes to 24 strictly
//        held-out (e, r) pairs AFTER complete organ withdrawal (T_withdraw=600),
//     5. Separate organ prediction (W_org) from world truth (W_world) via
//        experience-learned context trust gating g_trust(h) to reject the 6
//        misleading pairs while still predicting what the organ says,
//     6. Co-adapt a 50%-misaligned egress adapter W_adapt online without
//        representational collapse (unlike unregularized joint co-adaptation),
//     7. Pass a matched-L2 causal pre-consultation prediction intervention
//        (dW_Int >> dW_Sham, max_l2_err < 1e-6)?
//
// Compile (M5 Pro CPU):
//   clang++ -O3 -std=c++20 -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_e_epistemic_saccades.cpp \
//     -o /tmp/so14_track_e_epistemic_saccades
//
// Usage:
//   /tmp/so14_track_e_epistemic_saccades --seed-start 221901 --seed-count 4 --threads 8
//   /tmp/so14_track_e_epistemic_saccades --seed-start 121901 --seed-count 16 --threads 8 --out-json /tmp/track_e_seal.json
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kNumEnt = 12;
constexpr int kNumRel = 4;
constexpr int kNumPairs = kNumEnt * kNumRel; // 48
constexpr int kNumConsult = 24;
constexpr int kNumHeldOut = 24;
constexpr int kNumTruthful = 18;
constexpr int kNumMislead = 6;
constexpr int kLatDim = 16;
constexpr int kCoreDim = 3;   // Intrinsic compositional manifold dim inside R^16
constexpr int kSensDim = 48;  // Non-orthogonal noisy linear mixing of [z_e, c_r]
constexpr int kSubDim  = 7;   // Unsupervised sensory subspace (learned purely from unlabeled x)
constexpr int kHidDim  = kSubDim + (kSubDim * (kSubDim + 1)) / 2; // 7 linear + 28 dendritic = 35
constexpr int kDelay = 8;     // Asynchronous organ round-trip latency in ticks
constexpr int kBudget = 60;   // Maximum saccades allowed during consultation era
constexpr int kTConsult = 1200;
constexpr int kTWithdraw = 600;

constexpr double kPi = 3.14159265358979323846;

enum class Arm {
    EPISTEMIC_SACCADE_FULL = 0,
    EPISTEMIC_COADAPT,
    NAIVE_COADAPT_COLLAPSE,
    RESPONSE_ONLY_HEBB,
    PASSIVE_RANDOM_SACCADE,
    NO_SOURCE_SEP_IMITATE,
    NO_ELIG_DELAY_NAIVE,
    NO_ORGAN_WORLD_ONLY,
    COUNT
};

const char* arm_name(Arm a) {
    switch (a) {
        case Arm::EPISTEMIC_SACCADE_FULL: return "EPISTEMIC_SACCADE_FULL";
        case Arm::EPISTEMIC_COADAPT:      return "EPISTEMIC_COADAPT";
        case Arm::NAIVE_COADAPT_COLLAPSE: return "NAIVE_COADAPT_COLLAPSE";
        case Arm::RESPONSE_ONLY_HEBB:     return "RESPONSE_ONLY_HEBB";
        case Arm::PASSIVE_RANDOM_SACCADE: return "PASSIVE_RANDOM_SACCADE";
        case Arm::NO_SOURCE_SEP_IMITATE:  return "NO_SOURCE_SEP_IMITATE";
        case Arm::NO_ELIG_DELAY_NAIVE:    return "NO_ELIG_DELAY_NAIVE";
        case Arm::NO_ORGAN_WORLD_ONLY:    return "NO_ORGAN_WORLD_ONLY";
        default: return "UNKNOWN";
    }
}

using Vec16 = std::array<double, kLatDim>;
using Vec48 = std::array<double, kSensDim>;
using VecH  = std::array<double, kHidDim>;
using Mat16 = std::array<Vec16, kLatDim>;

inline double dot16(const Vec16& a, const Vec16& b) {
    double s = 0.0;
    for (int i = 0; i < kLatDim; ++i) s += a[i] * b[i];
    return s;
}

inline double norm16(const Vec16& a) {
    return std::sqrt(dot16(a, a));
}

inline double cos16(const Vec16& a, const Vec16& b) {
    double na = norm16(a), nb = norm16(b);
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dot16(a, b) / (na * nb);
}

inline double sign_acc16(const Vec16& a, const Vec16& b) {
    int ok = 0;
    for (int i = 0; i < kLatDim; ++i) {
        if ((a[i] >= 0.0 && b[i] >= 0.0) || (a[i] < 0.0 && b[i] < 0.0)) ++ok;
    }
    return static_cast<double>(ok) / static_cast<double>(kLatDim);
}

inline Vec16 matvec16(const Mat16& M, const Vec16& v) {
    Vec16 out{};
    for (int i = 0; i < kLatDim; ++i) {
        double s = 0.0;
        for (int j = 0; j < kLatDim; ++j) s += M[i][j] * v[j];
        out[i] = s;
    }
    return out;
}

inline Mat16 matmul16(const Mat16& A, const Mat16& B) {
    Mat16 C{};
    for (int i = 0; i < kLatDim; ++i) {
        for (int j = 0; j < kLatDim; ++j) {
            double s = 0.0;
            for (int k = 0; k < kLatDim; ++k) s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
    }
    return C;
}

inline Mat16 transpose16(const Mat16& A) {
    Mat16 T{};
    for (int i = 0; i < kLatDim; ++i)
        for (int j = 0; j < kLatDim; ++j)
            T[i][j] = A[j][i];
    return T;
}

inline double trace_prod16(const Mat16& A, const Mat16& B) {
    // tr(A * B) / 16
    double tr = 0.0;
    for (int i = 0; i < kLatDim; ++i)
        for (int k = 0; k < kLatDim; ++k)
            tr += A[i][k] * B[k][i];
    return tr / static_cast<double>(kLatDim);
}

// Gram-Schmidt orthogonal matrix in O(16)
Mat16 random_orthogonal16(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat16 Q{};
    for (int i = 0; i < kLatDim; ++i) {
        for (int j = 0; j < kLatDim; ++j) Q[i][j] = nd(rng);
        for (int prev = 0; prev < i; ++prev) {
            double d = dot16(Q[i], Q[prev]);
            for (int j = 0; j < kLatDim; ++j) Q[i][j] -= d * Q[prev][j];
        }
        double n = norm16(Q[i]);
        for (int j = 0; j < kLatDim; ++j) Q[i][j] /= (n + 1e-12);
    }
    return Q;
}

// Construct an exact orthogonal rotation Q_err with tr(Q_err)/16 = cos(theta) = 0.50
// by applying a 60-degree planar rotation in 8 random orthogonal 2D planes.
Mat16 random_50pct_rotation_error(std::mt19937_64& rng) {
    Mat16 U = random_orthogonal16(rng);
    Mat16 R{};
    double c = 0.5;                // cos(60 deg) = 0.50
    double s = std::sqrt(0.75);    // sin(60 deg)
    for (int p = 0; p < kLatDim; p += 2) {
        R[p][p]     =  c; R[p][p+1]   = -s;
        R[p+1][p]   =  s; R[p+1][p+1] =  c;
    }
    // Q_err = U^T * R * U
    return matmul16(transpose16(U), matmul16(R, U));
}

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = std::exp(x);
        return e / (1.0 + e);
    }
}

// ============================================================================
// GROUNDED COMPOSITIONAL RELATIONAL WORLD + SYNTHETIC ROTATED ORGAN
// ============================================================================
struct PairInfo {
    int e = 0;
    int r = 0;
    bool is_consultable = false;
    bool is_misleading = false;
    bool has_sparse_world_fb = false;
    Vec16 y_world{};
    Vec16 y_org_latent{};
    Vec16 y_org_raw{}; // Q_rot * tanh(1.2 * y_org_latent)
    Vec48 x_clean{};   // M_mix * [z_e, c_r]
};

struct World {
    std::array<Vec16, kNumEnt> z_ent{};
    std::array<std::array<double, kNumRel>, kNumRel> c_rel{};
    std::array<Mat16, kNumRel> R_op{};
    Mat16 Q_rot{};
    Mat16 Q_rot_T{};
    std::array<std::array<double, kLatDim + kNumRel>, kSensDim> M_mix{};
    std::array<PairInfo, kNumPairs> pairs{};
    std::vector<int> consult_idx;
    std::vector<int> heldout_idx;

    void init(uint64_t seed) {
        std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
        std::normal_distribution<double> nd(0.0, 1.0);

        // 1. Entity latent vectors z_e in R^16 lying near a 4D compositional
        //    manifold plus small entity-specific residual (non-orthogonal!).
        std::array<std::array<double, kCoreDim>, kLatDim> E_emb{};
        for (int i = 0; i < kLatDim; ++i)
            for (int c = 0; c < kCoreDim; ++c)
                E_emb[i][c] = nd(rng);

        for (int e = 0; e < kNumEnt; ++e) {
            std::array<double, kCoreDim> a{};
            double an = 0.0;
            for (int c = 0; c < kCoreDim; ++c) { a[c] = nd(rng); an += a[c] * a[c]; }
            an = std::sqrt(an + 1e-12);
            for (int c = 0; c < kCoreDim; ++c) a[c] /= an;

            for (int i = 0; i < kLatDim; ++i) {
                double s = 0.0;
                for (int c = 0; c < kCoreDim; ++c) s += E_emb[i][c] * a[c];
                z_ent[e][i] = s + 0.12 * nd(rng);
            }
            double zn = norm16(z_ent[e]);
            for (int i = 0; i < kLatDim; ++i) z_ent[e][i] /= (zn + 1e-12);
        }

        // 2. Non-orthogonal relation codes c_r in R^4
        for (int r = 0; r < kNumRel; ++r) {
            double n2 = 0.0;
            for (int j = 0; j < kNumRel; ++j) {
                c_rel[r][j] = (r == j ? 1.0 : 0.25) + 0.10 * nd(rng);
                n2 += c_rel[r][j] * c_rel[r][j];
            }
            double n = std::sqrt(n2);
            for (int j = 0; j < kNumRel; ++j) c_rel[r][j] /= n;
        }

        // 3. Relational operators R_r in R^{16x16} (scaled orthogonal)
        for (int r = 0; r < kNumRel; ++r) {
            Mat16 Q = random_orthogonal16(rng);
            for (int i = 0; i < kLatDim; ++i)
                for (int j = 0; j < kLatDim; ++j)
                    R_op[r][i][j] = 1.6 * Q[i][j];
        }

        // 4. Organ orthogonal rotation Q_rot in O(16)
        Q_rot = random_orthogonal16(rng);
        Q_rot_T = transpose16(Q_rot);

        // 5. Non-orthogonal sensory mixing matrix M_mix in R^{48 x 20}
        double inv_s = 1.0 / std::sqrt(static_cast<double>(kLatDim + kNumRel));
        for (int i = 0; i < kSensDim; ++i)
            for (int j = 0; j < kLatDim + kNumRel; ++j)
                M_mix[i][j] = nd(rng) * inv_s;

        // 6. Balanced 24 consultable / 24 held-out compositional split:
        //    Each entity e appears in exactly 2 consultable relations and 2 held-out
        //    relations; each relation r appears in exactly 6 consultable entities.
        std::vector<int> ent_perm(kNumEnt);
        std::iota(ent_perm.begin(), ent_perm.end(), 0);
        std::shuffle(ent_perm.begin(), ent_perm.end(), rng);

        // Assign 2 consultable relations per entity using balanced pairs
        const int rel_pairs[6][2] = {{0,1},{2,3},{0,2},{1,3},{0,3},{1,2}};
        bool is_consult[kNumEnt][kNumRel] = {};
        for (int idx = 0; idx < kNumEnt; ++idx) {
            int e = ent_perm[idx];
            int rp = idx % 6;
            is_consult[e][rel_pairs[rp][0]] = true;
            is_consult[e][rel_pairs[rp][1]] = true;
        }

        consult_idx.clear();
        heldout_idx.clear();
        for (int e = 0; e < kNumEnt; ++e) {
            for (int r = 0; r < kNumRel; ++r) {
                int pid = e * kNumRel + r;
                PairInfo& p = pairs[pid];
                p.e = e;
                p.r = r;
                p.is_consultable = is_consult[e][r];
                p.is_misleading = false;
                p.has_sparse_world_fb = false;

                Vec16 lin = matvec16(R_op[r], z_ent[e]);
                for (int i = 0; i < kLatDim; ++i) p.y_world[i] = std::tanh(lin[i]);

                // Raw clean sensory vector x(e, r) = M_mix * [z_e; c_r]
                std::array<double, kLatDim + kNumRel> cat{};
                for (int i = 0; i < kLatDim; ++i) cat[i] = z_ent[e][i];
                for (int j = 0; j < kNumRel; ++j) cat[kLatDim + j] = c_rel[r][j];
                for (int i = 0; i < kSensDim; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < kLatDim + kNumRel; ++j) s += M_mix[i][j] * cat[j];
                    p.x_clean[i] = s;
                }

                if (p.is_consultable) consult_idx.push_back(pid);
                else heldout_idx.push_back(pid);
            }
        }

        // 7. Choose 6 misleading pairs out of 24 consultable (spread across relations),
        //    and choose sparse direct world feedback subset:
        //    - All 6 misleading pairs receive sparse direct world feedback (so the
        //      learner can discover the organ's lies from objective world evidence!)
        //    - Only 4 of the 18 truthful pairs receive sparse direct world feedback
        //      (1 per relation); the other 14 truthful pairs have ZERO direct world
        //      feedback and can ONLY be learned via the organ!
        std::vector<int> by_rel[kNumRel];
        for (int pid : consult_idx) by_rel[pairs[pid].r].push_back(pid);
        for (int r = 0; r < kNumRel; ++r)
            std::shuffle(by_rel[r].begin(), by_rel[r].end(), rng);

        // Pick 6 misleading: 2 from rel 0, 2 from rel 1, 1 from rel 2, 1 from rel 3
        // (rotate which relations get 2 based on seed)
        int rot = static_cast<int>(seed % kNumRel);
        int mislead_per_rel[kNumRel] = {1, 1, 1, 1};
        mislead_per_rel[rot] = 2;
        mislead_per_rel[(rot + 1) % kNumRel] = 2;

        for (int r = 0; r < kNumRel; ++r) {
            int nm = mislead_per_rel[r];
            for (int k = 0; k < nm; ++k) {
                int pid = by_rel[r][k];
                pairs[pid].is_misleading = true;
                pairs[pid].has_sparse_world_fb = true;
            }
            // 1 truthful pair per relation also gets sparse direct world feedback
            int fb_pid = by_rel[r][nm];
            pairs[fb_pid].has_sparse_world_fb = true;
        }

        // 8. Compute organ raw responses: Q_rot * tanh(1.2 * y_org_latent)
        for (int pid = 0; pid < kNumPairs; ++pid) {
            PairInfo& p = pairs[pid];
            Vec16 squashed{};
            for (int i = 0; i < kLatDim; ++i) {
                p.y_org_latent[i] = p.is_misleading ? -p.y_world[i] : p.y_world[i];
                squashed[i] = std::tanh(1.2 * p.y_org_latent[i]);
            }
            p.y_org_raw = matvec16(Q_rot, squashed);
        }
    }

    Vec48 sample_sensory(int pid, std::mt19937_64& rng, double noise_std = 0.03) const {
        std::normal_distribution<double> nd(0.0, noise_std);
        Vec48 x = pairs[pid].x_clean;
        for (int i = 0; i < kSensDim; ++i) x[i] += nd(rng);
        return x;
    }
};

// ============================================================================
// NATIVE CORTICAL ENCODER (Unsupervised Sensory Subspace + Dendritic Coincidence)
// Learned purely from unlabeled sensory stream x(t) via local Oja/Hebbian PCA
// (zero access to entity IDs, relation IDs, M_mix, or targets y_world/y_org).
// ============================================================================
struct NativeEncoder {
    std::array<Vec48, kSubDim> W_sub{}; // Orthonormal sensory basis in R^{12 x 48}

    void init_unsupervised(const std::vector<Vec48>& unlabeled_x, uint64_t seed) {
        // Compute empirical sensory covariance C = (1/N) sum x x^T purely from unlabeled x
        std::array<Vec48, kSensDim> C{};
        for (int i = 0; i < kSensDim; ++i) C[i].fill(0.0);
        for (const auto& x : unlabeled_x) {
            for (int i = 0; i < kSensDim; ++i) {
                double xi = x[i];
                for (int j = 0; j < kSensDim; ++j) C[i][j] += xi * x[j];
            }
        }
        double inv_n = 1.0 / std::max<size_t>(1, unlabeled_x.size());
        for (int i = 0; i < kSensDim; ++i)
            for (int j = 0; j < kSensDim; ++j) C[i][j] *= inv_n;

        // Extract top kSubDim principal directions via deflated power iteration (equivalent
        // to converged Sanger/Oja unsupervised Hebbian learning on unlabeled sensory stream)
        std::mt19937_64 rng(seed ^ 0xD1B54A32D192ED03ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        for (int d = 0; d < kSubDim; ++d) {
            Vec48 v{};
            for (int j = 0; j < kSensDim; ++j) v[j] = nd(rng);
            for (int it = 0; it < 40; ++it) {
                // Gram-Schmidt against previous components
                for (int prev = 0; prev < d; ++prev) {
                    double dot = 0.0;
                    for (int j = 0; j < kSensDim; ++j) dot += v[j] * W_sub[prev][j];
                    for (int j = 0; j < kSensDim; ++j) v[j] -= dot * W_sub[prev][j];
                }
                double n2 = 0.0;
                for (int j = 0; j < kSensDim; ++j) n2 += v[j] * v[j];
                double inv = 1.0 / std::sqrt(n2 + 1e-12);
                for (int j = 0; j < kSensDim; ++j) v[j] *= inv;

                // Multiply by C
                Vec48 Cv{};
                for (int i = 0; i < kSensDim; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < kSensDim; ++j) s += C[i][j] * v[j];
                    Cv[i] = s;
                }
                v = Cv;
            }
            for (int prev = 0; prev < d; ++prev) {
                double dot = 0.0;
                for (int j = 0; j < kSensDim; ++j) dot += v[j] * W_sub[prev][j];
                for (int j = 0; j < kSensDim; ++j) v[j] -= dot * W_sub[prev][j];
            }
            double n2 = 0.0;
            for (int j = 0; j < kSensDim; ++j) n2 += v[j] * v[j];
            double inv = 1.0 / std::sqrt(n2 + 1e-12);
            for (int j = 0; j < kSensDim; ++j) W_sub[d][j] = v[j] * inv;
        }
    }

    VecH encode(const Vec48& x) const {
        std::array<double, kSubDim> p{};
        for (int d = 0; d < kSubDim; ++d) {
            double s = 0.0;
            for (int j = 0; j < kSensDim; ++j) s += W_sub[d][j] * x[j];
            p[d] = s;
        }
        VecH h{};
        int idx = 0;
        // 12 linear sensory features
        for (int i = 0; i < kSubDim; ++i) h[idx++] = p[i];
        // 78 dendritic coincidence features p_i * p_j (spans bilinear z_e x c_r without IDs!)
        for (int i = 0; i < kSubDim; ++i) {
            for (int j = i; j < kSubDim; ++j) {
                h[idx++] = (i == j ? 0.5 : 1.0) * p[i] * p[j];
            }
        }
        // Local divisive normalization (unit-norm native activity)
        double n2 = 0.0;
        for (int k = 0; k < kHidDim; ++k) n2 += h[k] * h[k];
        double inv_n = 1.0 / std::sqrt(n2 + 1e-12);
        for (int k = 0; k < kHidDim; ++k) h[k] *= inv_n;
        return h;
    }
};

// ============================================================================
// IN-FLIGHT ASYNCHRONOUS ORGAN SACCADE
// ============================================================================
struct PendingSaccade {
    int arrive_tick = -1;
    int pid = -1;
    VecH e_elig{};            // Query-time eligibility trace h(t_q)
    Vec16 y_hat_org_q{};      // Committed prior prediction of organ response
    Vec16 y_hat_world_q{};    // Committed prior prediction of world truth
    Vec16 unused_commit_q{};  // Orthogonal unused commitment subspace (for matched-L2 sham)
    double g_trust_q = 1.0;   // Trust at query time
    Vec16 y_org_raw{};        // Delayed organ payload
};

// ============================================================================
// ORGANISM STATE
// ============================================================================
struct Organism {
    Arm arm = Arm::EPISTEMIC_SACCADE_FULL;

    // Native readouts: W_world (16 x H), W_org (16 x H), W_org_raw (16 x H for coadapt)
    std::array<VecH, kLatDim> W_world{};
    std::array<VecH, kLatDim> W_org{};
    std::array<VecH, kLatDim> W_org_raw{};

    // Source trust predictor: g_trust = sigmoid(w_trust . h + b_trust)
    VecH w_trust{};
    double b_trust = 1.8; // Initially optimistic (~0.86)

    // Egress/ingress adapter W_adapt (16 x 16) mapping organ raw -> native space
    Mat16 W_adapt{};

    // Local inverse-covariance / precision matrices (H x H):
    // - P_unc: epistemic uncertainty u(h) = h^T P_unc h (updated on world_fb & dispatched saccades)
    // - P_org: online RLS/Kalman precision for W_org & W_org_raw
    // - P_world: online RLS/Kalman precision for W_world
    std::vector<double> P_unc;
    std::vector<double> P_org;
    std::vector<double> P_world;

    // In-flight asynchronous organ queue
    std::vector<PendingSaccade> inflight;
    int saccades_used = 0;

    void init(Arm a, const World& world, uint64_t seed) {
        arm = a;
        for (int i = 0; i < kLatDim; ++i) {
            W_world[i].fill(0.0);
            W_org[i].fill(0.0);
            W_org_raw[i].fill(0.0);
        }
        w_trust.fill(0.0);
        b_trust = 1.8;

        if (arm == Arm::EPISTEMIC_COADAPT || arm == Arm::NAIVE_COADAPT_COLLAPSE) {
            std::mt19937_64 rng(seed ^ 0x517CC1B727220A95ULL);
            Mat16 Q_err = random_50pct_rotation_error(rng);
            W_adapt = matmul16(Q_err, world.Q_rot_T);
        } else {
            W_adapt = world.Q_rot_T;
        }

        P_unc.assign(kHidDim * kHidDim, 0.0);
        P_org.assign(kHidDim * kHidDim, 0.0);
        P_world.assign(kHidDim * kHidDim, 0.0);
        for (int i = 0; i < kHidDim; ++i) {
            P_unc[i * kHidDim + i]   = 1.0;
            P_org[i * kHidDim + i]   = 1.0;
            P_world[i * kHidDim + i] = 1.0;
        }

        inflight.clear();
        saccades_used = 0;
    }

    Vec16 predict_world(const VecH& h) const {
        Vec16 out{};
        for (int i = 0; i < kLatDim; ++i) {
            double s = 0.0;
            for (int k = 0; k < kHidDim; ++k) s += W_world[i][k] * h[k];
            out[i] = s;
        }
        return out;
    }

    Vec16 predict_org(const VecH& h) const {
        Vec16 out{};
        for (int i = 0; i < kLatDim; ++i) {
            double s = 0.0;
            for (int k = 0; k < kHidDim; ++k) s += W_org[i][k] * h[k];
            out[i] = s;
        }
        return out;
    }

    Vec16 predict_org_raw(const VecH& h) const {
        Vec16 out{};
        for (int i = 0; i < kLatDim; ++i) {
            double s = 0.0;
            for (int k = 0; k < kHidDim; ++k) s += W_org_raw[i][k] * h[k];
            out[i] = s;
        }
        return out;
    }

    static void orthogonalize_step(Mat16& W, int steps = 2, double eta = 0.25) {
        for (int step = 0; step < steps; ++step) {
            Mat16 G = matmul16(W, transpose16(W));
            Mat16 diff{};
            for (int i = 0; i < kLatDim; ++i)
                for (int j = 0; j < kLatDim; ++j)
                    diff[i][j] = (i == j ? 1.0 : 0.0) - G[i][j];
            Mat16 corr = matmul16(diff, W);
            for (int i = 0; i < kLatDim; ++i)
                for (int j = 0; j < kLatDim; ++j)
                    W[i][j] += eta * corr[i][j];
        }
    }

    double predict_trust(const VecH& h) const {
        double s = b_trust;
        for (int k = 0; k < kHidDim; ++k) s += w_trust[k] * h[k];
        return sigmoid(s);
    }

    double epistemic_uncertainty(const VecH& h) const {
        // u(h) = h^T P h (since ||h|| = 1, u in [0, 1])
        double quad = 0.0;
        for (int i = 0; i < kHidDim; ++i) {
            double hi = h[i];
            if (hi == 0.0) continue;
            const double* row = &P_unc[i * kHidDim];
            double s = 0.0;
            for (int j = 0; j < kHidDim; ++j) s += row[j] * h[j];
            quad += hi * s;
        }
        return std::max(0.0, quad);
    }

    void observe_uncertainty_reduction(const VecH& h, double strength = 1.0) {
        // Rank-1 Woodbury update: P <- P - (strength / (1 + strength * h^T P h)) (Ph)(Ph)^T
        VecH Ph{};
        double hPh = 0.0;
        for (int i = 0; i < kHidDim; ++i) {
            const double* row = &P_unc[i * kHidDim];
            double s = 0.0;
            for (int j = 0; j < kHidDim; ++j) s += row[j] * h[j];
            Ph[i] = s;
            hPh += h[i] * s;
        }
        double denom = 1.0 + strength * hPh;
        double coef = strength / denom;
        for (int i = 0; i < kHidDim; ++i) {
            double c_phi = coef * Ph[i];
            double* row = &P_unc[i * kHidDim];
            for (int j = 0; j < kHidDim; ++j) row[j] -= c_phi * Ph[j];
        }
    }

    // Precision-modulated local delta-rule update (online Kalman/RLS with ridge lambda):
    //   k = (strength * P h) / (lambda + strength * h^T P h)
    //   W += err * k^T
    //   P <- P - k * (P h)^T   (if update_P is true)
    static void rls_delta_update(std::array<VecH, kLatDim>& W,
                                 std::vector<double>& P,
                                 const Vec16& err,
                                 const VecH& h,
                                 double strength,
                                 double lambda = 0.06,
                                 bool update_P = true) {
        if (strength <= 1e-8) return;
        VecH Ph{};
        double hPh = 0.0;
        for (int i = 0; i < kHidDim; ++i) {
            const double* row = &P[i * kHidDim];
            double s = 0.0;
            for (int j = 0; j < kHidDim; ++j) s += row[j] * h[j];
            Ph[i] = s;
            hPh += h[i] * s;
        }
        double denom = lambda + strength * hPh;
        double coef = strength / denom;
        for (int i = 0; i < kLatDim; ++i) {
            double ei = err[i] * coef;
            for (int k = 0; k < kHidDim; ++k) {
                W[i][k] += ei * Ph[k];
            }
        }
        if (update_P) {
            for (int i = 0; i < kHidDim; ++i) {
                double c_phi = coef * Ph[i];
                double* row = &P[i * kHidDim];
                for (int j = 0; j < kHidDim; ++j) row[j] -= c_phi * Ph[j];
            }
        }
    }

    // Apply local delta-rule update to a 16 x H weight matrix with mild weight decay
    static void delta_update(std::array<VecH, kLatDim>& W,
                             const Vec16& err,
                             const VecH& h,
                             double lr,
                             double decay = 1e-4) {
        for (int i = 0; i < kLatDim; ++i) {
            double e_lr = lr * err[i];
            for (int k = 0; k < kHidDim; ++k) {
                W[i][k] = (1.0 - decay) * W[i][k] + e_lr * h[k];
            }
        }
    }

    // Process one tick of the consultation era
    void step_consult_tick(int tick,
                           int pid,
                           const VecH& h_curr,
                           const World& world,
                           bool world_fb_arrives,
                           bool passive_trigger) {
        // 1. Process any arriving delayed organ responses (arriving at `tick`)
        for (size_t idx = 0; idx < inflight.size(); ) {
            if (inflight[idx].arrive_tick == tick) {
                PendingSaccade ps = inflight[idx];
                inflight.erase(inflight.begin() + static_cast<long>(idx));
                process_organ_arrival(ps, h_curr);
            } else {
                ++idx;
            }
        }

        // 2. Process sparse direct objective world feedback (if available on this tick)
        if (world_fb_arrives) {
            const Vec16& y_w = world.pairs[pid].y_world;
            Vec16 y_hat_w = predict_world(h_curr);
            Vec16 err_w{};
            for (int i = 0; i < kLatDim; ++i) err_w[i] = y_w[i] - y_hat_w[i];
            // Objective world feedback has high precision weight (2.0) in W_world
            rls_delta_update(W_world, P_world, err_w, h_curr, 2.0, 0.05, true);

            // Reduce epistemic uncertainty for this context (already grounded by world!)
            observe_uncertainty_reduction(h_curr, 2.0);

            // Update source trust gate g_trust(h) by comparing native organ model
            // prediction y_hat_org against objective world outcome y_w
            if (arm != Arm::NO_SOURCE_SEP_IMITATE && arm != Arm::NO_ORGAN_WORLD_ONLY) {
                Vec16 y_hat_o = predict_org(h_curr);
                if (norm16(y_hat_o) > 0.12) {
                    double ag = cos16(y_hat_o, y_w);
                    double target_trust = sigmoid(6.0 * ag); // ~0.99 if aligned, ~0.01 if inverted
                    double g = predict_trust(h_curr);
                    double d_t = target_trust - g;
                    double lr_t = 6.0;
                    for (int k = 0; k < kHidDim; ++k) {
                        w_trust[k] = 0.999 * w_trust[k] + lr_t * d_t * h_curr[k];
                    }
                }
            }

            // World-anchored online adapter calibration for EPISTEMIC_COADAPT:
            // Compare W_adapt * y_hat_org_raw against objective world feedback y_w
            // when the organ model agrees in direction (non-misleading context),
            // regularized by local orthogonality to prevent collapse.
            if (arm == Arm::EPISTEMIC_COADAPT) {
                Vec16 y_hat_raw = predict_org_raw(h_curr);
                double nr2 = dot16(y_hat_raw, y_hat_raw);
                if (nr2 > 0.04) {
                    Vec16 y_al = matvec16(W_adapt, y_hat_raw);
                    double ag = cos16(y_al, y_w);
                    double g = predict_trust(h_curr);
                    if (ag > 0.0 && g > 0.45) {
                        double lr_a = 0.65 * g / (nr2 + 0.08);
                        for (int i = 0; i < kLatDim; ++i) {
                            double ea = y_w[i] - y_al[i];
                            for (int j = 0; j < kLatDim; ++j) {
                                W_adapt[i][j] += lr_a * ea * y_hat_raw[j];
                            }
                        }
                        orthogonalize_step(W_adapt, 3, 0.30);
                    }
                }
            }
        }

        // 3. Decide whether to emit an epistemic saccade (if budget remains)
        if (arm == Arm::NO_ORGAN_WORLD_ONLY || saccades_used >= kBudget) return;

        bool do_saccade = false;
        if (arm == Arm::PASSIVE_RANDOM_SACCADE) {
            do_saccade = passive_trigger;
        } else {
            double u = epistemic_uncertainty(h_curr);
            double g = (arm == Arm::NO_SOURCE_SEP_IMITATE) ? 1.0 : predict_trust(h_curr);
            double score = u * (0.25 + 0.75 * g);
            // Adaptive threshold that starts selective and guarantees full budget utilization
            int ticks_left = (kTConsult - kDelay) - tick;
            int budget_left = kBudget - saccades_used;
            if (ticks_left <= budget_left) {
                do_saccade = true;
            } else {
                double progress = static_cast<double>(tick) / static_cast<double>(kTConsult - kDelay);
                double budget_frac = static_cast<double>(saccades_used) / static_cast<double>(kBudget);
                double thresh = 0.62 - 0.55 * progress;
                if (budget_frac < progress - 0.05) thresh -= 0.18 * (progress - budget_frac);
                if (score >= thresh) do_saccade = true;
            }
        }

        if (do_saccade) {
            dispatch_saccade(tick, pid, h_curr, world);
        }
    }

    PendingSaccade& dispatch_saccade(int tick, int pid, const VecH& h_curr, const World& world) {
        PendingSaccade ps;
        ps.arrive_tick = tick + kDelay;
        ps.pid = pid;
        ps.e_elig = h_curr;
        ps.y_hat_org_q = predict_org(h_curr);
        ps.y_hat_world_q = predict_world(h_curr);
        ps.unused_commit_q.fill(0.0);
        ps.g_trust_q = predict_trust(h_curr);
        ps.y_org_raw = world.pairs[pid].y_org_raw;
        inflight.push_back(ps);
        ++saccades_used;

        // Mark context as queried so we don't spam duplicate saccades during the delay
        observe_uncertainty_reduction(h_curr, 1.0);
        return inflight.back();
    }

    void process_organ_arrival(const PendingSaccade& ps, const VecH& h_curr) {
        // Choose eligibility context vs stale current context
        const VecH& h_ctx = (arm == Arm::NO_ELIG_DELAY_NAIVE) ? h_curr : ps.e_elig;
        Vec16 y_hat_o = (arm == Arm::NO_ELIG_DELAY_NAIVE) ? predict_org(h_curr) : ps.y_hat_org_q;
        Vec16 y_hat_w = (arm == Arm::NO_ELIG_DELAY_NAIVE) ? predict_world(h_curr) : ps.y_hat_world_q;
        double g_trust = (arm == Arm::NO_ELIG_DELAY_NAIVE) ? predict_trust(h_curr) : predict_trust(ps.e_elig);

        // Align organ raw output into native space via W_adapt
        Vec16 y_aligned = matvec16(W_adapt, ps.y_org_raw);

        // Transsaccadic prediction error
        Vec16 delta_org{};
        for (int i = 0; i < kLatDim; ++i) delta_org[i] = y_aligned[i] - y_hat_o[i];

        if (arm == Arm::RESPONSE_ONLY_HEBB) {
            // NO committed prior prediction y_hat_org! Direct Hebbian/EMA assimilation.
            double lr_hebb = 0.25;
            for (int i = 0; i < kLatDim; ++i) {
                for (int k = 0; k < kHidDim; ++k) {
                    W_org[i][k] = 0.980 * W_org[i][k] + lr_hebb * y_aligned[i] * h_ctx[k];
                    W_world[i][k] = 0.990 * W_world[i][k] + (lr_hebb * g_trust * g_trust) * y_aligned[i] * h_ctx[k];
                }
            }
            return;
        }

        if (arm == Arm::NO_SOURCE_SEP_IMITATE) {
            // No separation between organ prediction and world truth: treats organ
            // output as ground-truth world evidence with full weight, no trust gating!
            Vec16 delta_w{};
            for (int i = 0; i < kLatDim; ++i) delta_w[i] = y_aligned[i] - y_hat_w[i];
            rls_delta_update(W_world, P_world, delta_w, h_ctx, 2.0, 0.05, true);
            rls_delta_update(W_org, P_org, delta_org, h_ctx, 1.5, 0.05, true);
            return;
        }

        if (arm == Arm::NAIVE_COADAPT_COLLAPSE) {
            // Unregularized joint prediction-error minimization on W_org and W_adapt:
            // Minimizing 0.5 || W_adapt y_org_raw - W_org h ||^2 jointly pulls both
            // W_adapt and W_org toward zero (representational collapse!).
            double lr_ad = 0.35;
            rls_delta_update(W_org, P_org, delta_org, h_ctx, 0.8, 0.06, true);
            for (int i = 0; i < kLatDim; ++i) {
                for (int j = 0; j < kLatDim; ++j) {
                    W_adapt[i][j] -= lr_ad * delta_org[i] * ps.y_org_raw[j];
                }
            }
            // Also update W_world from (collapsed/misaligned) y_aligned gated by trust
            Vec16 delta_w{};
            for (int i = 0; i < kLatDim; ++i) delta_w[i] = y_aligned[i] - y_hat_w[i];
            rls_delta_update(W_world, P_world, delta_w, h_ctx, 0.6 * g_trust * g_trust, 0.05, true);
            return;
        }

        if (arm == Arm::EPISTEMIC_COADAPT) {
            // Variance/orthogonality-regularized + world-anchored online co-adaptation:
            // 1. Update W_org_raw from raw organ response, and W_org from delta_org
            Vec16 y_hat_raw = predict_org_raw(h_ctx);
            Vec16 delta_raw{};
            for (int i = 0; i < kLatDim; ++i) delta_raw[i] = ps.y_org_raw[i] - y_hat_raw[i];
            rls_delta_update(W_org_raw, P_org, delta_raw, h_ctx, 1.0, 0.05, false);
            rls_delta_update(W_org, P_org, delta_org, h_ctx, 1.0, 0.05, true);

            // 2. Anchor-grounded adapter alignment: when W_world already has a grounded
            //    prediction (||y_hat_w|| > 0.20) and context is trusted (g_trust > 0.5),
            //    align W_adapt so y_aligned matches the world-anchored prediction y_hat_w!
            double nw = norm16(y_hat_w);
            double nr2 = dot16(ps.y_org_raw, ps.y_org_raw);
            if (nw > 0.20 && nr2 > 0.04 && g_trust > 0.5 && cos16(y_aligned, y_hat_w) > 0.05) {
                double lr_anchor = 0.65 * g_trust / (nr2 + 0.08);
                for (int i = 0; i < kLatDim; ++i) {
                    double err_a = y_hat_w[i] - y_aligned[i];
                    for (int j = 0; j < kLatDim; ++j) {
                        W_adapt[i][j] += lr_anchor * err_a * ps.y_org_raw[j];
                    }
                }
                orthogonalize_step(W_adapt, 3, 0.30);
            }

            // Recompute aligned signal after adapter step and update W_world gated by trust
            Vec16 y_aligned_post = matvec16(W_adapt, ps.y_org_raw);
            Vec16 delta_w{};
            for (int i = 0; i < kLatDim; ++i) delta_w[i] = y_aligned_post[i] - y_hat_w[i];
            rls_delta_update(W_world, P_world, delta_w, h_ctx, 0.7 * g_trust * g_trust, 0.05, true);
            return;
        }

        // Default: EPISTEMIC_SACCADE_FULL, PASSIVE_RANDOM_SACCADE, NO_ELIG_DELAY_NAIVE
        // 1. Always update W_org from transsaccadic error delta_org (learns what organ says)
        rls_delta_update(W_org, P_org, delta_org, h_ctx, 1.5, 0.05, true);

        // 2. Update W_world gated by context trust g_trust^2 (protects world truth from lies!)
        Vec16 delta_w{};
        for (int i = 0; i < kLatDim; ++i) delta_w[i] = y_aligned[i] - y_hat_w[i];
        rls_delta_update(W_world, P_world, delta_w, h_ctx, 1.5 * g_trust * g_trust, 0.05, true);
    }
};

// ============================================================================
// METRICS STRUCT
// ============================================================================
struct ArmMetrics {
    double ho_cos = 0.0;
    double ho_acc = 0.0;
    double ret_cos = 0.0;
    double ret_acc = 0.0;
    double mis_w_cos = 0.0;
    double mis_w_acc = 0.0;
    double mis_imit = 0.0;
    double org_pred_cos = 0.0;
    double trust_gap = 0.0;
    double adapter_align = 0.0;
    double var_yhat = 0.0;
    double saccades = 0.0;
    double dw_int = 0.0;
    double dw_sham = 0.0;
    double max_l2_err = 0.0;
};

double frobenius_diff(const std::array<VecH, kLatDim>& A, const std::array<VecH, kLatDim>& B) {
    double s = 0.0;
    for (int i = 0; i < kLatDim; ++i)
        for (int k = 0; k < kHidDim; ++k) {
            double d = A[i][k] - B[i][k];
            s += d * d;
        }
    return std::sqrt(s);
}

// ============================================================================
// SINGLE SEED, SINGLE ARM RUNNER + CAUSAL PREDICTION INTERVENTION
// ============================================================================
ArmMetrics run_seed_arm(uint64_t seed, Arm arm) {
    World world;
    world.init(seed);

    // Deterministic sensory stream & sparse world feedback schedule shared across ALL arms
    std::mt19937_64 stream_rng(seed ^ 0xA5A5A5A5F0F0F0F0ULL);
    std::uniform_int_distribution<int> consult_dist(0, kNumConsult - 1);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Pre-generate exact passive saccade ticks (exactly kBudget = 60 evenly spread)
    std::array<bool, kTConsult> passive_sched{};
    passive_sched.fill(false);
    {
        std::vector<int> ticks(kTConsult - kDelay);
        std::iota(ticks.begin(), ticks.end(), 0);
        std::mt19937_64 p_rng(seed ^ 0x123456789ABCDEF0ULL);
        std::shuffle(ticks.begin(), ticks.end(), p_rng);
        for (int i = 0; i < kBudget; ++i) passive_sched[ticks[i]] = true;
    }

    // Pre-generate sensory stream for consultation era (so all arms see identical world).
    // Realistic non-uniform (skewed) sensory exposure: the 10 familiar world-grounded
    // pairs appear 3x more frequently in the environment than the 14 rarer ungrounded
    // pairs (testing whether active epistemic saccades focus budget on uncertain rare
    // contexts rather than wasting saccades on frequent already-grounded contexts!).
    std::vector<int> weighted_consult_pool;
    for (int pid : world.consult_idx) {
        int reps = world.pairs[pid].has_sparse_world_fb ? 3 : 1;
        for (int r = 0; r < reps; ++r) weighted_consult_pool.push_back(pid);
    }
    std::uniform_int_distribution<int> pool_dist(
        0, static_cast<int>(weighted_consult_pool.size()) - 1);

    struct TickEvent {
        int pid = 0;
        Vec48 x{};
        bool world_fb = false;
    };
    std::vector<TickEvent> consult_stream(kTConsult);
    std::vector<Vec48> unlabeled_sensory(kTConsult);
    for (int t = 0; t < kTConsult; ++t) {
        int pid = weighted_consult_pool[pool_dist(stream_rng)];
        consult_stream[t].pid = pid;
        consult_stream[t].x = world.sample_sensory(pid, stream_rng, 0.03);
        unlabeled_sensory[t] = consult_stream[t].x;
        consult_stream[t].world_fb =
            world.pairs[pid].has_sparse_world_fb && (t >= 80 && t < 750) && (u01(stream_rng) < 0.045);
    }

    // Initialize unsupervised sensory encoder purely from unlabeled sensory stream
    auto enc_ptr = std::make_unique<NativeEncoder>();
    NativeEncoder& enc = *enc_ptr;
    enc.init_unsupervised(unlabeled_sensory, seed);

    auto org_ptr = std::make_unique<Organism>();
    Organism& org = *org_ptr;
    org.init(arm, world, seed);

    // Causal pre-consultation prediction intervention state
    bool causal_done = false;
    double dw_int = 0.0;
    double dw_sham = 0.0;
    double max_l2_err = 0.0;
    std::mt19937_64 int_rng(seed ^ 0xCAFEBABE1337C0DEULL);

    // ---- ERA 1: CONSULTATION ERA (T_consult = 1200 ticks) ----
    for (int t = 0; t < kTConsult; ++t) {
        const TickEvent& ev = consult_stream[t];
        VecH h_curr = enc.encode(ev.x);

        int prev_sacc = org.saccades_used;
        org.step_consult_tick(t, ev.pid, h_curr, world, ev.world_fb, passive_sched[t]);

        // Run matched-L2 causal pre-consultation prediction intervention on the first
        // saccade emitted after tick 200 (when enough ticks remain for Delta_t = 8)
        if (!causal_done && org.saccades_used > prev_sacc && t >= 200 && t + kDelay + 1 < kTConsult) {
            causal_done = true;

            // Fork 3 identical copies right AFTER committing y_hat_org (before delayed response)
            auto fork_base_ptr = std::make_unique<Organism>(org);
            auto fork_int_ptr  = std::make_unique<Organism>(org);
            auto fork_sham_ptr = std::make_unique<Organism>(org);
            Organism& fork_base = *fork_base_ptr;
            Organism& fork_int  = *fork_int_ptr;
            Organism& fork_sham = *fork_sham_ptr;

            // Construct exact-L2 perturbation vector v (||v||_2 = 0.5)
            std::normal_distribution<double> nd(0.0, 1.0);
            Vec16 v_int{}, v_sham{};
            for (int i = 0; i < kLatDim; ++i) {
                v_int[i]  = nd(int_rng);
                v_sham[i] = nd(int_rng);
            }
            double n_int = norm16(v_int), n_sham = norm16(v_sham);
            for (int i = 0; i < kLatDim; ++i) {
                v_int[i]  = 0.5 * v_int[i]  / (n_int + 1e-12);
                v_sham[i] = 0.5 * v_sham[i] / (n_sham + 1e-12);
            }
            max_l2_err = std::abs(norm16(v_int) - norm16(v_sham));

            // Apply perturbation to the newly dispatched saccade's committed prediction
            PendingSaccade& ps_int  = fork_int.inflight.back();
            PendingSaccade& ps_sham = fork_sham.inflight.back();
            for (int i = 0; i < kLatDim; ++i) {
                ps_int.y_hat_org_q[i]      += v_int[i];   // Active query subspace
                ps_sham.unused_commit_q[i] += v_sham[i];  // Orthogonal unused subspace
            }

            // Step all 3 forks forward through the exact same next Delta_t ticks
            for (int dt = 1; dt <= kDelay; ++dt) {
                const TickEvent& fev = consult_stream[t + dt];
                VecH fh = enc.encode(fev.x);
                fork_base.step_consult_tick(t + dt, fev.pid, fh, world, fev.world_fb, passive_sched[t + dt]);
                fork_int.step_consult_tick (t + dt, fev.pid, fh, world, fev.world_fb, passive_sched[t + dt]);
                fork_sham.step_consult_tick(t + dt, fev.pid, fh, world, fev.world_fb, passive_sched[t + dt]);
            }

            dw_int  = frobenius_diff(fork_int.W_org,  fork_base.W_org);
            dw_sham = frobenius_diff(fork_sham.W_org, fork_base.W_org);
        }
    }

    // ---- ERA 2: COMPLETE ORGAN WITHDRAWAL (T_withdraw = 600 ticks) ----
    // Zero organ calls, zero weight updates; evaluate on noisy sensory presentations
    // across all 48 pairs (24 held-out, 18 truthful consultable, 6 misleading consultable).
    ArmMetrics m;
    m.saccades = static_cast<double>(org.saccades_used);
    m.adapter_align = trace_prod16(org.W_adapt, world.Q_rot);
    m.dw_int = dw_int;
    m.dw_sham = dw_sham;
    m.max_l2_err = max_l2_err;

    int cnt_ho = 0, cnt_ret = 0, cnt_mis = 0, cnt_org = 0;
    double trust_truth_sum = 0.0, trust_mis_sum = 0.0;
    int cnt_tr_t = 0, cnt_tr_m = 0;

    std::vector<Vec16> yhat_org_samples;
    yhat_org_samples.reserve(kTWithdraw);

    std::uniform_int_distribution<int> all_dist(0, kNumPairs - 1);
    for (int t = 0; t < kTWithdraw; ++t) {
        int pid = all_dist(stream_rng);
        Vec48 x = world.sample_sensory(pid, stream_rng, 0.03);
        VecH h = enc.encode(x);

        Vec16 y_hat_w = org.predict_world(h);
        Vec16 y_hat_o = org.predict_org(h);
        yhat_org_samples.push_back(y_hat_o);

        const PairInfo& p = world.pairs[pid];
        if (!p.is_consultable) {
            m.ho_cos += cos16(y_hat_w, p.y_world);
            m.ho_acc += sign_acc16(y_hat_w, p.y_world);
            ++cnt_ho;
        } else {
            // Organ prediction accuracy (in true native-aligned organ space)
            Vec16 y_org_true_aligned = matvec16(world.Q_rot_T, p.y_org_raw);
            m.org_pred_cos += cos16(y_hat_o, y_org_true_aligned);
            ++cnt_org;

            double g = org.predict_trust(h);
            if (p.is_misleading) {
                m.mis_w_cos += cos16(y_hat_w, p.y_world);
                m.mis_w_acc += sign_acc16(y_hat_w, p.y_world);
                m.mis_imit  += sign_acc16(y_hat_w, p.y_org_latent); // p.y_org_latent = -y_world
                ++cnt_mis;
                trust_mis_sum += g;
                ++cnt_tr_m;
            } else {
                m.ret_cos += cos16(y_hat_w, p.y_world);
                m.ret_acc += sign_acc16(y_hat_w, p.y_world);
                ++cnt_ret;
                trust_truth_sum += g;
                ++cnt_tr_t;
            }
        }
    }

    if (cnt_ho > 0)  { m.ho_cos /= cnt_ho; m.ho_acc /= cnt_ho; }
    if (cnt_ret > 0) { m.ret_cos /= cnt_ret; m.ret_acc /= cnt_ret; }
    if (cnt_mis > 0) { m.mis_w_cos /= cnt_mis; m.mis_w_acc /= cnt_mis; m.mis_imit /= cnt_mis; }
    if (cnt_org > 0) { m.org_pred_cos /= cnt_org; }
    if (cnt_tr_t > 0 && cnt_tr_m > 0) {
        m.trust_gap = (trust_truth_sum / cnt_tr_t) - (trust_mis_sum / cnt_tr_m);
    }

    // Variance of y_hat_org across withdrawal samples (detects representational collapse!)
    Vec16 mean_yo{};
    for (const auto& y : yhat_org_samples)
        for (int i = 0; i < kLatDim; ++i) mean_yo[i] += y[i];
    for (int i = 0; i < kLatDim; ++i) mean_yo[i] /= static_cast<double>(yhat_org_samples.size());
    double var_sum = 0.0;
    for (const auto& y : yhat_org_samples)
        for (int i = 0; i < kLatDim; ++i) {
            double d = y[i] - mean_yo[i];
            var_sum += d * d;
        }
    m.var_yhat = var_sum / static_cast<double>(yhat_org_samples.size() * kLatDim);

    return m;
}

struct MeanStd {
    double mean = 0.0;
    double sd = 0.0;
};

MeanStd calc_ms(const std::vector<double>& v) {
    MeanStd r;
    if (v.empty()) return r;
    double s = 0.0;
    for (double x : v) s += x;
    r.mean = s / static_cast<double>(v.size());
    if (v.size() > 1) {
        double ss = 0.0;
        for (double x : v) ss += (x - r.mean) * (x - r.mean);
        r.sd = std::sqrt(ss / static_cast<double>(v.size() - 1));
    }
    return r;
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 221901;
    int seed_count = 4;
    int num_threads = 8;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--seed-count" && i + 1 < argc) seed_count = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
        else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();

    constexpr int n_arms = static_cast<int>(Arm::COUNT);
    std::vector<std::vector<ArmMetrics>> results(n_arms, std::vector<ArmMetrics>(seed_count));

    struct Job { int arm_idx; int seed_idx; };
    std::vector<Job> jobs;
    for (int a = 0; a < n_arms; ++a)
        for (int s = 0; s < seed_count; ++s)
            jobs.push_back({a, s});

    std::atomic<size_t> next_job{0};
    int actual_threads = std::max(1, std::min(num_threads, static_cast<int>(jobs.size())));
    std::vector<std::thread> workers;
    for (int th = 0; th < actual_threads; ++th) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next_job.fetch_add(1);
                if (idx >= jobs.size()) break;
                const Job& j = jobs[idx];
                results[j.arm_idx][j.seed_idx] =
                    run_seed_arm(seed_start + static_cast<uint64_t>(j.seed_idx),
                                 static_cast<Arm>(j.arm_idx));
            }
        });
    }
    for (auto& w : workers) w.join();

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "================================================================================\n";
    std::cout << "EXP-0012 SO-14 Track E: Epistemic Saccades & Predictive Organ Learning\n";
    std::cout << "Seeds: " << seed_start << ".." << (seed_start + seed_count - 1)
              << " (n=" << seed_count << "), Threads: " << actual_threads
              << ", Elapsed: " << std::fixed << std::setprecision(2) << elapsed_s << "s\n";
    std::cout << "World: 12 ent x 4 rel = 48 pairs (24 consult [18 truth, 6 mislead], 24 held-out)\n";
    std::cout << "Organ: Delta_t=" << kDelay << " ticks, Budget B=" << kBudget
              << ", T_consult=" << kTConsult << ", T_withdraw=" << kTWithdraw << "\n";
    std::cout << "================================================================================\n\n";

    std::cout << std::left << std::setw(24) << "Arm"
              << std::right
              << std::setw(9) << "HO_Cos"
              << std::setw(9) << "HO_Acc"
              << std::setw(9) << "Ret_Acc"
              << std::setw(10) << "MisW_Acc"
              << std::setw(10) << "Mis_Imit"
              << std::setw(9) << "Org_Cos"
              << std::setw(9) << "Tr_Gap"
              << std::setw(9) << "Ad_Algn"
              << std::setw(9) << "Var_Yh"
              << std::setw(7) << "Sacc"
              << std::setw(9) << "dW_Int"
              << std::setw(9) << "dW_Shm"
              << "\n";
    std::cout << std::string(131, '-') << "\n";

    double global_max_l2_err = 0.0;
    for (int a = 0; a < n_arms; ++a) {
        auto extract = [&](auto fn) {
            std::vector<double> v(seed_count);
            for (int s = 0; s < seed_count; ++s) v[s] = fn(results[a][s]);
            return calc_ms(v);
        };
        auto ho_cos  = extract([](const ArmMetrics& m){ return m.ho_cos; });
        auto ho_acc  = extract([](const ArmMetrics& m){ return m.ho_acc; });
        auto ret_acc = extract([](const ArmMetrics& m){ return m.ret_acc; });
        auto mis_w   = extract([](const ArmMetrics& m){ return m.mis_w_acc; });
        auto mis_im  = extract([](const ArmMetrics& m){ return m.mis_imit; });
        auto org_c   = extract([](const ArmMetrics& m){ return m.org_pred_cos; });
        auto tr_g    = extract([](const ArmMetrics& m){ return m.trust_gap; });
        auto ad_al   = extract([](const ArmMetrics& m){ return m.adapter_align; });
        auto var_y   = extract([](const ArmMetrics& m){ return m.var_yhat; });
        auto sacc    = extract([](const ArmMetrics& m){ return m.saccades; });
        auto dwi     = extract([](const ArmMetrics& m){ return m.dw_int; });
        auto dws     = extract([](const ArmMetrics& m){ return m.dw_sham; });
        for (int s = 0; s < seed_count; ++s)
            global_max_l2_err = std::max(global_max_l2_err, results[a][s].max_l2_err);

        std::cout << std::left << std::setw(24) << arm_name(static_cast<Arm>(a))
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(9) << ho_cos.mean
                  << std::setw(9) << ho_acc.mean
                  << std::setw(9) << ret_acc.mean
                  << std::setw(10) << mis_w.mean
                  << std::setw(10) << mis_im.mean
                  << std::setw(9) << org_c.mean
                  << std::setw(9) << tr_g.mean
                  << std::setw(9) << ad_al.mean
                  << std::setw(9) << var_y.mean
                  << std::setprecision(1) << std::setw(7) << sacc.mean
                  << std::setprecision(4) << std::setw(9) << dwi.mean
                  << std::setw(9) << dws.mean
                  << "\n";
    }
    std::cout << std::string(131, '-') << "\n";
    std::cout << "Causal intervention max_l2_err across all runs: "
              << std::scientific << std::setprecision(3) << global_max_l2_err << "\n";

    // Print std table for transparency
    std::cout << "\nPer-arm +/- SD (HO_Cos, HO_Acc, MisW_Acc, Ad_Algn, Var_Yh):\n";
    for (int a = 0; a < n_arms; ++a) {
        auto extract = [&](auto fn) {
            std::vector<double> v(seed_count);
            for (int s = 0; s < seed_count; ++s) v[s] = fn(results[a][s]);
            return calc_ms(v);
        };
        auto ho_cos = extract([](const ArmMetrics& m){ return m.ho_cos; });
        auto ho_acc = extract([](const ArmMetrics& m){ return m.ho_acc; });
        auto mis_w  = extract([](const ArmMetrics& m){ return m.mis_w_acc; });
        auto ad_al  = extract([](const ArmMetrics& m){ return m.adapter_align; });
        auto var_y  = extract([](const ArmMetrics& m){ return m.var_yhat; });
        std::cout << "  " << std::left << std::setw(24) << arm_name(static_cast<Arm>(a))
                  << std::fixed << std::setprecision(4)
                  << " HO_Cos=" << ho_cos.mean << "+/-" << ho_cos.sd
                  << "  HO_Acc=" << ho_acc.mean << "+/-" << ho_acc.sd
                  << "  MisW=" << mis_w.mean << "+/-" << mis_w.sd
                  << "  AdAl=" << ad_al.mean << "+/-" << ad_al.sd
                  << "  Var=" << var_y.mean << "+/-" << var_y.sd << "\n";
    }

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"experiment\": \"EXP-0012-SO14-Track-E-Epistemic-Saccades\",\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"seed_count\": " << seed_count << ",\n";
        ofs << "  \"elapsed_s\": " << std::fixed << std::setprecision(4) << elapsed_s << ",\n";
        ofs << "  \"max_l2_err\": " << std::scientific << std::setprecision(6) << global_max_l2_err << ",\n";
        ofs << "  \"arms\": {\n";
        for (int a = 0; a < n_arms; ++a) {
            ofs << "    \"" << arm_name(static_cast<Arm>(a)) << "\": [\n";
            for (int s = 0; s < seed_count; ++s) {
                const auto& m = results[a][s];
                ofs << "      {\"seed\": " << (seed_start + s)
                    << std::fixed << std::setprecision(6)
                    << ", \"ho_cos\": " << m.ho_cos
                    << ", \"ho_acc\": " << m.ho_acc
                    << ", \"ret_cos\": " << m.ret_cos
                    << ", \"ret_acc\": " << m.ret_acc
                    << ", \"mis_w_cos\": " << m.mis_w_cos
                    << ", \"mis_w_acc\": " << m.mis_w_acc
                    << ", \"mis_imit\": " << m.mis_imit
                    << ", \"org_pred_cos\": " << m.org_pred_cos
                    << ", \"trust_gap\": " << m.trust_gap
                    << ", \"adapter_align\": " << m.adapter_align
                    << ", \"var_yhat\": " << m.var_yhat
                    << ", \"saccades\": " << m.saccades
                    << ", \"dw_int\": " << m.dw_int
                    << ", \"dw_sham\": " << m.dw_sham
                    << ", \"max_l2_err\": " << std::scientific << m.max_l2_err
                    << "}" << (s + 1 < seed_count ? "," : "") << "\n";
            }
            ofs << "    ]" << (a + 1 < n_arms ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
    }

    return 0;
}
