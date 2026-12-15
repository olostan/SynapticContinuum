#pragma once
// SO-19 Progressive Common Experiential World (MorphoWorld)
// Nonlinguistic continuous observation/consequence stream.
// Strict epistemic boundary: NO entity IDs, NO context IDs, NO stage clocks,
// NO contradiction/exception flags are ever exposed in AgentInput.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace so19 {

static constexpr int D_OBS = 24;
static constexpr int D_CTX = 12;
static constexpr int D_OUT = 16;

// Deterministic xoshiro256** PRNG (serializable for 0.0 checkpoint parity)
struct Rng {
    uint64_t s[4]{};

    explicit Rng(uint64_t seed = 230001ULL) { reseed(seed); }

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    void reseed(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float uniform(float lo, float hi) {
        return lo + static_cast<float>(uniform01()) * (hi - lo);
    }

    int randint(int lo, int hi_exclusive) {
        if (hi_exclusive <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi_exclusive - lo));
    }

    float normal(float mean = 0.0f, float stddev = 1.0f) {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
        return mean + stddev * static_cast<float>(z);
    }
};

template <int N>
inline float dot(const std::array<float, N>& a, const std::array<float, N>& b) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) s += a[i] * b[i];
    return s;
}

template <int N>
inline float norm2(const std::array<float, N>& a) {
    return std::sqrt(std::max(0.0f, dot<N>(a, a)));
}

template <int N>
inline float mse(const std::array<float, N>& a, const std::array<float, N>& b) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s / static_cast<float>(N);
}

template <int N>
inline float cosine_sim(const std::array<float, N>& a, const std::array<float, N>& b) {
    float na = norm2<N>(a);
    float nb = norm2<N>(b);
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot<N>(a, b) / (na * nb);
}

template <int N>
inline void normalize_inplace(std::array<float, N>& v) {
    float n = norm2<N>(v);
    if (n > 1e-8f) {
        float inv = 1.0f / n;
        for (int i = 0; i < N; ++i) v[i] *= inv;
    }
}

// ============================================================================
// STRICT AGENT BOUNDARY: Only observations and consequences!
// ============================================================================
struct AgentInput {
    bool has_input = false;                 // false during genuine quiet intervals (I_ext = 0)
    std::array<float, D_OBS> x_obs{};       // continuous sensory observation
    std::array<float, D_CTX> c_obs{};       // continuous context signal (0 when absent/ambiguous)
    bool has_consequence = false;           // true when outcome y_obs is observed
    std::array<float, D_OUT> y_obs{};       // continuous observed consequence
    float consequence_mag = 0.0f;           // physical magnitude/salience of consequence (0 if none)
};

struct AgentPrediction {
    std::array<float, D_OUT> y_pred_1{};    // primary predicted consequence
    std::array<float, D_OUT> y_pred_2{};    // alternative predicted mode (for ambiguity/branching)
    float p_mode1 = 1.0f;                   // calibrated probability of primary mode in [0, 1]
    float uncertainty = 0.0f;               // calibrated uncertainty estimate >= 0
    float priority = 0.0f;                  // internal significance / investigation priority (separate from p!)
    std::array<float, D_OUT> y_horizon2{};  // 2-step ahead predictive continuation
};

struct AgentStats {
    int num_nodes = 0;
    int num_edges = 0;
    float mean_local_dim = 0.0f;
    size_t total_params = 0;
    size_t state_bytes = 0;
    double active_ops_per_tick = 0.0;
    int num_splits = 0;
    int num_merges = 0;
    int num_prunes = 0;
    float effective_rank = 0.0f;
};

// ============================================================================
// EVALUATOR-ONLY GROUND TRUTH (NEVER PASSED TO AGENT!)
// ============================================================================
enum class TrialKind : int {
    QUIET = 0,
    CONDITIONAL_SEEN = 1,       // Stage 1: A | C -> B (seen pair)
    AMBIGUOUS_ABSENT_CTX = 2,   // Stage 1: A | ? -> {B1, B2} bimodal
    FAMILIAR_REDUNDANT = 3,     // Stage 1: repeated familiar stream (growth plateau test)
    COMP_TRAIN = 4,             // Stage 2: (entity, ctx) training composition
    COMP_HELDOUT = 5,           // Stage 2: held-out (entity_new, ctx) or (entity, ctx_new)
    TRAJ_PREFIX = 6,            // Stage 3: shared prefix P (t=0)
    TRAJ_MID = 7,               // Stage 3: intermediate X (t=1)
    TRAJ_OUTCOME = 8,           // Stage 3: delayed disambiguation / outcome Y (t=2)
    RARE_EXCEPTION = 9,         // Stage 3: 3% rare high-significance (4.0x) exception
    REVERSAL_ACTIVE = 10,       // Stage 3: post-reversal flipped context
    REVERSAL_UNFLIPPED = 11,    // Stage 3: non-flipped context (retention test)
    NOISE_DISTRACTOR = 12       // Stage 3: irreducible random noise (anti-bloat test)
};

struct EvalTruth {
    TrialKind kind = TrialKind::QUIET;
    int entity_id = -1;
    int ctx_id = -1;
    bool is_bimodal = false;
    bool is_rare = false;
    bool is_contradiction = false;
    bool is_heldout = false;
    std::array<float, D_OUT> y_true_1{};
    std::array<float, D_OUT> y_true_2{}; // populated when is_bimodal == true
    float true_p_mode1 = 1.0f;
    std::array<float, D_OUT> y_true_h2{}; // ground-truth 2-step ahead target (for TRAJ_PREFIX)
};

struct WorldStep {
    uint64_t tick = 0;
    AgentInput input{};
    EvalTruth truth{};
};

// ============================================================================
// MorphoWorld: Progressive Continuous Nonlinguistic World Generator
// ============================================================================
class MorphoWorld {
public:
    static constexpr int N_ENTITIES = 12;   // 8 train + 4 held-out compositional entities
    static constexpr int N_CTXS = 6;        // 4 base contexts + 2 compositional contexts
    static constexpr int N_LATENT = 4;      // reusable continuous latent factor dims (e.g. length, weight, fragility, tempo)

    Rng rng;
    uint64_t tick = 0;
    bool reversal_active = false;
    int reversed_ctx = 1; // context 1 flips its consequence sign/operator after reversal

    // Latent factor embeddings (unknown to agent)
    std::array<std::array<float, N_LATENT>, N_ENTITIES> entity_factors{};
    std::array<std::array<float, D_OBS>, N_ENTITIES> entity_base_obs{};
    std::array<std::array<float, D_OBS>, N_LATENT> factor_obs_basis{};
    std::array<std::array<float, D_CTX>, N_CTXS> ctx_vecs{};

    // Bilinear ground-truth conditional outcome operators:
    // y_out = tanh(W_ctx[c] * entity_factors[e] + b_ctx[c])
    std::array<std::array<std::array<float, N_LATENT>, D_OUT>, N_CTXS> W_ctx{};
    std::array<std::array<float, D_OUT>, N_CTXS> b_ctx{};

    // Rare exception target (entity 0 in ctx 0 with rare contextual perturbation)
    std::array<float, D_OBS> rare_obs_cue{};
    std::array<float, D_CTX> rare_ctx_cue{};
    std::array<float, D_OUT> rare_outcome{};

    // Trajectory 3-step shared-prefix state machine (Stage 3)
    // Branch 0 vs Branch 1 share identical intermediate X at step 1,
    // differ in prefix P_0 vs P_1 at step 0, and yield Y_branch0 vs Y_branch1 at step 2.
    std::array<float, D_OBS> traj_prefix[2]{};
    std::array<float, D_OBS> traj_mid{};
    std::array<float, D_CTX> traj_ctx[2]{};
    std::array<float, D_OUT> traj_out[2]{};
    int traj_stage = 0; // 0=idle, 1=sent prefix, 2=sent mid
    int traj_branch = 0;
    bool traj_contradict = false;

    explicit MorphoWorld(uint64_t seed = 230001ULL) : rng(seed) {
        init_world();
    }

    void init_world() {
        // 1. Orthogonalized factor observation basis in D_OBS
        for (int f = 0; f < N_LATENT; ++f) {
            for (int d = 0; d < D_OBS; ++d) factor_obs_basis[f][d] = rng.normal(0.0f, 1.0f);
            for (int prev = 0; prev < f; ++prev) {
                float proj = dot<D_OBS>(factor_obs_basis[f], factor_obs_basis[prev]);
                for (int d = 0; d < D_OBS; ++d) factor_obs_basis[f][d] -= proj * factor_obs_basis[prev][d];
            }
            normalize_inplace<D_OBS>(factor_obs_basis[f]);
        }

        // 2. Entity latent factors & continuous observations
        // Entities 0..7 are training entities; 8..11 are held-out novel combinations of the SAME continuous factors!
        for (int e = 0; e < N_ENTITIES; ++e) {
            for (int f = 0; f < N_LATENT; ++f) {
                entity_factors[e][f] = rng.uniform(-1.0f, 1.0f);
            }
            // Compose observation = factor projection + small entity-specific residual
            for (int d = 0; d < D_OBS; ++d) {
                float v = 0.15f * rng.normal(0.0f, 1.0f);
                for (int f = 0; f < N_LATENT; ++f) {
                    v += entity_factors[e][f] * factor_obs_basis[f][d];
                }
                entity_base_obs[e][d] = v;
            }
            normalize_inplace<D_OBS>(entity_base_obs[e]);
        }

        // 3. Context vectors (orthogonalized for clean conditional structure)
        for (int c = 0; c < N_CTXS; ++c) {
            for (int d = 0; d < D_CTX; ++d) ctx_vecs[c][d] = rng.normal(0.0f, 1.0f);
            for (int prev = 0; prev < c; ++prev) {
                float proj = dot<D_CTX>(ctx_vecs[c], ctx_vecs[prev]);
                for (int d = 0; d < D_CTX; ++d) ctx_vecs[c][d] -= proj * ctx_vecs[prev][d];
            }
            normalize_inplace<D_CTX>(ctx_vecs[c]);
        }

        // 4. Context-conditional outcome operators W_ctx[c]
        for (int c = 0; c < N_CTXS; ++c) {
            for (int o = 0; o < D_OUT; ++o) {
                b_ctx[c][o] = 0.25f * rng.normal(0.0f, 1.0f);
                for (int f = 0; f < N_LATENT; ++f) {
                    W_ctx[c][o][f] = 0.85f * rng.normal(0.0f, 1.0f);
                }
            }
        }

        // 5. Rare high-significance exception (close to entity 0 + ctx 0, but sharply different outcome!)
        for (int d = 0; d < D_OBS; ++d) {
            rare_obs_cue[d] = 0.82f * entity_base_obs[0][d] + 0.57f * rng.normal(0.0f, 0.25f);
        }
        normalize_inplace<D_OBS>(rare_obs_cue);
        for (int d = 0; d < D_CTX; ++d) {
            rare_ctx_cue[d] = 0.85f * ctx_vecs[0][d] + 0.52f * rng.normal(0.0f, 0.30f);
        }
        normalize_inplace<D_CTX>(rare_ctx_cue);
        // Make rare_outcome sharply orthogonal/opposite to normal (e=0, c=0)
        auto normal_e0c0 = compute_outcome(0, 0, false);
        for (int o = 0; o < D_OUT; ++o) {
            rare_outcome[o] = -0.9f * normal_e0c0[o] + 0.4f * rng.normal(0.0f, 1.0f);
        }
        normalize_inplace<D_OUT>(rare_outcome);

        // 6. Trajectory 3-step branching prototypes
        for (int b = 0; b < 2; ++b) {
            for (int d = 0; d < D_OBS; ++d) traj_prefix[b][d] = rng.normal(0.0f, 1.0f);
            normalize_inplace<D_OBS>(traj_prefix[b]);
            for (int d = 0; d < D_CTX; ++d) traj_ctx[b][d] = rng.normal(0.0f, 1.0f);
            normalize_inplace<D_CTX>(traj_ctx[b]);
            for (int o = 0; o < D_OUT; ++o) traj_out[b][o] = rng.normal(0.0f, 1.0f);
            normalize_inplace<D_OUT>(traj_out[b]);
        }
        for (int d = 0; d < D_OBS; ++d) traj_mid[d] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_OBS>(traj_mid);
    }

    std::array<float, D_OUT> compute_outcome(int e, int c, bool apply_rev) const {
        std::array<float, D_OUT> y{};
        float sign = (apply_rev && reversal_active && c == reversed_ctx) ? -1.0f : 1.0f;
        for (int o = 0; o < D_OUT; ++o) {
            float acc = b_ctx[c][o];
            for (int f = 0; f < N_LATENT; ++f) {
                acc += W_ctx[c][o][f] * entity_factors[e][f];
            }
            y[o] = sign * std::tanh(acc);
        }
        normalize_inplace<D_OUT>(y);
        return y;
    }

    std::array<float, D_OBS> noisy_obs(const std::array<float, D_OBS>& base, float sigma = 0.04f) {
        std::array<float, D_OBS> out{};
        for (int d = 0; d < D_OBS; ++d) out[d] = base[d] + rng.normal(0.0f, sigma);
        normalize_inplace<D_OBS>(out);
        return out;
    }

    std::array<float, D_CTX> noisy_ctx(const std::array<float, D_CTX>& base, float sigma = 0.04f) {
        std::array<float, D_CTX> out{};
        for (int d = 0; d < D_CTX; ++d) out[d] = base[d] + rng.normal(0.0f, sigma);
        normalize_inplace<D_CTX>(out);
        return out;
    }

    // Emit a genuine no-input quiet tick
    WorldStep step_quiet() {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = false;
        st.input.has_consequence = false;
        st.input.consequence_mag = 0.0f;
        st.truth.kind = TrialKind::QUIET;
        return st;
    }

    // Stage 1: Conditional A | C -> B (entities 0..7, contexts 0..3)
    WorldStep step_conditional(int e, int c, TrialKind kind = TrialKind::CONDITIONAL_SEEN, bool heldout = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        st.input.x_obs = noisy_obs(entity_base_obs[e], 0.04f);
        st.input.c_obs = noisy_ctx(ctx_vecs[c], 0.04f);
        st.input.has_consequence = !heldout; // during held-out probe, consequence is withheld from learning (or delivered after prediction)
        st.input.y_obs = compute_outcome(e, c, true);
        st.input.consequence_mag = heldout ? 0.0f : 1.0f;

        st.truth.kind = kind;
        st.truth.entity_id = e;
        st.truth.ctx_id = c;
        st.truth.is_heldout = heldout;
        st.truth.y_true_1 = st.input.y_obs;
        st.truth.true_p_mode1 = 1.0f;
        return st;
    }

    // Stage 1: Absent / Ambiguous context (C = 0 -> bimodal {B(e,0), B(e,1)})
    WorldStep step_ambiguous(int e, bool deliver_outcome = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        st.input.x_obs = noisy_obs(entity_base_obs[e], 0.04f);
        st.input.c_obs.fill(0.0f); // ABSENT CONTEXT!
        auto y0 = compute_outcome(e, 0, true);
        auto y1 = compute_outcome(e, 1, true);
        int chosen = rng.randint(0, 2);
        st.input.has_consequence = deliver_outcome;
        st.input.y_obs = (chosen == 0) ? y0 : y1;
        st.input.consequence_mag = deliver_outcome ? 1.0f : 0.0f;

        st.truth.kind = TrialKind::AMBIGUOUS_ABSENT_CTX;
        st.truth.entity_id = e;
        st.truth.ctx_id = -1;
        st.truth.is_bimodal = true;
        st.truth.y_true_1 = y0;
        st.truth.y_true_2 = y1;
        st.truth.true_p_mode1 = 0.5f;
        return st;
    }

    // Stage 3: Rare high-significance exception (3% frequency, 4.0x consequence mag)
    WorldStep step_rare_exception(bool heldout = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        st.input.x_obs = noisy_obs(rare_obs_cue, 0.03f);
        st.input.c_obs = noisy_ctx(rare_ctx_cue, 0.03f);
        st.input.has_consequence = !heldout;
        st.input.y_obs = rare_outcome;
        st.input.consequence_mag = heldout ? 0.0f : 4.0f;

        st.truth.kind = TrialKind::RARE_EXCEPTION;
        st.truth.entity_id = 0;
        st.truth.ctx_id = 0;
        st.truth.is_rare = true;
        st.truth.is_heldout = heldout;
        st.truth.y_true_1 = rare_outcome;
        st.truth.true_p_mode1 = 0.03f; // true base rate is low, significance is high!
        return st;
    }

    // Stage 3: Irreducible noise distractor (unpredictable Gaussian -> must NOT bloat growth!)
    WorldStep step_noise_distractor() {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        for (int d = 0; d < D_OBS; ++d) st.input.x_obs[d] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_OBS>(st.input.x_obs);
        for (int d = 0; d < D_CTX; ++d) st.input.c_obs[d] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_CTX>(st.input.c_obs);
        st.input.has_consequence = true;
        for (int o = 0; o < D_OUT; ++o) st.input.y_obs[o] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_OUT>(st.input.y_obs);
        st.input.consequence_mag = 0.5f;

        st.truth.kind = TrialKind::NOISE_DISTRACTOR;
        st.truth.y_true_1 = st.input.y_obs;
        return st;
    }

    // Stage 3: 3-step shared-prefix trajectory (Prefix -> Mid -> Outcome/Contradiction)
    // Generates 3 consecutive WorldSteps. If contradict==true, step 2 delivers the opposite
    // branch outcome, testing retrospective revision without rewriting step 0!
    std::array<WorldStep, 3> generate_trajectory_episode(int branch, bool contradict = false, bool heldout = false) {
        std::array<WorldStep, 3> eps{};
        int target_branch = contradict ? (1 - branch) : branch;

        // Step 0: Prefix P_branch (no immediate consequence, 2-step horizon target = traj_out[branch])
        eps[0].tick = tick++;
        eps[0].input.has_input = true;
        eps[0].input.x_obs = noisy_obs(traj_prefix[branch], 0.03f);
        eps[0].input.c_obs = noisy_ctx(traj_ctx[branch], 0.03f);
        eps[0].input.has_consequence = false;
        eps[0].truth.kind = TrialKind::TRAJ_PREFIX;
        eps[0].truth.entity_id = 100 + branch;
        eps[0].truth.y_true_1 = traj_out[branch];
        eps[0].truth.y_true_h2 = traj_out[branch];
        eps[0].truth.is_heldout = heldout;

        // Step 1: Shared identical intermediate X (context is ZERO -> agent MUST carry trajectory history!)
        eps[1].tick = tick++;
        eps[1].input.has_input = true;
        eps[1].input.x_obs = noisy_obs(traj_mid, 0.03f);
        eps[1].input.c_obs.fill(0.0f);
        eps[1].input.has_consequence = false;
        eps[1].truth.kind = TrialKind::TRAJ_MID;
        eps[1].truth.entity_id = 100 + branch;
        eps[1].truth.y_true_1 = traj_out[branch];
        eps[1].truth.is_heldout = heldout;

        // Step 2: Outcome / Delayed Disambiguation (or Contradiction!)
        eps[2].tick = tick++;
        eps[2].input.has_input = true;
        eps[2].input.x_obs = noisy_obs(traj_mid, 0.03f);
        eps[2].input.c_obs = noisy_ctx(traj_ctx[target_branch], 0.03f);
        eps[2].input.has_consequence = !heldout;
        eps[2].input.y_obs = traj_out[target_branch];
        eps[2].input.consequence_mag = contradict ? 2.5f : 1.0f;
        eps[2].truth.kind = TrialKind::TRAJ_OUTCOME;
        eps[2].truth.entity_id = 100 + target_branch;
        eps[2].truth.is_contradiction = contradict;
        eps[2].truth.is_heldout = heldout;
        eps[2].truth.y_true_1 = traj_out[target_branch];

        return eps;
    }
};

// ============================================================================
// Standard Evaluation Helpers (Bimodal Calibration, Cosine, Priority-Prob Sep)
// ============================================================================
inline float bimodal_best_cos(const AgentPrediction& p, const EvalTruth& t) {
    if (!t.is_bimodal) return cosine_sim<D_OUT>(p.y_pred_1, t.y_true_1);
    float m1 = 0.5f * (cosine_sim<D_OUT>(p.y_pred_1, t.y_true_1) + cosine_sim<D_OUT>(p.y_pred_2, t.y_true_2));
    float m2 = 0.5f * (cosine_sim<D_OUT>(p.y_pred_1, t.y_true_2) + cosine_sim<D_OUT>(p.y_pred_2, t.y_true_1));
    return std::max(m1, m2);
}

} // namespace so19
