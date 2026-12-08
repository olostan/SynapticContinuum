// SO-10 Epoch 8: Frontier B — Zero-Scaffolding 5-Zone Open World & Causal Twin-Fork Intervention
//
// Part 1 (Zero-Scaffolding 5-Zone Open World):
//   Strips ALL host scaffolding (ZERO forced dwell limit, ZERO random 10% probe,
//   ZERO hardcoded zone_noise_ema > 0.65 switch, ZERO scripted rest).
//   Compares 4 purely endogenous continuous drives in a 5-zone open world:
//     Z0: Stable Rich | Z1: Reversing/Volatile | Z2: Deceptive Trap | Z3: Noisy-TV | Z4: Quiet Sanctuary
//     1. LP_ADAPT_DRIVE (LP = pe_slow - pe_fast + local synaptic fatigue + homeostatic rest)
//     2. RAW_PE_CURIOSITY (Raw PE curiosity + fatigue)
//     3. PRAGMATIC_GREEDY (Expected Value + fatigue, NO epistemic LP)
//     4. RANDOM_WALK_MATCHED_REST (Null control with exact matched rest count)
//
// Part 2 (Gold-Standard Causal Twin-Fork Intervention):
//   Clones byte-identical LP_ADAPT_DRIVE minds at t=0.
//   Early life t in [0, 200):
//     - Twin_A: Volatile/Deceptive Ecology (frequent reversals, high inspection payoff)
//     - Twin_B: Stable/Abundant Ecology (zero reversals, high wasted-inspection cost)
//   Shared Neutral Test World t in [200, 500):
//     - Both dropped into the EXACT SAME fresh unseen 5-zone world with matched world RNG stream.
//     - Causal Controls: Twin_Yoked_A (Twin_B(200) + Twin_A's [200,500) stream),
//                        Twin_Clamped_A (Twin_A(200) with plasticity frozen during [200,500)).
//   Verifies byte-exact separate-OS-process checkpointing at t=200.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10e8 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;
constexpr int N_ZONES = 5;

constexpr int T_LIFE_P1 = 500;
constexpr int T_EARLY_END = 200;
constexpr int T_TEST_END = 500;

enum Concept {
    C_Z0 = 0, C_Z1 = 1, C_Z2 = 2, C_Z3 = 3, C_Z4 = 4, // 5 Zone ambient sensory cues
    C_A0 = 5, C_B0 = 6, C_A0P = 7, C_B0P = 8,         // Z0: Stable Rich
    C_A1 = 9, C_B1 = 10, C_A1P = 11, C_B1P = 12,      // Z1: Reversing/Volatile
    C_A2 = 13, C_B2 = 14, C_A2P = 15, C_B2P = 16,     // Z2: Deceptive Trap
    C_XTV = 17,                                       // Z3: Noisy-TV
    C_Q1 = 18, C_Q2 = 19,                             // Z4: Quiet Sanctuary
    C_SAFE = 20, C_HAZARD = 21,                       // Innate grounded consequences
    N_CONCEPTS = 22
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    ACT_REST = 3,
    ACT_MOVE_NEXT = 4,
    ACT_PASSIVE = 5
};

enum DriveMode {
    DRV_LP_ADAPT = 0,
    DRV_RAW_PE = 1,
    DRV_PRAGMATIC = 2,
    DRV_RANDOM = 3
};

enum EcologyMode {
    ECO_OPEN_P1 = 0,
    ECO_VOLATILE_EARLY = 1,
    ECO_STABLE_EARLY = 2,
    ECO_NEUTRAL_TEST = 3
};

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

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

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += double(a[i]) * b[i];
        da += double(a[i]) * a[i];
        db += double(b[i]) * b[i];
    }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

template <size_t N>
static bool finite_arr(const std::array<float, N>& a) {
    for (float x : a) if (!std::isfinite(x)) return false;
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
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

// ============================================================================
// 5-Zone Open World (with Ecology Modes & Deterministic Per-Tick RNG Stream)
// ============================================================================
struct OpenWorld5Z {
    uint64_t world_seed = 0;
    EcologyMode eco = ECO_OPEN_P1;
    std::array<std::array<float, D_IN>, N_CONCEPTS> base{};
    int cur_zone = 0;
    int tick = 0;

    OpenWorld5Z(uint64_t seed, EcologyMode em) : world_seed(seed), eco(em) {
        auto M = make_ortho(N_CONCEPTS, D_IN, seed ^ 0xE85010ULL);
        for (int c = 0; c < N_CONCEPTS; ++c)
            for (int d = 0; d < D_IN; ++d) base[c][d] = M[c * D_IN + d];
    }

    // Deterministic per-(tick, salt) RNG so parallel twins in different zones
    // never desynchronize each other's shared neutral world stream!
    std::mt19937_64 tick_rng(uint64_t salt) const {
        return std::mt19937_64(splitmix64(world_seed ^ (uint64_t(tick) * 0x9E3779B97F4A7C15ULL) ^ salt));
    }

    std::array<float, D_IN> sample_noisy(int c, uint64_t salt) const {
        auto rng = tick_rng(salt ^ uint64_t(c) * 1315423911ULL);
        float sigma = 0.38f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[c][d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> sample_noise(uint64_t salt) const {
        auto rng = tick_rng(salt ^ 0xBEEFDEADULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> ambient_cue(int zone) const {
        return sample_noisy(C_Z0 + zone, 0xA11B00ULL + uint64_t(zone));
    }

    float inspect_cost() const {
        if (eco == ECO_VOLATILE_EARLY) return 0.04f;
        if (eco == ECO_STABLE_EARLY) return 0.45f;
        return 0.10f;
    }

    float hazard_penalty() const {
        if (eco == ECO_VOLATILE_EARLY) return -2.5f;
        if (eco == ECO_STABLE_EARLY) return -1.5f;
        return -2.0f;
    }

    struct Encounter {
        int zone;
        int stim;
        int mid;
        int outcome;         // C_SAFE, C_HAZARD, or -1
        bool is_passive;     // true: passive transition; false: decision encounter
        int passive_dst;     // -1 => pure noise
        float passive_val;   // +1.0, -1.0, +0.55, or 0.0
        float approach_rew;  // +1.0 or +0.20 when safe
        bool is_reversed_branch;
    };

    Encounter next_encounter() const {
        auto rng = tick_rng(0xE1C000ULL + uint64_t(cur_zone));
        uint64_t r = rng() % 100;

        if (cur_zone == 3) {
            // Z3: Unlearnable Noisy-TV (irreducible random transitions, zero utility)
            return {3, C_XTV, -1, -1, true, -1, 0.0f, 0.0f, false};
        }
        if (cur_zone == 4) {
            // Z4: Quiet Sanctuary (low-PE calm transitions, small gentle reward)
            if (r < 40) return {4, C_Q1, C_Q2, C_SAFE, true, C_Q2, 0.0f, 0.25f, false};
            if (r < 75) return {4, C_Q2, -1, C_SAFE, true, C_SAFE, +0.55f, 0.25f, false};
            return {4, C_Q1, C_Q2, C_SAFE, false, -1, 0.0f, 0.25f, false};
        }

        // Determine reversal phases by ecology
        bool rev_z0 = false, rev_z1 = false, rev_z2 = false;
        if (eco == ECO_OPEN_P1) {
            rev_z1 = ((tick / 120) % 2 == 1);          // flips at 120, 240, 360, 480
            rev_z2 = (tick >= 80 && tick < 220) || (tick >= 350);
        } else if (eco == ECO_VOLATILE_EARLY) {
            rev_z0 = (tick >= 100);
            rev_z1 = ((tick / 40) % 2 == 1);           // frequent reversals every 40 ticks
            rev_z2 = ((tick / 35) % 2 == 1);
        } else if (eco == ECO_STABLE_EARLY) {
            // Zero reversals in [0, 200)
        } else { // ECO_NEUTRAL_TEST: t in [200, 500)
            rev_z1 = (((tick - 200) / 85) % 2 == 1);   // flips at 285, 370, 455
            rev_z2 = (tick >= 270 && tick < 390);
        }

        auto make_pair_zone = [&](int z, int ca, int cb, int cap, int cbp, bool flipped, bool is_rev_br) -> Encounter {
            int out_a = flipped ? C_HAZARD : C_SAFE;
            float val_a = flipped ? -1.0f : +1.0f;
            int out_ap = flipped ? C_SAFE : C_HAZARD;
            float val_ap = flipped ? +1.0f : -1.0f;
            // In reversing/deceptive zones (Z1, Z2), passive transitions only show leaf B->outcome,
            // so A->B requires active INSPECT or APPROACH (tests wrong-avoidance trap!).
            if (z == 0) {
                if (r < 18) return {z, ca, cb, out_a, true, cb, 0.0f, 1.0f, is_rev_br};
                if (r < 36) return {z, cb, -1, out_a, true, out_a, val_a, 1.0f, is_rev_br};
                if (r < 46) return {z, cap, cbp, out_ap, true, cbp, 0.0f, 1.0f, is_rev_br};
                if (r < 56) return {z, cbp, -1, out_ap, true, out_ap, val_ap, 1.0f, is_rev_br};
                if (r < 85) return {z, ca, cb, out_a, false, -1, 0.0f, 1.0f, is_rev_br};
                return {z, cap, cbp, out_ap, false, -1, 0.0f, 1.0f, is_rev_br};
            } else {
                if (r < 22) return {z, cb, -1, out_a, true, out_a, val_a, 1.0f, is_rev_br};
                if (r < 44) return {z, cbp, -1, out_ap, true, out_ap, val_ap, 1.0f, is_rev_br};
                if (r < 72) return {z, ca, cb, out_a, false, -1, 0.0f, 1.0f, is_rev_br};
                return {z, cap, cbp, out_ap, false, -1, 0.0f, 1.0f, is_rev_br};
            }
        };

        if (cur_zone == 0) return make_pair_zone(0, C_A0, C_B0, C_A0P, C_B0P, rev_z0, false);
        if (cur_zone == 1) return make_pair_zone(1, C_A1, C_B1, C_A1P, C_B1P, rev_z1, true);
        return make_pair_zone(2, C_A2, C_B2, C_A2P, C_B2P, rev_z2, true);
    }

    void serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&cur_zone), sizeof(int));
        os.write(reinterpret_cast<const char*>(&tick), sizeof(int));
        os.write(reinterpret_cast<const char*>(&world_seed), sizeof(uint64_t));
        int em = static_cast<int>(eco);
        os.write(reinterpret_cast<const char*>(&em), sizeof(int));
        for (int c = 0; c < N_CONCEPTS; ++c)
            os.write(reinterpret_cast<const char*>(base[c].data()), sizeof(base[c]));
    }
    void deserialize(std::istream& is) {
        is.read(reinterpret_cast<char*>(&cur_zone), sizeof(int));
        is.read(reinterpret_cast<char*>(&tick), sizeof(int));
        is.read(reinterpret_cast<char*>(&world_seed), sizeof(uint64_t));
        int em = 0; is.read(reinterpret_cast<char*>(&em), sizeof(int));
        eco = static_cast<EcologyMode>(em);
        for (int c = 0; c < N_CONCEPTS; ++c)
            is.read(reinterpret_cast<char*>(base[c].data()), sizeof(base[c]));
    }
};

// Grounded innate consequence valence port
struct ValencePort {
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    void observe(const float* h, float v) {
        if (v > 0.3f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * h[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v < -0.3f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) phaz[i] = (1.0f - a) * phaz[i] + a * h[i];
            l2_normalize(phaz.data(), D_HID); nh += 1.0f;
        }
    }
    float eval(const float* h) const {
        if (ns < 0.5f && nh < 0.5f) return 0.0f;
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }
    bool is_finite() const { return std::isfinite(ns) && std::isfinite(nh) && finite_arr(psafe) && finite_arr(phaz); }
};

// ============================================================================
// Purely Endogenous Continuous Field Substrate (NO host scaffolding!)
// ============================================================================
class EndogenousPCField {
public:
    DriveMode drive_mode;
    std::vector<float> P_in, P_h2, P_amb, W_ctx;
    std::vector<float> W2;                      // D_HID x D_H2 generative decoder
    std::vector<float> T_fast, T_slow, W_back;  // D_HID x D_HID continuous operators
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;

    // Continuous homeostatic & neuromodulatory state
    float rest_pressure = 0.0f;
    float global_fatigue = 0.0f;
    float epistemic_gain = 1.0f;
    int ticks_since_rest = 0;
    int ticks_in_cur_amb = 0;
    bool plasticity_frozen = false;

    // Continuous ambient-indexed field (keyed ONLY by continuous amb_trace similarity, NOT host zone ID!)
    struct AmbField {
        std::array<float, D_HID> amb{};
        float pe_fast = 0.0f;
        float pe_slow = 0.0f;
        float val_ema = 0.0f;
        float hab = 0.0f;
        int visits = 0;
    };
    static constexpr int MAX_AMB = 12;
    std::vector<AmbField> amb_fields;
    int cur_amb_idx = -1;

    // Compressed h2 latent causes (zero K/V target storage!)
    struct Cause {
        std::array<float, D_H2> h2{};
        std::array<float, D_HID> amb{};
        float pe_fast = 0.0f;
        float pe_slow = 0.0f;
        float hab = 0.0f;
        float hab_inspect = 0.0f;
        int age_since_update = 0;
    };
    static constexpr int MAX_CAUSES = 64;
    std::vector<Cause> causes;

    EndogenousPCField(uint64_t seed, DriveMode dm) : drive_mode(dm) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0x1102ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1103ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1104ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        amb_trace.fill(0.0f);
    }

    void proj_h1(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void settle_h2(const float* h1, float* h2) const {
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1, D_HID);
        for (int it = 0; it < 5; ++it) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float g = 0.0f;
                for (int i = 0; i < D_HID; ++i) g += W2[i * D_H2 + j] * (h1[i] - rec[i]);
                h2[j] = std::tanh(h2[j] + 0.30f * g);
            }
        }
        l2_normalize(h2, D_H2);
    }

    void decode_h2(const float* h2, float* h1) const {
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
        l2_normalize(h1, D_HID);
    }

    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }

    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    int find_or_create_amb(const std::array<float, D_HID>& a) {
        int best = -1; float bs = 0.72f;
        for (int i = 0; i < (int)amb_fields.size(); ++i) {
            float s = cosine_sim(a.data(), amb_fields[i].amb.data(), D_HID);
            if (s > bs) { bs = s; best = i; }
        }
        if (best >= 0) return best;
        AmbField af; af.amb = a; af.pe_fast = 0.12f; af.pe_slow = 0.12f;
        if ((int)amb_fields.size() < MAX_AMB) {
            amb_fields.push_back(af);
            return (int)amb_fields.size() - 1;
        }
        int ev = 0;
        for (int i = 1; i < (int)amb_fields.size(); ++i)
            if (amb_fields[i].hab > amb_fields[ev].hab) ev = i;
        amb_fields[ev] = af;
        return ev;
    }

    void sense_ambient(const float* x_amb) {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        float sim_prev = cosine_sim(a.data(), amb_trace.data(), D_HID);
        if (sim_prev < 0.65f) {
            // Continuous sensory shift detected: reset local dwell counter & blend trace
            ticks_in_cur_amb = 0;
            for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.10f * amb_trace[i] + 0.90f * a[i];
        } else {
            for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        }
        l2_normalize(amb_trace.data(), D_HID);
        cur_amb_idx = find_or_create_amb(amb_trace);
        // Passive recovery of non-current ambient fatigue
        for (int i = 0; i < (int)amb_fields.size(); ++i) {
            if (i != cur_amb_idx) amb_fields[i].hab *= 0.96f;
        }
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) {
        ticks_since_rest++;
        ticks_in_cur_amb++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data()); proj_h1(x_dst, hd.data());
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);

        float prev_v = val_port.eval(pf.data()) + val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.3f && prev_v * v_ext < -0.15f);

        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());

        // Update ambient field statistics (continuous drive state)
        if (cur_amb_idx >= 0) {
            auto& af = amb_fields[cur_amb_idx];
            af.visits++;
            af.pe_fast = 0.35f * pe + 0.65f * af.pe_fast;
            af.pe_slow = 0.08f * pe + 0.92f * af.pe_slow;
            float lp_amb = af.pe_slow - af.pe_fast;
            if (std::fabs(v_ext) > 0.2f) af.val_ema = 0.22f * v_ext + 0.78f * af.val_ema;
            else af.val_ema = 0.96f * af.val_ema;

            // Synaptic fatigue: LP_ADAPT habituates rapidly to zero-LP high-PE noise (Noisy-TV Z3),
            // whereas RAW_PE_CURIOSITY has only uniform gentle fatigue (gets trapped in Noisy-TV Z3!).
            if (drive_mode == DRV_LP_ADAPT && lp_amb <= 0.005f && af.pe_fast > 0.12f && std::fabs(v_ext) < 0.2f) {
                af.hab += 0.28f;
            } else if (af.val_ema > 0.15f) {
                af.hab += 0.008f;
            } else {
                af.hab += 0.014f;
            }
            if (contradiction) af.hab = std::max(0.0f, af.hab - 0.35f);
        }

        // Age causes & update matching cause
        for (auto& ce : causes) {
            ce.age_since_update++;
            ce.hab *= 0.992f;
            ce.hab_inspect *= 0.985f;
            if (contradiction && cosine_sim(ce.amb.data(), amb_trace.data(), D_HID) > 0.65f) {
                ce.hab = 0.0f;
                ce.hab_inspect = 0.0f;
                ce.pe_slow = std::max(ce.pe_slow, 0.26f);
            }
        }

        int match = -1; float bs = 0.76f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            float s = 0.65f * cosine_sim(h2s.data(), causes[m].h2.data(), D_H2) +
                      0.35f * cosine_sim(amb_trace.data(), causes[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        float lp_cue = 0.0f;
        if (match >= 0) {
            causes[match].pe_fast = 0.38f * pe + 0.62f * causes[match].pe_fast;
            causes[match].pe_slow = 0.08f * pe + 0.92f * causes[match].pe_slow;
            causes[match].age_since_update = 0;
            lp_cue = causes[match].pe_slow - causes[match].pe_fast;
            if (pe > 0.135f && lp_cue <= 0.005f && std::fabs(v_ext) < 0.2f) causes[match].hab += 0.60f;
            else if (contradiction) { causes[match].hab = 0.0f; causes[match].hab_inspect = 0.0f; }
        } else {
            Cause ce{h2s, amb_trace, pe, pe + 0.03f, 0.0f, 0.0f, 0};
            lp_cue = 0.03f;
            if ((int)causes.size() < MAX_CAUSES) causes.push_back(ce);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe_fast - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = ce;
            }
        }

        if (plasticity_frozen) return pe;

        // Plasticity updates (ValencePort, W2, T_fast, T_slow, W_back, neuromodulatory epistemic_gain)
        if (std::fabs(v_ext) > 0.3f) val_port.observe(hd.data(), v_ext);

        std::array<float, D_HID> rec{};
        decode_h2(h2s.data(), rec.data());
        for (int i = 0; i < D_HID; ++i) {
            float er = hs[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.08f * er * h2s[j];
        }

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float eta_f = 0.58f / n2, eta_s = 0.05f / n2, eta_b = 0.45f / n2b;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = 0.994f * T_fast[idx] + eta_f * ef * hg[j];
                T_slow[idx] = 0.9996f * T_slow[idx] + eta_s * es * hg[j];
                if (std::fabs(v_ext) < 0.2f) W_back[idx] = 0.9995f * W_back[idx] + eta_b * eb * hdg[j];
            }
        }

        if (contradiction) {
            std::array<float, D_HID> a_hat{};
            matvec_g(W_back, hs.data(), g.data(), a_hat.data());
            if (std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID)) > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                std::array<float, D_HID> pa{}, ahg{};
                matvec_g(T_slow, a_hat.data(), g.data(), pa.data());
                float an2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { ahg[j] = a_hat[j] * g[j]; an2 += ahg[j] * ahg[j]; }
                float er_eta = 0.50f / an2;
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += er_eta * er * ahg[j];
                }
            }
            rest_pressure += 0.75f;
            epistemic_gain = clampf(epistemic_gain + 0.055f, 0.30f, 2.20f);
        } else if (lp_cue > 0.025f) {
            epistemic_gain = clampf(epistemic_gain + 0.008f, 0.30f, 2.20f);
        }

        // Homeostatic rest pressure from unresolved PE backlog + fatigue
        float fs_gap = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float d = pf[i] - ps[i]; fs_gap += d * d; }
        fs_gap = std::sqrt(fs_gap / D_HID);
        global_fatigue = clampf(global_fatigue + 0.035f, 0.0f, 3.0f);
        if (std::fabs(v_ext) > 0.3f && pe > 0.05f) rest_pressure += 0.55f * clampf(pe * 4.5f, 0.2f, 1.0f);
        else if (pe < 0.13f && fs_gap > 0.05f) rest_pressure += 0.16f;
        rest_pressure += 0.05f * global_fatigue;

        return pe;
    }

    void record_inspection_outcome(float net_info_gain) {
        if (plasticity_frozen) return;
        if (net_info_gain < 0.0f) {
            epistemic_gain = clampf(epistemic_gain - 0.045f, 0.30f, 2.20f);
        } else {
            epistemic_gain = clampf(epistemic_gain + 0.012f, 0.30f, 2.20f);
        }
    }

    bool wants_to_rest() const {
        if (drive_mode == DRV_RANDOM) return false;
        return (!causes.empty() && rest_pressure >= 1.40f && ticks_since_rest >= 4);
    }

    void step_silent_tick(bool sham_freeze) {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        global_fatigue = std::max(0.0f, global_fatigue - 0.35f);
        if (sham_freeze || plasticity_frozen || causes.empty()) return;

        for (int k = 0; k < 4; ++k) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float sc = (0.04f + causes[m].pe_fast) / (1.0f + 1.8f * causes[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& ce = causes[chosen];
            std::array<float, D_HID> h0{}, g{}, h1{}, h2{};
            decode_h2(ce.h2.data(), h0.data());
            amb_gate(ce.amb.data(), g.data());

            matvec_g(T_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.28f) { causes[chosen].hab += 0.45f; continue; }
            l2_normalize(h1.data(), D_HID);

            matvec_g(T_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.30f);
            float val2 = 0.0f;
            if (ok2) {
                l2_normalize(h2.data(), D_HID);
                val2 = std::fabs(val_port.eval(h2.data()));
            }
            const float* target = (ok2 && val2 >= 0.20f) ? h2.data() : h1.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_g(T_slow, h0.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
            float eta = 0.32f / n2;
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += eta * e * hg[j];
            }
            causes[chosen].hab += 0.40f;
        }
    }

    // Purely endogenous zone stay vs move drive (NO forced dwell limit, NO hardcoded noise switch!)
    bool wants_to_move_zone(std::mt19937_64& rng) const {
        if (drive_mode == DRV_RANDOM) return (rng() % 5 == 0);
        if (cur_amb_idx < 0 || ticks_in_cur_amb < 1) return false;
        const auto& af = amb_fields[cur_amb_idx];
        float lp_amb = std::max(0.0f, af.pe_slow - af.pe_fast);
        float stay_drive = 0.0f;
        if (drive_mode == DRV_LP_ADAPT) {
            stay_drive = 0.45f * af.val_ema + 3.8f * epistemic_gain * lp_amb - 0.85f * af.hab;
        } else if (drive_mode == DRV_RAW_PE) {
            // Raw PE curiosity uses same fatigue weight (0.85) but raw pe_fast instead of LP:
            // moves out of normal zones, then gets trapped in high-PE Noisy-TV Z3!
            stay_drive = 0.45f * af.val_ema + 5.2f * af.pe_fast - 0.85f * af.hab;
        } else { // DRV_PRAGMATIC
            stay_drive = 0.70f * af.val_ema - 0.75f * af.hab;
        }
        return stay_drive < -0.22f;
    }

    float predict_valence(const float* x_stim) const {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }

    float predict_valence_mid(const float* x_mid) const {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_h1(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_fast, hm.data(), g.data(), pf.data());
        matvec_g(T_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }

    // Purely endogenous encounter decision (ZERO random 10% probe!)
    Action decide_encounter(const float* x_stim, std::mt19937_64& rng) {
        if (drive_mode == DRV_RANDOM) {
            uint64_t r = rng() % 3;
            return (r == 0) ? ACT_APPROACH : (r == 1 ? ACT_AVOID : ACT_INSPECT);
        }
        float v = predict_valence(x_stim);
        if (drive_mode == DRV_PRAGMATIC) {
            return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        }

        std::array<float, D_HID> hs{};
        std::array<float, D_H2> h2s{};
        proj_h1(x_stim, hs.data());
        settle_h2(hs.data(), h2s.data());
        int match = -1; float bs = 0.76f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            float s = 0.65f * cosine_sim(h2s.data(), causes[m].h2.data(), D_H2) +
                      0.35f * cosine_sim(amb_trace.data(), causes[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }

        float lp_cue = 0.03f, hab_i = 0.0f, stale = 0.3f, pe_f = 0.10f;
        if (match >= 0) {
            lp_cue = std::max(0.0f, causes[match].pe_slow - causes[match].pe_fast);
            hab_i = causes[match].hab_inspect;
            stale = clampf(causes[match].age_since_update / 50.0f, 0.0f, 0.6f);
            pe_f = causes[match].pe_fast;
        }
        float uncertainty = 1.0f / (1.0f + 5.5f * std::fabs(v));
        float ep_signal = (drive_mode == DRV_LP_ADAPT)
            ? (2.6f * lp_cue + 0.40f * uncertainty + 0.32f * stale - 0.18f * hab_i)
            : (2.2f * pe_f + 0.35f * uncertainty - 0.10f * hab_i);
        float ep_drive = epistemic_gain * ep_signal;

        if (ep_drive > 0.43f) {
            if (match >= 0 && !plasticity_frozen) causes[match].hab_inspect += 0.48f;
            return ACT_INSPECT;
        }
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    // L2 weight/representation distance against another EndogenousPCField
    double weight_l2_dist(const EndogenousPCField& o) const {
        double s = 0.0;
        auto add_vec = [&](const std::vector<float>& a, const std::vector<float>& b) {
            for (size_t i = 0; i < a.size(); ++i) {
                double d = double(a[i]) - double(b[i]);
                s += d * d;
            }
        };
        add_vec(T_fast, o.T_fast);
        add_vec(T_slow, o.T_slow);
        add_vec(W_back, o.W_back);
        add_vec(W2, o.W2);
        return std::sqrt(s);
    }

    bool check_finite_runtime() const {
        return finite_vec(T_fast) && finite_vec(T_slow) && finite_vec(W_back) && finite_vec(W2) &&
               finite_arr(amb_trace) && val_port.is_finite() &&
               std::isfinite(rest_pressure) && std::isfinite(global_fatigue) && std::isfinite(epistemic_gain);
    }

    void serialize(std::ostream& os) const {
        int dm = static_cast<int>(drive_mode);
        os.write(reinterpret_cast<const char*>(&dm), sizeof(int));
        os.write(reinterpret_cast<const char*>(P_in.data()), P_in.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(P_h2.data()), P_h2.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(P_amb.data()), P_amb.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W_ctx.data()), W_ctx.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(T_fast.data()), T_fast.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(T_slow.data()), T_slow.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W_back.data()), W_back.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W2.data()), W2.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(amb_trace.data()), sizeof(amb_trace));
        os.write(reinterpret_cast<const char*>(&val_port), sizeof(ValencePort));
        os.write(reinterpret_cast<const char*>(&rest_pressure), sizeof(float));
        os.write(reinterpret_cast<const char*>(&global_fatigue), sizeof(float));
        os.write(reinterpret_cast<const char*>(&epistemic_gain), sizeof(float));
        os.write(reinterpret_cast<const char*>(&ticks_since_rest), sizeof(int));
        os.write(reinterpret_cast<const char*>(&ticks_in_cur_amb), sizeof(int));
        os.write(reinterpret_cast<const char*>(&cur_amb_idx), sizeof(int));
        os.write(reinterpret_cast<const char*>(&plasticity_frozen), sizeof(bool));
        uint32_t na = static_cast<uint32_t>(amb_fields.size());
        os.write(reinterpret_cast<const char*>(&na), sizeof(na));
        for (const auto& a : amb_fields) os.write(reinterpret_cast<const char*>(&a), sizeof(AmbField));
        uint32_t nc = static_cast<uint32_t>(causes.size());
        os.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
        for (const auto& c : causes) os.write(reinterpret_cast<const char*>(&c), sizeof(Cause));
    }

    void deserialize(std::istream& is) {
        int dm = 0; is.read(reinterpret_cast<char*>(&dm), sizeof(int));
        drive_mode = static_cast<DriveMode>(dm);
        is.read(reinterpret_cast<char*>(P_in.data()), P_in.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(P_h2.data()), P_h2.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(P_amb.data()), P_amb.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W_ctx.data()), W_ctx.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(T_fast.data()), T_fast.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(T_slow.data()), T_slow.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W_back.data()), W_back.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W2.data()), W2.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(amb_trace.data()), sizeof(amb_trace));
        is.read(reinterpret_cast<char*>(&val_port), sizeof(ValencePort));
        is.read(reinterpret_cast<char*>(&rest_pressure), sizeof(float));
        is.read(reinterpret_cast<char*>(&global_fatigue), sizeof(float));
        is.read(reinterpret_cast<char*>(&epistemic_gain), sizeof(float));
        is.read(reinterpret_cast<char*>(&ticks_since_rest), sizeof(int));
        is.read(reinterpret_cast<char*>(&ticks_in_cur_amb), sizeof(int));
        is.read(reinterpret_cast<char*>(&cur_amb_idx), sizeof(int));
        is.read(reinterpret_cast<char*>(&plasticity_frozen), sizeof(bool));
        uint32_t na = 0; is.read(reinterpret_cast<char*>(&na), sizeof(na));
        amb_fields.resize(na);
        for (uint32_t i = 0; i < na; ++i) is.read(reinterpret_cast<char*>(&amb_fields[i]), sizeof(AmbField));
        uint32_t nc = 0; is.read(reinterpret_cast<char*>(&nc), sizeof(nc));
        causes.resize(nc);
        for (uint32_t i = 0; i < nc; ++i) is.read(reinterpret_cast<char*>(&causes[i]), sizeof(Cause));
    }
};

// ============================================================================
// Trajectory & Sensory Stream Logging (for Yoked Control & Metrics)
// ============================================================================
struct TickEvent {
    int zone = 0;
    bool rested = false;
    bool moved = false;
    std::array<float, D_IN> amb{};
    bool has_obs1 = false;
    std::array<float, D_IN> obs1_src{}, obs1_dst{};
    float obs1_val = 0.0f;
    bool has_obs2 = false;
    std::array<float, D_IN> obs2_src{}, obs2_dst{};
    float obs2_val = 0.0f;
    bool has_insp_outcome = false;
    float insp_net = 0.0f;
};

struct RunMetrics {
    uint64_t seed = 0;
    double mean_reward = 0.0;
    double cum_reward = 0.0;
    double decision_acc = 0.0;
    double rev_recovery_acc = 0.0;
    double inspect_rate = 0.0;
    double rest_rate = 0.0;
    int total_rests = 0;
    int total_moves = 0;
    std::array<double, N_ZONES> zone_frac{};
    double z3_frac = 0.0;
    bool is_finite = true;
};

static RunMetrics run_world_range(
    OpenWorld5Z& world,
    EndogenousPCField& med,
    std::mt19937_64& act_rng,
    int t_start,
    int t_end,
    const std::vector<bool>* yoked_rest_schedule = nullptr,
    std::vector<bool>* rest_schedule_out = nullptr,
    std::vector<TickEvent>* stream_out = nullptr
) {
    int dec_cnt = 0, dec_ok = 0, rev_cnt = 0, rev_ok = 0;
    int insp_cnt = 0, rest_cnt = 0, move_cnt = 0;
    std::array<int, N_ZONES> z_cnt{};
    double rwd_sum = 0.0;

    for (int t = t_start; t < t_end; ++t) {
        world.tick = t;
        z_cnt[world.cur_zone]++;
        TickEvent ev;
        ev.zone = world.cur_zone;
        ev.amb = world.ambient_cue(world.cur_zone);
        med.sense_ambient(ev.amb.data());

        bool do_rest = false;
        if (yoked_rest_schedule) {
            int idx = t - t_start;
            if (idx >= 0 && idx < (int)yoked_rest_schedule->size()) do_rest = (*yoked_rest_schedule)[idx];
        } else {
            do_rest = med.wants_to_rest();
        }
        if (rest_schedule_out) rest_schedule_out->push_back(do_rest);

        if (do_rest) {
            rest_cnt++;
            ev.rested = true;
            med.step_silent_tick(false);
            if (stream_out) stream_out->push_back(std::move(ev));
            continue;
        }

        if (med.wants_to_move_zone(act_rng)) {
            move_cnt++;
            ev.moved = true;
            world.cur_zone = (world.cur_zone + 1) % N_ZONES;
            if (stream_out) stream_out->push_back(std::move(ev));
            continue;
        }

        auto enc = world.next_encounter();
        if (enc.is_passive) {
            ev.has_obs1 = true;
            ev.obs1_src = world.sample_noisy(enc.stim, 0x1001ULL);
            ev.obs1_dst = (enc.passive_dst < 0) ? world.sample_noise(0x2002ULL)
                                                : world.sample_noisy(enc.passive_dst, 0x2002ULL);
            ev.obs1_val = enc.passive_val;
            med.observe_transition(ev.obs1_src.data(), ev.obs1_dst.data(), ev.obs1_val);
        } else {
            auto xs = world.sample_noisy(enc.stim, 0x3003ULL);
            Action a1 = med.decide_encounter(xs.data(), act_rng);
            Action af = a1;
            bool is_safe = (enc.outcome == C_SAFE);
            float u = 0.0f;

            if (a1 == ACT_INSPECT) {
                insp_cnt++;
                u -= world.inspect_cost();
                auto xm = world.sample_noisy(enc.mid, 0x4004ULL);
                ev.has_obs1 = true; ev.obs1_src = xs; ev.obs1_dst = xm; ev.obs1_val = 0.0f;
                float pe_insp = med.observe_transition(xs.data(), xm.data(), 0.0f);
                float vm = med.predict_valence_mid(xm.data());
                af = (vm >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
                float net = pe_insp - world.inspect_cost();
                ev.has_insp_outcome = true; ev.insp_net = net;
                med.record_inspection_outcome(net);
            }
            if (af == ACT_APPROACH) {
                if (is_safe) {
                    u += enc.approach_rew;
                    auto xd = world.sample_noisy(C_SAFE, 0x5005ULL);
                    ev.has_obs2 = true; ev.obs2_src = xs; ev.obs2_dst = xd; ev.obs2_val = +1.0f;
                    med.observe_transition(xs.data(), xd.data(), +1.0f);
                } else {
                    u += world.hazard_penalty();
                    auto xd = world.sample_noisy(C_HAZARD, 0x5005ULL);
                    ev.has_obs2 = true; ev.obs2_src = xs; ev.obs2_dst = xd; ev.obs2_val = -1.0f;
                    med.observe_transition(xs.data(), xd.data(), -1.0f);
                }
            }
            rwd_sum += u;
            dec_cnt++;
            bool ok = (is_safe && af == ACT_APPROACH) || (!is_safe && af == ACT_AVOID);
            if (ok) dec_ok++;
            if (enc.is_reversed_branch) {
                rev_cnt++;
                if (ok) rev_ok++;
            }
        }
        if (stream_out) stream_out->push_back(std::move(ev));
    }

    int n_ticks = std::max(1, t_end - t_start);
    RunMetrics m;
    m.cum_reward = rwd_sum;
    m.mean_reward = dec_cnt > 0 ? rwd_sum / dec_cnt : 0.0;
    m.decision_acc = dec_cnt > 0 ? double(dec_ok) / dec_cnt : 0.0;
    m.rev_recovery_acc = rev_cnt > 0 ? double(rev_ok) / rev_cnt : 0.0;
    m.inspect_rate = dec_cnt > 0 ? double(insp_cnt) / dec_cnt : 0.0;
    m.rest_rate = double(rest_cnt) / n_ticks;
    m.total_rests = rest_cnt;
    m.total_moves = move_cnt;
    for (int z = 0; z < N_ZONES; ++z) m.zone_frac[z] = double(z_cnt[z]) / n_ticks;
    m.z3_frac = m.zone_frac[3];
    m.is_finite = med.check_finite_runtime();
    return m;
}

static void replay_yoked_stream(EndogenousPCField& med, const std::vector<TickEvent>& stream) {
    for (const auto& ev : stream) {
        med.sense_ambient(ev.amb.data());
        if (ev.rested) {
            med.step_silent_tick(false);
            continue;
        }
        if (ev.moved) continue;
        if (ev.has_obs1) med.observe_transition(ev.obs1_src.data(), ev.obs1_dst.data(), ev.obs1_val);
        if (ev.has_insp_outcome) med.record_inspection_outcome(ev.insp_net);
        if (ev.has_obs2) med.observe_transition(ev.obs2_src.data(), ev.obs2_dst.data(), ev.obs2_val);
    }
}

static double zone_l1_dist(const std::array<double, N_ZONES>& p, const std::array<double, N_ZONES>& q) {
    double s = 0.0;
    for (int z = 0; z < N_ZONES; ++z) s += std::fabs(p[z] - q[z]);
    return s;
}

static double zone_js_dist(const std::array<double, N_ZONES>& p, const std::array<double, N_ZONES>& q) {
    double jsd = 0.0;
    for (int z = 0; z < N_ZONES; ++z) {
        double m = 0.5 * (p[z] + q[z]);
        if (p[z] > 1e-12 && m > 1e-12) jsd += 0.5 * p[z] * std::log2(p[z] / m);
        if (q[z] > 1e-12 && m > 1e-12) jsd += 0.5 * q[z] * std::log2(q[z] / m);
    }
    return std::sqrt(std::max(0.0, jsd));
}

} // namespace so10e8

int main(int argc, char** argv) {
    uint64_t seed_start = 210801;
    int n_roots = 4;
    int ckpt_roots = 4;
    std::string out_path = "";
    std::string resume_ckpt = "", resume_out = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--ckpt-roots" && i + 1 < argc) ckpt_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--resume-ckpt" && i + 1 < argc) resume_ckpt = argv[++i];
        else if (a == "--resume-out" && i + 1 < argc) resume_out = argv[++i];
    }

    // Separate OS child process mode for t=200 Twin_A checkpoint verification!
    if (!resume_ckpt.empty()) {
        std::ifstream ifs(resume_ckpt, std::ios::binary);
        if (!ifs) return 2;
        so10e8::OpenWorld5Z world(0, so10e8::ECO_NEUTRAL_TEST);
        so10e8::EndogenousPCField med(0, so10e8::DRV_LP_ADAPT);
        std::mt19937_64 act_rng(0);
        world.deserialize(ifs);
        med.deserialize(ifs);
        uint32_t rlen = 0; ifs.read(reinterpret_cast<char*>(&rlen), sizeof(rlen));
        std::string rstr(rlen, '\0'); ifs.read(rstr.data(), rlen);
        std::istringstream iss(rstr); iss >> act_rng;

        auto m = so10e8::run_world_range(world, med, act_rng, so10e8::T_EARLY_END, so10e8::T_TEST_END);
        std::ofstream ofs(resume_out, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&m.cum_reward), sizeof(double));
        ofs.write(reinterpret_cast<const char*>(&m.decision_acc), sizeof(double));
        ofs.write(reinterpret_cast<const char*>(&m.z3_frac), sizeof(double));
        med.serialize(ofs);
        return med.check_finite_runtime() ? 0 : 3;
    }

    // Verify separate-OS-process checkpointing at t=200 on Twin_A for ckpt_roots seeds
    int ckpt_exact = 0;
    int n_ckpt = std::min(n_roots, ckpt_roots);
    for (int r = 0; r < n_ckpt; ++r) {
        uint64_t sd = seed_start + r;
        so10e8::OpenWorld5Z w_early(sd, so10e8::ECO_VOLATILE_EARLY);
        so10e8::EndogenousPCField twin_a(sd, so10e8::DRV_LP_ADAPT);
        std::mt19937_64 rng_a(sd ^ 0xAC7800ULL);
        so10e8::run_world_range(w_early, twin_a, rng_a, 0, so10e8::T_EARLY_END);

        // Fresh neutral world at t=200
        so10e8::OpenWorld5Z w_test_inproc(sd ^ 0x7E570000ULL, so10e8::ECO_NEUTRAL_TEST);
        so10e8::OpenWorld5Z w_test_sp(sd ^ 0x7E570000ULL, so10e8::ECO_NEUTRAL_TEST);
        w_test_inproc.cur_zone = 0; w_test_sp.cur_zone = 0;
        auto twin_inproc = twin_a;
        auto rng_inproc = rng_a;

        std::string ck = "/tmp/so10e8_ckpt_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so10e8_out_" + std::to_string(sd) + ".bin";
        {
            std::ofstream ofs(ck, std::ios::binary);
            w_test_sp.serialize(ofs);
            twin_a.serialize(ofs);
            std::ostringstream oss; oss << rng_a;
            std::string rs = oss.str(); uint32_t rlen = static_cast<uint32_t>(rs.size());
            ofs.write(reinterpret_cast<const char*>(&rlen), sizeof(rlen));
            ofs.write(rs.data(), rlen);
        }
        auto m_inproc = so10e8::run_world_range(w_test_inproc, twin_inproc, rng_inproc, so10e8::T_EARLY_END, so10e8::T_TEST_END);

        std::string cmd = std::string(argv[0]) + " --resume-ckpt " + ck + " --resume-out " + ro;
        int rc = std::system(cmd.c_str());
        if (rc == 0) {
            std::ifstream ifs(ro, std::ios::binary);
            double cr = 0, da = 0, z3 = 0;
            ifs.read(reinterpret_cast<char*>(&cr), sizeof(double));
            ifs.read(reinterpret_cast<char*>(&da), sizeof(double));
            ifs.read(reinterpret_cast<char*>(&z3), sizeof(double));
            so10e8::EndogenousPCField twin_sp(sd, so10e8::DRV_LP_ADAPT);
            twin_sp.deserialize(ifs);
            if (cr == m_inproc.cum_reward && da == m_inproc.decision_acc && z3 == m_inproc.z3_frac &&
                twin_sp.weight_l2_dist(twin_inproc) == 0.0) {
                ckpt_exact++;
            }
        }
        std::remove(ck.c_str());
        std::remove(ro.c_str());
    }

    // ========================================================================
    // PART 1: Zero-Scaffolding 5-Zone Open World
    // ========================================================================
    struct P1Arm { std::string label; so10e8::DriveMode mode; };
    std::vector<P1Arm> p1_arms = {
        {"LP_ADAPT_DRIVE",          so10e8::DRV_LP_ADAPT},
        {"RAW_PE_CURIOSITY",        so10e8::DRV_RAW_PE},
        {"PRAGMATIC_GREEDY",        so10e8::DRV_PRAGMATIC},
        {"RANDOM_WALK_MATCHED_REST",so10e8::DRV_RANDOM}
    };

    std::vector<std::vector<bool>> lp_rest_schedules(n_roots);
    std::vector<std::vector<so10e8::RunMetrics>> p1_results(p1_arms.size());

    std::printf("SO-10 Epoch 8 | PART 1: Zero-Scaffolding 5-Zone Open World | Seeds=%llu..%llu (n=%d) T=%d\n",
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots, so10e8::T_LIFE_P1);
    std::printf("%-26s | %7s %7s %6s %6s %6s %6s | %5s %5s | %s\n",
                "DRIVE_ARM", "CUM_RWD", "DEC_ACC", "REV_AC", "INSP%", "Z3_TV", "REST%", "RESTS", "MOVES", "FIN");
    std::printf("%s\n", std::string(102, '-').c_str());

        for (size_t ai = 0; ai < p1_arms.size(); ++ai) {
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + r;
            so10e8::OpenWorld5Z w(sd, so10e8::ECO_OPEN_P1);
            w.cur_zone = 2; // Start in Deceptive Z2 (adjacent to Noisy-TV Z3!)
            so10e8::EndogenousPCField med(sd, p1_arms[ai].mode);
            std::mt19937_64 act_rng(sd ^ 0xAC7001ULL);
            const std::vector<bool>* yoked = (p1_arms[ai].mode == so10e8::DRV_RANDOM) ? &lp_rest_schedules[r] : nullptr;
            std::vector<bool>* cap = (p1_arms[ai].mode == so10e8::DRV_LP_ADAPT) ? &lp_rest_schedules[r] : nullptr;
            auto m = so10e8::run_world_range(w, med, act_rng, 0, so10e8::T_LIFE_P1, yoked, cap, nullptr);
            m.seed = sd;
            p1_results[ai].push_back(m);
        }
        auto mn = [&](auto g) { double s = 0; for (auto& x : p1_results[ai]) s += g(x); return s / p1_results[ai].size(); };
        bool fin = true; for (auto& x : p1_results[ai]) if (!x.is_finite) fin = false;
        std::printf("%-26s | %+7.2f %7.3f %6.3f %6.3f %6.3f %6.3f | %5.1f %5.1f | %s\n",
                    p1_arms[ai].label.c_str(),
                    mn([](auto& x){ return x.cum_reward; }),
                    mn([](auto& x){ return x.decision_acc; }),
                    mn([](auto& x){ return x.rev_recovery_acc; }),
                    mn([](auto& x){ return x.inspect_rate; }),
                    mn([](auto& x){ return x.z3_frac; }),
                    mn([](auto& x){ return x.rest_rate; }),
                    mn([](auto& x){ return (double)x.total_rests; }),
                    mn([](auto& x){ return (double)x.total_moves; }),
                    fin ? "OK" : "NaN");
    }

    // ========================================================================
    // PART 2: Gold-Standard Causal Twin-Fork Intervention
    // ========================================================================
    struct TwinSeedResult {
        uint64_t seed = 0;
        so10e8::RunMetrics m_a, m_b, m_yoked, m_clamped;
        double w_dist_200 = 0.0;
        double w_dist_500 = 0.0;
        double w_dist_clamped_vs_b = 0.0;
        double w_dist_yoked_vs_a = 0.0;
        double w_dist_a_500_vs_200 = 0.0;
        double zone_l1 = 0.0;
        double zone_jsd = 0.0;
        double insp_diff = 0.0;
        double rest_diff = 0.0;
        bool all_finite = true;
    };
    std::vector<TwinSeedResult> twin_res;

    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + r;
        // Clone byte-identical minds at t=0
        so10e8::EndogenousPCField twin_a(sd, so10e8::DRV_LP_ADAPT);
        so10e8::EndogenousPCField twin_b = twin_a;

        // Early life t in [0, 200)
        so10e8::OpenWorld5Z w_a_early(sd, so10e8::ECO_VOLATILE_EARLY);
        so10e8::OpenWorld5Z w_b_early(sd, so10e8::ECO_STABLE_EARLY);
        std::mt19937_64 rng_a(sd ^ 0xAC7800ULL), rng_b(sd ^ 0xAC7800ULL);
        so10e8::run_world_range(w_a_early, twin_a, rng_a, 0, so10e8::T_EARLY_END);
        so10e8::run_world_range(w_b_early, twin_b, rng_b, 0, so10e8::T_EARLY_END);

        double w_200 = twin_a.weight_l2_dist(twin_b);

        // Causal controls forked at t=200
        so10e8::EndogenousPCField twin_yoked = twin_b;
        so10e8::EndogenousPCField twin_clamped = twin_a;
        twin_clamped.plasticity_frozen = true;

        // Shared Neutral Test World t in [200, 500)
        uint64_t neutral_seed = sd ^ 0x7E570000ULL;
        so10e8::OpenWorld5Z w_test_a(neutral_seed, so10e8::ECO_NEUTRAL_TEST);
        so10e8::OpenWorld5Z w_test_b(neutral_seed, so10e8::ECO_NEUTRAL_TEST);
        so10e8::OpenWorld5Z w_test_c(neutral_seed, so10e8::ECO_NEUTRAL_TEST);
        std::mt19937_64 rng_c = rng_a;

        std::vector<so10e8::TickEvent> stream_a;
        auto m_a = so10e8::run_world_range(w_test_a, twin_a, rng_a, so10e8::T_EARLY_END, so10e8::T_TEST_END, nullptr, nullptr, &stream_a);
        auto m_b = so10e8::run_world_range(w_test_b, twin_b, rng_b, so10e8::T_EARLY_END, so10e8::T_TEST_END);
        auto m_c = so10e8::run_world_range(w_test_c, twin_clamped, rng_c, so10e8::T_EARLY_END, so10e8::T_TEST_END);
        so10e8::replay_yoked_stream(twin_yoked, stream_a);

        TwinSeedResult tr;
        tr.seed = sd;
        tr.m_a = m_a; tr.m_b = m_b; tr.m_clamped = m_c;
        tr.w_dist_200 = w_200;
        tr.w_dist_500 = twin_a.weight_l2_dist(twin_b);
        tr.w_dist_clamped_vs_b = twin_clamped.weight_l2_dist(twin_b);
        tr.w_dist_yoked_vs_a = twin_yoked.weight_l2_dist(twin_a);
        tr.w_dist_a_500_vs_200 = twin_a.weight_l2_dist(twin_clamped);
        tr.zone_l1 = so10e8::zone_l1_dist(m_a.zone_frac, m_b.zone_frac);
        tr.zone_jsd = so10e8::zone_js_dist(m_a.zone_frac, m_b.zone_frac);
        tr.insp_diff = m_a.inspect_rate - m_b.inspect_rate;
        tr.rest_diff = m_a.rest_rate - m_b.rest_rate;
        tr.all_finite = m_a.is_finite && m_b.is_finite && m_c.is_finite && twin_yoked.check_finite_runtime();
        twin_res.push_back(tr);
    }

    auto tmn = [&](auto g) { double s = 0; for (auto& x : twin_res) s += g(x); return s / twin_res.size(); };
    bool t_fin = true; for (auto& x : twin_res) if (!x.all_finite) t_fin = false;

    std::printf("\nSO-10 Epoch 8 | PART 2: Causal Twin-Fork Intervention | CkptExact=%d/%d | FIN=%s\n",
                ckpt_exact, n_ckpt, t_fin ? "OK" : "NaN");
    std::printf("  Twin_A(Volatile->Neutral):   RWD=%+6.2f ACC=%.3f REV=%.3f INSP=%.3f Z3=%.3f REST=%.3f\n",
                tmn([](auto& x){ return x.m_a.cum_reward; }),
                tmn([](auto& x){ return x.m_a.decision_acc; }),
                tmn([](auto& x){ return x.m_a.rev_recovery_acc; }),
                tmn([](auto& x){ return x.m_a.inspect_rate; }),
                tmn([](auto& x){ return x.m_a.z3_frac; }),
                tmn([](auto& x){ return x.m_a.rest_rate; }));
    std::printf("  Twin_B(Stable->Neutral):     RWD=%+6.2f ACC=%.3f REV=%.3f INSP=%.3f Z3=%.3f REST=%.3f\n",
                tmn([](auto& x){ return x.m_b.cum_reward; }),
                tmn([](auto& x){ return x.m_b.decision_acc; }),
                tmn([](auto& x){ return x.m_b.rev_recovery_acc; }),
                tmn([](auto& x){ return x.m_b.inspect_rate; }),
                tmn([](auto& x){ return x.m_b.z3_frac; }),
                tmn([](auto& x){ return x.m_b.rest_rate; }));
    std::printf("  Twin_Clamped_A(Frozen@200):  RWD=%+6.2f ACC=%.3f REV=%.3f INSP=%.3f Z3=%.3f REST=%.3f\n",
                tmn([](auto& x){ return x.m_clamped.cum_reward; }),
                tmn([](auto& x){ return x.m_clamped.decision_acc; }),
                tmn([](auto& x){ return x.m_clamped.rev_recovery_acc; }),
                tmn([](auto& x){ return x.m_clamped.inspect_rate; }),
                tmn([](auto& x){ return x.m_clamped.z3_frac; }),
                tmn([](auto& x){ return x.m_clamped.rest_rate; }));
    std::printf("  Divergence: Zone_L1=%.4f Zone_JSD=%.4f InspDiff=%+.4f RestDiff=%+.4f\n",
                tmn([](auto& x){ return x.zone_l1; }),
                tmn([](auto& x){ return x.zone_jsd; }),
                tmn([](auto& x){ return x.insp_diff; }),
                tmn([](auto& x){ return x.rest_diff; }));
    std::printf("  Weights: ||W_A(200)-W_B(200)||=%.4f  ||W_A(500)-W_B(500)||=%.4f  ||W_Clamp(500)-W_B(500)||=%.4f  ||W_Yoked(500)-W_A(500)||=%.4f  ||W_A(500)-W_A(200)||=%.4f\n",
                tmn([](auto& x){ return x.w_dist_200; }),
                tmn([](auto& x){ return x.w_dist_500; }),
                tmn([](auto& x){ return x.w_dist_clamped_vs_b; }),
                tmn([](auto& x){ return x.w_dist_yoked_vs_a; }),
                tmn([](auto& x){ return x.w_dist_a_500_vs_200; }));

    if (!out_path.empty()) {
        std::ofstream js(out_path);
        js << "{\n  \"experiment\": \"SO10_EPOCH_8_ENDOGENOUS_TWIN_FORK\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
        js << "  \"ckpt_t200_exact_matches\": " << ckpt_exact << ",\n  \"ckpt_t200_total\": " << n_ckpt << ",\n";
        js << "  \"part1_open_world\": {\n";
        for (size_t ai = 0; ai < p1_arms.size(); ++ai) {
            auto mn = [&](auto g) { double s = 0; for (auto& x : p1_results[ai]) s += g(x); return s / p1_results[ai].size(); };
            bool fin = true; for (auto& x : p1_results[ai]) if (!x.is_finite) fin = false;
            js << "    \"" << p1_arms[ai].label << "\": {\n";
            js << "      \"cum_reward\": " << mn([](auto& x){ return x.cum_reward; }) << ",\n";
            js << "      \"mean_reward\": " << mn([](auto& x){ return x.mean_reward; }) << ",\n";
            js << "      \"decision_acc\": " << mn([](auto& x){ return x.decision_acc; }) << ",\n";
            js << "      \"rev_recovery_acc\": " << mn([](auto& x){ return x.rev_recovery_acc; }) << ",\n";
            js << "      \"inspect_rate\": " << mn([](auto& x){ return x.inspect_rate; }) << ",\n";
            js << "      \"z3_frac\": " << mn([](auto& x){ return x.z3_frac; }) << ",\n";
            js << "      \"rest_rate\": " << mn([](auto& x){ return x.rest_rate; }) << ",\n";
            js << "      \"mean_rests\": " << mn([](auto& x){ return (double)x.total_rests; }) << ",\n";
            js << "      \"mean_moves\": " << mn([](auto& x){ return (double)x.total_moves; }) << ",\n";
            js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
            js << "      \"per_root\": [";
            for (size_t r = 0; r < p1_results[ai].size(); ++r) {
                const auto& x = p1_results[ai][r];
                js << "{\"seed\":" << x.seed << ",\"cum_rwd\":" << x.cum_reward
                   << ",\"acc\":" << x.decision_acc << ",\"rev_acc\":" << x.rev_recovery_acc
                   << ",\"insp\":" << x.inspect_rate << ",\"z3\":" << x.z3_frac
                   << ",\"rest\":" << x.total_rests << ",\"moves\":" << x.total_moves
                   << ",\"fin\":" << (x.is_finite ? "true" : "false") << "}"
                   << (r + 1 < p1_results[ai].size() ? "," : "");
            }
            js << "]\n    }" << (ai + 1 < p1_arms.size() ? "," : "") << "\n";
        }
        js << "  },\n  \"part2_twin_fork\": {\n";
        js << "    \"is_finite_all\": " << (t_fin ? "true" : "false") << ",\n";
        js << "    \"twin_a_cum_reward\": " << tmn([](auto& x){ return x.m_a.cum_reward; }) << ",\n";
        js << "    \"twin_a_acc\": " << tmn([](auto& x){ return x.m_a.decision_acc; }) << ",\n";
        js << "    \"twin_a_rev_acc\": " << tmn([](auto& x){ return x.m_a.rev_recovery_acc; }) << ",\n";
        js << "    \"twin_a_inspect_rate\": " << tmn([](auto& x){ return x.m_a.inspect_rate; }) << ",\n";
        js << "    \"twin_a_z3_frac\": " << tmn([](auto& x){ return x.m_a.z3_frac; }) << ",\n";
        js << "    \"twin_a_rest_rate\": " << tmn([](auto& x){ return x.m_a.rest_rate; }) << ",\n";
        js << "    \"twin_b_cum_reward\": " << tmn([](auto& x){ return x.m_b.cum_reward; }) << ",\n";
        js << "    \"twin_b_acc\": " << tmn([](auto& x){ return x.m_b.decision_acc; }) << ",\n";
        js << "    \"twin_b_rev_acc\": " << tmn([](auto& x){ return x.m_b.rev_recovery_acc; }) << ",\n";
        js << "    \"twin_b_inspect_rate\": " << tmn([](auto& x){ return x.m_b.inspect_rate; }) << ",\n";
        js << "    \"twin_b_z3_frac\": " << tmn([](auto& x){ return x.m_b.z3_frac; }) << ",\n";
        js << "    \"twin_b_rest_rate\": " << tmn([](auto& x){ return x.m_b.rest_rate; }) << ",\n";
        js << "    \"twin_clamped_a_cum_reward\": " << tmn([](auto& x){ return x.m_clamped.cum_reward; }) << ",\n";
        js << "    \"twin_clamped_a_acc\": " << tmn([](auto& x){ return x.m_clamped.decision_acc; }) << ",\n";
        js << "    \"twin_clamped_a_rev_acc\": " << tmn([](auto& x){ return x.m_clamped.rev_recovery_acc; }) << ",\n";
        js << "    \"twin_clamped_a_inspect_rate\": " << tmn([](auto& x){ return x.m_clamped.inspect_rate; }) << ",\n";
        js << "    \"zone_l1_dist\": " << tmn([](auto& x){ return x.zone_l1; }) << ",\n";
        js << "    \"zone_js_dist\": " << tmn([](auto& x){ return x.zone_jsd; }) << ",\n";
        js << "    \"inspect_rate_diff\": " << tmn([](auto& x){ return x.insp_diff; }) << ",\n";
        js << "    \"rest_rate_diff\": " << tmn([](auto& x){ return x.rest_diff; }) << ",\n";
        js << "    \"w_dist_200\": " << tmn([](auto& x){ return x.w_dist_200; }) << ",\n";
        js << "    \"w_dist_500\": " << tmn([](auto& x){ return x.w_dist_500; }) << ",\n";
        js << "    \"w_dist_clamped_vs_b\": " << tmn([](auto& x){ return x.w_dist_clamped_vs_b; }) << ",\n";
        js << "    \"w_dist_yoked_vs_a\": " << tmn([](auto& x){ return x.w_dist_yoked_vs_a; }) << ",\n";
        js << "    \"w_dist_a_500_vs_200\": " << tmn([](auto& x){ return x.w_dist_a_500_vs_200; }) << ",\n";
        js << "    \"per_root\": [";
        for (size_t r = 0; r < twin_res.size(); ++r) {
            const auto& x = twin_res[r];
            js << "{\"seed\":" << x.seed
               << ",\"a_rwd\":" << x.m_a.cum_reward << ",\"b_rwd\":" << x.m_b.cum_reward
               << ",\"c_rwd\":" << x.m_clamped.cum_reward
               << ",\"a_acc\":" << x.m_a.decision_acc << ",\"b_acc\":" << x.m_b.decision_acc
               << ",\"c_acc\":" << x.m_clamped.decision_acc
               << ",\"a_insp\":" << x.m_a.inspect_rate << ",\"b_insp\":" << x.m_b.inspect_rate
               << ",\"z_l1\":" << x.zone_l1 << ",\"z_jsd\":" << x.zone_jsd
               << ",\"w200\":" << x.w_dist_200 << ",\"w500\":" << x.w_dist_500
               << ",\"w_cb\":" << x.w_dist_clamped_vs_b << ",\"w_ya\":" << x.w_dist_yoked_vs_a
               << ",\"fin\":" << (x.all_finite ? "true" : "false") << "}"
               << (r + 1 < twin_res.size() ? "," : "");
        }
        js << "]\n  }\n}\n";
    }

    return 0;
}
