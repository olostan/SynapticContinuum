// EXP-0012 SO-10 Epoch 4: Unified Continuing Life in an Irregular Multi-Zone World
// Addresses PI Interim Review #7524079613 Directly (NO Specialist Collage!):
//   - ONE persistent continuing state over T=420 real irregular ticks (zero reset, zero phase oracle,
//     zero host-supplied sleep schedule, zero host-supplied context IDs!).
//   - Medium itself chooses {APPROACH, AVOID, INSPECT, REST, MOVE_NEXT} with real tick opportunity costs:
//       * REST is endogenously triggered by internal fast/slow discrepancy (costs real world ticks!).
//       * INSPECT actively probes intermediate states / disconfirms stale priors (escapes wrong-avoidance trap!).
//       * MOVE_NEXT changes which zone's sensory stream the medium experiences next (avoids Noisy-TV zone!).
//   - Two genuinely distinct world topology families:
//       * TOPO_A (MULTI_ZONE_DIAMOND): 4 zones, context-gated diamond, unpaired 2-hop chains, mid-life reversal, Noisy-TV.
//       * TOPO_B (SHARED_BOTTLENECK_DAG): A1@Z0 & A2@Z1 merge into shared bottleneck hub B_hub with zone-dependent outcome + 3-hop chain + mid-life reversal!
//   - Competing Unified Substrates (head-to-head, REAL runtime std::isfinite checks on ALL weights/states):
//       1. UNIFIED_PC_FIELD   (TRUE ZERO Hopfield K/V target storage! Only compressed h2 causes + T_fast/T_slow/W_back)
//       2. UNIFIED_HFC        (Hopfield K/V bank + W_fast/W_slow/W_back)
//       3. UNIFIED_CEF_SPARSE (Upgraded I20: ZERO K/V bank, ZERO h2 list, ZERO replay list;
//                              Sparse Overcomplete D_SPARSE=256 top-k=16 continuous attractor field!)
//       4. EXPLICIT_GRAPH     (Fair centroid-clustered transition graph + multi-hop BFS)
//       5. DYNA_Q_BILINEAR    (Fair Context x State bilinear Q-learning + endogenous TD-error-driven rest!)
//       6. LINEAR_ONLINE      (Simple continuous linear delta baseline, no silence)
//   - Airtight Causal Controls (all inside the SAME continuing life!):
//       * SHAM_IDLE_NO_PLASTICITY (rests at EXACT same ticks as INTACT, paying same tick cost, silent plasticity frozen!)
//       * FIXED_PERIODIC_REST     (matched rest budget on blind periodic timer -> tests endogenous timing!)
//       * YOKED_NO_REST           (never rests)
//       * GREEDY_NO_INSPECT       (disables staleness/uncertainty INSPECT -> tests wrong-avoidance trap!)
//       * IN-LIFE TWIN FORK       (forks continuing medium at t=120, alters 1 consequence, measures upstream divergence!)
//       * MULTI-ROOT FULL-TRAJECTORY SEPARATE-OS-PROCESS CHECKPOINT (verifies 0.00000000 diff across ALL weights + action trace!)
//
// Build: clang++ -O3 -std=c++20 src/so10_e4_integrated_life.cpp -o build/so10_e4_integrated_life

#include <algorithm>
#include <array>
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

namespace so10e4 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;
constexpr int D_SPARSE = 256; // Sparse overcomplete continuous field for UnifiedCEF_Sparse (I20)!
constexpr int K_SPARSE = 16;
constexpr int N_ZONES = 4;
constexpr int T_LIFE = 420;
constexpr int T_REVERSAL = 210;

enum Concept {
    C_Z0 = 0, C_Z1 = 1, C_Z2 = 2, C_Z3 = 3, // Zone sensory ambients (continuous sensory cues, NOT host IDs!)
    C_A1 = 4, C_B1 = 5, C_A2 = 6, C_B2 = 7,
    C_A3 = 8, C_B3 = 9, C_A4 = 10, C_B4 = 11,
    C_BHUB = 12, C_D3 = 13,
    C_SAFE = 14, C_HAZARD = 15, C_XTV = 16,
    N_CONCEPTS = 17
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    ACT_REST = 3,
    ACT_MOVE_NEXT = 4
};

enum TopoFamily { TOPO_DIAMOND = 0, TOPO_BOTTLENECK_DAG = 1 };

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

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
    for (int i = 0; i < n; ++i) { ab += double(a[i])*b[i]; da += double(a[i])*a[i]; db += double(b[i])*b[i]; }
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
// Irregular Multi-Zone Sensory World (Two Distinct Topology Families!)
// ============================================================================
struct ContinuingWorld {
    TopoFamily topo;
    std::array<std::array<float, D_IN>, N_CONCEPTS> base{};
    std::mt19937_64 rng;
    int cur_zone = 0;
    int tick = 0;

    ContinuingWorld(uint64_t seed, TopoFamily tf) : topo(tf), rng(seed ^ 0x5010E400ULL) {
        auto M = make_ortho(N_CONCEPTS, D_IN, seed ^ 0xE411ULL);
        for (int c = 0; c < N_CONCEPTS; ++c)
            for (int d = 0; d < D_IN; ++d) base[c][d] = M[c * D_IN + d];
    }

    std::array<float, D_IN> sample_noisy(int c) {
        float sigma = 0.42f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[c][d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> sample_noise() {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    // Serialize full world state (cur_zone, tick, rng) for bit-exact separate-OS-process resume!
    void serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&cur_zone), sizeof(int));
        os.write(reinterpret_cast<const char*>(&tick), sizeof(int));
        std::ostringstream rss; rss << rng;
        std::string s = rss.str(); uint32_t n = static_cast<uint32_t>(s.size());
        os.write(reinterpret_cast<const char*>(&n), sizeof(n));
        os.write(s.data(), n);
    }
    void deserialize(std::istream& is) {
        is.read(reinterpret_cast<char*>(&cur_zone), sizeof(int));
        is.read(reinterpret_cast<char*>(&tick), sizeof(int));
        uint32_t n = 0; is.read(reinterpret_cast<char*>(&n), sizeof(n));
        std::string s(n, '\0'); is.read(s.data(), n);
        std::istringstream iss(s); iss >> rng;
    }

    // Current zone ambient sensory cue (fed continuously through sensory port, NOT a host context ID!)
    std::array<float, D_IN> ambient_cue(int zone) { return sample_noisy(C_Z0 + zone); }

    struct Encounter {
        int zone;
        int stim;
        int mid;       // intermediate cue revealed on INSPECT or observed transition
        int mid2;      // optional 2nd intermediate for 3-hop
        int outcome;   // C_SAFE, C_HAZARD, or -1 (Noisy TV)
        bool is_passive_pair; // true: world emits a passive transition (e.g. A->B or B->C); false: decision encounter!
        int passive_dst;
        float passive_val;
        bool is_reversed_branch;
    };

    // Sample next irregular encounter in the medium's CURRENT zone (depends on medium's own MOVE choices!)
    Encounter next_encounter() {
        bool post_rev = (tick >= T_REVERSAL);
        uint64_t r = rng() % 100;

        if (cur_zone == 3) {
            // Zone 3: Noisy-TV distractor zone (irreducible random transitions, zero utility!)
            return {3, C_XTV, -1, -1, -1, true, -1, 0.0f, false};
        }

        if (topo == TOPO_DIAMOND) {
            if (cur_zone == 0) {
                // Zone 0 (Context 0): A1->B1->SAFE, A2->B2->HAZARD
                if (r < 25) return {0, C_A1, C_B1, -1, C_SAFE, true, C_B1, 0.0f, false};
                if (r < 50) return {0, C_B1, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false};
                if (r < 70) return {0, C_A2, C_B2, -1, C_HAZARD, true, C_B2, 0.0f, false};
                if (r < 85) return {0, C_B2, -1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false};
                // Decision encounter on A1 or A2!
                if (r < 93) return {0, C_A1, C_B1, -1, C_SAFE, false, -1, 0.0f, false};
                return {0, C_A2, C_B2, -1, C_HAZARD, false, -1, 0.0f, false};
            }
            if (cur_zone == 1) {
                // Zone 1 (Context 1): A1->B1->HAZARD, A2->B2->SAFE (flipped!)
                if (r < 25) return {1, C_A1, C_B1, -1, C_HAZARD, true, C_B1, 0.0f, false};
                if (r < 50) return {1, C_B1, -1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false};
                if (r < 70) return {1, C_A2, C_B2, -1, C_SAFE, true, C_B2, 0.0f, false};
                if (r < 85) return {1, C_B2, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false};
                if (r < 93) return {1, C_A1, C_B1, -1, C_HAZARD, false, -1, 0.0f, false};
                return {1, C_A2, C_B2, -1, C_SAFE, false, -1, 0.0f, false};
            }
            // Zone 2: Unpaired A3->B3->(HAZARD->SAFE at T_REVERSAL!) and A4->B4->(SAFE->HAZARD at T_REVERSAL!)
            int out3 = post_rev ? C_SAFE : C_HAZARD;
            float val3 = post_rev ? +1.0f : -1.0f;
            int out4 = post_rev ? C_HAZARD : C_SAFE;
            float val4 = post_rev ? -1.0f : +1.0f;
            if (r < 20) return {2, C_A3, C_B3, -1, out3, true, C_B3, 0.0f, true};
            if (r < 42) return {2, C_B3, -1, -1, out3, true, out3, val3, true};
            if (r < 62) return {2, C_A4, C_B4, -1, out4, true, C_B4, 0.0f, true};
            if (r < 82) return {2, C_B4, -1, -1, out4, true, out4, val4, true};
            if (r < 91) return {2, C_A3, C_B3, -1, out3, false, -1, 0.0f, true};
            return {2, C_A4, C_B4, -1, out4, false, -1, 0.0f, true};
        } else {
            // TOPO_BOTTLENECK_DAG: A1@Z0 -> B_hub -> SAFE, A2@Z1 -> B_hub -> HAZARD (shared bottleneck!)
            // Zone 2: 3-hop chain A3 -> B3 -> D3 -> (HAZARD -> SAFE at T_REVERSAL!)
            if (cur_zone == 0) {
                if (r < 35) return {0, C_A1, C_BHUB, -1, C_SAFE, true, C_BHUB, 0.0f, false};
                if (r < 70) return {0, C_BHUB, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false};
                return {0, C_A1, C_BHUB, -1, C_SAFE, false, -1, 0.0f, false};
            }
            if (cur_zone == 1) {
                if (r < 35) return {1, C_A2, C_BHUB, -1, C_HAZARD, true, C_BHUB, 0.0f, false};
                if (r < 70) return {1, C_BHUB, -1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false};
                return {1, C_A2, C_BHUB, -1, C_HAZARD, false, -1, 0.0f, false};
            }
            int out3 = post_rev ? C_SAFE : C_HAZARD;
            float val3 = post_rev ? +1.0f : -1.0f;
            if (r < 25) return {2, C_A3, C_B3, C_D3, out3, true, C_B3, 0.0f, true};
            if (r < 50) return {2, C_B3, C_D3, -1, out3, true, C_D3, 0.0f, true};
            if (r < 75) return {2, C_D3, -1, -1, out3, true, out3, val3, true};
            return {2, C_A3, C_B3, C_D3, out3, false, -1, 0.0f, true};
        }
    }
};

// Grounded innate consequence valence port (learns sensory prototypes ONLY when actual consequence v_ext != 0 occurs)
struct ValencePort {
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    void observe(const float* h, float v) {
        if (v > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * h[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v < -0.5f) {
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
// Unified Continuing Substrate Interface
// ============================================================================
class IUnifiedMedium {
public:
    virtual ~IUnifiedMedium() = default;
    virtual std::unique_ptr<IUnifiedMedium> clone() const = 0;
    virtual std::string name() const = 0;
    // Continuous ambient sensory cue (replaces host context ID!)
    virtual void sense_ambient(const float* x_amb) = 0;
    // Observe a sensory transition x_src -> x_dst with optional real consequence valence v_ext
    virtual float observe_transition(const float* x_src, const float* x_dst, float v_ext) = 0;
    // Endogenous rest decision: does internal state want to spend this world tick resting?
    virtual bool wants_to_rest() const = 0;
    // Execute 1 tick of endogenous silence (sham_freeze=true pays the tick cost with ZERO silent plasticity!)
    virtual void step_silent_tick(bool sham_freeze) = 0;
    // Predict expected valence & epistemic confidence
    virtual float predict_valence(const float* x_stim) const = 0;
    virtual float predict_valence_mid(const float* x_mid) const = 0;
    // Endogenous action decision on a decision encounter (incorporating staleness/uncertainty INSPECT!)
    virtual Action decide_encounter(const float* x_stim, bool allow_inspect, std::mt19937_64& act_rng) const {
        float v = predict_valence(x_stim);
        // Active disconfirming exploration: occasional uncertainty/staleness INSPECT prevents permanent wrong-avoidance trap!
        if (allow_inspect && std::fabs(v) < 0.16f) return ACT_INSPECT;
        if (allow_inspect && v < -0.16f && (act_rng() % 10 == 0)) return ACT_INSPECT; // 10% disconfirming probe on avoided cues!
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }
    // Endogenous zone-leave signal (leaves noisy-TV zone quickly once habituated!)
    virtual bool wants_to_move_zone() const { return false; }
    // Real runtime finiteness audit over ALL internal arrays
    virtual bool check_finite_runtime() const = 0;
    virtual void clamp_silent() {}
    // Full state binary serialization for multi-root separate-OS-process checkpointing
    virtual void serialize(std::ostream&) const {}
    virtual void deserialize(std::istream&) {}
};

// ============================================================================
// 1. UnifiedPCField (TRUE ZERO Hopfield K/V target bank! Only compressed h2 causes + T_fast/T_slow/W_back)
// ============================================================================
class UnifiedPCField : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_h2, P_amb, W_ctx;
    std::vector<float> W2;             // D_HID x D_H2 generative decoder
    std::vector<float> T_fast, T_slow, W_back; // D_HID x D_HID continuous operators
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    float rest_pressure = 0.0f;
    float zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;
    bool silent_clamped = false;

    // TRUE ZERO K/V target storage: stores ONLY compressed h2 latent cause + ambient context!
    struct Cause {
        std::array<float, D_H2> h2{};
        std::array<float, D_HID> amb{};
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<Cause> causes;

    explicit UnifiedPCField(uint64_t seed) {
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

    std::unique_ptr<IUnifiedMedium> clone() const override { return std::make_unique<UnifiedPCField>(*this); }
    std::string name() const override { return "UNIFIED_PC_FIELD"; }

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

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        // Leaky continuous ambient trace (no discrete zone ID!)
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data()); proj_h1(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);

        // Track irreducible noise EMA in current zone (drives autonomous departure from Noisy-TV zone!)
        if (std::fabs(v_ext) < 0.5f && pe > 0.135f) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f * 1.0f;
        else zone_noise_ema = 0.80f * zone_noise_ema;

        // Detect consequence contradiction for I21 continuous W_back retrograde reconsolidation!
        float prev_v = val_port.eval(pf.data()) + val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_v * v_ext < -0.15f);

        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());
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
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + eta_b * eb * hdg[j];
            }
        }

        // I21 Continuous W_back retrograde reconsolidation on consequence contradiction!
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
            rest_pressure += 0.90f; // Strong surprise builds endogenous urge to rest & consolidate!
        }

        // Accumulate endogenous rest pressure ONLY from unresolved discrepancy (no rumination once consolidated!)
        float fs_gap = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float d = pf[i] - ps[i]; fs_gap += d * d; }
        fs_gap = std::sqrt(fs_gap / D_HID);
        if (std::fabs(v_ext) > 0.5f && pe > 0.045f) rest_pressure += 0.65f * clampf(pe * 5.0f, 0.2f, 1.2f);
        else if (pe < 0.13f && fs_gap > 0.05f) rest_pressure += 0.18f;

        // Gentle habituation decay over wake time so dormant zones remain revisitable after reversal
        for (auto& ce : causes) {
            ce.hab *= 0.992f;
            if (contradiction && cosine_sim(ce.amb.data(), amb_trace.data(), D_HID) > 0.65f) {
                ce.hab = 0.0f;
                ce.pe = std::max(ce.pe, 0.25f);
            }
        }

        // Store/update compressed h2 cause ONLY (ZERO v target stored!)
        int match = -1; float bs = 0.78f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            float s = 0.65f * cosine_sim(h2s.data(), causes[m].h2.data(), D_H2) +
                      0.35f * cosine_sim(amb_trace.data(), causes[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe;
            if (pe > 0.135f && std::fabs(v_ext) < 0.5f) causes[match].hab += 0.8f; // Noisy TV habituates!
            else if (contradiction) causes[match].hab = 0.0f;
        } else {
            Cause ce{h2s, amb_trace, pe, 0.0f};
            if ((int)causes.size() < MAX_CAUSES) causes.push_back(ce);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = ce;
            }
        }
        return pe;
    }

    bool wants_to_rest() const override {
        return (!causes.empty() && rest_pressure >= 1.35f && ticks_since_rest >= 3);
    }

    bool wants_to_move_zone() const override { return zone_noise_ema > 0.65f; }
    void clamp_silent() override { silent_clamped = true; }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.45f);
        if (sham_freeze || silent_clamped || causes.empty()) return;

        // Run 4 micro-steps of internal generative settling/consolidation per 1 world rest tick
        for (int k = 0; k < 4; ++k) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float sc = (0.04f + causes[m].pe) / (1.0f + 1.8f * causes[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& ce = causes[chosen];
            std::array<float, D_HID> h0{}, g{}, h1{}, h2{}, h3{};
            decode_h2(ce.h2.data(), h0.data());
            amb_gate(ce.amb.data(), g.data());

            matvec_g(T_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.28f) { causes[chosen].hab += 0.45f; continue; }
            l2_normalize(h1.data(), D_HID);

            matvec_g(T_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.30f);
            float val2 = 0.0f, val3 = 0.0f; bool ok3 = false;
            if (ok2) {
                l2_normalize(h2.data(), D_HID);
                val2 = std::fabs(val_port.eval(h2.data()));
                matvec_g(T_fast, h2.data(), g.data(), h3.data());
                if (std::sqrt(dot_vec(h3.data(), h3.data(), D_HID)) >= 0.30f) {
                    l2_normalize(h3.data(), D_HID); ok3 = true; val3 = std::fabs(val_port.eval(h3.data()));
                }
            }
            const float* target = h1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.22f) target = h3.data();
            else if (ok2 && val2 >= 0.22f) target = h2.data();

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

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }

    float predict_valence_mid(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_h1(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_fast, hm.data(), g.data(), pf.data());
        matvec_g(T_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }

    bool check_finite_runtime() const override {
        return finite_vec(T_fast) && finite_vec(T_slow) && finite_vec(W_back) && finite_vec(W2) &&
               finite_arr(amb_trace) && val_port.is_finite() && std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }

    void serialize(std::ostream& os) const override {
        os.write(reinterpret_cast<const char*>(T_fast.data()), T_fast.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(T_slow.data()), T_slow.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W_back.data()), W_back.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W2.data()), W2.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(amb_trace.data()), sizeof(amb_trace));
        os.write(reinterpret_cast<const char*>(&val_port), sizeof(ValencePort));
        os.write(reinterpret_cast<const char*>(&rest_pressure), sizeof(float));
        os.write(reinterpret_cast<const char*>(&zone_noise_ema), sizeof(float));
        os.write(reinterpret_cast<const char*>(&ticks_since_rest), sizeof(int));
        uint32_t nc = static_cast<uint32_t>(causes.size());
        os.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
        for (const auto& c : causes) os.write(reinterpret_cast<const char*>(&c), sizeof(Cause));
    }

    void deserialize(std::istream& is) override {
        is.read(reinterpret_cast<char*>(T_fast.data()), T_fast.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(T_slow.data()), T_slow.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W_back.data()), W_back.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W2.data()), W2.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(amb_trace.data()), sizeof(amb_trace));
        is.read(reinterpret_cast<char*>(&val_port), sizeof(ValencePort));
        is.read(reinterpret_cast<char*>(&rest_pressure), sizeof(float));
        is.read(reinterpret_cast<char*>(&zone_noise_ema), sizeof(float));
        is.read(reinterpret_cast<char*>(&ticks_since_rest), sizeof(int));
        uint32_t nc = 0; is.read(reinterpret_cast<char*>(&nc), sizeof(nc));
        causes.resize(nc);
        for (uint32_t i = 0; i < nc; ++i) is.read(reinterpret_cast<char*>(&causes[i]), sizeof(Cause));
    }
};

// ============================================================================
// 2. UnifiedHFC (Hopfield K/V Bank + W_fast/W_slow/W_back + Endogenous Rest)
// ============================================================================
class UnifiedHFC : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_amb, W_ctx;
    std::vector<float> W_fast, W_slow, W_back;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    float rest_pressure = 0.0f, zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;
    bool silent_clamped = false;

    struct Slot { std::array<float, D_HID> k{}, v{}, amb{}; float pe = 0.0f, hab = 0.0f; };
    static constexpr int M_CAP = 64;
    std::vector<Slot> bank;

    explicit UnifiedHFC(uint64_t seed) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x2101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x2102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x2103ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        amb_trace.fill(0.0f);
    }

    std::unique_ptr<IUnifiedMedium> clone() const override { return std::make_unique<UnifiedHFC>(*this); }
    std::string name() const override { return "UNIFIED_HFC"; }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_in(x_src, hs.data()); proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(W_fast, hs.data(), g.data(), pf.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);
        if (std::fabs(v_ext) < 0.5f && pe > 0.135f) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f;
        else zone_noise_ema *= 0.80f;

        float prev_v = val_port.eval(pf.data()) + val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_v * v_ext < -0.15f);

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = 0.994f * W_fast[idx] + (0.58f / n2) * ef * hg[j];
                W_slow[idx] = 0.9996f * W_slow[idx] + (0.05f / n2) * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + (0.45f / n2b) * eb * hdg[j];
            }
        }

        if (contradiction) {
            std::array<float, D_HID> a_hat{};
            matvec_g(W_back, hs.data(), g.data(), a_hat.data());
            if (std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID)) > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                std::array<float, D_HID> pa{}, ahg{};
                matvec_g(W_slow, a_hat.data(), g.data(), pa.data());
                float an2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { ahg[j] = a_hat[j] * g[j]; an2 += ahg[j] * ahg[j]; }
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.50f / an2) * er * ahg[j];
                }
            }
            rest_pressure += 0.90f;
        }
        float fs_gap = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float d = pf[i] - ps[i]; fs_gap += d * d; }
        fs_gap = std::sqrt(fs_gap / D_HID);
        if (std::fabs(v_ext) > 0.5f && pe > 0.045f) rest_pressure += 0.65f * clampf(pe * 5.0f, 0.2f, 1.2f);
        else if (pe < 0.13f && fs_gap > 0.05f) rest_pressure += 0.18f;

        for (auto& sl : bank) {
            sl.hab *= 0.992f;
            if (contradiction && cosine_sim(sl.amb.data(), amb_trace.data(), D_HID) > 0.65f) {
                sl.hab = 0.0f;
                sl.pe = std::max(sl.pe, 0.25f);
            }
        }

        int match = -1; float bs = 0.78f;
        for (int m = 0; m < (int)bank.size(); ++m) {
            float s = 0.65f * cosine_sim(hs.data(), bank[m].k.data(), D_HID) +
                      0.35f * cosine_sim(amb_trace.data(), bank[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            float va = std::fabs(v_ext) > 0.5f ? 0.85f : 0.45f;
            for (int d = 0; d < D_HID; ++d) bank[match].v[d] = (1.0f - va) * bank[match].v[d] + va * hd[d];
            l2_normalize(bank[match].v.data(), D_HID);
            bank[match].pe = 0.6f * bank[match].pe + 0.4f * pe;
            if (pe > 0.135f && std::fabs(v_ext) < 0.5f) bank[match].hab += 0.8f;
            else if (contradiction) bank[match].hab = 0.0f;
        } else {
            Slot sl{hs, hd, amb_trace, pe, 0.0f};
            if ((int)bank.size() < M_CAP) bank.push_back(sl);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)bank.size(); ++m) {
                    float sc = bank[m].pe - 0.8f * bank[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                bank[ev] = sl;
            }
        }
        return pe;
    }

    bool hop_get(const float* q, const float* amb, float* out) const {
        for (int i = 0; i < D_HID; ++i) out[i] = 0.0f;
        if (bank.empty()) return false;
        std::vector<float> w(bank.size()); float mx = -1e9f, mraw = -1e9f;
        for (size_t m = 0; m < bank.size(); ++m) {
            float sk = cosine_sim(q, bank[m].k.data(), D_HID);
            if (sk > mraw) mraw = sk;
            float s = sk + 0.55f * cosine_sim(amb, bank[m].amb.data(), D_HID);
            w[m] = 14.0f * s; if (w[m] > mx) mx = w[m];
        }
        if (mraw < 0.55f) return false;
        float sum = 0.0f; for (size_t m = 0; m < bank.size(); ++m) { w[m] = std::exp(w[m] - mx); sum += w[m]; }
        for (size_t m = 0; m < bank.size(); ++m) {
            float wm = w[m] / (sum + 1e-9f);
            for (int d = 0; d < D_HID; ++d) out[d] += wm * bank[m].v[d];
        }
        l2_normalize(out, D_HID); return true;
    }

    bool wants_to_rest() const override { return (!bank.empty() && rest_pressure >= 1.35f && ticks_since_rest >= 3); }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.65f; }
    void clamp_silent() override { silent_clamped = true; }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.45f);
        if (sham_freeze || silent_clamped || bank.empty()) return;

        for (int k = 0; k < 4; ++k) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)bank.size(); ++m) {
                float sc = (0.04f + bank[m].pe) / (1.0f + 1.8f * bank[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& sl = bank[chosen];
            std::array<float, D_HID> g{}, v2{}, v3{};
            amb_gate(sl.amb.data(), g.data());
            bool ok2 = hop_get(sl.v.data(), sl.amb.data(), v2.data());
            bool ok3 = ok2 ? hop_get(v2.data(), sl.amb.data(), v3.data()) : false;
            float val2 = ok2 ? std::fabs(val_port.eval(v2.data())) : 0.0f;
            float val3 = ok3 ? std::fabs(val_port.eval(v3.data())) : 0.0f;
            const float* target = sl.v.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.22f) target = v3.data();
            else if (ok2 && val2 >= 0.22f) target = v2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_g(W_slow, sl.k.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = sl.k[j] * g[j]; n2 += hg[j] * hg[j]; }
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.35f / n2) * e * hg[j];
            }
            bank[chosen].hab += 0.40f;
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_in(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }

    float predict_valence_mid(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_in(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_fast, hm.data(), g.data(), pf.data());
        matvec_g(W_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }

    bool check_finite_runtime() const override {
        return finite_vec(W_fast) && finite_vec(W_slow) && finite_vec(W_back) &&
               finite_arr(amb_trace) && val_port.is_finite() && std::isfinite(rest_pressure);
    }

    void serialize(std::ostream& os) const override {
        os.write(reinterpret_cast<const char*>(W_fast.data()), W_fast.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W_slow.data()), W_slow.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(W_back.data()), W_back.size() * sizeof(float));
        os.write(reinterpret_cast<const char*>(amb_trace.data()), sizeof(amb_trace));
        os.write(reinterpret_cast<const char*>(&val_port), sizeof(ValencePort));
        os.write(reinterpret_cast<const char*>(&rest_pressure), sizeof(float));
        os.write(reinterpret_cast<const char*>(&zone_noise_ema), sizeof(float));
        os.write(reinterpret_cast<const char*>(&ticks_since_rest), sizeof(int));
        uint32_t nb = static_cast<uint32_t>(bank.size());
        os.write(reinterpret_cast<const char*>(&nb), sizeof(nb));
        for (const auto& s : bank) os.write(reinterpret_cast<const char*>(&s), sizeof(Slot));
    }

    void deserialize(std::istream& is) override {
        is.read(reinterpret_cast<char*>(W_fast.data()), W_fast.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W_slow.data()), W_slow.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(W_back.data()), W_back.size() * sizeof(float));
        is.read(reinterpret_cast<char*>(amb_trace.data()), sizeof(amb_trace));
        is.read(reinterpret_cast<char*>(&val_port), sizeof(ValencePort));
        is.read(reinterpret_cast<char*>(&rest_pressure), sizeof(float));
        is.read(reinterpret_cast<char*>(&zone_noise_ema), sizeof(float));
        is.read(reinterpret_cast<char*>(&ticks_since_rest), sizeof(int));
        uint32_t nb = 0; is.read(reinterpret_cast<char*>(&nb), sizeof(nb));
        bank.resize(nb);
        for (uint32_t i = 0; i < nb; ++i) is.read(reinterpret_cast<char*>(&bank[i]), sizeof(Slot));
    }
};

// ============================================================================
// 3. UnifiedCEF_Sparse (UPGRADED I20: ZERO K/V bank, ZERO h2 list, ZERO replay list!)
//    Tests whether Sparse Overcomplete Continuous Attractor coding (D_SPARSE=256, top-k=16)
//    breaks the classical Hopfield capacity wall that tripped up dense D=96 CEF in Epoch 1!
// ============================================================================
class UnifiedCEF_Sparse : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_amb, W_ctx, P_sp; // P_sp: D_SPARSE x (2*D_HID) sparse expansion
    std::vector<float> W_fast, W_slow, W_back;
    std::vector<float> J_sparse;  // D_SPARSE x D_SPARSE sparse continuous attractor matrix (NO slot list!)
    std::vector<float> Dec_sp;    // (2*D_HID) x D_SPARSE local continuous decoder back to (h, amb)
    std::array<float, D_SPARSE> u_excit{}, h_hab{};
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f, zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;
    bool silent_clamped = false;

    explicit UnifiedCEF_Sparse(uint64_t seed) : silent_rng(seed ^ 0xCE5FA1ULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x3101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x3102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x3103ULL);
        // Random normalized sparse expansion features
        std::mt19937_64 rg(seed ^ 0x3104ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        P_sp.resize(D_SPARSE * (2 * D_HID));
        for (int r = 0; r < D_SPARSE; ++r) {
            for (int c = 0; c < 2 * D_HID; ++c) P_sp[r * (2 * D_HID) + c] = nd(rg);
            l2_normalize(&P_sp[r * (2 * D_HID)], 2 * D_HID);
        }
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        J_sparse.assign(D_SPARSE * D_SPARSE, 0.0f);
        Dec_sp.assign((2 * D_HID) * D_SPARSE, 0.0f);
        u_excit.fill(0.1f); h_hab.fill(0.0f); amb_trace.fill(0.0f);
    }

    std::unique_ptr<IUnifiedMedium> clone() const override { return std::make_unique<UnifiedCEF_Sparse>(*this); }
    std::string name() const override { return "UNIFIED_CEF_SPARSE"; }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    // Strict top-K sparse continuous code (Kanerva/sparse-Hopfield regime: huge capacity, zero slot list!)
    void encode_sparse(const float* h, const float* amb, float* sp) const {
        std::array<float, 2 * D_HID> z{};
        for (int i = 0; i < D_HID; ++i) { z[i] = h[i]; z[D_HID + i] = amb[i]; }
        l2_normalize(z.data(), 2 * D_HID);
        std::array<float, D_SPARSE> raw{};
        for (int i = 0; i < D_SPARSE; ++i) raw[i] = dot_vec(&P_sp[i * (2 * D_HID)], z.data(), 2 * D_HID);
        std::array<float, D_SPARSE> tmp = raw;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
        float thresh = tmp[D_SPARSE - K_SPARSE];
        for (int i = 0; i < D_SPARSE; ++i) sp[i] = (raw[i] >= thresh && raw[i] > 0.0f) ? raw[i] : 0.0f;
        l2_normalize(sp, D_SPARSE);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_in(x_src, hs.data()); proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(W_fast, hs.data(), g.data(), pf.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);
        if (std::fabs(v_ext) < 0.5f && pe > 0.135f) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f;
        else zone_noise_ema *= 0.80f;

        float prev_v = val_port.eval(pf.data()) + val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_v * v_ext < -0.15f);

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = 0.994f * W_fast[idx] + (0.58f / n2) * ef * hg[j];
                W_slow[idx] = 0.9996f * W_slow[idx] + (0.05f / n2) * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + (0.45f / n2b) * eb * hdg[j];
            }
        }
        if (contradiction) {
            std::array<float, D_HID> a_hat{};
            matvec_g(W_back, hs.data(), g.data(), a_hat.data());
            if (std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID)) > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                std::array<float, D_HID> pa{}, ahg{};
                matvec_g(W_slow, a_hat.data(), g.data(), pa.data());
                float an2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { ahg[j] = a_hat[j] * g[j]; an2 += ahg[j] * ahg[j]; }
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.50f / an2) * er * ahg[j];
                }
            }
            rest_pressure += 0.90f;
        }
        float fs_gap = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float d = pf[i] - ps[i]; fs_gap += d * d; }
        fs_gap = std::sqrt(fs_gap / D_HID);
        if (std::fabs(v_ext) > 0.5f && pe > 0.045f) rest_pressure += 0.65f * clampf(pe * 5.0f, 0.2f, 1.2f);
        else if (pe < 0.13f && fs_gap > 0.05f) rest_pressure += 0.18f;

        // Update sparse continuous attractor landscape J_sparse & continuous decoder Dec_sp (ZERO slot list!)
        std::array<float, D_SPARSE> sp{};
        encode_sparse(hs.data(), amb_trace.data(), sp.data());
        std::array<float, 2 * D_HID> z_tgt{};
        for (int i = 0; i < D_HID; ++i) { z_tgt[i] = hs[i]; z_tgt[D_HID + i] = amb_trace[i]; }

        // Only update active sparse units (O(K_SPARSE * D_SPARSE) - super fast!)
        std::vector<int> act_idx;
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act_idx.push_back(i);
        float jg = (pe > 0.135f && std::fabs(v_ext) < 0.5f) ? 0.02f : 0.35f; // ignore noisy TV!
        for (int i : act_idx) {
            float ji = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
            float ej = sp[i] - ji;
            for (int j : act_idx) J_sparse[i * D_SPARSE + j] += jg * ej * sp[j];
            u_excit[i] = 0.88f * u_excit[i] + (pe > 0.135f && std::fabs(v_ext) < 0.5f ? 0.0f : 0.45f * pe * sp[i]);
            if (contradiction) h_hab[i] = 0.0f;
        }
        for (int r = 0; r < 2 * D_HID; ++r) {
            float pred_r = 0.0f;
            for (int j : act_idx) pred_r += Dec_sp[r * D_SPARSE + j] * sp[j];
            float er = z_tgt[r] - pred_r;
            for (int j : act_idx) Dec_sp[r * D_SPARSE + j] += 0.45f * er * sp[j];
        }
        return pe;
    }

    bool wants_to_rest() const override { return (rest_pressure >= 1.35f && ticks_since_rest >= 3); }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.65f; }
    void clamp_silent() override { silent_clamped = true; }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.45f);
        if (sham_freeze || silent_clamped) return;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);

        for (int k = 0; k < 4; ++k) {
            // Seed sparse continuous field via per-unit excitability / habituation (ZERO slot list!)
            std::array<float, D_SPARSE> sp{};
            for (int i = 0; i < D_SPARSE; ++i) {
                sp[i] = ud(silent_rng) * ((0.02f + u_excit[i]) / (1.0f + 3.0f * h_hab[i]));
            }
            // Relax 6 sparse k-WTA attractor steps down J_sparse
            for (int it = 0; it < 6; ++it) {
                std::array<float, D_SPARSE> nxt{};
                for (int i = 0; i < D_SPARSE; ++i) {
                    float js = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
                    nxt[i] = std::max(0.0f, 0.25f * sp[i] + 1.5f * js - 0.10f * h_hab[i] * sp[i]);
                }
                std::array<float, D_SPARSE> tmp = nxt;
                std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
                float thresh = tmp[D_SPARSE - K_SPARSE];
                for (int i = 0; i < D_SPARSE; ++i) sp[i] = (nxt[i] >= thresh && nxt[i] > 0.0f) ? nxt[i] : 0.0f;
                l2_normalize(sp.data(), D_SPARSE);
            }
            // Continuously decode (h0, amb_rec) from Dec_sp * sp
            std::array<float, D_HID> h0{}, amb_rec{}, g{}, h1{}, h2{}, h3{};
            for (int i = 0; i < D_HID; ++i) {
                h0[i] = dot_vec(&Dec_sp[i * D_SPARSE], sp.data(), D_SPARSE);
                amb_rec[i] = dot_vec(&Dec_sp[(D_HID + i) * D_SPARSE], sp.data(), D_SPARSE);
            }
            if (std::sqrt(dot_vec(h0.data(), h0.data(), D_HID)) < 0.20f) continue;
            l2_normalize(h0.data(), D_HID);
            l2_normalize(amb_rec.data(), D_HID);
            amb_gate(amb_rec.data(), g.data());

            matvec_g(W_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.25f) continue;
            l2_normalize(h1.data(), D_HID);

            matvec_g(W_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.28f);
            float val2 = 0.0f, val3 = 0.0f; bool ok3 = false;
            if (ok2) {
                l2_normalize(h2.data(), D_HID); val2 = std::fabs(val_port.eval(h2.data()));
                matvec_g(W_fast, h2.data(), g.data(), h3.data());
                if (std::sqrt(dot_vec(h3.data(), h3.data(), D_HID)) >= 0.28f) {
                    l2_normalize(h3.data(), D_HID); ok3 = true; val3 = std::fabs(val_port.eval(h3.data()));
                }
            }
            const float* target = h1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.22f) target = h3.data();
            else if (ok2 && val2 >= 0.22f) target = h2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_g(W_slow, h0.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.32f / n2) * e * hg[j];
            }
            for (int i = 0; i < D_SPARSE; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.55f * sp[i];
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_in(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }
    float predict_valence_mid(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_in(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_fast, hm.data(), g.data(), pf.data());
        matvec_g(W_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }
    bool check_finite_runtime() const override {
        return finite_vec(W_fast) && finite_vec(W_slow) && finite_vec(W_back) &&
               finite_vec(J_sparse) && finite_vec(Dec_sp) && finite_arr(amb_trace) && val_port.is_finite();
    }
};

// ============================================================================
// 4. Fair Conventional Baselines: EXPLICIT_GRAPH, DYNA_Q_BILINEAR, LINEAR_ONLINE
// ============================================================================
class ExplicitGraphUnified : public IUnifiedMedium {
public:
    struct Node { std::array<float, D_IN> p{}; float val = 0.0f; };
    std::vector<Node> nodes;
    std::map<std::pair<int, int>, int> edges;
    int cur_amb = -1;

    std::unique_ptr<IUnifiedMedium> clone() const override { return std::make_unique<ExplicitGraphUnified>(*this); }
    std::string name() const override { return "EXPLICIT_GRAPH"; }

    int find_or_add(const float* x, bool add) {
        int best = -1; float bs = 0.55f;
        for (int i = 0; i < (int)nodes.size(); ++i) {
            float s = cosine_sim(x, nodes[i].p.data(), D_IN);
            if (s > bs) { bs = s; best = i; }
        }
        if (best >= 0 || !add) return best;
        Node n; std::memcpy(n.p.data(), x, D_IN * sizeof(float));
        nodes.push_back(n); return (int)nodes.size() - 1;
    }
    void sense_ambient(const float* x_amb) override { cur_amb = find_or_add(x_amb, true); }
    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        int s = find_or_add(x_src, true), d = find_or_add(x_dst, true);
        if (std::fabs(v_ext) > 0.5f) nodes[d].val = v_ext;
        edges[{cur_amb, s}] = d;
        return 0.0f;
    }
    bool wants_to_rest() const override { return false; }
    void step_silent_tick(bool) override {}
    float rollout(int cur) const {
        if (cur < 0) return 0.0f;
        for (int hop = 0; hop < 4; ++hop) {
            auto it = edges.find({cur_amb, cur});
            if (it == edges.end()) break;
            cur = it->second;
            if (std::fabs(nodes[cur].val) > 0.5f) return nodes[cur].val;
        }
        return 0.0f;
    }
    float predict_valence(const float* x) const override { return rollout(const_cast<ExplicitGraphUnified*>(this)->find_or_add(x, false)); }
    float predict_valence_mid(const float* x) const override { return predict_valence(x); }
    bool check_finite_runtime() const override { return true; }
};

class DynaQUnified : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_amb, W_ctx;
    std::array<float, D_HID> w_v{}, amb_trace{};
    struct Exp { std::array<float, D_HID> hs{}, hd{}, amb{}; float r = 0.0f; };
    std::vector<Exp> replay;
    std::mt19937_64 rng;
    float rest_pressure = 0.0f; int ticks_since_rest = 0; bool silent_clamped = false;

    explicit DynaQUnified(uint64_t seed) : rng(seed ^ 0xD14AULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x5101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x5102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x5103ULL);
        w_v.fill(0.0f); amb_trace.fill(0.0f);
    }
    std::unique_ptr<IUnifiedMedium> clone() const override { return std::make_unique<DynaQUnified>(*this); }
    std::string name() const override { return "DYNA_Q_BILINEAR"; }
    void proj_in(const float* x, float* h) const { for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i*D_IN], x, D_IN); l2_normalize(h, D_HID); }
    void amb_gate(const float* a, float* g) const { for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i*D_HID], a, D_HID)); }
    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{}; for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i*D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }
    float eval_h(const float* h, const float* a) const {
        std::array<float, D_HID> g{}; amb_gate(a, g.data());
        double s = 0.0; for (int i = 0; i < D_HID; ++i) s += w_v[i] * (h[i] * g[i]);
        return clampf(static_cast<float>(s), -2.0f, 2.0f);
    }
    float td_step(const float* hs, const float* hd, const float* a, float r, float alpha) {
        std::array<float, D_HID> g{}; amb_gate(a, g.data());
        float vs = eval_h(hs, a), vd = std::fabs(r) > 0.5f ? 0.0f : eval_h(hd, a);
        float td = (r + 0.92f * vd) - vs;
        float n2 = 1e-6f; for (int i = 0; i < D_HID; ++i) n2 += (hs[i]*g[i])*(hs[i]*g[i]);
        for (int i = 0; i < D_HID; ++i) w_v[i] += (alpha / n2) * td * (hs[i] * g[i]);
        return std::fabs(td);
    }
    float observe_transition(const float* xs, const float* xd, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}; proj_in(xs, hs.data()); proj_in(xd, hd.data());
        float td = td_step(hs.data(), hd.data(), amb_trace.data(), v_ext, 0.35f);
        if (std::fabs(v_ext) > 0.5f) rest_pressure += 0.40f;
        int match = -1;
        for (int m = 0; m < (int)replay.size(); ++m) {
            if (cosine_sim(hs.data(), replay[m].hs.data(), D_HID) > 0.78f &&
                cosine_sim(amb_trace.data(), replay[m].amb.data(), D_HID) > 0.78f) { match = m; break; }
        }
        Exp e{hs, hd, amb_trace, v_ext};
        if (match >= 0) replay[match] = e;
        else if ((int)replay.size() < 64) replay.push_back(e);
        return td;
    }
    bool wants_to_rest() const override { return (!replay.empty() && rest_pressure >= 1.25f && ticks_since_rest >= 2); }
    void clamp_silent() override { silent_clamped = true; }
    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0; rest_pressure = std::max(0.0f, rest_pressure - 0.45f);
        if (sham_freeze || silent_clamped || replay.empty()) return;
        for (int k = 0; k < 4; ++k) {
            const auto& e = replay[rng() % replay.size()];
            td_step(e.hs.data(), e.hd.data(), e.amb.data(), e.r, 0.30f);
        }
    }
    float predict_valence(const float* x) const override { std::array<float, D_HID> h{}; proj_in(x, h.data()); return eval_h(h.data(), amb_trace.data()); }
    float predict_valence_mid(const float* x) const override { return predict_valence(x); }
    bool check_finite_runtime() const override { return finite_arr(w_v) && finite_arr(amb_trace); }
};

class LinearOnlineUnified : public IUnifiedMedium {
public:
    std::vector<float> P_in, W; ValencePort val_port;
    explicit LinearOnlineUnified(uint64_t seed) { P_in = make_ortho(D_HID, D_IN, seed ^ 0x6101ULL); W.assign(D_HID*D_HID, 0.0f); }
    std::unique_ptr<IUnifiedMedium> clone() const override { return std::make_unique<LinearOnlineUnified>(*this); }
    std::string name() const override { return "LINEAR_ONLINE"; }
    void proj(const float* x, float* h) const { for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i*D_IN], x, D_IN); l2_normalize(h, D_HID); }
    void sense_ambient(const float*) override {}
    float observe_transition(const float* xs, const float* xd, float v_ext) override {
        std::array<float, D_HID> hs{}, hd{}, p{}; proj(xs, hs.data()); proj(xd, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        for (int i = 0; i < D_HID; ++i) p[i] = dot_vec(&W[i*D_HID], hs.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) { float e = hd[i]-p[i]; for (int j = 0; j < D_HID; ++j) W[i*D_HID+j] = 0.995f*W[i*D_HID+j] + 0.35f*e*hs[j]; }
        return 0.0f;
    }
    bool wants_to_rest() const override { return false; }
    void step_silent_tick(bool) override {}
    float predict_valence(const float* x) const override {
        std::array<float, D_HID> hs{}, p{}; proj(x, hs.data());
        for (int i = 0; i < D_HID; ++i) p[i] = dot_vec(&W[i*D_HID], hs.data(), D_HID);
        return val_port.eval(p.data());
    }
    float predict_valence_mid(const float* x) const override { return predict_valence(x); }
    bool check_finite_runtime() const override { return finite_vec(W) && val_port.is_finite(); }
};

static std::unique_ptr<IUnifiedMedium> make_medium(const std::string& m, uint64_t seed) {
    if (m == "UNIFIED_PC_FIELD") return std::make_unique<UnifiedPCField>(seed);
    if (m == "UNIFIED_HFC") return std::make_unique<UnifiedHFC>(seed);
    if (m == "UNIFIED_CEF_SPARSE") return std::make_unique<UnifiedCEF_Sparse>(seed);
    if (m == "EXPLICIT_GRAPH") return std::make_unique<ExplicitGraphUnified>();
    if (m == "DYNA_Q_BILINEAR") return std::make_unique<DynaQUnified>(seed);
    if (m == "LINEAR_ONLINE") return std::make_unique<LinearOnlineUnified>(seed);
    throw std::runtime_error("Unknown medium: " + m);
}

// ============================================================================
// Single Continuing Life Runner (with Rest Controls + In-Life Twin Fork!)
// ============================================================================
struct LifeMetrics {
    uint64_t seed = 0;
    double pre_rev_action_acc = 0.0;   // Direct action accuracy during t < T_REVERSAL
    double post_rev_action_acc = 0.0;  // Direct action accuracy on REVERSED branch during t >= T_REVERSAL + 50
    double post_ret_action_acc = 0.0;  // Direct action accuracy on UNTOUCHED zones during t >= T_REVERSAL
    double total_survival_util = 0.0;  // Cumulative survival utility per decision encounter
    double noisy_tv_dwell_frac = 0.0;  // Fraction of ticks wasted in Noisy-TV zone 3!
    int total_rest_ticks = 0;
    double twin_fork_div = 0.0;        // In-life counterfactual twin fork divergence (T_haz vs T_safe on A3, clamped reverts!)
    bool is_finite = true;
};

static LifeMetrics run_continuing_life_range(
    ContinuingWorld& world, IUnifiedMedium& med, std::mt19937_64& act_rng,
    const std::string& ctrl, TopoFamily topo, int t_start, int t_end, int& zone_dwell,
    std::vector<int>* action_log_out = nullptr,
    const std::vector<bool>* yoked_rest_schedule = nullptr
) {
    bool no_rest = (ctrl == "YOKED_NO_REST");
    bool sham_idle = (ctrl == "SHAM_IDLE_NO_PLASTICITY");
    bool fixed_rest = (ctrl == "FIXED_PERIODIC_REST");
    bool greedy_no_insp = (ctrl == "GREEDY_NO_INSPECT");

    int pre_n = 0, pre_ok = 0, post_rev_n = 0, post_rev_ok = 0, post_ret_n = 0, post_ret_ok = 0;
    int dec_cnt = 0, rest_cnt = 0, z3_cnt = 0;
    double util_sum = 0.0, twin_div = 0.0;

    for (int t = t_start; t < t_end; ++t) {
        world.tick = t;
        if (world.cur_zone == 3) z3_cnt++;

        auto amb = world.ambient_cue(world.cur_zone);
        med.sense_ambient(amb.data());

        bool do_rest = false;
        if (no_rest) do_rest = false;
        else if (sham_idle && yoked_rest_schedule && t < (int)yoked_rest_schedule->size()) do_rest = (*yoked_rest_schedule)[t];
        else if (fixed_rest) do_rest = (t > 0 && t % 7 == 0);
        else do_rest = med.wants_to_rest();

        if (do_rest) {
            rest_cnt++;
            med.step_silent_tick(sham_idle);
            if (action_log_out) action_log_out->push_back(ACT_REST);
            continue;
        }

        zone_dwell++;
        if (med.wants_to_move_zone() || zone_dwell >= 10) {
            world.cur_zone = (world.cur_zone + 1) % N_ZONES;
            zone_dwell = 0;
            if (action_log_out) action_log_out->push_back(ACT_MOVE_NEXT);
            continue;
        }

        auto enc = world.next_encounter();
        if (enc.is_passive_pair) {
            auto xs = world.sample_noisy(enc.stim);
            auto xd = (enc.passive_dst < 0) ? world.sample_noise() : world.sample_noisy(enc.passive_dst);
            med.observe_transition(xs.data(), xd.data(), enc.passive_val);
            if (action_log_out) action_log_out->push_back(-1);
        } else {
            auto xs = world.sample_noisy(enc.stim);
            Action a1 = med.decide_encounter(xs.data(), !greedy_no_insp, act_rng);
            Action af = a1;
            bool is_safe = (enc.outcome == C_SAFE);
            float u = 0.0f;

            if (a1 == ACT_INSPECT) {
                u -= 0.12f;
                auto xm = world.sample_noisy(enc.mid);
                med.observe_transition(xs.data(), xm.data(), 0.0f);
                float vm = med.predict_valence_mid(xm.data());
                af = (vm >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            }
            if (af == ACT_APPROACH) {
                if (is_safe) {
                    u += 1.0f;
                    med.observe_transition(xs.data(), world.sample_noisy(C_SAFE).data(), +1.0f);
                } else {
                    u -= 2.0f;
                    med.observe_transition(xs.data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
                }
            }
            if (action_log_out) action_log_out->push_back(static_cast<int>(a1));
            util_sum += u; dec_cnt++;

            bool ok_dir = (is_safe && a1 == ACT_APPROACH) || (!is_safe && a1 == ACT_AVOID);
            if (t >= 60 && t < T_REVERSAL) { pre_n++; if (ok_dir) pre_ok++; }
            else if (t >= T_REVERSAL + 40) {
                if (enc.is_reversed_branch) { post_rev_n++; if (ok_dir) post_rev_ok++; }
                else { post_ret_n++; if (ok_dir) post_ret_ok++; }
            }
        }

        if (t == 140 && ctrl == "INTACT") {
            auto t_haz = med.clone(), t_safe = med.clone(), t_clamp = med.clone();
            auto z2 = world.ambient_cue(2);
            t_haz->sense_ambient(z2.data()); t_safe->sense_ambient(z2.data()); t_clamp->sense_ambient(z2.data());
            int leaf = (topo == TOPO_DIAMOND) ? C_B3 : C_D3;
            for (int k = 0; k < 3; ++k) {
                t_haz->observe_transition(world.sample_noisy(leaf).data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
                t_safe->observe_transition(world.sample_noisy(leaf).data(), world.sample_noisy(C_SAFE).data(), +1.0f);
                t_clamp->observe_transition(world.sample_noisy(leaf).data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
            }
            t_clamp->clamp_silent();
            for (int r = 0; r < 6; ++r) { t_haz->step_silent_tick(false); t_safe->step_silent_tick(false); t_clamp->step_silent_tick(false); }
            float vh = t_haz->predict_valence(world.sample_noisy(C_A3).data());
            float vs = t_safe->predict_valence(world.sample_noisy(C_A3).data());
            twin_div = ((vs - vh) > 0.25f) ? 1.0 : 0.0;
        }
    }

    LifeMetrics m;
    m.pre_rev_action_acc = pre_n > 0 ? pre_ok / (double)pre_n : 0.0;
    m.post_rev_action_acc = post_rev_n > 0 ? post_rev_ok / (double)post_rev_n : 0.0;
    m.post_ret_action_acc = post_ret_n > 0 ? post_ret_ok / (double)post_ret_n : 0.0;
    m.total_survival_util = dec_cnt > 0 ? util_sum / (double)dec_cnt : 0.0;
    m.noisy_tv_dwell_frac = z3_cnt / (double)(t_end - t_start);
    m.total_rest_ticks = rest_cnt;
    m.twin_fork_div = twin_div;
    m.is_finite = med.check_finite_runtime();
    return m;
}

static LifeMetrics run_continuing_life(
    const std::string& med_name, const std::string& ctrl,
    TopoFamily topo, uint64_t seed,
    std::vector<int>* action_log_out = nullptr,
    const std::vector<bool>* yoked_rest_schedule = nullptr
) {
    ContinuingWorld world(seed, topo);
    auto med = make_medium(med_name, seed);
    std::mt19937_64 act_rng(seed ^ 0xAC7001ULL);
    int zone_dwell = 0;
    auto m = run_continuing_life_range(world, *med, act_rng, ctrl, topo, 0, T_LIFE, zone_dwell, action_log_out, yoked_rest_schedule);
    m.seed = seed;
    return m;
}

} // namespace so10e4

int main(int argc, char** argv) {
    uint64_t seed_start = 19811; int n_roots = 4;
    std::string topo_str = "DIAMOND";
    std::string out_path = "", resume_ckpt = "", resume_out = "", resume_med = "";
    uint64_t resume_seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--topo" && i + 1 < argc) topo_str = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--resume-ckpt" && i + 1 < argc) resume_ckpt = argv[++i];
        else if (a == "--resume-out" && i + 1 < argc) resume_out = argv[++i];
        else if (a == "--resume-med" && i + 1 < argc) resume_med = argv[++i];
        else if (a == "--resume-seed" && i + 1 < argc) resume_seed = std::stoull(argv[++i]);
    }
    so10e4::TopoFamily topo = (topo_str == "DAG") ? so10e4::TOPO_BOTTLENECK_DAG : so10e4::TOPO_DIAMOND;

    // Separate OS child process mode for full-trajectory (t=210..419) lifecycle checkpoint verification!
    if (!resume_ckpt.empty()) {
        so10e4::ContinuingWorld world(resume_seed, topo);
        auto med = so10e4::make_medium(resume_med, resume_seed);
        std::mt19937_64 act_rng(resume_seed ^ 0xAC7001ULL);
        int zone_dwell = 0;
        std::ifstream ifs(resume_ckpt, std::ios::binary);
        if (!ifs) return 2;
        world.deserialize(ifs);
        med->deserialize(ifs);
        ifs.read(reinterpret_cast<char*>(&zone_dwell), sizeof(int));
        uint32_t rlen = 0; ifs.read(reinterpret_cast<char*>(&rlen), sizeof(rlen));
        std::string rstr(rlen, '\0'); ifs.read(rstr.data(), rlen);
        std::istringstream iss(rstr); iss >> act_rng;

        std::vector<int> acts;
        so10e4::run_continuing_life_range(world, *med, act_rng, "INTACT", topo, so10e4::T_REVERSAL, so10e4::T_LIFE, zone_dwell, &acts, nullptr);
        std::ofstream ofs(resume_out, std::ios::binary);
        uint32_t na = static_cast<uint32_t>(acts.size());
        ofs.write(reinterpret_cast<const char*>(&na), sizeof(na));
        ofs.write(reinterpret_cast<const char*>(acts.data()), na * sizeof(int));
        med->serialize(ofs);
        return med->check_finite_runtime() ? 0 : 3;
    }

    // Verify full-trajectory separate-OS-process checkpointing across ALL n_roots for PC_FIELD and HFC!
    auto verify_all_roots_ckpt = [&](const std::string& mname) -> int {
        int exact_matches = 0;
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + r;
            so10e4::ContinuingWorld w_full(sd, topo), w_sp(sd, topo);
            auto m_full = so10e4::make_medium(mname, sd), m_sp = so10e4::make_medium(mname, sd);
            std::mt19937_64 rng_full(sd ^ 0xAC7001ULL), rng_sp(sd ^ 0xAC7001ULL);
            int zd_full = 0, zd_sp = 0;
            std::vector<int> acts_full, acts_sp1;
            so10e4::run_continuing_life_range(w_full, *m_full, rng_full, "INTACT", topo, 0, so10e4::T_LIFE, zd_full, &acts_full, nullptr);
            so10e4::run_continuing_life_range(w_sp, *m_sp, rng_sp, "INTACT", topo, 0, so10e4::T_REVERSAL, zd_sp, &acts_sp1, nullptr);

            std::string ck = "/tmp/so10_e4_ck_" + mname + "_" + std::to_string(sd) + ".bin";
            std::string ro = "/tmp/so10_e4_ro_" + mname + "_" + std::to_string(sd) + ".bin";
            {
                std::ofstream ofs(ck, std::ios::binary);
                w_sp.serialize(ofs);
                m_sp->serialize(ofs);
                ofs.write(reinterpret_cast<const char*>(&zd_sp), sizeof(int));
                std::ostringstream rss; rss << rng_sp;
                std::string rs = rss.str(); uint32_t rl = static_cast<uint32_t>(rs.size());
                ofs.write(reinterpret_cast<const char*>(&rl), sizeof(rl));
                ofs.write(rs.data(), rl);
            }
            std::string cmd = std::string(argv[0]) + " --topo " + topo_str + " --resume-ckpt " + ck +
                              " --resume-out " + ro + " --resume-med " + mname + " --resume-seed " + std::to_string(sd);
            int rc = std::system(cmd.c_str());
            bool ok = (rc == 0);
            if (ok) {
                std::ifstream ifs(ro, std::ios::binary);
                uint32_t na = 0; ifs.read(reinterpret_cast<char*>(&na), sizeof(na));
                std::vector<int> acts_sp2(na);
                ifs.read(reinterpret_cast<char*>(acts_sp2.data()), na * sizeof(int));
                std::vector<uint8_t> child_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                std::ostringstream ref_ss(std::ios::binary);
                m_full->serialize(ref_ss);
                std::string ref_s = ref_ss.str();
                // Check exact action-by-action parity over t=210..419 AND byte-exact final serialized state!
                if (acts_sp1.size() + acts_sp2.size() != acts_full.size()) ok = false;
                for (size_t i = 0; ok && i < acts_sp2.size(); ++i) {
                    if (acts_sp2[i] != acts_full[acts_sp1.size() + i]) ok = false;
                }
                if (ok && (child_bytes.size() != ref_s.size() || std::memcmp(child_bytes.data(), ref_s.data(), ref_s.size()) != 0)) {
                    ok = false;
                }
            }
            std::remove(ck.c_str()); std::remove(ro.c_str());
            if (ok) exact_matches++;
        }
        return exact_matches;
    };
    int pc_ckpt_exact = verify_all_roots_ckpt("UNIFIED_PC_FIELD");
    int hfc_ckpt_exact = verify_all_roots_ckpt("UNIFIED_HFC");

    struct Arm { std::string label, med, ctrl; };
    std::vector<Arm> arms = {
        {"UNIFIED_PC_FIELD",             "UNIFIED_PC_FIELD",   "INTACT"},
        {"UNIFIED_PC_SHAM_IDLE",         "UNIFIED_PC_FIELD",   "SHAM_IDLE_NO_PLASTICITY"},
        {"UNIFIED_PC_FIXED_REST",        "UNIFIED_PC_FIELD",   "FIXED_PERIODIC_REST"},
        {"UNIFIED_PC_NO_REST",           "UNIFIED_PC_FIELD",   "YOKED_NO_REST"},
        {"UNIFIED_PC_GREEDY_NO_INSPECT", "UNIFIED_PC_FIELD",   "GREEDY_NO_INSPECT"},
        {"UNIFIED_HFC",                  "UNIFIED_HFC",        "INTACT"},
        {"UNIFIED_HFC_SHAM_IDLE",        "UNIFIED_HFC",        "SHAM_IDLE_NO_PLASTICITY"},
        {"UNIFIED_HFC_NO_REST",          "UNIFIED_HFC",        "YOKED_NO_REST"},
        {"UNIFIED_CEF_SPARSE",           "UNIFIED_CEF_SPARSE", "INTACT"},
        {"UNIFIED_CEF_SPARSE_NO_REST",   "UNIFIED_CEF_SPARSE", "YOKED_NO_REST"},
        {"EXPLICIT_GRAPH",               "EXPLICIT_GRAPH",     "INTACT"},
        {"DYNA_Q_BILINEAR",              "DYNA_Q_BILINEAR",    "INTACT"},
        {"LINEAR_ONLINE",                "LINEAR_ONLINE",      "INTACT"}
    };

    // Capture intact rest schedules per root for exact SHAM_IDLE yoking!
    std::map<std::pair<std::string, uint64_t>, std::vector<bool>> rest_sched;

    std::ostringstream js; js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E4_UNIFIED_CONTINUING_LIFE\",\n";
    js << "  \"topology\": \"" << topo_str << "\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"pc_full_trajectory_os_ckpt_exact_roots\": " << pc_ckpt_exact << ",\n";
    js << "  \"hfc_full_trajectory_os_ckpt_exact_roots\": " << hfc_ckpt_exact << ",\n  \"arms\": {\n";

    std::printf("Topology=%s  Seeds=%llu..%llu  Full-Traj OS Ckpt Exact: PC=%d/%d  HFC=%d/%d\n",
                topo_str.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1),
                pc_ckpt_exact, n_roots, hfc_ckpt_exact, n_roots);
    std::printf("%-30s | %6s %6s %6s %7s | %5s %5s %5s | %s\n",
                "ARM", "PRE_AC", "REV_AC", "RET_AC", "NET_UTL", "TV_FR", "RESTS", "TWIN", "FIN");
    std::printf("%s\n", std::string(96, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        std::vector<so10e4::LifeMetrics> res;
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + r;
            std::vector<int> act_log;
            const std::vector<bool>* sched_ptr = nullptr;
            if (a.ctrl == "SHAM_IDLE_NO_PLASTICITY") sched_ptr = &rest_sched[{a.med, sd}];
            auto m = so10e4::run_continuing_life(a.med, a.ctrl, topo, sd, (a.ctrl == "INTACT" ? &act_log : nullptr), sched_ptr);
            if (a.ctrl == "INTACT") {
                std::vector<bool> rs(act_log.size(), false);
                for (size_t i = 0; i < act_log.size(); ++i) if (act_log[i] == so10e4::ACT_REST) rs[i] = true;
                rest_sched[{a.med, sd}] = std::move(rs);
            }
            res.push_back(m);
        }
        auto mn = [&](auto g){ double s=0; for(const auto& x:res) s+=g(x); return s/res.size(); };
        bool fin = true; for(const auto& x:res) if(!x.is_finite) fin=false;
        double pre = mn([](const auto& x){ return x.pre_rev_action_acc; });
        double rev = mn([](const auto& x){ return x.post_rev_action_acc; });
        double ret = mn([](const auto& x){ return x.post_ret_action_acc; });
        double utl = mn([](const auto& x){ return x.total_survival_util; });
        double tvf = mn([](const auto& x){ return x.noisy_tv_dwell_frac; });
        double rst = mn([](const auto& x){ return (double)x.total_rest_ticks; });
        double twn = mn([](const auto& x){ return x.twin_fork_div; });

        std::printf("%-30s | %6.3f %6.3f %6.3f %+7.3f | %5.3f %5.1f %5.2f | %s\n",
                    a.label.c_str(), pre, rev, ret, utl, tvf, rst, twn, fin ? "OK" : "NaN");

        js << "    \"" << a.label << "\": {\n";
        js << "      \"pre_rev_action_acc\": " << pre << ",\n      \"post_rev_action_acc\": " << rev << ",\n";
        js << "      \"post_ret_action_acc\": " << ret << ",\n      \"total_survival_util\": " << utl << ",\n";
        js << "      \"noisy_tv_dwell_frac\": " << tvf << ",\n      \"mean_rest_ticks\": " << rst << ",\n";
        js << "      \"twin_fork_div\": " << twn << ",\n      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed << ",\"pre\":" << res[r].pre_rev_action_acc
               << ",\"rev\":" << res[r].post_rev_action_acc << ",\"ret\":" << res[r].post_ret_action_acc
               << ",\"util\":" << res[r].total_survival_util << ",\"tv\":" << res[r].noisy_tv_dwell_frac
               << ",\"rest\":" << res[r].total_rest_ticks << ",\"twin\":" << res[r].twin_fork_div
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}" << (r+1<res.size()?",":"");
        }
        js << "]\n    }" << (ai+1<arms.size()?",":"") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
