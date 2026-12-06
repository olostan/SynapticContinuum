#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include <array>
#include <unordered_map>

namespace exp0012 {

// ============================================================================
// F6: BFF / C³-Inspired Bounded Local Computational Program VM (v2 — PI §3)
//
// Arms:
//   F6a_FROZEN_MIX         : Frozen heterogeneous mixture of hand-seeded motifs
//   F6b_OUTER_EVO          : Outer-loop phenotype-directed bank mutation (full state reset + disjoint val root)
//   F6c_LOCAL_HEURISTIC    : Own non-saturated change heuristic oa*(1-oa)*|da| (honest comparator)
//   F6c_RECIPIENT_FEEDBACK : Explicit locally observable recipient-feedback / eligibility path
//   F6_CTL_SHUFFLED_FB     : Shuffled recipient-feedback control
//   F6_CTL_NO_COPY         : Identical init, copy disabled
//   F6_CTL_UNCOND_COPY     : Unconditional copy (takeover/churn control)
//   F6_CTL_YOKED_REINF     : Replays exact per-epoch effective copies & mutations randomly
//   F6_CTL_RANDOM_BANK     : Random unseeded program bank
// Note: F6d_SUPERVISED_BOOT is explicitly DEFERRED (not aliased to F6c).
// ============================================================================

enum class F6Arm {
    F6a_FROZEN_MIX,
    F6b_OUTER_EVO,
    F6c_LOCAL_HEURISTIC,
    F6c_RECIPIENT_FEEDBACK,
    F6_CTL_SHUFFLED_FB,
    F6_CTL_NO_COPY,
    F6_CTL_UNCOND_COPY,
    F6_CTL_YOKED_REINF,
    F6_CTL_RANDOM_BANK
};

inline const char* f6_arm_name(F6Arm arm) {
    switch (arm) {
        case F6Arm::F6a_FROZEN_MIX: return "F6a_FROZEN_MIX";
        case F6Arm::F6b_OUTER_EVO: return "F6b_OUTER_EVO";
        case F6Arm::F6c_LOCAL_HEURISTIC: return "F6c_LOCAL_HEURISTIC";
        case F6Arm::F6c_RECIPIENT_FEEDBACK: return "F6c_RECIPIENT_FEEDBACK";
        case F6Arm::F6_CTL_SHUFFLED_FB: return "F6_CTL_SHUFFLED_FB";
        case F6Arm::F6_CTL_NO_COPY: return "F6_CTL_NO_COPY";
        case F6Arm::F6_CTL_UNCOND_COPY: return "F6_CTL_UNCOND_COPY";
        case F6Arm::F6_CTL_YOKED_REINF: return "F6_CTL_YOKED_REINF";
        case F6Arm::F6_CTL_RANDOM_BANK: return "F6_CTL_RANDOM_BANK";
    }
    return "UNKNOWN";
}

enum class VmOp : uint8_t {
    NOP = 0,
    ADD = 1,
    SUB = 2,
    MUL = 3,
    TANH = 4,
    RELU = 5,
    GATE_GT = 6,
    BLEND = 7,
    LOAD_CONST = 8,
    SCALE = 9,
    NEG = 10,      // Signed inhibition support (PI §3)
    NUM_OPS = 11
};

struct VmInstr {
    uint8_t op = 0;
    uint8_t dst = 0;
    uint8_t a = 0;
    uint8_t b = 0;
};

constexpr size_t kProgramLen = 12;
constexpr size_t kNumRegs = 8;
constexpr size_t kMaxBank = 64;

// Register convention (signed multi-channel I/O, PI §3):
//   r0: signed incoming weighted activation sum
//   r1: incoming temporal/channel difference (in_pos - in_neg or in_max - in_mean)
//   r2: local activation a in [-1, 1]
//   r3: local recovery r in [0, 1]
//   r4: local modulation m in [-0.5, 1.0]
//   r5: local receptive/slow state q in [-1, 1]
//   r6: outgoing activation candidate in [-1, 1]
//   r7: outgoing recovery candidate in [0, 1]

struct Program {
    std::array<VmInstr, kProgramLen> code{};
    uint64_t hash = 0;
    uint64_t lineage_id = 0;
    uint64_t parent_lineage = 0;
    uint32_t generation = 0;

    void compute_hash() {
        hash = fnv1a_64(code.data(), code.size() * sizeof(VmInstr));
    }

    uint32_t effective_ops() const {
        uint32_t cnt = 0;
        for (const auto& ins : code) {
            if (ins.op != static_cast<uint8_t>(VmOp::NOP)) ++cnt;
        }
        return cnt;
    }
};

inline float vm_imm(uint8_t idx) {
    static constexpr float kTable[8] = {0.05f, 0.15f, 0.35f, 0.65f, 0.90f, 1.80f, -0.50f, 2.20f};
    return kTable[idx & 7u];
}

inline std::vector<Program> build_seeded_motifs() {
    std::vector<Program> bank;
    uint64_t lid = 1;
    auto make_prog = [&](std::initializer_list<VmInstr> ops) {
        Program p;
        p.lineage_id = lid++;
        size_t idx = 0;
        for (const auto& ins : ops) {
            if (idx < kProgramLen) p.code[idx++] = ins;
        }
        p.compute_hash();
        bank.push_back(p);
    };

    // Motif 0: Excitable signed pulse amplifier with refractory reset
    make_prog({
        {static_cast<uint8_t>(VmOp::SCALE), 6, 0, 7},      // r6 = 2.2 * in_sum
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::LOAD_CONST), 7, 0, 1}, // r7 = 0.15
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 7},        // r6 -= 0.15
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::SCALE), 7, 2, 3},      // r7 = 0.65 * a
        {static_cast<uint8_t>(VmOp::BLEND), 7, 7, 3},      // r7 = 0.5*(0.65*a + r)
    });

    // Motif 1: Coincidence / temporal-contrast gate (uses r1 = in_diff)
    make_prog({
        {static_cast<uint8_t>(VmOp::MUL), 6, 0, 1},        // r6 = in_sum * in_diff
        {static_cast<uint8_t>(VmOp::SCALE), 6, 6, 7},
        {static_cast<uint8_t>(VmOp::ADD), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3},
    });

    // Motif 2: Modulated propagator (m scales incoming drive)
    make_prog({
        {static_cast<uint8_t>(VmOp::LOAD_CONST), 7, 0, 5},
        {static_cast<uint8_t>(VmOp::ADD), 7, 7, 4},
        {static_cast<uint8_t>(VmOp::MUL), 6, 0, 7},
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3},
    });

    // Motif 3: Receptive matcher (amplifies when incoming aligns with q)
    make_prog({
        {static_cast<uint8_t>(VmOp::MUL), 6, 0, 5},
        {static_cast<uint8_t>(VmOp::SCALE), 6, 6, 7},
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3},
    });

    // Motif 4: Signed inhibitory rebound / phase inverter (prevents fixed-point lock!)
    make_prog({
        {static_cast<uint8_t>(VmOp::SUB), 6, 0, 2},        // r6 = in_sum - a
        {static_cast<uint8_t>(VmOp::NEG), 6, 6, 0},        // signed inversion
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3},
    });

    // Motif 5: Refractory rebound oscillator
    make_prog({
        {static_cast<uint8_t>(VmOp::SCALE), 6, 0, 5},
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // strong recovery inhibition
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},
        {static_cast<uint8_t>(VmOp::SCALE), 7, 2, 4},
        {static_cast<uint8_t>(VmOp::BLEND), 7, 7, 3},
    });

    return bank;
}

inline Program random_program(Rng& rng, uint64_t& next_lid) {
    Program p;
    p.lineage_id = next_lid++;
    for (size_t k = 0; k < kProgramLen; ++k) {
        p.code[k].op = static_cast<uint8_t>(rng.randint(static_cast<uint32_t>(VmOp::NUM_OPS)));
        p.code[k].dst = static_cast<uint8_t>(rng.randint(kNumRegs));
        p.code[k].a = static_cast<uint8_t>(rng.randint(kNumRegs));
        p.code[k].b = static_cast<uint8_t>(rng.randint(kNumRegs));
    }
    p.compute_hash();
    return p;
}

inline Program mutate_program(const Program& parent, Rng& rng, uint64_t& next_lid) {
    Program child = parent;
    child.lineage_id = next_lid++;
    child.parent_lineage = parent.lineage_id;
    child.generation = parent.generation + 1;
    int n_mut = 1 + static_cast<int>(rng.randint(2));
    for (int m = 0; m < n_mut; ++m) {
        size_t pos = rng.randint(static_cast<uint32_t>(kProgramLen));
        uint32_t field = rng.randint(4);
        if (field == 0) child.code[pos].op = static_cast<uint8_t>(rng.randint(static_cast<uint32_t>(VmOp::NUM_OPS)));
        else if (field == 1) child.code[pos].dst = static_cast<uint8_t>(rng.randint(kNumRegs));
        else if (field == 2) child.code[pos].a = static_cast<uint8_t>(rng.randint(kNumRegs));
        else child.code[pos].b = static_cast<uint8_t>(rng.randint(kNumRegs));
    }
    child.compute_hash();
    return child;
}

struct YokedSchedule {
    std::vector<uint64_t> eff_copies_per_epoch;
    std::vector<uint64_t> mutations_per_epoch;
};

struct F6State {
    uint32_t N = 0;
    std::vector<Program> bank;
    uint64_t next_lineage_id = 100;
    std::vector<uint16_t> prog_id;
    std::vector<float> a, r, m, q, prev_a, local_credit, elig;
    Rng rng;
    uint64_t bank_reclaims = 0;
    uint64_t bank_saturation_events = 0;

    uint64_t checksum() const {
        uint64_t h = fnv1a_64(a.data(), a.size() * sizeof(float));
        h = fnv1a_64(r.data(), r.size() * sizeof(float), h);
        h = fnv1a_64(m.data(), m.size() * sizeof(float), h);
        h = fnv1a_64(prog_id.data(), prog_id.size() * sizeof(uint16_t), h);
        h = fnv1a_64(local_credit.data(), local_credit.size() * sizeof(float), h);
        h = fnv1a_64(rng.s, sizeof(rng.s), h);
        for (const auto& p : bank) h = fnv1a_64(&p.hash, sizeof(p.hash), h);
        return h;
    }
};

// Full F6 VM checkpoint save/load (PI §5: exact resume parity including full VM state & RNG)
inline bool save_f6_checkpoint(const std::string& path, const F6State& st, uint32_t step) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    uint32_t magic = 0xE012F602u, ver = 2;
    uint64_t cksum = st.checksum();
    auto wr = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto wr_vec = [&](const auto& vec) {
        uint64_t sz = vec.size();
        wr(sz);
        if (sz > 0) ofs.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(vec[0]));
    };
    wr(magic); wr(ver); wr(step); wr(st.N); wr(cksum);
    wr(st.next_lineage_id); wr(st.rng.s); wr(st.bank_reclaims); wr(st.bank_saturation_events);
    wr_vec(st.bank); wr_vec(st.prog_id);
    wr_vec(st.a); wr_vec(st.r); wr_vec(st.m); wr_vec(st.q);
    wr_vec(st.prev_a); wr_vec(st.local_credit); wr_vec(st.elig);
    return ofs.good();
}

inline bool load_f6_checkpoint(const std::string& path, F6State& st, uint32_t& step) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0, ver = 0;
    uint64_t expected_cksum = 0;
    auto rd = [&](auto& v) { ifs.read(reinterpret_cast<char*>(&v), sizeof(v)); };
    auto rd_vec = [&](auto& vec) {
        uint64_t sz = 0;
        rd(sz);
        vec.resize(sz);
        if (sz > 0) ifs.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(vec[0]));
    };
    rd(magic); rd(ver); rd(step); rd(st.N); rd(expected_cksum);
    if (!ifs || magic != 0xE012F602u || ver != 2) return false;
    rd(st.next_lineage_id); rd(st.rng.s); rd(st.bank_reclaims); rd(st.bank_saturation_events);
    rd_vec(st.bank); rd_vec(st.prog_id);
    rd_vec(st.a); rd_vec(st.r); rd_vec(st.m); rd_vec(st.q);
    rd_vec(st.prev_a); rd_vec(st.local_credit); rd_vec(st.elig);
    return ifs.good() && (st.checksum() == expected_cksum);
}

struct F6Metrics {
    PhenotypeSummary pheno;
    uint64_t dispatched_slots = 0;   // total VM instruction slots dispatched (incl outer/probe)
    uint64_t effective_vm_ops = 0;   // non-NOP ops executed (incl outer/probe)
    uint32_t unique_programs = 0;
    double mean_effective_ops = 0.0;
    double nop_fraction = 0.0;
    double top_program_share = 0.0;
    uint64_t attempted_copies = 0;
    uint64_t effective_copies = 0;   // only copies where new_pid != old_pid
    uint64_t mutation_events = 0;
    uint64_t bank_reclaims = 0;
    uint64_t bank_saturation_events = 0;
    bool degeneracy_flag = false;
    YokedSchedule schedule;
};

inline void exec_vm_node(const Program& prog, float in_sum, float in_diff,
                         float a, float r, float m, float q,
                         float& out_a, float& out_r, uint32_t& ops_executed) {
    float reg[kNumRegs] = {in_sum, in_diff, a, r, m, q, 0.0f, r};
    uint32_t fuel = 0;
    for (size_t pc = 0; pc < kProgramLen; ++pc) {
        const auto& ins = prog.code[pc];
        uint8_t dst = ins.dst & 7u;
        uint8_t ra = ins.a & 7u;
        uint8_t rb = ins.b & 7u;
        switch (static_cast<VmOp>(ins.op)) {
            case VmOp::NOP: break;
            case VmOp::ADD: reg[dst] = std::clamp(reg[ra] + reg[rb], -4.0f, 4.0f); ++fuel; break;
            case VmOp::SUB: reg[dst] = std::clamp(reg[ra] - reg[rb], -4.0f, 4.0f); ++fuel; break;
            case VmOp::MUL: reg[dst] = std::clamp(reg[ra] * reg[rb], -4.0f, 4.0f); ++fuel; break;
            case VmOp::TANH: reg[dst] = std::tanh(reg[ra]); ++fuel; break;
            case VmOp::RELU: reg[dst] = std::max(0.0f, reg[ra]); ++fuel; break;
            case VmOp::GATE_GT: reg[dst] = (reg[ra] > reg[rb]) ? reg[dst] : 0.0f; ++fuel; break;
            case VmOp::BLEND: reg[dst] = 0.5f * (reg[ra] + reg[rb]); ++fuel; break;
            case VmOp::LOAD_CONST: reg[dst] = vm_imm(rb); ++fuel; break;
            case VmOp::SCALE: reg[dst] = std::clamp(reg[ra] * vm_imm(rb), -4.0f, 4.0f); ++fuel; break;
            case VmOp::NEG: reg[dst] = -reg[ra]; ++fuel; break;
            default: break;
        }
    }
    out_a = std::clamp(reg[6], -1.0f, 1.0f);
    out_r = std::clamp(reg[7], 0.0f, 1.0f);
    ops_executed = fuel;
}

// Allocate or reclaim a zero-population program slot in bank (PI §3: prevents silent mutation death)
inline int insert_mutated_program(F6State& st, const Program& child) {
    // Check if an identical hash already exists (interning!)
    for (size_t k = 0; k < st.bank.size(); ++k) {
        if (st.bank[k].hash == child.hash) return static_cast<int>(k);
    }
    if (st.bank.size() < kMaxBank) {
        st.bank.push_back(child);
        return static_cast<int>(st.bank.size() - 1);
    }
    // Count populations to safely reclaim an extinct (pop == 0) slot
    std::array<uint32_t, kMaxBank> pop{};
    for (uint16_t pid : st.prog_id) {
        if (pid < kMaxBank) pop[pid]++;
    }
    for (size_t k = 0; k < st.bank.size(); ++k) {
        if (pop[k] == 0) {
            st.bank[k] = child;
            ++st.bank_reclaims;
            return static_cast<int>(k);
        }
    }
    ++st.bank_saturation_events;
    return -1;
}

inline void init_f6_state(F6State& st, uint32_t N, F6Arm arm, uint64_t seed,
                          const std::vector<Program>* custom_bank = nullptr) {
    st.N = N;
    st.rng = Rng(seed ^ 0x6666ULL);
    st.next_lineage_id = 100;
    st.bank_reclaims = 0;
    st.bank_saturation_events = 0;
    if (custom_bank) {
        st.bank = *custom_bank;
    } else if (arm == F6Arm::F6_CTL_RANDOM_BANK) {
        st.bank.clear();
        for (size_t i = 0; i < 12; ++i) st.bank.push_back(random_program(st.rng, st.next_lineage_id));
    } else {
        st.bank = build_seeded_motifs();
    }
    st.prog_id.resize(N);
    for (uint32_t i = 0; i < N; ++i) st.prog_id[i] = static_cast<uint16_t>(i % st.bank.size());
    st.a.assign(N, 0.0f);
    st.r.assign(N, 0.0f);
    st.m.assign(N, 0.0f);
    st.q.resize(N);
    st.prev_a.assign(N, 0.0f);
    st.local_credit.assign(N, 0.0f);
    st.elig.assign(N, 0.0f);

    uint32_t stride = std::max(16u, N / 4);
    uint32_t width = std::max(8u, stride / 8);
    for (uint32_t s = 0; s < 4; ++s) {
        uint32_t start = s * stride;
        for (uint32_t j = 0; j < width && start + j < N; ++j) st.a[start + j] = (s % 2 == 0) ? 0.85f : -0.85f;
        for (uint32_t j = width; j < width * 2 && start + j < N; ++j) st.r[start + j] = 0.50f;
    }
    for (uint32_t i = 0; i < N; ++i) st.q[i] = st.rng.uniform_f(-0.8f, 0.8f);
}

inline bool step_f6_one(const CSRGraph& g, F6State& st, F6Arm arm, uint32_t step_idx,
                        uint32_t num_threads, F6Metrics& metrics,
                        const YokedSchedule* yoked_sched = nullptr, bool frozen_programs = false) {
    const uint32_t N = g.N;
    std::vector<float> a_next(N), r_next(N), m_next(N), recip_return(N, 0.0f);
    std::atomic<uint64_t> step_eff_ops{0};
    std::atomic<bool> ok{true};

    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t /*tid*/) {
        uint64_t l_ops = 0;
        bool l_ok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
            uint32_t deg = static_cast<uint32_t>(e1 - e0);
            float inv_d = deg > 0 ? (1.0f / static_cast<float>(deg)) : 0.0f;
            float in_sum = 0.0f, in_max = -2.0f, in_min = 2.0f;
            for (uint64_t e = e0; e < e1; ++e) {
                float v = st.a[g.src[e]];
                float w = g.unit_weights ? inv_d : g.weight[e];
                in_sum += w * v;
                if (v > in_max) in_max = v;
                if (v < in_min) in_min = v;
            }
            float in_diff = (deg > 0) ? (in_max - in_min) : 0.0f;
            float oa = 0.0f, or_ = 0.0f;
            uint32_t ops = 0;
            exec_vm_node(st.bank[st.prog_id[i]], in_sum, in_diff, st.a[i], st.r[i], st.m[i], st.q[i], oa, or_, ops);
            l_ops += ops;
            if (!std::isfinite(oa) || !std::isfinite(or_)) l_ok = false;
            a_next[i] = oa;
            r_next[i] = or_;
            float da = std::abs(oa - st.a[i]);
            m_next[i] = std::clamp(0.90f * st.m[i] + 0.15f * da - 0.02f, -0.4f, 0.8f);

            // Local recipient return-signal: did node i undergo a non-saturated, sign-consistent
            // transformation correlated with its incoming drive? (Strictly local observable!)
            float non_sat = std::max(0.0f, 1.0f - oa * oa); // peaks at 0, 0 at saturation +/-1
            float align = std::clamp(oa * in_sum, -1.0f, 1.0f);
            recip_return[i] = non_sat * std::max(0.0f, align) * std::min(1.0f, 2.0f * da);

            if (arm == F6Arm::F6c_LOCAL_HEURISTIC) {
                float heur = non_sat * std::min(1.0f, 2.0f * da);
                st.local_credit[i] = 0.90f * st.local_credit[i] + 0.10f * heur;
            }
            // Eligibility trace tracks recent non-saturated activity of node i
            st.elig[i] = 0.80f * st.elig[i] + 0.20f * std::abs(oa) * non_sat;
        }
        step_eff_ops.fetch_add(l_ops, std::memory_order_relaxed);
        if (!l_ok) ok.store(false, std::memory_order_relaxed);
    });

    // Explicit recipient-feedback path (PI §3): recipients propagate local return-signal back
    // to eligible senders along local edges (or shuffled in F6_CTL_SHUFFLED_FB)
    if (arm == F6Arm::F6c_RECIPIENT_FEEDBACK || arm == F6Arm::F6_CTL_SHUFFLED_FB) {
        std::vector<float> fb_accum(N, 0.0f);
        std::vector<uint32_t> fb_cnt(N, 0);
        for (uint32_t j = 0; j < N; ++j) {
            float ret = recip_return[j];
            if (ret <= 1e-6f) continue;
            uint64_t e0 = g.row_ptr[j], e1 = g.row_ptr[j + 1];
            for (uint64_t e = e0; e < e1; ++e) {
                uint32_t sender = g.src[e];
                if (arm == F6Arm::F6_CTL_SHUFFLED_FB) {
                    sender = static_cast<uint32_t>(splitmix64(sender ^ (step_idx * 0x9e3779b9ULL)) % N);
                }
                fb_accum[sender] += ret * st.elig[sender];
                fb_cnt[sender]++;
            }
        }
        for (uint32_t i = 0; i < N; ++i) {
            float fb = fb_cnt[i] > 0 ? (fb_accum[i] / static_cast<float>(fb_cnt[i])) : 0.0f;
            st.local_credit[i] = 0.90f * st.local_credit[i] + 0.10f * fb;
        }
    }

    metrics.dispatched_slots += static_cast<uint64_t>(N) * kProgramLen;
    metrics.effective_vm_ops += step_eff_ops.load();

    st.prev_a = st.a;
    st.a.swap(a_next);
    st.r.swap(r_next);
    st.m.swap(m_next);

    // Program copy / replacement epoch
    if (!frozen_programs && (step_idx % 8 == 7)) {
        std::vector<uint16_t> pid_next = st.prog_id;
        uint64_t ep_eff = 0, ep_mut = 0;
        uint32_t ep_idx = step_idx / 8;

        if (arm == F6Arm::F6c_LOCAL_HEURISTIC ||
            arm == F6Arm::F6c_RECIPIENT_FEEDBACK ||
            arm == F6Arm::F6_CTL_SHUFFLED_FB) {
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (e0 == e1) continue;
                uint32_t best_j = i;
                float best_c = st.local_credit[i] + 0.0003f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    if (st.local_credit[j] > best_c) {
                        best_c = st.local_credit[j];
                        best_j = j;
                    }
                }
                if (best_j != i && st.rng.uniform01_f() < 0.06f) {
                    ++metrics.attempted_copies;
                    uint16_t new_pid = st.prog_id[best_j];
                    if (st.rng.uniform01_f() < 0.03f) {
                        Program child = mutate_program(st.bank[new_pid], st.rng, st.next_lineage_id);
                        int slot = insert_mutated_program(st, child);
                        if (slot >= 0) {
                            new_pid = static_cast<uint16_t>(slot);
                            ++metrics.mutation_events;
                            ++ep_mut;
                        }
                    }
                    if (new_pid != st.prog_id[i]) {
                        pid_next[i] = new_pid;
                        ++metrics.effective_copies;
                        ++ep_eff;
                    }
                }
            }
        } else if (arm == F6Arm::F6_CTL_UNCOND_COPY) {
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (e0 == e1) continue;
                if (st.rng.uniform01_f() < 0.15f) {
                    ++metrics.attempted_copies;
                    uint32_t j = g.src[e0 + st.rng.randint(static_cast<uint32_t>(e1 - e0))];
                    if (st.prog_id[j] != st.prog_id[i]) {
                        pid_next[i] = st.prog_id[j];
                        ++metrics.effective_copies;
                        ++ep_eff;
                    }
                }
            }
        } else if (arm == F6Arm::F6_CTL_YOKED_REINF && yoked_sched) {
            // Replay EXACT per-epoch effective copy & mutation schedule (PI §3 fix!)
            uint64_t target_eff = (ep_idx < yoked_sched->eff_copies_per_epoch.size())
                                      ? yoked_sched->eff_copies_per_epoch[ep_idx] : 0;
            uint64_t target_mut = (ep_idx < yoked_sched->mutations_per_epoch.size())
                                      ? yoked_sched->mutations_per_epoch[ep_idx] : 0;
            uint64_t max_tries = target_eff * 6 + 16;
            for (uint64_t tr = 0; tr < max_tries && ep_eff < target_eff; ++tr) {
                uint32_t i = st.rng.randint(N);
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (e0 == e1) continue;
                uint32_t j = g.src[e0 + st.rng.randint(static_cast<uint32_t>(e1 - e0))];
                ++metrics.attempted_copies;
                uint16_t new_pid = st.prog_id[j];
                if (ep_mut < target_mut) {
                    Program child = mutate_program(st.bank[new_pid], st.rng, st.next_lineage_id);
                    int slot = insert_mutated_program(st, child);
                    if (slot >= 0) {
                        new_pid = static_cast<uint16_t>(slot);
                        ++metrics.mutation_events;
                        ++ep_mut;
                    }
                }
                if (new_pid != pid_next[i]) {
                    pid_next[i] = new_pid;
                    ++metrics.effective_copies;
                    ++ep_eff;
                }
            }
        }
        metrics.schedule.eff_copies_per_epoch.push_back(ep_eff);
        metrics.schedule.mutations_per_epoch.push_back(ep_mut);
        st.prog_id.swap(pid_next);
    }

    return ok.load(std::memory_order_relaxed);
}

inline F6Metrics run_f6_protocol(const CSRGraph& g, F6Arm arm, uint32_t steps,
                                 uint64_t seed, uint32_t num_threads,
                                 const YokedSchedule* yoked_sched = nullptr,
                                 const std::vector<Program>* initial_bank = nullptr,
                                 std::vector<Program>* out_final_bank = nullptr,
                                 Watchdog* wd = nullptr) {
    double t0 = now_sec();
    F6Metrics res;
    const uint32_t N = g.N;
    F6State st;
    init_f6_state(st, N, arm, seed, initial_bank);

    // F6b_OUTER_EVO: FULL state reset per candidate bank + evaluation on DISJOINT validation root (PI §3 fix)
    if (arm == F6Arm::F6b_OUTER_EVO) {
        std::vector<Program> best_bank = st.bank;
        double best_score = -1.0;
        Rng evo_rng(seed ^ 0xE700ULL);
        uint64_t evo_lid = 500;
        for (int gen = 0; gen < 3; ++gen) {
            std::vector<Program> cand = best_bank;
            if (gen > 0) {
                size_t slot = evo_rng.randint(static_cast<uint32_t>(cand.size()));
                cand[slot] = mutate_program(cand[slot], evo_rng, evo_lid);
                ++res.mutation_events;
            }
            F6State trial;
            init_f6_state(trial, N, F6Arm::F6a_FROZEN_MIX, seed + 1000ULL, &cand); // Full clean reset!
            for (uint32_t t = 0; t < 24; ++t) {
                step_f6_one(g, trial, F6Arm::F6a_FROZEN_MIX, t, num_threads, res, nullptr, true);
            }
            uint32_t act = 0;
            double da = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                if (std::abs(trial.a[i]) > 0.1f) ++act;
                da += std::abs(trial.a[i] - trial.prev_a[i]);
            }
            double af = static_cast<double>(act) / N;
            double score = (af > 0.02 && af < 0.85) ? (da / N) : 0.0;
            if (score > best_score) {
                best_score = score;
                best_bank = cand;
            }
        }
        // Validate best_bank on a DISJOINT validation root seed (seed ^ 0xD150127ULL)
        init_f6_state(st, N, F6Arm::F6a_FROZEN_MIX, seed ^ 0xD150127ULL, &best_bank);
    }

    uint32_t mid_step = steps / 2;
    double mid_active = 0.0, delta_acc = 0.0;
    uint32_t delta_cnt = 0;
    F6State ckpt;

    for (uint32_t t = 0; t < steps; ++t) {
        if (wd && (t % 8 == 0) && !wd->check()) {
            res.pheno.aborted_watchdog = true;
            res.pheno.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
            res.pheno.wall_sec = now_sec() - t0;
            return res;
        }
        if (t == mid_step) {
            uint32_t act = 0;
            for (float v : st.a) if (std::abs(v) > 0.10f) ++act;
            mid_active = static_cast<double>(act) / N;
            ckpt = st;
        }
        bool frozen = (arm == F6Arm::F6a_FROZEN_MIX || arm == F6Arm::F6b_OUTER_EVO ||
                       arm == F6Arm::F6_CTL_NO_COPY || arm == F6Arm::F6_CTL_RANDOM_BANK);
        bool ok = step_f6_one(g, st, arm, t, num_threads, res, yoked_sched, frozen);
        if (!ok) {
            res.pheno.finite_ok = false;
            res.pheno.exit_reason = "NUMERIC_FAIL";
            break;
        }
        if (t >= steps - 10) {
            double d = 0.0;
            for (uint32_t i = 0; i < N; ++i) d += std::abs(st.a[i] - st.prev_a[i]);
            delta_acc += d / N;
            ++delta_cnt;
        }
    }
    if (out_final_bank) *out_final_bank = st.bank;

    double sum = 0.0, sum2 = 0.0;
    uint32_t act = 0, quiet = 0;
    for (float v : st.a) {
        double mv = std::abs(v);
        sum += mv;
        sum2 += mv * mv;
        if (mv > 0.10) ++act;
        if (mv < 0.05) ++quiet;
    }
    res.pheno.mean_act = sum / N;
    res.pheno.std_act = std::sqrt(std::max(0.0, sum2 / N - res.pheno.mean_act * res.pheno.mean_act));
    res.pheno.active_frac = static_cast<double>(act) / N;
    res.pheno.quiet_frac = static_cast<double>(quiet) / N;
    res.pheno.temporal_delta = delta_cnt > 0 ? delta_acc / delta_cnt : 0.0;
    res.pheno.persistence_ratio = (mid_active > 1e-6) ? (res.pheno.active_frac / mid_active) : 0.0;
    res.pheno.regime = classify_regime(res.pheno.finite_ok, res.pheno.active_frac, res.pheno.mean_act,
                                       res.pheno.std_act, res.pheno.temporal_delta, res.pheno.persistence_ratio);

    // Same-port, disjoint-downstream probe with FROZEN programs (m continues evolving identically!)
    if (res.pheno.finite_ok && ckpt.N == N) {
        PortMasks pm = build_port_masks(N, seed ^ 0xCAFEULL);
        auto run_f6_branch = [&](int cue_mode, double& dose_out, std::vector<float>& out_a) -> bool {
            F6State cur = ckpt;
            dose_out = 0.0;
            uint32_t psteps = 24;
            for (uint32_t t = 0; t < psteps; ++t) {
                if ((cue_mode == 1 && (t == 0 || t == 1)) || (cue_mode == 2 && (t == 0 || t == 3))) {
                    for (uint32_t idx : pm.port_in) {
                        float before = cur.a[idx];
                        cur.a[idx] = std::clamp(cur.a[idx] + 0.28f, -1.0f, 1.0f);
                        dose_out += std::abs(cur.a[idx] - before);
                    }
                }
                if (wd && (t % 8 == 0) && !wd->check()) {
                    res.pheno.aborted_watchdog = true;
                    res.pheno.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
                    return false;
                }
                if (!step_f6_one(g, cur, F6Arm::F6a_FROZEN_MIX, t, num_threads, res, nullptr, true)) {
                    return false;
                }
            }
            out_a = std::move(cur.a);
            return true;
        };
        std::vector<float> a0, aA, aB;
        double d0 = 0.0;
        bool okp = run_f6_branch(0, d0, a0) &&
                   run_f6_branch(1, res.pheno.realized_dose_A, aA) &&
                   run_f6_branch(2, res.pheno.realized_dose_B, aB);
        if (!okp && !res.pheno.aborted_watchdog) {
            res.pheno.probe_finite_ok = false;
        } else if (okp) {
            auto mask_rms = [&](const std::vector<float>& x, const std::vector<float>& y) {
                double acc = 0.0;
                for (uint32_t idx : pm.port_out) {
                    double d = static_cast<double>(x[idx]) - y[idx];
                    acc += d * d;
                }
                return pm.port_out.empty() ? 0.0 : std::sqrt(acc / pm.port_out.size());
            };
            res.pheno.cueAB_out_l2_t30 = mask_rms(aA, aB);
            res.pheno.cue0_out_l2_t30 = mask_rms(aA, a0);
            res.pheno.dose_rel_diff = std::abs(res.pheno.realized_dose_A - res.pheno.realized_dose_B) /
                                      std::max(1e-6, 0.5 * (res.pheno.realized_dose_A + res.pheno.realized_dose_B));
            res.pheno.dose_balanced = (res.pheno.dose_rel_diff <= kDoseRelTolerance) && (res.pheno.realized_dose_A > 1e-4);
            res.pheno.selectivity_eligible = res.pheno.valid_dynamics() && res.pheno.probe_finite_ok && res.pheno.dose_balanced;

            // Matched causal lesion for F6 (count/activity/degree-matched target vs nontarget; Wave 1B upgrade!)
            if (res.pheno.selectivity_eligible) {
                std::vector<uint8_t> excl(N, 0);
                for (uint32_t i : pm.port_in) excl[i] = 1;
                for (uint32_t i : pm.port_out) excl[i] = 1;
                uint32_t K = std::max(8u, std::min(256u, N / 64));
                struct Cand { uint32_t id; float mag; uint32_t deg; };
                std::vector<Cand> cands;
                for (uint32_t i = 0; i < N; ++i) {
                    if (excl[i]) continue;
                    float mag = std::abs(ckpt.a[i]);
                    if (mag > 0.10f) cands.push_back({i, mag, static_cast<uint32_t>(g.row_ptr[i + 1] - g.row_ptr[i])});
                }
                // Deterministic strict weak order using quantized magnitude bins (PI Blocker 3 fix)
                std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
                    int bx = static_cast<int>(x.mag * 50.0f);
                    int by = static_cast<int>(y.mag * 50.0f);
                    if (bx != by) return bx > by;
                    if (x.deg != y.deg) return x.deg > y.deg;
                    return x.id < y.id;
                });
                uint32_t pairs = std::min(K, static_cast<uint32_t>(cands.size() / 2));
                res.pheno.lesion_matched_count = pairs;
                if (pairs > 0) {
                    auto run_les = [&](bool is_target, int cue_mode, std::vector<float>& out_a) -> bool {
                        F6State cur = ckpt;
                        for (uint32_t k = 0; k < pairs; ++k) cur.a[cands[2 * k + (is_target ? 0 : 1)].id] = 0.0f;
                        uint32_t psteps = 24;
                        for (uint32_t t = 0; t < psteps; ++t) {
                            if ((cue_mode == 1 && (t == 0 || t == 1)) || (cue_mode == 2 && (t == 0 || t == 3))) {
                                for (uint32_t idx : pm.port_in) cur.a[idx] = std::clamp(cur.a[idx] + 0.28f, -1.0f, 1.0f);
                            }
                            if (!step_f6_one(g, cur, F6Arm::F6a_FROZEN_MIX, t, num_threads, res, nullptr, true)) return false;
                        }
                        out_a = std::move(cur.a);
                        return true;
                    };
                    std::vector<float> tA, tB, ntA, ntB;
                    if (run_les(true, 1, tA) && run_les(true, 2, tB) && run_les(false, 1, ntA) && run_les(false, 2, ntB)) {
                        res.pheno.lesion_target_signed_loss = res.pheno.cueAB_out_l2_t30 - mask_rms(tA, tB);
                        res.pheno.lesion_nontarget_signed_loss = res.pheno.cueAB_out_l2_t30 - mask_rms(ntA, ntB);
                    }
                }
            }
        }
    }

    std::unordered_map<uint64_t, uint32_t> hash_counts;
    double eff_ops_sum = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        const auto& p = st.bank[st.prog_id[i]];
        hash_counts[p.hash]++;
        eff_ops_sum += p.effective_ops();
    }
    res.unique_programs = static_cast<uint32_t>(hash_counts.size());
    res.mean_effective_ops = eff_ops_sum / N;
    res.nop_fraction = 1.0 - (res.mean_effective_ops / static_cast<double>(kProgramLen));
    uint32_t max_share = 0;
    for (const auto& kv : hash_counts) max_share = std::max(max_share, kv.second);
    res.top_program_share = static_cast<double>(max_share) / N;
    res.bank_reclaims = st.bank_reclaims;
    res.bank_saturation_events = st.bank_saturation_events;
    res.degeneracy_flag = (res.top_program_share > 0.85) || (res.nop_fraction > 0.75);
    res.pheno.effective_edge_ops = static_cast<uint64_t>(steps) * g.num_edges();
    res.pheno.wall_sec = now_sec() - t0;
    return res;
}

} // namespace exp0012
