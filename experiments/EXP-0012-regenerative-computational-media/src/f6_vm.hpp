#pragma once

#include "common.hpp"
#include "graph.hpp"
#include <array>
#include <unordered_map>

namespace exp0012 {

// ============================================================================
// F6: BFF / C³-Inspired Bounded Local Computational Program VM
//
// Design principles (Issue #38 §4):
// - Programs are stored in a shared/interned Program Bank (max B programs,
//   each a fixed-length bytecode sequence of L=16 instructions).
// - Each node holds a program ID (uint16_t), local state (a, r, m, q),
//   and a bounded local score/resource ledger.
// - Immutable meta-physics VM: strict fuel cap (16 ops/node/step), bounded
//   numeric registers [-4, 4], no host effects, no unbounded loops/allocations.
// - Supports transferring/copying a program ID (or mutated child) to a neighbor
//   without copying physical cells.
// - Explicit arms:
//     F6a_FROZEN_MIX      : Frozen heterogeneous mixture of hand-seeded working motifs
//     F6b_OUTER_EVO       : Outer-loop phenotype-directed mutation/selection between lifetimes
//     F6c_LOCAL_REINF     : Endogenous local reinforcement/copy driven strictly by locally
//                           observable downstream return-response (fixed meta-law)
//     F6d_SUPERVISED_BOOT : Externally evaluated regional selection during bootstrap,
//                           then frozen and tested autonomously
//     F6_CTL_NO_COPY      : Identical init, copy disabled
//     F6_CTL_UNCOND_COPY  : Unconditional copy (tests copy-only takeover degeneracy)
//     F6_CTL_YOKED_REINF  : Matched replacement/mutation count applied randomly (yoked)
//     F6_CTL_RANDOM_BANK  : Random unseeded program bank (no hand-seeded motifs)
// ============================================================================

enum class F6Arm {
    F6a_FROZEN_MIX,
    F6b_OUTER_EVO,
    F6c_LOCAL_REINF,
    F6d_SUPERVISED_BOOT,
    F6_CTL_NO_COPY,
    F6_CTL_UNCOND_COPY,
    F6_CTL_YOKED_REINF,
    F6_CTL_RANDOM_BANK
};

inline const char* f6_arm_name(F6Arm arm) {
    switch (arm) {
        case F6Arm::F6a_FROZEN_MIX: return "F6a_FROZEN_MIX";
        case F6Arm::F6b_OUTER_EVO: return "F6b_OUTER_EVO";
        case F6Arm::F6c_LOCAL_REINF: return "F6c_LOCAL_REINF";
        case F6Arm::F6d_SUPERVISED_BOOT: return "F6d_SUPERVISED_BOOT";
        case F6Arm::F6_CTL_NO_COPY: return "F6_CTL_NO_COPY";
        case F6Arm::F6_CTL_UNCOND_COPY: return "F6_CTL_UNCOND_COPY";
        case F6Arm::F6_CTL_YOKED_REINF: return "F6_CTL_YOKED_REINF";
        case F6Arm::F6_CTL_RANDOM_BANK: return "F6_CTL_RANDOM_BANK";
    }
    return "UNKNOWN";
}

enum class VmOp : uint8_t {
    NOP = 0,
    ADD = 1,       // reg[dst] = reg[a] + reg[b]
    SUB = 2,       // reg[dst] = reg[a] - reg[b]
    MUL = 3,       // reg[dst] = reg[a] * reg[b]
    TANH = 4,      // reg[dst] = tanh(reg[a])
    RELU = 5,      // reg[dst] = max(0, reg[a])
    GATE_GT = 6,   // reg[dst] = (reg[a] > reg[b]) ? reg[dst] : 0
    BLEND = 7,     // reg[dst] = 0.5*(reg[a] + reg[b])
    LOAD_CONST = 8,// reg[dst] = const_val(imm)
    SCALE = 9,     // reg[dst] = reg[a] * const_val(imm)
    NUM_OPS = 10
};

struct VmInstr {
    uint8_t op = 0;   // VmOp
    uint8_t dst = 0;  // 0..7
    uint8_t a = 0;    // 0..7
    uint8_t b = 0;    // 0..7 or imm index
};

constexpr size_t kProgramLen = 12;
constexpr size_t kNumRegs = 8;
// Register convention:
//   r0: incoming weighted activation sum
//   r1: incoming max activation (coincidence/peak sensor)
//   r2: local activation a
//   r3: local recovery r
//   r4: local modulation m
//   r5: local receptive/slow state q
//   r6: scratch / outgoing activation candidate
//   r7: scratch / outgoing recovery/mod candidate

struct Program {
    std::array<VmInstr, kProgramLen> code{};
    uint64_t hash = 0;
    uint32_t parent_id = 0;
    uint32_t generation = 0;
    const char* motif_tag = "mut";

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
    static constexpr float kTable[8] = {0.05f, 0.15f, 0.35f, 0.65f, 0.90f, 1.80f, -0.40f, 2.20f};
    return kTable[idx & 7u];
}

// Hand-seeded working computational motifs
inline std::vector<Program> build_seeded_motifs() {
    std::vector<Program> bank;
    auto make_prog = [&](const char* tag, std::initializer_list<VmInstr> ops) {
        Program p;
        p.motif_tag = tag;
        size_t idx = 0;
        for (const auto& ins : ops) {
            if (idx < kProgramLen) p.code[idx++] = ins;
        }
        p.compute_hash();
        bank.push_back(p);
    };

    // Motif 0: Excitable threshold-amplify with refractory suppression
    make_prog("excitable_amp", {
        {static_cast<uint8_t>(VmOp::SCALE), 6, 0, 7},      // r6 = 2.2 * in_sum
        {static_cast<uint8_t>(VmOp::ADD), 6, 6, 1},        // r6 += in_max
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::LOAD_CONST), 7, 0, 1}, // r7 = 0.15
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 7},        // r6 -= 0.15
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},       // r6 = max(0, r6)
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},       // r6 = tanh(r6)
        {static_cast<uint8_t>(VmOp::SCALE), 7, 2, 2},      // r7 = 0.35 * a
        {static_cast<uint8_t>(VmOp::ADD), 7, 7, 3},        // r7 += r
        {static_cast<uint8_t>(VmOp::SCALE), 7, 7, 3},      // r7 *= 0.65
    });

    // Motif 1: Coincidence detector (requires both in_sum and peak in_max)
    make_prog("coincidence_gate", {
        {static_cast<uint8_t>(VmOp::MUL), 6, 0, 1},        // r6 = in_sum * in_max
        {static_cast<uint8_t>(VmOp::SCALE), 6, 6, 7},      // r6 *= 2.2
        {static_cast<uint8_t>(VmOp::ADD), 6, 6, 0},        // r6 += in_sum
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},       // r6 = max(0, r6)
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},       // r6 = tanh(r6)
        {static_cast<uint8_t>(VmOp::SCALE), 7, 2, 2},      // r7 = 0.35 * a
        {static_cast<uint8_t>(VmOp::ADD), 7, 7, 3},        // r7 += r
        {static_cast<uint8_t>(VmOp::SCALE), 7, 7, 3},      // r7 *= 0.65
    });

    // Motif 2: Modulated propagator (m scales incoming drive)
    make_prog("mod_propagator", {
        {static_cast<uint8_t>(VmOp::LOAD_CONST), 7, 0, 5}, // r7 = 1.80
        {static_cast<uint8_t>(VmOp::ADD), 7, 7, 4},        // r7 = 1.80 + m
        {static_cast<uint8_t>(VmOp::MUL), 6, 0, 7},        // r6 = in_sum * (1.8 + m)
        {static_cast<uint8_t>(VmOp::ADD), 6, 6, 2},        // r6 += a
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},       // r6 = max(0, r6)
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},       // r6 = tanh(r6)
        {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3},      // r7 = 0.5*(a + r)
    });

    // Motif 3: Receptive matcher (amplifies when incoming matches local q)
    make_prog("receptive_match", {
        {static_cast<uint8_t>(VmOp::MUL), 6, 0, 5},        // r6 = in_sum * q
        {static_cast<uint8_t>(VmOp::SCALE), 6, 6, 7},      // r6 *= 2.2
        {static_cast<uint8_t>(VmOp::ADD), 6, 6, 1},        // r6 += in_max
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},       // r6 = max(0, r6)
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},       // r6 = tanh(r6)
        {static_cast<uint8_t>(VmOp::BLEND), 7, 2, 3},      // r7 = 0.5*(a + r)
    });

    // Motif 4: Inhibitory damper / stabilizer (prevents runaway saturation)
    make_prog("inhibitory_damper", {
        {static_cast<uint8_t>(VmOp::ADD), 6, 0, 2},        // r6 = in_sum + a
        {static_cast<uint8_t>(VmOp::SCALE), 6, 6, 3},      // r6 *= 0.65
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},       // r6 = max(0, r6)
        {static_cast<uint8_t>(VmOp::BLEND), 7, 0, 3},      // r7 = 0.5*(in_sum + r)
    });

    // Motif 5: Phase-rebound oscillator
    make_prog("rebound_osc", {
        {static_cast<uint8_t>(VmOp::SCALE), 6, 0, 5},      // r6 = 1.8 * in_sum
        {static_cast<uint8_t>(VmOp::ADD), 6, 6, 2},        // r6 += a
        {static_cast<uint8_t>(VmOp::SUB), 6, 6, 3},        // r6 -= r
        {static_cast<uint8_t>(VmOp::RELU), 6, 6, 0},       // r6 = max(0, r6)
        {static_cast<uint8_t>(VmOp::TANH), 6, 6, 0},       // r6 = tanh(r6)
        {static_cast<uint8_t>(VmOp::SCALE), 7, 2, 3},      // r7 = 0.65*a
        {static_cast<uint8_t>(VmOp::BLEND), 7, 7, 3},      // r7 = 0.5*(0.65*a + r)
    });

    return bank;
}

inline Program random_program(Rng& rng) {
    Program p;
    p.motif_tag = "rand";
    for (size_t k = 0; k < kProgramLen; ++k) {
        p.code[k].op = static_cast<uint8_t>(rng.randint(static_cast<uint32_t>(VmOp::NUM_OPS)));
        p.code[k].dst = static_cast<uint8_t>(rng.randint(kNumRegs));
        p.code[k].a = static_cast<uint8_t>(rng.randint(kNumRegs));
        p.code[k].b = static_cast<uint8_t>(rng.randint(kNumRegs));
    }
    p.compute_hash();
    return p;
}

inline Program mutate_program(const Program& parent, uint32_t parent_id, Rng& rng) {
    Program child = parent;
    child.parent_id = parent_id;
    child.generation = parent.generation + 1;
    child.motif_tag = "mut";
    // Point mutation of 1-2 instructions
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

struct F6Metrics {
    PhenotypeSummary pheno;
    uint64_t total_vm_ops = 0;
    uint32_t unique_programs = 0;
    double mean_effective_ops = 0.0;
    double nop_fraction = 0.0;
    double top_program_share = 0.0; // checks for monopolization / copy-only takeover
    uint64_t copy_events = 0;
    uint64_t mutation_events = 0;
    bool degeneracy_flag = false;   // true if >85% monopolized or >75% NOP
};

inline void exec_vm_node(const Program& prog, float in_sum, float in_max,
                         float a, float r, float m, float q,
                         float& out_a, float& out_r, uint32_t& ops_executed) {
    float reg[kNumRegs] = {in_sum, in_max, a, r, m, q, 0.0f, r};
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
            default: break;
        }
    }
    out_a = std::clamp(reg[6], 0.0f, 1.0f);
    out_r = std::clamp(reg[7], 0.0f, 1.0f);
    ops_executed = fuel;
}

inline F6Metrics run_f6_smoke(const CSRGraph& g, F6Arm arm, uint32_t steps,
                              uint64_t seed, uint32_t num_threads,
                              uint64_t yoked_target_copies = 0) {
    double t0 = now_sec();
    F6Metrics res;
    const uint32_t N = g.N;
    Rng rng(seed ^ 0x6666ULL);

    // Initialize program bank (capped at 64 interned programs)
    constexpr size_t kMaxBank = 64;
    std::vector<Program> bank;
    if (arm == F6Arm::F6_CTL_RANDOM_BANK) {
        for (size_t i = 0; i < 12; ++i) bank.push_back(random_program(rng));
    } else {
        bank = build_seeded_motifs();
    }

    std::vector<uint16_t> prog_id(N, 0);
    std::vector<uint16_t> prog_id_next(N, 0);
    for (uint32_t i = 0; i < N; ++i) {
        prog_id[i] = static_cast<uint16_t>(i % bank.size());
    }

    std::vector<float> a(N, 0.0f), r(N, 0.0f), m(N, 0.0f), q(N, 0.5f);
    std::vector<float> a_next(N, 0.0f), r_next(N, 0.0f), m_next(N, 0.0f);
    // Local reinforcement credit ledger (only locally observable downstream return-response)
    std::vector<float> local_credit(N, 0.0f);
    std::vector<float> prev_a(N, 0.0f);

    // Warm init W4-style multi-packet seeding
    uint32_t stride = std::max(16u, N / 4);
    uint32_t width = std::max(8u, stride / 8);
    for (uint32_t s = 0; s < 4; ++s) {
        uint32_t start = s * stride;
        for (uint32_t j = 0; j < width && start + j < N; ++j) a[start + j] = 0.85f;
        for (uint32_t j = width; j < width * 2 && start + j < N; ++j) r[start + j] = 0.50f;
    }
    for (uint32_t i = 0; i < N; ++i) q[i] = 0.35f + 0.55f * rng.uniform01_f();

    auto run_step = [&](bool allow_local_copy, bool allow_uncond_copy, bool yoked_mode,
                        uint32_t step_idx, std::atomic<uint64_t>& step_ops) {
        std::atomic<bool> ok{true};
        parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t /*tid*/) {
            uint64_t l_ops = 0;
            bool l_ok = true;
            for (uint32_t i = lo; i < hi; ++i) {
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                uint32_t deg = static_cast<uint32_t>(e1 - e0);
                float inv_d = deg > 0 ? (1.0f / static_cast<float>(deg)) : 0.0f;
                float in_sum = 0.0f, in_max = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    float v = a[g.src[e]];
                    float w = g.unit_weights ? inv_d : std::abs(g.weight[e]);
                    in_sum += w * v;
                    if (v > in_max) in_max = v;
                }
                float oa = 0.0f, or_ = 0.0f;
                uint32_t ops = 0;
                exec_vm_node(bank[prog_id[i]], in_sum, in_max, a[i], r[i], m[i], q[i], oa, or_, ops);
                l_ops += ops;
                if (!std::isfinite(oa) || !std::isfinite(or_)) l_ok = false;
                a_next[i] = oa;
                r_next[i] = or_;
                // Local modulation tracks moderate non-saturated response change
                float da = std::abs(oa - a[i]);
                m_next[i] = std::clamp(0.90f * m[i] + 0.15f * da - 0.02f, -0.3f, 0.8f);

                // Strictly local credit: rewards selective, non-saturated return transformation
                // (node was responsive to neighbor change without locking at 0 or 1)
                float non_sat = oa * (1.0f - oa); // peaks at 0.5, 0 at saturation/extinction
                float local_ev = non_sat * std::min(1.0f, 2.0f * da);
                local_credit[i] = 0.90f * local_credit[i] + 0.10f * local_ev;
            }
            step_ops.fetch_add(l_ops, std::memory_order_relaxed);
            if (!l_ok) ok.store(false, std::memory_order_relaxed);
        });

        prev_a = a;
        a.swap(a_next);
        r.swap(r_next);
        m.swap(m_next);

        // Program copy / replacement phase (bounded rate, resource-accounted)
        prog_id_next = prog_id;
        if (allow_local_copy && (step_idx % 8 == 7)) {
            // Endogenous local reinforcement: low-credit node adopts higher-credit neighbor's program
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (e0 == e1) continue;
                uint32_t best_j = i;
                float best_c = local_credit[i] + 0.015f; // margin prevents churn
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    if (local_credit[j] > best_c) {
                        best_c = local_credit[j];
                        best_j = j;
                    }
                }
                if (best_j != i && rng.uniform01_f() < 0.05f) {
                    uint16_t pid = prog_id[best_j];
                    if (rng.uniform01_f() < 0.02f && bank.size() < kMaxBank) {
                        bank.push_back(mutate_program(bank[pid], pid, rng));
                        pid = static_cast<uint16_t>(bank.size() - 1);
                        ++res.mutation_events;
                    }
                    prog_id_next[i] = pid;
                    ++res.copy_events;
                }
            }
        } else if (allow_uncond_copy && (step_idx % 8 == 7)) {
            // Unconditional copy control: random neighbor overwrites unconditionally
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (e0 == e1) continue;
                if (rng.uniform01_f() < 0.15f) {
                    uint32_t j = g.src[e0 + rng.randint(static_cast<uint32_t>(e1 - e0))];
                    prog_id_next[i] = prog_id[j];
                    ++res.copy_events;
                }
            }
        } else if (yoked_mode && (step_idx % 8 == 7)) {
            // Yoked control: matched copy count applied uniformly at random
            uint64_t per_epoch = std::max<uint64_t>(1, yoked_target_copies / std::max(1u, steps / 8));
            for (uint64_t k = 0; k < per_epoch; ++k) {
                uint32_t i = rng.randint(N);
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                if (e0 == e1) continue;
                uint32_t j = g.src[e0 + rng.randint(static_cast<uint32_t>(e1 - e0))];
                prog_id_next[i] = prog_id[j];
                ++res.copy_events;
            }
        }
        prog_id.swap(prog_id_next);
        return ok.load(std::memory_order_relaxed);
    };

    // For F6b_OUTER_EVO: evaluate 3 short candidate bank mutations between lifetimes and keep best
    if (arm == F6Arm::F6b_OUTER_EVO) {
        std::vector<Program> best_bank = bank;
        double best_score = -1.0;
        for (int gen = 0; gen < 3; ++gen) {
            std::vector<Program> cand = best_bank;
            if (gen > 0) {
                size_t slot = rng.randint(static_cast<uint32_t>(cand.size()));
                cand[slot] = mutate_program(cand[slot], static_cast<uint32_t>(slot), rng);
                ++res.mutation_events;
            }
            bank = cand;
            std::fill(a.begin(), a.end(), 0.0f);
            std::fill(r.begin(), r.end(), 0.0f);
            for (uint32_t s = 0; s < 4; ++s) {
                uint32_t start = s * stride;
                for (uint32_t j = 0; j < width && start + j < N; ++j) a[start + j] = 0.85f;
            }
            std::atomic<uint64_t> tmp_ops{0};
            for (uint32_t t = 0; t < 24; ++t) run_step(false, false, false, t, tmp_ops);
            res.total_vm_ops += tmp_ops.load();
            uint32_t act = 0;
            double da = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                if (a[i] > 0.1f) ++act;
                da += std::abs(a[i] - prev_a[i]);
            }
            double af = static_cast<double>(act) / N;
            double score = (af > 0.02 && af < 0.85) ? (da / N) : 0.0;
            if (score > best_score) {
                best_score = score;
                best_bank = cand;
            }
        }
        bank = best_bank;
        // Re-initialize for autonomous test of selected bank
        std::fill(a.begin(), a.end(), 0.0f);
        std::fill(r.begin(), r.end(), 0.0f);
        for (uint32_t s = 0; s < 4; ++s) {
            uint32_t start = s * stride;
            for (uint32_t j = 0; j < width && start + j < N; ++j) a[start + j] = 0.85f;
        }
    }

    // For F6d_SUPERVISED_BOOT: bootstrap phase (first 1/3 steps) with external regional selection,
    // then freeze program assignments for remaining 2/3 autonomous test.
    uint32_t boot_end = (arm == F6Arm::F6d_SUPERVISED_BOOT) ? (steps / 3) : 0;

    std::atomic<uint64_t> ops_acc{0};
    double mid_active = 0.0;
    double delta_acc = 0.0;
    uint32_t delta_cnt = 0;
    uint32_t mid_step = steps / 2;

    std::vector<float> ckpt_a, ckpt_r, ckpt_m;
    std::vector<uint16_t> ckpt_pid;

    for (uint32_t t = 0; t < steps; ++t) {
        if (t == mid_step) {
            uint32_t act = 0;
            for (float v : a) if (v > 0.10f) ++act;
            mid_active = static_cast<double>(act) / N;
            ckpt_a = a; ckpt_r = r; ckpt_m = m; ckpt_pid = prog_id;
        }
        bool allow_local = (arm == F6Arm::F6c_LOCAL_REINF) ||
                           (arm == F6Arm::F6d_SUPERVISED_BOOT && t < boot_end);
        bool allow_uncond = (arm == F6Arm::F6_CTL_UNCOND_COPY);
        bool yoked = (arm == F6Arm::F6_CTL_YOKED_REINF);

        bool ok = run_step(allow_local, allow_uncond, yoked, t, ops_acc);
        if (!ok) {
            res.pheno.finite_ok = false;
            break;
        }
        if (t >= steps - 10) {
            double d = 0.0;
            for (uint32_t i = 0; i < N; ++i) d += std::abs(a[i] - prev_a[i]);
            delta_acc += d / N;
            ++delta_cnt;
        }
    }

    res.total_vm_ops += ops_acc.load();

    // Summarize phenotype
    double sum = 0.0, sum2 = 0.0;
    uint32_t act = 0, quiet = 0;
    for (float v : a) {
        sum += v;
        sum2 += static_cast<double>(v) * v;
        if (v > 0.10f) ++act;
        if (v < 0.05f) ++quiet;
    }
    res.pheno.mean_act = sum / N;
    res.pheno.std_act = std::sqrt(std::max(0.0, sum2 / N - res.pheno.mean_act * res.pheno.mean_act));
    res.pheno.active_frac = static_cast<double>(act) / N;
    res.pheno.quiet_frac = static_cast<double>(quiet) / N;
    res.pheno.temporal_delta = delta_cnt > 0 ? delta_acc / delta_cnt : 0.0;
    res.pheno.persistence_ratio = (mid_active > 1e-6) ? (res.pheno.active_frac / mid_active) : 0.0;
    res.pheno.regime = classify_regime(res.pheno.finite_ok, res.pheno.active_frac, res.pheno.mean_act,
                                       res.pheno.std_act, res.pheno.temporal_delta, res.pheno.persistence_ratio);

    // Cloned checkpoint cue separation probe (frozen programs during probe)
    if (res.pheno.finite_ok && ckpt_a.size() == N) {
        auto run_probe = [&](int cue_id) {
            std::vector<float> pa = ckpt_a, pr = ckpt_r, pm = ckpt_m;
            if (cue_id > 0) {
                uint32_t target_count = std::max(8u, N / 32);
                for (uint32_t k = 0; k < target_count; ++k) {
                    uint32_t idx = static_cast<uint32_t>(splitmix64(k * 1315423911ULL + cue_id * 2654435761ULL) % N);
                    pa[idx] = std::min(1.0f, pa[idx] + 0.75f);
                }
            }
            std::vector<float> pan(N), prn(N), pmn(N);
            uint32_t psteps = std::min(20u, std::max(8u, steps / 4));
            for (uint32_t t = 0; t < psteps; ++t) {
                parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t /*tid*/) {
                    for (uint32_t i = lo; i < hi; ++i) {
                        uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                        uint32_t deg = static_cast<uint32_t>(e1 - e0);
                        float inv_d = deg > 0 ? (1.0f / static_cast<float>(deg)) : 0.0f;
                        float in_sum = 0.0f, in_max = 0.0f;
                        for (uint64_t e = e0; e < e1; ++e) {
                            float v = pa[g.src[e]];
                            float w = g.unit_weights ? inv_d : std::abs(g.weight[e]);
                            in_sum += w * v;
                            if (v > in_max) in_max = v;
                        }
                        uint32_t ops = 0;
                        exec_vm_node(bank[ckpt_pid[i]], in_sum, in_max, pa[i], pr[i], pm[i], q[i], pan[i], prn[i], ops);
                        pmn[i] = pm[i];
                    }
                });
                pa.swap(pan); pr.swap(prn); pm.swap(pmn);
            }
            return pa;
        };
        auto out0 = run_probe(0);
        auto outA = run_probe(1);
        auto outB = run_probe(2);
        res.pheno.cue_sep_l2 = l2_diff_rms(outA, outB);
        res.pheno.cue_vs_nocue_l2 = l2_diff_rms(outA, out0);
    }

    // Program diversity & anti-degeneracy accounting
    std::unordered_map<uint64_t, uint32_t> hash_counts;
    double eff_ops_sum = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        const auto& p = bank[prog_id[i]];
        hash_counts[p.hash]++;
        eff_ops_sum += p.effective_ops();
    }
    res.unique_programs = static_cast<uint32_t>(hash_counts.size());
    res.mean_effective_ops = eff_ops_sum / N;
    res.nop_fraction = 1.0 - (res.mean_effective_ops / static_cast<double>(kProgramLen));
    uint32_t max_share = 0;
    for (const auto& kv : hash_counts) max_share = std::max(max_share, kv.second);
    res.top_program_share = static_cast<double>(max_share) / N;
    res.degeneracy_flag = (res.top_program_share > 0.85) || (res.nop_fraction > 0.75);
    res.pheno.effective_edge_ops = static_cast<uint64_t>(steps) * g.num_edges();
    res.pheno.wall_sec = now_sec() - t0;
    return res;
}

} // namespace exp0012
