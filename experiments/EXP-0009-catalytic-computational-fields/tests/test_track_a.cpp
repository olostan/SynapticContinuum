#include "test_track_a.hpp"
#include "../src/rng.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace c3f {

namespace {

struct TestRecord {
    std::string id;
    bool passed = false;
    std::string detail;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

static void make_a1_heads_rep(uint8_t rep[64]) {
    std::memset(rep, 0x01, 64);
    rep[0] = 0x80; rep[1] = 0x40; rep[2] = '.'; rep[3] = '[';
    rep[4] = '}';  rep[5] = '>';  rep[6] = '.'; rep[7] = ']';
    rep[63] = 0x00;
}

static void make_a1_noheads_rep(uint8_t rep[64]) {
    std::memset(rep, 0x01, 64);
    int idx = 0;
    rep[idx++] = 0x00;
    for (int k = 0; k < 8; ++k) rep[idx++] = '+';
    rep[idx++] = '[';
    for (int k = 0; k < 8; ++k) rep[idx++] = '}';
    rep[idx++] = '-'; rep[idx++] = ']';
    rep[idx++] = '.'; rep[idx++] = '>'; rep[idx++] = '}';
    rep[idx++] = '['; rep[idx++] = '.'; rep[idx++] = '}'; rep[idx++] = '>'; rep[idx++] = ']';
    rep[idx++] = '.';
    rep[63] = 0x00;
}

static TestRecord run_a1(MetalEngine& metal) {
    TestRecord rec{"A1_BFF_KNOWN_REP", true, ""};
    std::ostringstream oss;

    uint8_t all1[64];
    std::memset(all1, 0x01, 64);

    // 1. bff_heads forward & reverse vs independently sourced cubff@f212e849 golden vectors
    uint8_t rep_h[64];
    make_a1_heads_rep(rep_h);
    {
        uint8_t tape[128];
        std::memcpy(tape, rep_h, 64);
        std::memcpy(tape + 64, all1, 64);
        auto er = f1_evaluate_tape(tape, 8192, true);
        uint64_t h = fnv1a_64(tape, 128);
        bool ok = (er.steps == 370 && er.ops == 256 &&
                   std::memcmp(tape, rep_h, 64) == 0 &&
                   std::memcmp(tape + 64, rep_h, 64) == 0 &&
                   h == 0xa36eaa6804685699ULL);
        if (!ok) { rec.passed = false; oss << "[FAIL heads_fwd steps=" << er.steps << " ops=" << er.ops << "] "; }

        std::memcpy(tape, all1, 64);
        std::memcpy(tape + 64, rep_h, 64);
        auto er_rev = f1_evaluate_tape(tape, 8192, true);
        uint64_t h_rev = fnv1a_64(tape, 128);
        bool ok_rev = (er_rev.steps == 626 && er_rev.ops == 506 &&
                       std::memcmp(tape, rep_h, 64) != 0 &&
                       std::memcmp(tape + 64, rep_h, 64) == 0 &&
                       h_rev == 0x31413481c09c80c7ULL);
        if (!ok_rev) { rec.passed = false; oss << "[FAIL heads_rev steps=" << er_rev.steps << " ops=" << er_rev.ops << "] "; }

        uint32_t csr = f1_check_selfrep_upstream(rep_h, cubff_seed_fn(101, 0), 0, 1, true);
        if (csr != 64) { rec.passed = false; oss << "[FAIL CheckSelfRep heads=" << csr << "] "; }
        auto causal = f1_check_causal_selfrep(rep_h, 777, true);
        if (!causal.left_only || !causal.exact_full_copy_left || causal.classification != "exact_full_copy") {
            rec.passed = false;
            oss << "[FAIL causal heads class=" << causal.classification << "] ";
        }

        // Negative controls for causal self-rep: all-zero eraser & neutral NOP must NEVER pass!
        uint8_t zero_eraser[64] = {};
        auto cz = f1_check_causal_selfrep(zero_eraser, 777, true);
        if (cz.functional_daughter_left || cz.functional_daughter_right || cz.classification != "zero_eraser") {
            rec.passed = false;
            oss << "[FAIL zero_eraser negative control class=" << cz.classification << "] ";
        }
        uint8_t nop_tape[64];
        std::memset(nop_tape, 'A', 64);
        auto cn = f1_check_causal_selfrep(nop_tape, 777, true);
        if (cn.functional_daughter_left || cn.functional_daughter_right || cn.classification != "neutral_nop") {
            rec.passed = false;
            oss << "[FAIL neutral_nop negative control class=" << cn.classification << "] ";
        }
    }

    // 2. bff_noheads forward & reverse vs upstream golden vectors
    uint8_t rep_n[64];
    make_a1_noheads_rep(rep_n);
    {
        uint8_t tape[128];
        std::memcpy(tape, rep_n, 64);
        std::memcpy(tape + 64, all1, 64);
        auto er = f1_evaluate_tape(tape, 8192, false);
        uint64_t h = fnv1a_64(tape, 128);
        bool ok = (er.steps == 508 && er.ops == 436 &&
                   std::memcmp(tape, rep_n, 64) == 0 &&
                   std::memcmp(tape + 64, rep_n, 64) == 0 &&
                   h == 0x145a323d6f6bd3c9ULL);
        if (!ok) { rec.passed = false; oss << "[FAIL noheads_fwd steps=" << er.steps << " ops=" << er.ops << "] "; }

        std::memcpy(tape, all1, 64);
        std::memcpy(tape + 64, rep_n, 64);
        auto er_rev = f1_evaluate_tape(tape, 8192, false);
        uint64_t h_rev = fnv1a_64(tape, 128);
        bool ok_rev = (er_rev.steps == 228 && er_rev.ops == 163 &&
                       std::memcmp(tape, rep_n, 64) != 0 &&
                       std::memcmp(tape + 64, rep_n, 64) != 0 &&
                       h_rev == 0x122e1da4c54c7436ULL);
        if (!ok_rev) { rec.passed = false; oss << "[FAIL noheads_rev steps=" << er_rev.steps << " ops=" << er_rev.ops << "] "; }

        uint32_t csr = f1_check_selfrep_upstream(rep_n, cubff_seed_fn(101, 0), 0, 1, false);
        if (csr != 64) { rec.passed = false; oss << "[FAIL CheckSelfRep noheads=" << csr << "] "; }
    }

    // 3. Multi-epoch upstream cubff@f212e849 golden parity (CPU AND Metal bit-exact!)
    for (bool heads : {true, false}) {
        F1State cpu_st{};
        cpu_st.n_cells = 64;
        cpu_st.grid_w = 8;
        cpu_st.grid_h = 8;
        cpu_st.seed = 101;
        cpu_st.fuel = 8192;
        cpu_st.bff_heads = heads;
        cpu_st.spatial_mode = false;
        cpu_st.mutation_prob_u30 = (1u << 18);
        f1_init_cubff(cpu_st, false);

        uint64_t init_h = fnv1a_64(cpu_st.tapes.data(), cpu_st.tapes.size());
        if (init_h != 0x39fca294d699dd36ULL) {
            rec.passed = false;
            oss << "[FAIL InitPrograms golden] ";
        }

        F1State gpu_st = cpu_st;
        for (int e = 0; e < 10; ++e) f1_step_epoch_cpu(cpu_st, 1);
        metal.run_f1_epochs(gpu_st, 10, 4);

        uint64_t exp_fnv = heads ? 0xbdd2e3707b19038dULL : 0x0e9c30155005042dULL;
        uint64_t exp_ops = heads ? 15078ULL : 3658ULL;
        uint64_t cpu_fnv = fnv1a_64(cpu_st.tapes.data(), cpu_st.tapes.size());
        uint64_t gpu_fnv = fnv1a_64(gpu_st.tapes.data(), gpu_st.tapes.size());

        if (cpu_fnv != exp_fnv || cpu_st.telem.ops != exp_ops) {
            rec.passed = false;
            oss << "[FAIL CPU 10ep golden heads=" << heads << " ops=" << cpu_st.telem.ops << "] ";
        }
        if (gpu_fnv != cpu_fnv || gpu_st.telem.ops != cpu_st.telem.ops ||
            gpu_st.telem.bracket_scans != cpu_st.telem.bracket_scans ||
            gpu_st.telem.effective_edits != cpu_st.telem.effective_edits) {
            rec.passed = false;
            oss << "[FAIL Metal vs CPU 10ep heads=" << heads << "] ";
        }
    }

    // 4. A1_F3_REP: 2-generation functional daughter from a=0 on CPU and Metal
    for (bool use_metal : {false, true}) {
        F3State st{};
        st.n_cells = 4;
        st.grid_w = 4;
        st.grid_h = 1;
        st.seed = 42;
        st.mutable_ops = true;
        st.open_boundary = true;
        st.mut_prob_u32 = 0;
        f3_init(st);

        // Zero bank op 0, zero all activations, all NOPs initially
        std::fill(st.act.begin(), st.act.end(), 0.0f);
        std::fill(st.ops.begin(), st.ops.end(), 0u);
        std::fill(st.theta.begin(), st.theta.end(), 0.0f);
        std::fill(st.bank_fp32.begin(), st.bank_fp32.begin() + kF3OpFloats, 0.0f);

        // Construct P_rep on cell 0
        uint32_t* p0 = st.ops.data();
        float* th0 = st.theta.data();
        p0[0] = f3_pack_op(OP_MIX, 0, 0, 0, 128, 0, 0); // alpha_s=0, +0.1*theta[0] = +0.1 > 0
        th0[0] = 1.0f;
        p0[1] = f3_pack_op(OP_PROJ_LR, 0, 0, 0, 0, 0, 0);        // 10,000
        p0[2] = f3_pack_op(OP_DIFFUSE_NBR, 1, 0, 0, 255, 0, 0);  // 5,000
        p0[12] = f3_pack_op(OP_WRITE, 0, 0, 0, 0, 0, 0);         // WRITE_BLOCK4 blk 0 (200k)
        p0[13] = f3_pack_op(OP_WRITE, 0, 4, 0, 0, 0, 0);         // WRITE_BLOCK4 blk 1 (200k)
        p0[14] = f3_pack_op(OP_WRITE, 0, 8, 0, 0, 0, 0);         // WRITE_BLOCK4 blk 2 (200k)
        p0[15] = f3_pack_op(OP_WRITE, 0, 12, 0, 0, 0, 0);        // WRITE_BLOCK4 blk 3 (200k)

        // Gen 1: Phase 0 pairs (0,1) and (2,3)
        if (use_metal) metal.run_f3_epochs(st, 1, 1, 0);
        else f3_step_epoch_cpu(st, 0, 1);

        bool gen1_exact = (std::memcmp(st.ops.data() + 16, p0, 16 * sizeof(uint32_t)) == 0 &&
                           std::memcmp(st.theta.data() + 16, th0, 16 * sizeof(float)) == 0);
        int64_t dr1 = f3_conservation_residual(st);
        uint64_t debit1 = st.telem.r_debit;

        // Reset activation a=0 on ALL cells before Gen 2!
        std::fill(st.act.begin(), st.act.end(), 0.0f);

        // Gen 2: Phase 1 pairs (1,2)
        if (use_metal) metal.run_f3_epochs(st, 1, 1, 1);
        else f3_step_epoch_cpu(st, 1, 1);

        bool gen2_exact = (std::memcmp(st.ops.data() + 32, p0, 16 * sizeof(uint32_t)) == 0 &&
                           std::memcmp(st.theta.data() + 32, th0, 16 * sizeof(float)) == 0);
        int64_t dr2 = f3_conservation_residual(st);
        uint64_t debit2 = st.telem.r_debit - debit1;

        if (!gen1_exact || !gen2_exact || dr1 != 0 || dr2 != 0 || debit1 != 815000 || debit2 != 815000) {
            rec.passed = false;
            oss << "[FAIL A1_F3_REP metal=" << use_metal
                << " g1=" << gen1_exact << " g2=" << gen2_exact
                << " d1=" << debit1 << " d2=" << debit2
                << " dr1=" << dr1 << " dr2=" << dr2 << "] ";
        }
    }

    if (rec.passed) {
        oss << "All upstream cubff@f212e849 golden vectors (heads/noheads single-pair, CheckSelfRep=64, 10-epoch CPU/Metal bit-exact) + F3 2-gen daughter from a=0 (815k/gen, dR=0) passed";
    }
    rec.detail = oss.str();
    return rec;
}

static TestRecord run_a2(MetalEngine& metal) {
    TestRecord rec{"A2_FUEL_EXHAUST", true, ""};
    std::ostringstream oss;

    // 1. bff_noheads infinite loop (CPU)
    {
        uint8_t tape[128] = {};
        tape[0] = '+'; tape[1] = '['; tape[2] = '>'; tape[3] = '<'; tape[4] = ']';
        auto er = f1_evaluate_tape(tape, 8192, false);
        if (er.steps != 8192 || !er.fuel_exhausted) {
            rec.passed = false;
            oss << "[FAIL noheads fuel=" << er.steps << "] ";
        }
    }
    // 2. bff_heads infinite loop (CPU + Metal kernel verification)
    {
        uint8_t tape[128] = {};
        tape[0] = 0x02; tape[1] = 0x40;
        tape[2] = '['; tape[3] = '>'; tape[4] = '<'; tape[5] = ']';
        auto er = f1_evaluate_tape(tape, 8192, true);
        if (er.steps != 8192 || !er.fuel_exhausted) {
            rec.passed = false;
            oss << "[FAIL heads fuel=" << er.steps << "] ";
        }
        F1State mst{};
        mst.n_cells = 2; mst.grid_w = 2; mst.grid_h = 1;
        mst.seed = 1; mst.fuel = 8192; mst.bff_heads = true;
        mst.spatial_mode = false; mst.mutation_prob_u30 = 0;
        f1_init_cubff(mst, true);
        // Set both cells to infinite loop so regardless of shuffle order pair (p1||p2) hits fuel=8192
        std::memcpy(mst.tapes.data(), tape, 64);
        std::memcpy(mst.tapes.data() + 64, tape, 64);
        metal.run_f1_epochs(mst, 1, 1);
        if (mst.telem.steps != 8192 || mst.telem.fuel_exhaust != 1) {
            rec.passed = false;
            oss << "[FAIL Metal fuel_exhaust steps=" << mst.telem.steps << " fex=" << mst.telem.fuel_exhaust << "] ";
        }
    }
    // 3. Unmatched '[' with zero byte at head0 halts cleanly (head0=1 -> tape[1]==0, pc=2 -> '[')
    {
        uint8_t tape[128] = {};
        tape[0] = '>'; tape[1] = 0; tape[2] = '[';
        auto er = f1_evaluate_tape(tape, 8192, false);
        if (er.fuel_exhausted || er.steps != 3) {
            rec.passed = false;
            oss << "[FAIL unmatched '[' steps=" << er.steps << "] ";
        }
    }
    // 4. Unmatched ']' with nonzero byte halts cleanly
    {
        uint8_t tape[128] = {};
        tape[0] = '+'; tape[1] = ']';
        auto er = f1_evaluate_tape(tape, 8192, false);
        if (er.fuel_exhausted || er.steps != 2) {
            rec.passed = false;
            oss << "[FAIL unmatched ']' steps=" << er.steps << "] ";
        }
    }
    // 5. Head wrap 0 <-> 127 & self-write
    {
        uint8_t tape[128] = {};
        tape[0] = '<'; // head0: 0 -> -1 -> 127
        tape[1] = '+'; // tape[127] = 1
        tape[2] = '{'; // head1: 0 -> -1 -> 127
        tape[3] = '>'; // head0: 127 -> 128 -> 0
        tape[4] = ','; // tape[0] = tape[127] = 1 (self-write!)
        f1_evaluate_tape(tape, 8192, false);
        if (tape[127] != 1 || tape[0] != 1) {
            rec.passed = false;
            oss << "[FAIL wrap/self-write] ";
        }
    }

    if (rec.passed) oss << "Exact fuel=8192 exhaustion, unmatched brackets, head wrap 0<->127, and self-write passed";
    rec.detail = oss.str();
    return rec;
}

static TestRecord run_a3(MetalEngine& metal) {
    TestRecord rec{"A3_POISON_RECOVER", true, ""};
    std::ostringstream oss;

    // (a) Unseeded all-zero soup with mu=0 must remain strictly quiescent
    {
        F1State st{};
        st.n_cells = 256; st.grid_w = 16; st.grid_h = 16;
        st.seed = 101; st.fuel = 8192; st.bff_heads = true;
        st.spatial_mode = true; st.mut_prob_u32 = 0; st.mig_prob_u32 = 0;
        f1_init_cubff(st, true);
        metal.run_f1_epochs(st, 20, 10);
        if (st.telem.effective_edits != 0 || st.telem.mutations != 0) {
            rec.passed = false;
            oss << "[FAIL unseeded mu=0 edits=" << st.telem.effective_edits << "] ";
        }
    }
    // (b) Unseeded all-zero soup with mu=1/4096 logs mutations
    {
        F1State st{};
        st.n_cells = 256; st.grid_w = 16; st.grid_h = 16;
        st.seed = 101; st.fuel = 8192; st.bff_heads = true;
        st.spatial_mode = true; st.mut_prob_u32 = 1048576u; st.mig_prob_u32 = 0;
        f1_init_cubff(st, true);
        metal.run_f1_epochs(st, 20, 10);
        if (st.telem.mutations == 0) {
            rec.passed = false;
            oss << "[FAIL unseeded mu=1/4096 zero mutations] ";
        }
    }
    // (c) Positive recovery control: all-1 soup + 1% seeded T_heads reproduces
    {
        F1State st{};
        st.n_cells = 256; st.grid_w = 16; st.grid_h = 16;
        st.seed = 101; st.fuel = 8192; st.bff_heads = true;
        st.spatial_mode = false; st.mutation_prob_u30 = 0;
        f1_init_cubff(st, true);
        std::fill(st.tapes.begin(), st.tapes.end(), 0x01);
        uint8_t rep_h[64];
        make_a1_heads_rep(rep_h);
        for (int i = 0; i < 4; ++i) std::memcpy(st.tapes.data() + i * 64, rep_h, 64);
        metal.run_f1_epochs(st, 12, 4);
        int count = 0;
        for (uint32_t i = 0; i < st.n_cells; ++i) {
            if (std::memcmp(st.tapes.data() + i * 64, rep_h, 64) == 0) count++;
        }
        if (count <= 4) {
            rec.passed = false;
            oss << "[FAIL positive recovery count=" << count << "] ";
        }
    }

    if (rec.passed) oss << "Unseeded mu=0 quiescent, mu=1/4096 logs mutations, positive seeded recovery expands (>4 copies)";
    rec.detail = oss.str();
    return rec;
}

static TestRecord run_a4(MetalEngine& metal) {
    TestRecord rec{"A4_DISJOINT_WRITE_RACE", true, ""};
    std::ostringstream oss;

    // 1. F1 spatial 64x64: 100 epochs CPU vs Metal bit-identical across chunk sizes {1,16} & tg_size {64,128,256},
    //    plus non-multiple-of-256 grid (30x30 = 450 pairs)
    {
        F1State cpu_st{};
        cpu_st.n_cells = 4096; cpu_st.grid_w = 64; cpu_st.grid_h = 64;
        cpu_st.seed = 101; cpu_st.fuel = 8192; cpu_st.bff_heads = true;
        cpu_st.spatial_mode = true; cpu_st.randomize_orient = true;
        cpu_st.mut_prob_u32 = 1048576u; cpu_st.mig_prob_u32 = 42949673u;
        f1_init_cubff(cpu_st, false);

        F1State gpu_64 = cpu_st;
        F1State gpu_128 = cpu_st;
        F1State gpu_256 = cpu_st;

        for (int e = 0; e < 100; ++e) f1_step_epoch_cpu(cpu_st, 4);
        metal.run_f1_epochs(gpu_64, 100, 1, 64);
        metal.run_f1_epochs(gpu_128, 100, 4, 128);
        metal.run_f1_epochs(gpu_256, 100, 16, 256);

        uint64_t h_cpu = fnv1a_64(cpu_st.tapes.data(), cpu_st.tapes.size());
        if (fnv1a_64(gpu_64.tapes.data(), gpu_64.tapes.size()) != h_cpu ||
            fnv1a_64(gpu_128.tapes.data(), gpu_128.tapes.size()) != h_cpu ||
            fnv1a_64(gpu_256.tapes.data(), gpu_256.tapes.size()) != h_cpu ||
            cpu_st.telem.ops != gpu_256.telem.ops ||
            cpu_st.telem.migrations != gpu_256.telem.migrations) {
            rec.passed = false;
            oss << "[FAIL F1 64x64 CPU/Metal/tg_size parity] ";
        }

        // Non-multiple-of-256 grid (30x30 -> 450 pairs)
        F1State c30{};
        c30.n_cells = 900; c30.grid_w = 30; c30.grid_h = 30;
        c30.seed = 109; c30.fuel = 8192; c30.bff_heads = true;
        c30.spatial_mode = true; c30.randomize_orient = true;
        c30.mut_prob_u32 = 1048576u; c30.mig_prob_u32 = 42949673u;
        f1_init_cubff(c30, false);
        F1State g30 = c30;
        for (int e = 0; e < 20; ++e) f1_step_epoch_cpu(c30, 2);
        metal.run_f1_epochs(g30, 20, 5, 256);
        if (c30.tapes != g30.tapes || c30.telem.ops != g30.telem.ops) {
            rec.passed = false;
            oss << "[FAIL F1 30x30 non-multiple-of-256 parity] ";
        }
    }

    // 2. F3 64x64: 1-epoch & 20-epoch CPU FP32 vs Metal FP32 vs CPU FP64 + tg_size {64,128,256} bit-exact invariance
    double max_1ep_diff = 0.0;
    double max_metal_cpu_diff = 0.0;
    double rms_metal_cpu_diff = 0.0;
    double max_fp64_fp32_diff = 0.0;
    double rms_fp64_fp32_diff = 0.0;
    {
        F3State cpu_st{};
        cpu_st.n_cells = 4096; cpu_st.grid_w = 64; cpu_st.grid_h = 64;
        cpu_st.seed = 101; cpu_st.mutable_ops = true; cpu_st.mut_prob_u32 = 1048576u;
        f3_init(cpu_st);

        F3State gpu_64 = cpu_st;
        F3State gpu_128 = cpu_st;
        F3State gpu_256 = cpu_st;
        F3State fp64_st = cpu_st;
        std::vector<double> act64(cpu_st.act.begin(), cpu_st.act.end());
        std::vector<double> th64(cpu_st.theta.begin(), cpu_st.theta.end());

        // 1-epoch strict ULP check
        f3_step_epoch_cpu(cpu_st, -1, 4);
        f3_step_epoch_cpu_fp64(fp64_st, act64, th64, -1);
        metal.run_f3_epochs(gpu_256, 1, 1, -1, 256);
        for (size_t i = 0; i < cpu_st.act.size(); ++i) {
            double dm = std::abs(static_cast<double>(cpu_st.act[i]) - static_cast<double>(gpu_256.act[i]));
            if (dm > max_1ep_diff) max_1ep_diff = dm;
        }

        // Remaining 19 epochs (total 20)
        for (int e = 1; e < 20; ++e) {
            f3_step_epoch_cpu(cpu_st, -1, 4);
            f3_step_epoch_cpu_fp64(fp64_st, act64, th64, -1);
        }
        metal.run_f3_epochs(gpu_256, 19, 5, -1, 256);
        metal.run_f3_epochs(gpu_128, 20, 5, -1, 128);
        metal.run_f3_epochs(gpu_64, 20, 4, -1, 64);

        bool tg_exact = (gpu_256.act == gpu_128.act && gpu_256.act == gpu_64.act &&
                         gpu_256.ops == gpu_128.ops && gpu_256.ops == gpu_64.ops);
        bool r_exact = true;
        bool ops_exact = (cpu_st.ops == gpu_256.ops);
        for (uint32_t i = 0; i < cpu_st.n_cells; ++i) {
            if (cpu_st.meta[i].r_micro != gpu_256.meta[i].r_micro) r_exact = false;
        }
        double sum_sq_m = 0.0, sum_sq_64 = 0.0;
        for (size_t i = 0; i < cpu_st.act.size(); ++i) {
            double dm = std::abs(static_cast<double>(cpu_st.act[i]) - static_cast<double>(gpu_256.act[i]));
            if (dm > max_metal_cpu_diff) max_metal_cpu_diff = dm;
            sum_sq_m += dm * dm;
            double d64 = std::abs(static_cast<double>(cpu_st.act[i]) - act64[i]);
            if (d64 > max_fp64_fp32_diff) max_fp64_fp32_diff = d64;
            sum_sq_64 += d64 * d64;
        }
        rms_metal_cpu_diff = std::sqrt(sum_sq_m / static_cast<double>(cpu_st.act.size()));
        rms_fp64_fp32_diff = std::sqrt(sum_sq_64 / static_cast<double>(cpu_st.act.size()));

        double bound_20ep = std::max(1e-5, 2.0 * max_fp64_fp32_diff + 1e-5);
        if (!tg_exact || !r_exact || !ops_exact || max_1ep_diff > 1e-5 || max_metal_cpu_diff > bound_20ep) {
            rec.passed = false;
            oss << "[FAIL F3 64x64 parity tg_exact=" << tg_exact << " r_exact=" << r_exact
                << " ops_exact=" << ops_exact << " 1ep_max=" << max_1ep_diff
                << " 20ep_max=" << max_metal_cpu_diff << " bound=" << bound_20ep << "] ";
        }
    }

    if (rec.passed) {
        oss << std::scientific << std::setprecision(3)
            << "F1 64x64/30x30 CPU=Metal bit-exact across tg_size {64,128,256}; "
            << "F3 64x64 tg_size {64,128,256} bit-exact, r_micro & ops exact, "
            << "1ep_max|Metal-CPU|=" << max_1ep_diff
            << ", 20ep_max|Metal-CPU|=" << max_metal_cpu_diff
            << " (rms=" << rms_metal_cpu_diff << ")"
            << ", 20ep_max|FP64-FP32|=" << max_fp64_fp32_diff
            << " (rms=" << rms_fp64_fp32_diff << ")";
    }
    rec.detail = oss.str();
    return rec;
}

static TestRecord run_a5(MetalEngine& metal) {
    TestRecord rec{"A5_CONSERVATION_LEDGER", true, ""};
    std::ostringstream oss;

    // 1. 64x64 F3 500 epochs exact int64 dR == 0, safety_flags == 0, bank post-quant sigma <= 0.5
    double max_bank_sigma = 0.0;
    {
        F3State st{};
        st.n_cells = 4096; st.grid_w = 64; st.grid_h = 64;
        st.seed = 103; st.mutable_ops = true; st.mut_prob_u32 = 1048576u;
        f3_init(st);
        for (double s : st.bank_post_quant_sigma) {
            if (s > max_bank_sigma) max_bank_sigma = s;
            if (s > 0.5000001) {
                rec.passed = false;
                oss << "[FAIL bank post-quant sigma=" << s << "] ";
            }
        }
        metal.run_f3_epochs(st, 2000, 50);
        int64_t dr = f3_conservation_residual(st);
        if (dr != 0 || st.telem.safety_flags != 0) {
            rec.passed = false;
            oss << "[FAIL 2000ep conservation dr=" << dr << " safety=" << st.telem.safety_flags << "] ";
        }
        // Verify read-only paired encounter probe (actual CPU F3 pair law)
        auto pp = f3_run_paired_encounter_probe(st, 32, 9007);
        if (pp.probe_conservation_dr != 0 || pp.n_sampled != 32) {
            rec.passed = false;
            oss << "[FAIL F3 paired encounter probe dr=" << pp.probe_conservation_dr << "] ";
        }
    }

    // 2. A5b multi-slot diffusion contraction: one-sided, mixed gains, both-sided, 16x saturated
    struct DiffCase { const char* name; int slots0; uint32_t g0; int slots1; uint32_t g1; float exp0; float exp1; };
    DiffCase cases[] = {
        {"one_sided",  1, 255, 0, 0,   1.0f, -1.0f},  // W_eff=0.25 -> 2 + 0.25*(-4) = 1, -2 - (-1) = -1
        {"both_sided", 1, 255, 1, 255, 0.0f,  0.0f},  // W_eff=0.50 -> 0, 0
        {"mixed_gain", 1, 128, 1, 51,  2.0f + (0.25f*(128.0f/255.0f) + 0.25f*(51.0f/255.0f))*(-4.0f),
                                      -2.0f - (0.25f*(128.0f/255.0f) + 0.25f*(51.0f/255.0f))*(-4.0f)},
        {"sat_16x",   16, 255, 16, 255, 0.0f, 0.0f},  // W_pair=8.0 -> W_eff=0.5 -> exact 0.0, 0.0
    };
    for (const auto& dc : cases) {
        for (bool use_metal : {false, true}) {
            F3State st{};
            st.n_cells = 2; st.grid_w = 2; st.grid_h = 1;
            st.seed = 7; st.mutable_ops = true; st.open_boundary = true; st.mut_prob_u32 = 0;
            f3_init(st);
            std::fill(st.act.begin(), st.act.end(), 0.0f);
            std::fill(st.ops.begin(), st.ops.end(), 0u);
            st.act[0] = 2.0f;
            st.act[16] = -2.0f;
            for (int k = 0; k < dc.slots0; ++k) st.ops[k] = f3_pack_op(OP_DIFFUSE_NBR, 0, 0, 0, dc.g0, 0, 0);
            for (int k = 0; k < dc.slots1; ++k) st.ops[16 + k] = f3_pack_op(OP_DIFFUSE_NBR, 0, 0, 0, dc.g1, 0, 0);

            if (use_metal) metal.run_f3_epochs(st, 1, 1, 0);
            else f3_step_epoch_cpu(st, 0, 1);

            float e0 = std::abs(st.act[0] - dc.exp0);
            float e1 = std::abs(st.act[16] - dc.exp1);
            int64_t dr = f3_conservation_residual(st);
            if (e0 > 1e-5f || e1 > 1e-5f || dr != 0) {
                rec.passed = false;
                oss << "[FAIL A5b " << dc.name << " metal=" << use_metal << " a0=" << st.act[0] << " a1=" << st.act[16] << " dr=" << dr << "] ";
            }
        }
    }

    // 3. Gate-first write debit (failed gate = 0 debit) + fixed-law masking (B2_F3_FIXED) + mutation ordering
    {
        F3State st{};
        st.n_cells = 2; st.grid_w = 2; st.grid_h = 1;
        st.seed = 9; st.mutable_ops = true; st.open_boundary = true; st.mut_prob_u32 = 0;
        f3_init(st);
        std::fill(st.act.begin(), st.act.end(), 0.0f); // gate_ch=0 is 0.0 <= 0 -> gate fails!
        std::fill(st.ops.begin(), st.ops.end(), 0u);
        st.ops[0] = f3_pack_op(OP_WRITE, 0, 0, 0, 0, 0, 0);
        metal.run_f3_epochs(st, 1, 1, 0);
        if (st.telem.r_debit != 0 || st.telem.write_attempts != 0) {
            rec.passed = false;
            oss << "[FAIL gate-first debit=" << st.telem.r_debit << "] ";
        }

        // Fixed-law masking check: even with positive gate, mutable_ops=false masks WRITE and MUTATE_PARAM to NOP
        st.act[0] = 1.0f;
        st.ops[1] = f3_pack_op(OP_MUTATE_PARAM, 0, 0, 0, 0, 0, 0);
        st.mutable_ops = false;
        uint64_t prev_debit = st.telem.r_debit;
        metal.run_f3_epochs(st, 1, 1, 0);
        if (st.telem.r_debit != prev_debit) {
            rec.passed = false;
            oss << "[FAIL fixed-law masking] ";
        }

        // Mutation ordering: incoming partner WRITE_SLOT overrides self MUTATE_PARAM on slot 0, and higher k wins
        F3State ord{};
        ord.n_cells = 2; ord.grid_w = 2; ord.grid_h = 1;
        ord.seed = 11; ord.mutable_ops = true; ord.open_boundary = true; ord.mut_prob_u32 = 0;
        f3_init(ord);
        std::fill(ord.act.begin(), ord.act.end(), 0.0f);
        std::fill(ord.ops.begin(), ord.ops.end(), 0u);
        std::fill(ord.theta.begin(), ord.theta.end(), 0.0f);
        ord.act[0] = 1.0f; // cell 0 gate passes
        ord.theta[0] = 1.25f;
        ord.theta[1] = -1.50f;
        // Cell 0 writes slot 0 -> partner slot 0 in k=0, then slot 1 -> partner slot 0 in k=1 (higher k wins!)
        ord.ops[0] = f3_pack_op(OP_WRITE, 0, 0, 0, 0, 0, 1); // WRITE_SLOT src=0 -> dst=0
        ord.ops[1] = f3_pack_op(OP_WRITE, 1, 0, 0, 0, 0, 1); // WRITE_SLOT src=1 -> dst=0 (overrides k=0)
        // Cell 1 mutates its own theta[0]
        ord.ops[16 + 0] = f3_pack_op(OP_MUTATE_PARAM, 0, 0, 0, 0, 0, 0);
        metal.run_f3_epochs(ord, 1, 1, 0);
        if (std::abs(ord.theta[16 + 0] - (-1.50f)) > 1e-6f || ord.ops[16 + 0] != ord.ops[1]) {
            rec.passed = false;
            oss << "[FAIL mutation ordering th=" << ord.theta[16 + 0] << "] ";
        }

        // Explicit SAFETY_NONFINITE NaN injection & clean sanitization
        F3State nf{};
        nf.n_cells = 2; nf.grid_w = 2; nf.grid_h = 1;
        nf.seed = 13; nf.mutable_ops = true; nf.open_boundary = true; nf.mut_prob_u32 = 0;
        f3_init(nf);
        std::fill(nf.ops.begin(), nf.ops.end(), 0u);
        nf.act[0] = std::numeric_limits<float>::quiet_NaN();
        nf.ops[0] = f3_pack_op(OP_MIX, 0, 0, 0, 128, 0, 0);
        metal.run_f3_epochs(nf, 1, 1, 0);
        if ((nf.telem.safety_flags & kSafetyNonFinite) == 0 || !std::isfinite(nf.act[0])) {
            rec.passed = false;
            oss << "[FAIL SAFETY_NONFINITE detection] ";
        }
    }

    if (rec.passed) {
        oss << std::fixed << std::setprecision(5)
            << "2000ep 64x64 dR=0, safety=0; paired F3 encounter probe dR=0; A5b (one-sided/both/mixed/16x-sat) exact contraction; gate-first, mutation-ordering, NaN recovery & fixed-law masking verified; max post-FP16 bank sigma=" << max_bank_sigma;
    }
    rec.detail = oss.str();
    return rec;
}

static TestRecord run_a6(MetalEngine& metal) {
    TestRecord rec{"A6_F3_SENSOR_ACTUATOR", true, ""};
    std::ostringstream oss;

    auto run_trial = [&](float stimulus, bool sever_relay, bool use_metal) -> float {
        F3State st{};
        st.n_cells = 32 * 32; st.grid_w = 32; st.grid_h = 32;
        st.seed = 17; st.mutable_ops = true; st.open_boundary = true; st.mut_prob_u32 = 0;
        f3_init(st);
        std::fill(st.act.begin(), st.act.end(), 0.0f);
        std::fill(st.ops.begin(), st.ops.end(), 0u);
        std::fill(st.theta.begin(), st.theta.end(), 0.0f);

        // Source (0,0) and relay (1,0) run DIFFUSE_NBR(src=0, gain_q=255) in slot 0
        st.ops[0 * 16 + 0] = f3_pack_op(OP_DIFFUSE_NBR, 0, 0, 0, 255, 0, 0);
        if (!sever_relay) {
            st.ops[1 * 16 + 0] = f3_pack_op(OP_DIFFUSE_NBR, 0, 0, 0, 255, 0, 0);
        }
        st.act[0 * 16 + 0] = stimulus;

        // Fixed 2-phase schedule: E-even (0) then E-odd (1)
        if (use_metal) {
            metal.run_f3_epochs(st, 1, 1, 0);
            metal.run_f3_epochs(st, 1, 1, 1);
        } else {
            f3_step_epoch_cpu(st, 0, 1);
            f3_step_epoch_cpu(st, 1, 1);
        }
        if (f3_conservation_residual(st) != 0) {
            rec.passed = false;
            oss << "[FAIL A6 dR!=0] ";
        }
        return st.act[2 * 16 + 0];
    };

    for (bool use_metal : {false, true}) {
        float pos = run_trial(+2.0f, false, use_metal);
        float neg = run_trial(-2.0f, false, use_metal);
        float zero = run_trial(0.0f, false, use_metal);
        float sev = run_trial(+2.0f, true, use_metal);
        if (std::abs(pos - 0.25f) > 1e-6f || std::abs(neg + 0.25f) > 1e-6f ||
            zero != 0.0f || sev != 0.0f) {
            rec.passed = false;
            oss << "[FAIL A6 metal=" << use_metal << " pos=" << pos << " neg=" << neg
                << " zero=" << zero << " sev=" << sev << "] ";
        }
    }

    if (rec.passed) {
        oss << "Open-boundary 32x32 relay: +2.0->+0.25, -2.0->-0.25 (latency 2 phases), zero=0.0, severed=0.0 on CPU & Metal";
    }
    rec.detail = oss.str();
    return rec;
}

static TestRecord run_a7(MetalEngine& metal, const std::string& self_exe_path, const std::string& config_path) {
    TestRecord rec{"A7_CHECKPOINT_MONITOR_PARITY", true, ""};
    std::ostringstream oss;

    std::string tmp_base = "/tmp/c3f_track_a7_test";
    std::filesystem::remove_all(tmp_base);
    std::filesystem::create_directories(tmp_base);

    // 1. F1 uninterrupted vs checkpoint + fresh OS-process restart + crash-between-rename
    {
        std::string f1_dir = tmp_base + "/f1";
        F1State full{};
        full.n_cells = 1024; full.grid_w = 32; full.grid_h = 32;
        full.seed = 101; full.fuel = 8192; full.bff_heads = true;
        full.spatial_mode = true; full.mut_prob_u32 = 1048576u; full.mig_prob_u32 = 42949673u;
        f1_init_cubff(full, false);

        F1State split = full;
        F1State notel = full;
        notel.enable_telemetry = false;

        metal.run_f1_epochs(full, 20, 5);
        metal.run_f1_epochs(notel, 20, 5);

        if (full.tapes != notel.tapes) {
            rec.passed = false;
            oss << "[FAIL F1 telem on/off parity] ";
        }

        metal.run_f1_epochs(split, 10, 5);
        CkptProvenance prov{};
        prov.law_config_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        prov.backend_tag = "metal";
        std::string sha_a, sha_b;
        if (!save_f1_checkpoint(split, f1_dir, prov, &sha_a)) {
            rec.passed = false;
            oss << "[FAIL F1 save_checkpoint] ";
        }
        // Same-epoch second save must create a new unique generation without overwriting prior immutable file
        if (!save_f1_checkpoint(split, f1_dir, prov, &sha_b) || sha_a == sha_b) {
            rec.passed = false;
            oss << "[FAIL F1 same-epoch unique generation] ";
        }

        // Wrong expected seed / law_sha must be rejected!
        {
            F1State dummy{};
            CkptExpected bad_seed{}; bad_seed.check_seed = true; bad_seed.seed = 9999;
            if (load_f1_checkpoint(dummy, f1_dir, bad_seed)) {
                rec.passed = false; oss << "[FAIL F1 bad_seed accepted] ";
            }
            CkptExpected bad_law{}; bad_law.check_law_sha = true; bad_law.law_config_sha256 = "bbbb";
            if (load_f1_checkpoint(dummy, f1_dir, bad_law)) {
                rec.passed = false; oss << "[FAIL F1 bad_law accepted] ";
            }
        }

        // Simulate crash-between-rename: leave a corrupt CURRENT_MANIFEST.tmp behind!
        {
            std::ofstream corrupt(f1_dir + "/CURRENT_MANIFEST.tmp");
            corrupt << "corrupt_partial_manifest.json\n";
        }

        // Fresh OS-process restart for remaining 10 epochs (forwarding --config for CWD independence)
        std::string cmd = "\"" + self_exe_path + "\" --mode a7_child_verify --config \"" + config_path + "\" --ckpt-dir \"" + f1_dir + "\" --substrate F1 --steps 10";
        int rc = std::system(cmd.c_str());
        if (rc != 0) {
            rec.passed = false;
            oss << "[FAIL F1 child restart rc=" << rc << "] ";
        } else {
            F1State reloaded{};
            if (!load_f1_checkpoint(reloaded, f1_dir) ||
                reloaded.epoch != full.epoch ||
                reloaded.tapes != full.tapes ||
                reloaded.telem.ops != full.telem.ops) {
                rec.passed = false;
                oss << "[FAIL F1 bit-exact restart parity] ";
            }
        }

        // Corrupt a byte in the latest checkpoint file header and verify SHA-256 rejection!
        {
            std::ifstream cur(f1_dir + "/CURRENT_MANIFEST");
            std::string mf_name; std::getline(cur, mf_name);
            std::ifstream mf(f1_dir + "/" + mf_name);
            std::string line, ckpt_f;
            while (std::getline(mf, line)) {
                auto p = line.find("\"checkpoint_file\"");
                if (p != std::string::npos) {
                    auto q1 = line.find('"', line.find(':', p) + 1);
                    auto q2 = line.find('"', q1 + 1);
                    ckpt_f = f1_dir + "/" + line.substr(q1 + 1, q2 - q1 - 1);
                }
            }
            if (!ckpt_f.empty()) {
                std::fstream fs(ckpt_f, std::ios::binary | std::ios::in | std::ios::out);
                fs.seekp(20);
                char b = 0; fs.read(&b, 1); b ^= 0xFF;
                fs.seekp(20); fs.write(&b, 1); fs.flush();
                F1State corrupted{};
                if (load_f1_checkpoint(corrupted, f1_dir)) {
                    rec.passed = false;
                    oss << "[FAIL F1 corrupted header byte accepted] ";
                }
            }
        }
    }

    // 2. F3 uninterrupted vs checkpoint + fresh OS-process restart + telemetry on/off parity (resource always ON)
    {
        std::string f3_dir = tmp_base + "/f3";
        F3State full{};
        full.n_cells = 1024; full.grid_w = 32; full.grid_h = 32;
        full.seed = 101; full.mutable_ops = true; full.mut_prob_u32 = 1048576u;
        f3_init(full);

        F3State split = full;
        F3State notel = full;
        notel.enable_telemetry = false;

        metal.run_f3_epochs(full, 20, 5);
        metal.run_f3_epochs(notel, 20, 5);

        if (full.act != notel.act || full.ops != notel.ops ||
            f3_conservation_residual(notel) != 0) {
            rec.passed = false;
            oss << "[FAIL F3 telem on/off parity or always-on conservation] ";
        }

        metal.run_f3_epochs(split, 10, 5);
        if (!save_f3_checkpoint(split, f3_dir)) {
            rec.passed = false;
            oss << "[FAIL F3 save_checkpoint] ";
        }

        std::string cmd = "\"" + self_exe_path + "\" --mode a7_child_verify --config \"" + config_path + "\" --ckpt-dir \"" + f3_dir + "\" --substrate F3 --steps 10";
        int rc = std::system(cmd.c_str());
        if (rc != 0) {
            rec.passed = false;
            oss << "[FAIL F3 child restart rc=" << rc << "] ";
        } else {
            F3State reloaded{};
            if (!load_f3_checkpoint(reloaded, f3_dir) ||
                reloaded.epoch != full.epoch ||
                reloaded.act != full.act ||
                reloaded.ops != full.ops ||
                reloaded.telem.r_debit != full.telem.r_debit ||
                reloaded.telem.r_dissip != full.telem.r_dissip ||
                reloaded.telem.r_inflow != full.telem.r_inflow ||
                reloaded.telem.r_overflow != full.telem.r_overflow ||
                reloaded.telem.clip_count != full.telem.clip_count ||
                f3_conservation_residual(reloaded) != 0) {
                rec.passed = false;
                oss << "[FAIL F3 bit-exact restart parity] ";
            }
        }
    }

    std::filesystem::remove_all(tmp_base);
    if (rec.passed) {
        oss << "Transactional CURRENT_MANIFEST checkpoint + fresh OS-process restart bit-exact (F1 & F3), crash-between-rename safe, telemetry on/off bit-identical with always-on resource conservation";
    }
    rec.detail = oss.str();
    return rec;
}

} // namespace

int run_a7_child_verify(MetalEngine& metal, const std::string& ckpt_dir, const std::string& substrate, uint64_t steps) {
    if (substrate == "F1") {
        F1State st{};
        if (!load_f1_checkpoint(st, ckpt_dir)) return 2;
        metal.run_f1_epochs(st, steps, 5);
        if (!save_f1_checkpoint(st, ckpt_dir)) return 3;
        return 0;
    } else if (substrate == "F3") {
        F3State st{};
        if (!load_f3_checkpoint(st, ckpt_dir)) return 2;
        metal.run_f3_epochs(st, steps, 5);
        if (!save_f3_checkpoint(st, ckpt_dir)) return 3;
        return 0;
    }
    return 1;
}

bool run_track_a_suite(MetalEngine& metal,
                       const ManifestConfig& cfg,
                       const std::string& self_exe_path,
                       const std::string& report_json_path) {
    (void)cfg;
    std::vector<TestRecord> results;
    results.push_back(run_a1(metal));
    results.push_back(run_a2(metal));
    results.push_back(run_a3(metal));
    results.push_back(run_a4(metal));
    results.push_back(run_a5(metal));
    results.push_back(run_a6(metal));
    results.push_back(run_a7(metal, self_exe_path, cfg.path));

    bool all_pass = true;
    std::cout << "=== EXP-0009 WP-01 TRACK A MICROSCOPIC VERIFICATION ===\n";
    for (const auto& r : results) {
        std::cout << (r.passed ? "[PASS] " : "[FAIL] ") << r.id << ": " << r.detail << "\n";
        if (!r.passed) all_pass = false;
    }
    std::cout << "=== TRACK A SUMMARY: " << (all_pass ? "100% PASS" : "FAILED") << " ===\n";

    if (!report_json_path.empty()) {
        std::ofstream ofs(report_json_path, std::ios::trunc);
        if (ofs) {
            ofs << "{\n  \"all_passed\": " << (all_pass ? "true" : "false") << ",\n  \"fixtures\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                ofs << "    {\"id\": \"" << results[i].id << "\", \"passed\": "
                    << (results[i].passed ? "true" : "false")
                    << ", \"detail\": \"" << json_escape(results[i].detail) << "\"}"
                    << (i + 1 < results.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
        }
    }
    return all_pass;
}

} // namespace c3f
