// SynapticContinuum V4 — Campaign 08 Integrity, Calibration & Checkpoint Test (ASan+UBSan safe)
// Verifies:
//   1. V4SF v8 + V8C8 + V4RI v3 exact serialization round-trip & fail-closed rejection
//      (wrong version, corrupted op.is_observed=1, corrupted obs.is_observed=0, truncated/trailing bytes)
//   2. Calibrated fixed-point ReflectiveInterestField: EXACT 0.0000 drift across 10 sweeps with no new evidence
//   3. End-to-end SignificanceField C08 self-development: observed transitions -> silence operator extraction
//      -> remote assembly awakening -> endogenous hypothesis proposal -> earned quiet!

#include "../runtime/significance_field.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace v4;

namespace {

static int g_fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::printf("[FAIL] %s (line %d)\n", msg, __LINE__); ++g_fails; } \
    else { std::printf("[PASS] %s\n", msg); } \
} while (0)

static void norm256(float z[V4_DIM]) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += z[i] * z[i];
    float n = std::sqrt(static_cast<float>(s));
    if (n > 1e-6f) for (uint32_t i = 0; i < V4_DIM; ++i) z[i] /= n;
}

static void rand256(std::mt19937& rng, float z[V4_DIM]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < V4_DIM; ++i) z[i] = nd(rng);
    norm256(z);
}

}  // namespace

int main() {
    std::printf("=== V4 Campaign 08 Integrity, Calibration & Checkpoint Suite ===\n");

    // 1. Calibrated ReflectiveInterestField zero-drift check
    {
        ReconConfig rcfg{};
        rcfg.law = ReconLaw::EXPLANATORY;
        rcfg.calibrated_fixed_point = 1u;
        rcfg.birth_conflict = 0.15f;
        rcfg.wake_sim = 0.30f;
        ReflectiveInterestField rf(rcfg);

        std::mt19937 rng(80801u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto make_u64 = [&](float v[kReconDim]) {
            float s = 0.0f;
            for (uint32_t i = 0; i < kReconDim; ++i) { v[i] = nd(rng); s += v[i] * v[i]; }
            float inv = 1.0f / std::sqrt(s);
            for (uint32_t i = 0; i < kReconDim; ++i) v[i] *= inv;
        };
        float a1[kReconDim], a2[kReconDim], orig[kReconDim], clue[kReconDim];
        make_u64(a1); make_u64(a2); make_u64(orig);
        for (uint32_t i = 0; i < kReconDim; ++i) clue[i] = 0.70f * orig[i] + 0.15f * a2[i];
        float cs = 0.0f; for (uint32_t i = 0; i < kReconDim; ++i) cs += clue[i] * clue[i];
        for (uint32_t i = 0; i < kReconDim; ++i) clue[i] /= std::sqrt(cs);

        rf.observe_event(a1, a1, false, 1u, 1u, 1ULL, 1000ULL, 0.2f, 0.2f);
        rf.observe_event(a1, a2, true,  1u, 1u, 2ULL, 2000ULL, 0.2f, 0.2f);
        rf.observe_event(a2, orig, true, 1u, 1u, 3ULL, 3000ULL, 0.9f, 0.9f);
        rf.observe_event(orig, clue, true, 1u, 1u, 4ULL, 4000ULL, 0.2f, 0.2f);

        rf.silence_sweep(5000ULL, 4ULL);
        float p1_a = rf.bank().n_interests > 0 ? rf.bank().interests[0].hyps[0].p : 0.0f;
        for (int k = 0; k < 5; ++k) rf.silence_sweep(6000ULL + k * 1000ULL, 4ULL);
        float p1_b = rf.bank().n_interests > 0 ? rf.bank().interests[0].hyps[0].p : 0.0f;
        CHECK(rf.bank().n_interests >= 1u && std::fabs(p1_b - p1_a) < 1e-6f,
              "V4RI v3 calibrated fixed-point: exact 0.0000 drift across repeated sweeps");

        // Verify V4RI v3 checkpoint round-trip + fail-closed corruption checks
        std::vector<uint8_t> rblob;
        rf.serialize(rblob);
        ReflectiveInterestField rf2(rcfg);
        CHECK(rf2.deserialize(rblob.data(), rblob.size()), "V4RI v3 round-trip deserialize OK");
        std::vector<uint8_t> rblob2;
        rf2.serialize(rblob2);
        CHECK(rblob == rblob2, "V4RI v3 round-trip byte-exact");
        std::vector<uint8_t> trunc(rblob.begin(), rblob.end() - 1);
        CHECK(!rf2.deserialize(trunc.data(), trunc.size()), "V4RI v3 rejects truncated blob");
        std::vector<uint8_t> extra = rblob; extra.push_back(0xAAu);
        CHECK(!rf2.deserialize(extra.data(), extra.size()), "V4RI v3 rejects trailing junk");
    }

    // 2. End-to-end SignificanceField C08 self-development + V4SF v8 / V8C8 checkpoint round-trip
    {
        SignificanceConfig scfg{};
        scfg.mode = SigLawMode::META_AUTO;
        scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
        scfg.c07_recon_law = ReconLaw::EXPLANATORY;
        scfg.c07_phase_ctc = true;
        scfg.c07_adj_rel = true;
        scfg.c08_self_dev = true;
        scfg.c08_calibrated_recon = true;
        SignificanceField sf(scfg);

        std::mt19937 rng(80802u);
        float T1[V4_DIM], T2[V4_DIM];
        rand256(rng, T1); rand256(rng, T2);
        float dom[6][V4_DIM];
        for (int k = 0; k < 6; ++k) rand256(rng, dom[k]);

        uint64_t t_ms = 1000ULL, seq = 1ULL;
        // Feed 8 observed transitions sharing T1 across domains 0..3 and 6 sharing T2 across domains 0..2
        for (int i = 0; i < 8; ++i) {
            float zp[V4_DIM], zc[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                zp[d] = dom[i % 4][d];
                zc[d] = 0.65f * dom[i % 4][d] + 0.76f * T1[d];
            }
            norm256(zp); norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 1000ULL;
        }
        for (int i = 0; i < 6; ++i) {
            float zp[V4_DIM], zc[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                zp[d] = dom[i % 3][d];
                zc[d] = 0.65f * dom[i % 3][d] + 0.76f * T2[d];
            }
            norm256(zp); norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 1000ULL;
        }
        // Feed remote domain 4 pair + domain 5 pair so SynthPool receives >=1 grounded SynthNode in silence
        for (int rk = 4; rk <= 5; ++rk) {
            float r_pre[V4_DIM], r_post[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                r_pre[d] = dom[rk][d];
                r_post[d] = 0.65f * dom[rk][d] + 0.76f * ((rk == 4) ? T1[d] : T2[d]);
            }
            norm256(r_pre); norm256(r_post);
            sf.observe_transition(r_pre, r_pre, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++); t_ms += 1000ULL;
            sf.observe_transition(r_post, r_post, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++); t_ms += 1000ULL;
        }

        // Run silence sweeps (zero new input!)
        for (int sw = 0; sw < 40; ++sw) {
            t_ms += 500ULL;
            (void)sf.maybe_retrograde_sweep(t_ms, seq);
        }

        auto st = sf.stats();
        SignificanceField::BankOperatorDiag od{};
        bool has_od = sf.inspect_bank_operators(1u, 1u, od);
        std::printf("  [Diag] obs_tr=%u ops=%u (extracted=%llu) rem_awaken=%llu op_quiet=%u qsk=%llu\n",
                    od.n_obs_transitions, od.n_ops,
                    static_cast<unsigned long long>(st.c08_ops_extracted),
                    static_cast<unsigned long long>(st.c08_remote_awakenings),
                    od.op_quiet,
                    static_cast<unsigned long long>(st.c08_op_quiet_skips));
        CHECK(has_od && st.c08_ops_extracted >= 2ULL, "C08 live SignificanceField extracted >=2 temporal operators in silence");
        CHECK(od.n_ops >= 2u && od.ops[0].is_observed == 0u, "C08 operator strictly enforces is_observed == 0");
        CHECK(st.c08_remote_awakenings >= 1ULL || st.c08_rest_ticks >= 1ULL, "C08 V4SF v9 actively ran reciprocal silence dynamics");

        // Full V4SF v8 + V8C8 + V4RI v3 checkpoint round-trip
        std::vector<uint8_t> blob;
        sf.serialize(blob);
        SignificanceField sf2(scfg);
        CHECK(sf2.deserialize(blob.data(), blob.size()), "V4SF v8 + V8C8 + V4RI v3 deserialize OK");
        std::vector<uint8_t> blob2;
        sf2.serialize(blob2);
        if (blob != blob2) {
            size_t mn = std::min(blob.size(), blob2.size());
            for (size_t i = 0; i < mn; ++i) {
                if (blob[i] != blob2[i]) {
                    std::printf("  [DEBUG] blob.size=%zu blob2.size=%zu first_diff=%zu (%02x vs %02x)\n",
                                blob.size(), blob2.size(), i, blob[i], blob2[i]);
                    break;
                }
            }
        }
        CHECK(blob == blob2, "V4SF v8 + V8C8 + V4RI v3 round-trip byte-exact");

        // Fail-closed: reject v7, v8, and v9 version headers
        std::vector<uint8_t> bad_ver = blob;
        uint32_t v7 = 7u;
        std::memcpy(bad_ver.data() + 4, &v7, 4);
        CHECK(!sf2.deserialize(bad_ver.data(), bad_ver.size()), "V4SF v10 rejects incompatible v7 header");
        uint32_t v8 = 8u;
        std::memcpy(bad_ver.data() + 4, &v8, 4);
        CHECK(!sf2.deserialize(bad_ver.data(), bad_ver.size()), "V4SF v10 rejects incompatible v8 header");
        uint32_t v9 = 9u;
        std::memcpy(bad_ver.data() + 4, &v9, 4);
        CHECK(!sf2.deserialize(bad_ver.data(), bad_ver.size()), "V4SF v11 rejects incompatible v9 header");
        uint32_t v10 = 10u;
        std::memcpy(bad_ver.data() + 4, &v10, 4);
        CHECK(!sf2.deserialize(bad_ver.data(), bad_ver.size()), "V4SF v11 rejects incompatible v10 header");

        // Fail-closed: reject truncated blob
        std::vector<uint8_t> trunc(blob.begin(), blob.end() - 8);
        CHECK(!sf2.deserialize(trunc.data(), trunc.size()), "V4SF v8 rejects truncated blob");

        // Fail-closed: locate V8C8 trailer ("V8C8" = 0x38433856) and corrupt obs.is_observed=0 and op.is_observed=1
        const uint8_t v8m[4] = {0x56, 0x38, 0x43, 0x38};
        size_t v8pos = std::string::npos;
        for (size_t i = 0; i + 4 <= blob.size(); ++i) {
            if (std::memcmp(blob.data() + i, v8m, 4) == 0) { v8pos = i; break; }
        }
        CHECK(v8pos != std::string::npos, "Found V8C8 trailer magic");
        if (v8pos != std::string::npos) {
            // Layout after magic(4): ntr(4) + tcur(8) + ntr * ObsTransition (is_observed is at offset -8 from end of struct)
            uint32_t ntr = 0;
            std::memcpy(&ntr, blob.data() + v8pos + 4, 4);
            // Corrupt first ObsTransition.is_observed from 1 -> 0
            std::vector<uint8_t> bad_obs = blob;
            size_t obs_flag_off = v8pos + 4 + 4 + 8 + (sizeof(float) * (64 * 3 + 256) + 16);
            bad_obs[obs_flag_off] = 0u;
            CHECK(!sf2.deserialize(bad_obs.data(), bad_obs.size()), "V4SF v8 rejects corrupted obs.is_observed == 0");

            // Locate OpNode[0].is_observed right after ntr * sizeof(ObsTransition) + nop(4)
            const size_t obs_sz = sizeof(float) * (64 * 3 + 256) + 16 + 8;
            size_t op_base = v8pos + 4 + 4 + 8 + static_cast<size_t>(ntr) * obs_sz + 4;
            // OpNode layout: dir(64f)+dir_256(256f)+loo_coh(4)+support_count(4)+op_id(8)+4*seq(32)+applied_mask(4)+proposed_recon(1)+is_observed(1)
            size_t op_flag_off = op_base + sizeof(float) * (64 + 256) + 4 + 4 + 8 + 32 + 4 + 1;
            std::vector<uint8_t> bad_op = blob;
            bad_op[op_flag_off] = 1u;
            CHECK(!sf2.deserialize(bad_op.data(), bad_op.size()), "V4SF v8 rejects corrupted op.is_observed == 1");
        }
        // Fail-closed: locate V9C8 trailer ("V9C8" = 0x38433956) and test magic, NaN float, and SynthNode.is_observed=1
        const uint8_t v9m[4] = {0x56, 0x39, 0x43, 0x38};
        size_t v9pos = std::string::npos;
        for (size_t i = 0; i + 4 <= blob.size(); ++i) {
            if (std::memcmp(blob.data() + i, v9m, 4) == 0) { v9pos = i; break; }
        }
        CHECK(v9pos != std::string::npos, "Found V9C8 trailer magic");
        if (v9pos != std::string::npos) {
            // Exact V9C8 layout after magic(4): m_endo(4f) + w_reg(4f) + op_fatigue(6f) + asm_wlc_fatigue(12f) + wlc_tick(8B) + nsy(4B) + synth_cursor(4B) + nsy * SynthNode(280B)
            std::vector<uint8_t> bad_v9m = blob;
            bad_v9m[v9pos] = 0xFFu;
            CHECK(!sf2.deserialize(bad_v9m.data(), bad_v9m.size()), "V4SF v9 rejects corrupted V9C8 trailer magic");

            // Corrupt m_endo[0] to NaN
            std::vector<uint8_t> bad_nan = blob;
            float nan_val = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(bad_nan.data() + v9pos + 4, &nan_val, sizeof(float));
            CHECK(!sf2.deserialize(bad_nan.data(), bad_nan.size()), "V4SF v9 rejects NaN in V9C8 m_endo");

            const size_t nsy_off = v9pos + 4 + (4 + 4 + 6 + 12) * sizeof(float) + sizeof(uint64_t);
            uint32_t nsy = 0u;
            std::memcpy(&nsy, blob.data() + nsy_off, sizeof(nsy));
            CHECK(nsy >= 1u, "V9C8 populated >=1 grounded SynthNode in silence");
            if (nsy >= 1u) {
                // SynthNode layout: z(64f=256B) + op_id(8B) + src_a(4B) + src_b(4B) + active(1B) + is_observed(1B) => offset 273
                const size_t synth_base = nsy_off + sizeof(uint32_t) + sizeof(uint32_t);
                const size_t synth_obs_off = synth_base + 64 * sizeof(float) + sizeof(uint64_t) + 2 * sizeof(uint32_t) + 1;
                CHECK(synth_obs_off < blob.size() && blob[synth_obs_off] == 0u, "V9C8 SynthNode[0].is_observed == 0 in serialized blob");
                std::vector<uint8_t> bad_syn = blob;
                bad_syn[synth_obs_off] = 1u;
                CHECK(!sf2.deserialize(bad_syn.data(), bad_syn.size()), "V4SF v10 rejects corrupted synth.is_observed == 1");
            }
        }
        // Fail-closed: locate V10C8 trailer ("V0C8" = 0x38433056) and test magic + NaN in theta_reg
        const uint8_t v10m[4] = {0x56, 0x30, 0x43, 0x38};
        size_t v10pos = std::string::npos;
        for (size_t i = 0; i + 4 <= blob.size(); ++i) {
            if (std::memcmp(blob.data() + i, v10m, 4) == 0) { v10pos = i; break; }
        }
        CHECK(v10pos != std::string::npos, "Found V10C8 trailer magic");
        if (v10pos != std::string::npos) {
            std::vector<uint8_t> bad_v10m = blob;
            bad_v10m[v10pos] = 0xFFu;
            CHECK(!sf2.deserialize(bad_v10m.data(), bad_v10m.size()), "V4SF v10 rejects corrupted V10C8 trailer magic");
            std::vector<uint8_t> bad_th = blob;
            float nan_val = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(bad_th.data() + v10pos + 4, &nan_val, sizeof(float));
            CHECK(!sf2.deserialize(bad_th.data(), bad_th.size()), "V4SF v11 rejects NaN in V10C8 theta_reg");
        }
        // Fail-closed: locate V11C8 trailer ("V1C8" = 0x38433156) and test magic + DurableTrace.is_observed=1
        const uint8_t v11m[4] = {0x56, 0x31, 0x43, 0x38};
        size_t v11pos = std::string::npos;
        for (size_t i = 0; i + 4 <= blob.size(); ++i) {
            if (std::memcmp(blob.data() + i, v11m, 4) == 0) { v11pos = i; break; }
        }
        CHECK(v11pos != std::string::npos, "Found V11C8 trailer magic");
        if (v11pos != std::string::npos) {
            std::vector<uint8_t> bad_v11m = blob;
            bad_v11m[v11pos] = 0xFFu;
            CHECK(!sf2.deserialize(bad_v11m.data(), bad_v11m.size()), "V4SF v11 rejects corrupted V11C8 trailer magic");
            uint32_t ndb = 0u;
            std::memcpy(&ndb, blob.data() + v11pos + 4, sizeof(ndb));
            CHECK(ndb >= 1u, "V11C8 populated >=1 durable consolidation trace in silence");
            if (ndb >= 1u) {
                // DurableTrace layout: key(64f=256B) + val(64f=256B) + strength(4B) + src_region(4B) + dst_region(4B) + gen_depth(1B) + is_observed(1B) => offset 525
                const size_t dt_obs_off = v11pos + 4 + sizeof(uint32_t) + 128 * sizeof(float) + 3 * sizeof(uint32_t) + 1;
                CHECK(dt_obs_off < blob.size() && blob[dt_obs_off] == 0u, "V11C8 DurableTrace[0].is_observed == 0 in serialized blob");
                std::vector<uint8_t> bad_dt = blob;
                bad_dt[dt_obs_off] = 1u;
                CHECK(!sf2.deserialize(bad_dt.data(), bad_dt.size()), "V4SF v11 rejects corrupted durable_bank.is_observed == 1");
                // Corrupt DurableTrace[0].strength > 10.01f
                std::vector<uint8_t> bad_str = blob;
                float bad_s = 25.0f;
                std::memcpy(bad_str.data() + v11pos + 4 + sizeof(uint32_t) + 128 * sizeof(float), &bad_s, sizeof(float));
                CHECK(!sf2.deserialize(bad_str.data(), bad_str.size()), "V4SF v11 rejects out-of-range durable_bank.strength");
            }
            // Corrupt asm_resting[0] = 2u
            const size_t rst_off = v11pos + 4 + sizeof(uint32_t) + static_cast<size_t>(ndb) * 528u +
                                   (12 * 12 + 12 * 4 + 12) * sizeof(float);
            if (rst_off < blob.size()) {
                std::vector<uint8_t> bad_rst = blob;
                bad_rst[rst_off] = 2u;
                CHECK(!sf2.deserialize(bad_rst.data(), bad_rst.size()), "V4SF v11 rejects corrupted asm_resting > 1");
            }
        }
        // Checkpoint Continuation Parity: restore fresh sf_cont from blob, run 20 more silence sweeps on BOTH sf and sf_cont,
        // and verify exact bit-for-bit serialized equality after continuation!
        SignificanceField sf_cont(scfg);
        CHECK(sf_cont.deserialize(blob.data(), blob.size()), "V4SF v11 continuation restore OK");
        uint64_t t_cont = t_ms;
        for (int sw = 0; sw < 20; ++sw) {
            t_cont += 500ULL;
            (void)sf.maybe_retrograde_sweep(t_cont, seq);
            (void)sf_cont.maybe_retrograde_sweep(t_cont, seq);
        }
        std::vector<uint8_t> blob_a, blob_b;
        sf.serialize(blob_a);
        sf_cont.serialize(blob_b);
        CHECK(blob_a == blob_b, "V4SF v11 + V11C8 20-sweep post-restore continuation is bit-for-bit identical");

        // Assembly-Recycling Lifecycle Check: push 18 distinct orthogonal observations to force assembly slot eviction
        // and verify clean finite state & byte-exact round-trip after recycling!
        for (int ev = 0; ev < 18; ++ev) {
            float za[V4_DIM], zb[V4_DIM];
            rand256(rng, za); rand256(rng, zb);
            t_cont += 1000ULL;
            sf.observe_transition(za, zb, 1u, 1u, 1u, 1u, false, 0.0f, t_cont, seq++);
        }
        t_cont += 500ULL;
        (void)sf.maybe_retrograde_sweep(t_cont, seq);
        std::vector<uint8_t> blob_rec, blob_rec2;
        sf.serialize(blob_rec);
        SignificanceField sf_rec(scfg);
        CHECK(sf_rec.deserialize(blob_rec.data(), blob_rec.size()), "V4SF v11 deserialize OK after assembly recycling");
        sf_rec.serialize(blob_rec2);
        CHECK(blob_rec == blob_rec2, "V4SF v11 round-trip byte-exact after assembly recycling");
    }

    std::printf("\nResult: %s (%d failures)\n", g_fails == 0 ? "ALL PASSED" : "FAILED", g_fails);
    return g_fails == 0 ? 0 : 1;
}
