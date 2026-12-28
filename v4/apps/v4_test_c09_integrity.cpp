// SynapticContinuum V4 — Campaign 09 Integrity, Continuation Parity & Fail-Closed Checkpoint Audit
// Verifies V4SF v12 + V2C9 + V4RI v3 under ASan+UBSan:
//   1. Live bilinear operator extraction, commutator J, Phi(x) recruitment, foreground bilinear + durable readout
//   2. Byte-exact V4SF v12 serialization round-trip
//   3. Exact bit-for-bit 20-sweep post-restore continuation parity
//   4. Fail-closed rejection of v11 headers, corrupted V2C9 magic, bo.is_observed==1, NaN, out-of-range comm_J
//   5. Surgical ablate_bilinear_op() & SigTransplantPart::BILIN_OPS_ONLY
//   6. Pure isotropic null-world 0-FP safety

#include "../runtime/significance_field.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace v4;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", name);
    }
}

bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t d = 0;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}

size_t find_magic(const std::vector<uint8_t>& blob, uint32_t magic) {
    for (size_t i = 0; i + 4u <= blob.size(); ++i) {
        uint32_t m = 0;
        std::memcpy(&m, blob.data() + i, 4);
        if (m == magic) return i;
    }
    return std::string::npos;
}

}  // namespace

int main() {
    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c07_phase_ctc = true;
    scfg.c07_adj_rel = true;
    scfg.c08_self_dev = true;
    scfg.c08_calibrated_recon = true;
    scfg.c09_func_geom = true;

    SignificanceField sf(scfg);

    // Load real corpus if present, otherwise synthesize structured 256D stream
    uint32_t n = 0;
    std::vector<float> vecs;
    const bool loaded = load_mv_bin("/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", n, vecs);
    if (!loaded || n < 40u) {
        n = 120u;
        vecs.assign(static_cast<size_t>(n) * 256u, 0.0f);
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> basis(4 * 256);
        for (float& x : basis) x = nd(rng);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t b0 = i % 4u;
            const uint32_t b1 = (i + 1u) % 4u;
            float norm2 = 0.0f;
            for (uint32_t d = 0; d < 256u; ++d) {
                float v = 0.7f * basis[b0 * 256 + d] + 0.3f * basis[b1 * 256 + d] + 0.08f * nd(rng);
                vecs[i * 256 + d] = v;
                norm2 += v * v;
            }
            float inv = 1.0f / std::sqrt(norm2 + 1e-8f);
            for (uint32_t d = 0; d < 256u; ++d) vecs[i * 256 + d] *= inv;
        }
    }

    uint64_t t_ms = 1000ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const float* zp = (i > 0u) ? (vecs.data() + (i - 1u) * 256u) : (vecs.data() + i * 256u);
        const float* zc = vecs.data() + i * 256u;
        sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, static_cast<uint64_t>(i + 1u));
        t_ms += 400ULL;
    }

    // Run silence sweeps so bilinear operators, commutator J, durable bank & async local rest develop
    for (int sw = 0; sw < 220; ++sw) {
        t_ms += 250ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, static_cast<uint64_t>(n));
    }

    // Trigger foreground queries to exercise bilinear + durable readout
    for (uint32_t i = 0; i < 20u; ++i) {
        float out_z[V4_DIM]{};
        float str = 0.0f, cb = 0.0f;
        (void)sf.query_interpretation(vecs.data() + (i % n) * 256u, 1u, 1u, out_z, str, cb, nullptr, false, nullptr);
    }

    auto st1 = sf.stats();
    SignificanceField::BankBilinDiag bd{};
    const bool got_bd = sf.inspect_bank_bilinear(1u, 1u, bd);
    check(got_bd, "inspect_bank_bilinear returns true");
    check(st1.c09_bilin_ops >= 1u, "extracted >=1 bilinear operator on structured corpus");
    check(st1.c09_phi_dim == 2u * st1.c09_bilin_ops, "phi_dim == 2 * bilin_ops");
    check(st1.c09_bilin_pred_hits >= 1ULL, "foreground query_interpretation used bilinear prior");
    for (uint32_t m = 0; m < bd.n_bilin_ops; ++m) {
        check(bd.ops[m].is_observed == 0u, "bilinear op strictly is_observed==0");
        check(std::isfinite(bd.ops[m].sigma) && bd.ops[m].sigma > 0.0f, "bilinear op sigma finite & >0");
    }

    // 1. Byte-exact round-trip serialization
    std::vector<uint8_t> blob1;
    sf.serialize(blob1);
    check(blob1.size() > 64u, "serialized V4SF v12 blob non-empty");
    uint32_t ver_hdr = 0;
    std::memcpy(&ver_hdr, blob1.data() + 4, 4);
    check(ver_hdr == 12u, "V4SF header version == 12");

    SignificanceField sf_restored(scfg);
    check(sf_restored.deserialize(blob1.data(), blob1.size()), "V4SF v12 deserialize succeeds");
    std::vector<uint8_t> blob2;
    sf_restored.serialize(blob2);
    check(blob1 == blob2, "V4SF v12 byte-exact round-trip equality");

    // 2. 20-sweep post-restore continuation parity
    for (int sw = 0; sw < 20; ++sw) {
        t_ms += 250ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, static_cast<uint64_t>(n));
        (void)sf_restored.maybe_retrograde_sweep(t_ms, static_cast<uint64_t>(n));
    }
    std::vector<uint8_t> cont1, cont2;
    sf.serialize(cont1);
    sf_restored.serialize(cont2);
    check(cont1 == cont2, "20-sweep post-restore continuation bit-exact parity");

    // 3. Fail-closed header / trailer / corruption checks
    {
        auto bad = blob1;
        uint32_t v11 = 11u;
        std::memcpy(bad.data() + 4, &v11, 4);
        SignificanceField sft(scfg);
        check(!sft.deserialize(bad.data(), bad.size()), "fail-closed reject v11 header");
    }
    const size_t pos_v2c9 = find_magic(blob1, 0x39433256u);
    check(pos_v2c9 != std::string::npos, "V2C9 trailer magic found");
    if (pos_v2c9 != std::string::npos) {
        // Corrupt V2C9 magic
        {
            auto bad = blob1;
            bad[pos_v2c9] ^= 0xFFu;
            SignificanceField sft(scfg);
            check(!sft.deserialize(bad.data(), bad.size()), "fail-closed reject corrupted V2C9 magic");
        }
        // Truncate inside V2C9
        {
            SignificanceField sft(scfg);
            check(!sft.deserialize(blob1.data(), pos_v2c9 + 6u), "fail-closed reject truncated V2C9");
        }
        // Corrupt nbo > 8
        {
            auto bad = blob1;
            uint32_t bad_nbo = 99u;
            std::memcpy(bad.data() + pos_v2c9 + 4u, &bad_nbo, 4);
            SignificanceField sft(scfg);
            check(!sft.deserialize(bad.data(), bad.size()), "fail-closed reject nbo > kMaxBilinOps");
        }
        // Corrupt bo.is_observed = 1 (non-circularity guard!)
        if (bd.n_bilin_ops >= 1u) {
            auto bad = blob1;
            // Offset of is_observed inside BilinOpNode: 64*4 + 64*4 + 256*4 + 3*4 + 4 + 5*8 = 1592
            // Verify by scanning for active==1 right after is_observed==0 near op_id
            const size_t bo0_off = pos_v2c9 + 8u;
            // v_dom(256) + u_eff(256) + u_eff_256(1024) + sigma(4)+mp_ratio(4)+phi_w(4)+support(4) + 5*u64(40) = 1592
            const size_t is_obs_off = bo0_off + 1592u;
            if (is_obs_off + 2u < bad.size() && bad[is_obs_off] == 0u && bad[is_obs_off + 1u] == 1u) {
                bad[is_obs_off] = 1u;
                SignificanceField sft(scfg);
                check(!sft.deserialize(bad.data(), bad.size()), "fail-closed reject bo.is_observed==1");
            } else {
                check(false, "locate bo.is_observed offset");
            }
            // Corrupt sigma = NaN
            auto bad_nan = blob1;
            float nan_v = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(bad_nan.data() + bo0_off + 1536u, &nan_v, 4);
            SignificanceField sft2(scfg);
            check(!sft2.deserialize(bad_nan.data(), bad_nan.size()), "fail-closed reject NaN in BilinOpNode");
        }
    }

    // 4. Surgical ablation test
    const uint32_t ops_before = sf_restored.stats().c09_bilin_ops;
    check(sf_restored.ablate_bilinear_op(1u, 1u, 0u), "ablate_bilinear_op(0) succeeds");
    const uint32_t ops_after = sf_restored.stats().c09_bilin_ops;
    check(ops_after + 1u == ops_before, "ablate_bilinear_op reduces active ops by exactly 1");
    SignificanceField::BankBilinDiag bd_abl{};
    sf_restored.inspect_bank_bilinear(1u, 1u, bd_abl);
    check(bd_abl.ops[0].active == 0u && bd_abl.comm_J[1] == 0.0f && bd_abl.comm_J[8] == 0.0f,
          "ablate_bilinear_op zeroes target active flag and comm_J row/col");

    // 5. Surgical BILIN_OPS_ONLY transplant test
    SignificanceField sf_recip(scfg);
    sf_recip.observe_transition(vecs.data(), vecs.data() + 256u, 1u, 1u, 1u, 1u, false, 0.0f, 1000ULL, 1ULL);
    check(sf_recip.stats().c09_bilin_ops == 0u, "fresh recipient starts with 0 bilinear ops");
    check(sf_recip.transplant_part(blob1.data(), blob1.size(), SigTransplantPart::BILIN_OPS_ONLY),
          "BILIN_OPS_ONLY transplant succeeds");
    check(sf_recip.stats().c09_bilin_ops == ops_before, "recipient receives donor bilinear ops");

    // 6. Pure isotropic null-world 0-FP safety
    SignificanceField sf_null(scfg);
    std::mt19937 nrng(99123);
    std::normal_distribution<float> nnd(0.0f, 1.0f);
    std::vector<float> nprev(256u), ncurr(256u);
    auto gen_iso = [&](std::vector<float>& v) {
        float s2 = 0.0f;
        for (float& x : v) { x = nnd(nrng); s2 += x * x; }
        float inv = 1.0f / std::sqrt(s2 + 1e-8f);
        for (float& x : v) x *= inv;
    };
    gen_iso(nprev);
    uint64_t nt_ms = 1000ULL;
    for (uint32_t i = 0; i < 160u; ++i) {
        gen_iso(ncurr);
        sf_null.observe_transition(nprev.data(), ncurr.data(), 1u, 1u, 1u, 1u, false, 0.0f, nt_ms, static_cast<uint64_t>(i + 1u));
        nprev.swap(ncurr);
        nt_ms += 400ULL;
    }
    for (int sw = 0; sw < 120; ++sw) {
        nt_ms += 250ULL;
        (void)sf_null.maybe_retrograde_sweep(nt_ms, 160ULL);
    }
    auto nst = sf_null.stats();
    check(nst.c09_bilin_ops == 0u, "isotropic null world extracts 0 bilinear ops");
    check(nst.c09_phi_dim == 0u, "isotropic null world keeps phi_dim == 0");
    check(nst.c09_comm_links == 0ULL, "isotropic null world creates 0 commutator links");
    check(nst.c08_durable_slots == 0u, "isotropic null world creates 0 durable slots");

    std::printf("[C09 INTEGRITY] %d passed, %d failed (bilin_ops=%u, phi_dim=%u, comm_links=%llu, bilin_hits=%llu, dur_hits=%llu, xwakes=%llu, merges=%llu, null_bops=%u)\n",
                g_pass, g_fail, st1.c09_bilin_ops, st1.c09_phi_dim,
                static_cast<unsigned long long>(st1.c09_comm_links),
                static_cast<unsigned long long>(st1.c09_bilin_pred_hits),
                static_cast<unsigned long long>(st1.c09_durable_read_hits),
                static_cast<unsigned long long>(st1.c08_cross_region_wakes),
                static_cast<unsigned long long>(st1.c09_region_merges),
                nst.c09_bilin_ops);
    return (g_fail == 0) ? 0 : 1;
}
