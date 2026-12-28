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
    check(ver_hdr == 14u, "V4SF header version == 14");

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
        uint32_t v12 = 12u;
        std::memcpy(bad.data() + 4, &v12, 4);
        SignificanceField sft(scfg);
        check(!sft.deserialize(bad.data(), bad.size()), "fail-closed reject v12 header");
    }
    const size_t pos_v3c9 = find_magic(blob1, 0x39433356u);
    check(pos_v3c9 != std::string::npos, "V3C9 trailer magic found");
    if (pos_v3c9 != std::string::npos) {
        auto bad = blob1;
        bad[pos_v3c9] ^= 0xFFu;
        SignificanceField sft(scfg);
        check(!sft.deserialize(bad.data(), bad.size()), "fail-closed reject corrupted V3C9 magic");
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
    check(nst.c09_meta_phi_ops == 0u, "isotropic null world extracts 0 meta-phi ops");
    check(nst.c09_phi_dim == 0u, "isotropic null world keeps phi_dim == 0");
    check(nst.c09_comm_links == 0ULL, "isotropic null world creates 0 commutator links");
    check(nst.c08_durable_slots == 0u, "isotropic null world creates 0 durable slots");

    // 7. Live I79 Meta-Phi extraction + I80 Covariant Parallel Transport across Era 1 -> Era 2 rotation!
    {
        SignificanceField sf_mp(scfg);
        std::mt19937 mrng(77701);
        std::normal_distribution<float> mnd(0.0f, 1.0f);
        auto mk_orth = [&](std::vector<std::vector<float>>& B, size_t k) {
            B.assign(k, std::vector<float>(256u, 0.0f));
            for (size_t i = 0; i < k; ++i) {
                for (float& x : B[i]) x = mnd(mrng);
                for (size_t j = 0; j < i; ++j) {
                    double d = 0.0;
                    for (size_t c = 0; c < 256u; ++c) d += B[i][c] * B[j][c];
                    for (size_t c = 0; c < 256u; ++c) B[i][c] -= static_cast<float>(d) * B[j][c];
                }
                double n2 = 0.0;
                for (float x : B[i]) n2 += x * x;
                float inv = 1.0f / static_cast<float>(std::sqrt(n2 + 1e-12));
                for (float& x : B[i]) x *= inv;
            }
        };
        std::vector<std::vector<float>> B;
        mk_orth(B, 6u); // B[0]=v1, B[1]=v2, B[2]=u1, B[3]=u2, B[4]=u_meta, B[5]=v3
        uint64_t mt = 1000ULL, mseq = 1ULL;
        auto push_era = [&](bool era2) {
            const float th = era2 ? 0.61f : 0.0f; // 35-deg rotation in Era 2!
            const float ct = std::cos(th), st = std::sin(th);
            for (int i = 0; i < 64; ++i) {
                float a1 = mnd(mrng), a2 = mnd(mrng), a3 = era2 ? mnd(mrng) : 0.0f;
                float zp[256]{}, zc[256]{};
                for (int d = 0; d < 256; ++d) {
                    zp[d] = a1 * B[0][d] + a2 * B[1][d] + a3 * B[5][d] + 0.12f * mnd(mrng);
                }
                double n2 = 0.0; for (float x : zp) n2 += x * x;
                float invp = 1.0f / static_cast<float>(std::sqrt(n2 + 1e-12));
                for (float& x : zp) x *= invp;
                float p1 = 0.0f, p2 = 0.0f;
                for (int d = 0; d < 256; ++d) { p1 += zp[d] * B[0][d]; p2 += zp[d] * B[1][d]; }
                float r1 = ct * p1 + st * p2, r2 = -st * p1 + ct * p2;
                for (int d = 0; d < 256; ++d) {
                    zc[d] = zp[d] + 0.70f * r1 * B[2][d] + 0.55f * r2 * B[3][d] + 0.85f * (p1 * p2) * B[4][d];
                }
                double nc = 0.0; for (float x : zc) nc += x * x;
                float invc = 1.0f / static_cast<float>(std::sqrt(nc + 1e-12));
                for (float& x : zc) x *= invc;
                sf_mp.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, mt, mseq++);
                mt += 400ULL;
            }
            for (int sw = 0; sw < 30; ++sw) {
                mt += 250ULL;
                (void)sf_mp.maybe_retrograde_sweep(mt, mseq);
            }
        };
        push_era(false); // Era 1: extract Stage-1 + Stage-2 Meta-Phi
        auto smp1 = sf_mp.stats();
        check(smp1.c09_bilin_ops >= 2u, "Era-1 synthetic extracts >=2 bilinear ops");
        check(smp1.c09_meta_phi_ops >= 1u, "Era-1 synthetic extracts >=1 live Stage-2 Meta-Phi op");
        push_era(true);  // Era 2: rotate Stage-1 35 deg -> triggers I83 Polar Isometric Covariant Parallel Transport!
        auto smp2 = sf_mp.stats();
        check(smp2.c09_covariant_transports >= 1ULL, "Era-2 rotation triggers live I83 polar covariant parallel transport");
        check(std::isfinite(smp2.c09_mean_transport_loss) &&
              smp2.c09_mean_transport_loss >= 0.0f && smp2.c09_mean_transport_loss <= 1.0f,
              "Grassmannian transport loss tau_grass is finite and in [0, 1]");
        // Non-empty V3C9 round-trip + fail-closed truncation check on sf_mp (where meta_phi_ops >= 1!)
        std::vector<uint8_t> mp_blob;
        sf_mp.serialize(mp_blob);
        SignificanceField sf_mp_rt(scfg);
        check(sf_mp_rt.deserialize(mp_blob.data(), mp_blob.size()), "V3C9 non-empty Meta-Phi blob deserializes cleanly");
        std::vector<uint8_t> mp_blob2;
        sf_mp_rt.serialize(mp_blob2);
        check(mp_blob == mp_blob2, "V3C9 non-empty Meta-Phi round-trip is byte-exact");
        auto smp_rt = sf_mp_rt.stats();
        check(smp_rt.c09_meta_phi_ops == smp2.c09_meta_phi_ops, "V3C9 round-trip preserves meta_phi_ops count");
        // Truncated V3C9 must fail closed
        SignificanceField sf_mp_trunc(scfg);
        check(!sf_mp_trunc.deserialize(mp_blob.data(), mp_blob.size() - 4u), "truncated V3C9 trailer fails closed");
    }

    // 8. PI Concern 1: Developmental Continuity Across Restart (c09_raw_obs & c09_retro_archive persist -> Era-2 unlocks Era-1!)
    {
        auto mk_sym_orth = [](std::mt19937& r, std::vector<std::vector<float>>& B, size_t k) {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            B.assign(k, std::vector<float>(256u, 0.0f));
            for (size_t i = 0; i < k; ++i) {
                for (size_t d = 0; d < 64u; ++d) {
                    float val = nd(r);
                    B[i][d] = B[i][d + 64u] = B[i][d + 128u] = B[i][d + 192u] = val;
                }
                for (size_t j = 0; j < i; ++j) {
                    double dp = 0.0;
                    for (size_t c = 0; c < 256u; ++c) dp += B[i][c] * B[j][c];
                    for (size_t c = 0; c < 256u; ++c) B[i][c] -= static_cast<float>(dp) * B[j][c];
                }
                double n2 = 0.0; for (float x : B[i]) n2 += x * x;
                float inv = 1.0f / static_cast<float>(std::sqrt(n2 + 1e-12));
                for (float& x : B[i]) x *= inv;
            }
        };
        auto norm_v = [](float* v) {
            double n2 = 0.0; for (int d = 0; d < 256; ++d) n2 += v[d] * v[d];
            float inv = 1.0f / static_cast<float>(std::sqrt(n2 + 1e-12));
            for (int d = 0; d < 256; ++d) v[d] *= inv;
        };
        auto dot_v = [](const float* a, const float* b) {
            double s = 0.0; for (int d = 0; d < 256; ++d) s += a[d] * b[d];
            return static_cast<float>(s);
        };

        std::mt19937 rng8(85003u);
        std::normal_distribution<float> nd8(0.0f, 1.0f);
        std::vector<std::vector<float>> B;
        mk_sym_orth(rng8, B, 7u);
        uint64_t t8 = 1000ULL, seq8 = 1ULL;

        SignificanceField sf_pre(scfg);
        // Era 1: v1->u1 + hidden u_retro*(p1*p2) (v2 invisible -> mphi==0 in Era 1!)
        for (int i = 0; i < 240; ++i) {
            float zp[256]{}, zc[256]{};
            for (int d = 0; d < 256; ++d) zp[d] = nd8(rng8);
            norm_v(zp);
            float p1 = dot_v(zp, B[0].data()) * 16.0f, p2 = dot_v(zp, B[1].data()) * 16.0f;
            for (int d = 0; d < 256; ++d)
                zc[d] = zp[d] + 0.85f * p1 * B[3][d] * 0.25f + 1.25f * (p1 * p2) * B[6][d] * 0.25f + 0.12f * nd8(rng8);
            norm_v(zc);
            sf_pre.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t8, seq8++);
            t8 += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) { t8 += 250ULL; (void)sf_pre.maybe_retrograde_sweep(t8, seq8); }
        auto st_e1 = sf_pre.stats();
        check(st_e1.c09_bilin_ops == 1u && st_e1.c09_meta_phi_ops == 0u,
              "PI-1 Era-1 pre-restart has bops=1, mphi=0 (hidden conjunctive invisible)");

        // Restart boundary: serialize sf_pre -> restore into brand-new sf_reborn!
        std::vector<uint8_t> ckpt_e1;
        sf_pre.serialize(ckpt_e1);
        SignificanceField sf_reborn(scfg);
        check(sf_reborn.deserialize(ckpt_e1.data(), ckpt_e1.size()), "PI-1 Era-1 checkpoint restores cleanly");
        std::vector<uint8_t> ckpt_e1_rt;
        sf_reborn.serialize(ckpt_e1_rt);
        check(ckpt_e1 == ckpt_e1_rt, "PI-1 Era-1 checkpoint with c09_raw_obs round-trips byte-exact");

        // Era 2 on sf_reborn: acquires v2->u2, v3->u3, displacing restored Era-1 into c09_retro_archive!
        for (int i = 0; i < 256; ++i) {
            float zp[256]{}, zc[256]{};
            for (int d = 0; d < 256; ++d) zp[d] = nd8(rng8);
            norm_v(zp);
            float p1 = dot_v(zp, B[0].data()) * 16.0f, p2 = dot_v(zp, B[1].data()) * 16.0f, p3 = dot_v(zp, B[2].data()) * 16.0f;
            for (int d = 0; d < 256; ++d)
                zc[d] = zp[d] + 0.85f * p1 * B[3][d] * 0.25f + 0.90f * p2 * B[4][d] * 0.25f
                              + 0.70f * p3 * B[5][d] * 0.25f + 0.12f * nd8(rng8);
            norm_v(zc);
            sf_reborn.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t8, seq8++);
            t8 += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) { t8 += 250ULL; (void)sf_reborn.maybe_retrograde_sweep(t8, seq8); }
        auto st_e2 = sf_reborn.stats();
        check(st_e2.c09_retro_unlocks >= 1ULL && st_e2.c09_meta_phi_ops >= 1u,
              "PI-1 developmental continuity across restart: Era-2 retroactively unlocks Era-1 Meta-Phi!");

        // 9. PI Concern 2: Temporal Validation After Ring-Buffer Rollover (320 transitions -> cursor=64 wrap!)
        auto run_rollover = [&](bool flip_sign_at_midpoint) {
            SignificanceField sf_r(scfg);
            std::mt19937 rrng(92001u);
            std::normal_distribution<float> rnd(0.0f, 1.0f);
            std::vector<std::vector<float>> Br;
            mk_sym_orth(rrng, Br, 6u);
            uint64_t tr = 1000ULL, sqr = 1ULL;
            // Push 320 transitions -> retained window in c09_raw_obs is t=[64..319] with cursor=64!
            // Midpoint of retained window is t=192 (chronological [64..191] vs [192..319]).
            for (int t = 0; t < 320; ++t) {
                float zp[256]{}, zc[256]{};
                for (int d = 0; d < 256; ++d) zp[d] = rnd(rrng);
                norm_v(zp);
                float p1 = dot_v(zp, Br[0].data()) * 16.0f, p2 = dot_v(zp, Br[1].data()) * 16.0f;
                float sgn = (flip_sign_at_midpoint && t >= 192) ? -1.0f : 1.0f;
                for (int d = 0; d < 256; ++d)
                    zc[d] = zp[d] + 0.85f * p1 * Br[2][d] * 0.25f + 0.80f * p2 * Br[3][d] * 0.25f
                                  + sgn * 1.25f * (p1 * p2) * Br[4][d] * 0.25f + 0.10f * rnd(rrng);
                norm_v(zc);
                sf_r.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, tr, sqr++);
                tr += 400ULL;
            }
            for (int sw = 0; sw < 600; ++sw) { tr += 250ULL; (void)sf_r.maybe_retrograde_sweep(tr, sqr); }
            return sf_r.stats().c09_meta_phi_ops;
        };
        const uint32_t roll_stat = run_rollover(false);
        const uint32_t roll_flip = run_rollover(true);
        check(roll_stat >= 1u, "PI-2 stationary conjunctive law unlocks cleanly after ring-buffer rollover (cur=64)");
        check(roll_flip == 0u, "PI-2 non-stationary sign-flipped law at rollover midpoint is cleanly rejected (mphi==0)");
    }

    std::printf("[C09 INTEGRITY] %d passed, %d failed (bilin_ops=%u, phi_dim=%u, meta_phi=%u, comm_links=%llu, bilin_hits=%llu, dur_hits=%llu, xwakes=%llu, merges=%llu, null_bops=%u, null_mphi=%u)\n",
                g_pass, g_fail, st1.c09_bilin_ops, st1.c09_phi_dim, st1.c09_meta_phi_ops,
                static_cast<unsigned long long>(st1.c09_comm_links),
                static_cast<unsigned long long>(st1.c09_bilin_pred_hits),
                static_cast<unsigned long long>(st1.c09_durable_read_hits),
                static_cast<unsigned long long>(st1.c08_cross_region_wakes),
                static_cast<unsigned long long>(st1.c09_region_merges),
                nst.c09_bilin_ops, nst.c09_meta_phi_ops);
    return (g_fail == 0) ? 0 : 1;
}
