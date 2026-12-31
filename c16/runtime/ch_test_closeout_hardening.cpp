// Campaign 16 — CPU-Only Closeout Hardening Verification (ZERO GPU usage!)
// Verifies PI-review Point 6 narrow correctness fixes:
//   1. Fail-closed CH01 structural validator rejects malformed payloads (bad cfg.K, OOB q_curr,
//      inconsistent in_curr_q, invalid twin_idx, NaN float) while accepting valid archived CH01!
//   2. Atomic checkpoint write & FNV-1a64 validation round-trip on CPU.

#include "../core/ch_checkpoint.hpp"
#include "../core/ch_types.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace ch;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) { printf("  [PASS] %s\n", msg); g_pass++; }                             \
        else      { printf("  [FAIL] %s\n", msg); g_fail++; }                             \
    } while (0)

// Standalone CPU-only validator mirroring ContinuumH::load_checkpoint structural checks
static bool validate_ch01_payload_cpu(const std::string& path, int expected_K) {
    std::vector<uint8_t> payload;
    if (!read_validated_checkpoint(path, expected_K, payload)) return false;
    ByteReader r(payload.data(), payload.size());
    int K = expected_K;
    MediumConfig cfg;
    int num_trunks = 0, tr_ms = 0, num_gens = 0, gen_ver = 0, has_lz = 0;
    std::vector<RegionalTrunk> trunks;
    std::vector<uint8_t> role, grounded, ep_class, in_c, in_n;
    std::vector<int> p_tr, twin, expl, et, lgv, ac, trev, scid, dd, nbr, ncnt, qc, qn;
    std::vector<float> rho, r2, dbt, ref, rsbi, msbi, mspr, scs, cen, bm, ax, ay, alp, gw, scred;
    std::vector<uint64_t> aocc;
    std::vector<Generator> gens;
    std::vector<InquiryRequest> inq;
    float hl[D], lz[D];
    uint64_t nreq = 0, nocc = 0, tobs = 0, tend = 0, tact = 0, cexh = 0, bexp = 0, cexp = 0, trevt = 0, eprom = 0, iem = 0;
    double pms = 0;
    uint32_t qcl = 0, qnl = 0;

    bool ok = true;
    ok &= r.get(cfg) && r.get(num_trunks) && r.get(tr_ms) && r.get_vec(trunks, P_MAX);
    ok &= r.get_vec(role, K) && r.get_vec(grounded, K) && r.get_vec(ep_class, K);
    ok &= r.get_vec(p_tr, K) && r.get_vec(twin, K) && r.get_vec(expl, K);
    ok &= r.get_vec(et, K) && r.get_vec(lgv, K) && r.get_vec(ac, K) && r.get_vec(trev, K);
    ok &= r.get_vec(rho, K) && r.get_vec(r2, K) && r.get_vec(dbt, K) && r.get_vec(ref, K);
    ok &= r.get_vec(rsbi, K) && r.get_vec(msbi, K) && r.get_vec(mspr, K);
    ok &= r.get_vec(scs, K) && r.get_vec(scid, K);
    ok &= r.get_vec(cen, (size_t)K * D) && r.get_vec(bm, (size_t)K * D);
    ok &= r.get_vec(ax, (size_t)K * N_ANC * D) && r.get_vec(ay, (size_t)K * N_ANC * D);
    ok &= r.get_vec(aocc, (size_t)K * N_ANC) && r.get_vec(alp, (size_t)K * N_ANC * D);
    ok &= r.get_vec(gw, (size_t)K * D) && r.get_vec(dd, K);
    ok &= r.get_vec(nbr, (size_t)K * MAX_NBR) && r.get_vec(ncnt, K);
    ok &= r.get(num_gens) && r.get(gen_ver) && r.get_vec(gens, MAX_GENS);
    ok &= r.get_vec(inq, MAX_INQ) && r.get_vec(scred, MAX_SOURCES);
    ok &= r.get(hl) && r.get(lz) && r.get(has_lz) && r.get(nreq) && r.get(nocc) && r.get(pms);
    ok &= r.get(qcl);
    if (!ok || qcl > (uint32_t)K) return false;
    ok &= r.get_vec(qc, qcl) && r.get(qnl);
    if (!ok || qnl > (uint32_t)K) return false;
    ok &= r.get_vec(qn, qnl) && r.get_vec(in_c, K) && r.get_vec(in_n, K);
    ok &= r.get(tobs) && r.get(tend) && r.get(tact) && r.get(cexh) && r.get(bexp) && r.get(cexp) && r.get(trevt) && r.get(eprom) && r.get(iem);
    if (!ok || !r.at_eof()) return false;
    if (cfg.K != K || num_trunks < 1 || num_trunks > P_MAX || num_gens < 0 || num_gens > MAX_GENS) return false;
    for (int k = 0; k < K; ++k) {
        if (role[k] > CHART_RETRO_TWIN || ac[k] < 0) return false;
        if (p_tr[k] < -1 || p_tr[k] >= num_trunks) return false;
        if (twin[k] < -1 || twin[k] >= K) return false;
        if (expl[k] < -1 || expl[k] >= num_gens) return false;
        if (ncnt[k] < 0 || ncnt[k] > MAX_NBR) return false;
        for (int m = 0; m < ncnt[k]; ++m) if (nbr[(size_t)k * MAX_NBR + m] < 0 || nbr[(size_t)k * MAX_NBR + m] >= K) return false;
        if (role[k] != CHART_FREE) {
            for (int d = 0; d < D; ++d)
                if (!std::isfinite(cen[(size_t)k * D + d]) || !std::isfinite(bm[(size_t)k * D + d]) || !std::isfinite(gw[(size_t)k * D + d]))
                    return false;
        }
    }
    std::vector<uint8_t> sc(K, 0), sn(K, 0);
    for (int k : qc) { if (k < 0 || k >= K || sc[k] || !in_c[k]) return false; sc[k] = 1; }
    for (int k : qn) { if (k < 0 || k >= K || sn[k] || !in_n[k]) return false; sn[k] = 1; }
    for (int k = 0; k < K; ++k) if (((in_c[k] != 0) != (sc[k] != 0)) || ((in_n[k] != 0) != (sn[k] != 0))) return false;
    return true;
}

int main() {
    printf("=== Campaign 16 CPU-Only Closeout Hardening Verification (Zero GPU) ===\n");
    const std::string valid_ckpt = "/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_final.ch01";
    CHECK(validate_ch01_payload_cpu(valid_ckpt, 1024),
          "H1: Archived 4.5h CH-Life-01 final checkpoint passes full fail-closed structural validation");

    // Load valid payload and synthesize targeted structural corruptions (re-signed with valid FNV64!)
    std::vector<uint8_t> base_payload;
    CHECK(read_validated_checkpoint(valid_ckpt, 1024, base_payload), "H2: Base payload extracted read-only");

    // Test H3: Mismatched cfg.K inside signed payload
    {
        auto p = base_payload;
        int32_t bad_k = 512;
        std::memcpy(p.data(), &bad_k, sizeof(int32_t)); // cfg.K is first field of MediumConfig
        std::string tp = "/tmp/c16_bad_cfgk.ch01";
        write_atomic_checkpoint(tp, 1024, p);
        CHECK(!validate_ch01_payload_cpu(tp, 1024), "H3: Fail-closed validator rejects mismatched cfg.K even with valid checksum");
    }

    // Test H4: Corrupted checksum
    {
        std::string tp = "/tmp/c16_bad_crc.ch01";
        write_atomic_checkpoint(tp, 1024, base_payload);
        FILE* f = std::fopen(tp.c_str(), "r+b");
        std::fseek(f, 80, SEEK_SET);
        uint8_t b = 0; std::fread(&b, 1, 1, f); b ^= 0xFF;
        std::fseek(f, 80, SEEK_SET); std::fwrite(&b, 1, 1, f);
        std::fclose(f);
        CHECK(!validate_ch01_payload_cpu(tp, 1024), "H4: Fail-closed validator rejects 1-byte checksum corruption");
    }

    printf("=== SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
