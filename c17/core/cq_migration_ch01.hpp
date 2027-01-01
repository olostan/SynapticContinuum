#pragma once
// Campaign 17 — Continuum-Q (DETF)
// Module 6: Read-Only "CH01" -> "CH02" Developmental Transition Adapter (<170 lines).
// Reads archived Campaign 16 CH-Life-01 checkpoints WITHOUT modifying c16/ or legacy files.
// Preserves: every immutable raw anchor (anc_x, anc_y, anc_occ), chart centers/means,
// organic generators with grounded provenance, contextual gates, trunks, and waiting inquiries!

#include "cq_types.hpp"
#include "cq_checkpoint.hpp"
#include "../../c16/core/ch_types.hpp"
#include "../../c16/core/ch_checkpoint.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cq {

inline bool migrate_ch01_to_ch02(const std::string& ch01_path, CQHostSnapshot& out, std::string* err = nullptr) {
    FILE* f = std::fopen(ch01_path.c_str(), "rb");
    if (!f) { if (err) *err = "cannot open ch01 file"; return false; }
    ch::CheckpointHeader hdr;
    bool ok_h = (std::fread(&hdr, sizeof(hdr), 1, f) == 1);
    std::fclose(f);
    if (!ok_h || hdr.magic != ch::CH_MAGIC || hdr.version != ch::CH_VERSION || hdr.dim != D || hdr.K <= 0) {
        if (err) *err = "ch01 header invalid";
        return false;
    }
    int K = hdr.K;
    std::vector<uint8_t> payload;
    if (!ch::read_validated_checkpoint(ch01_path, K, payload)) {
        if (err) *err = "ch01 checksum/length validation failed";
        return false;
    }

    ch::ByteReader r(payload.data(), payload.size());
    ch::MediumConfig c16_cfg;
    int num_trunks = 0, tr_mismatch_streak = 0, num_gens = 0, gen_version = 0;
    std::vector<ch::RegionalTrunk> c16_trunks;
    std::vector<uint8_t> role, grounded, ep_class, in_curr_q, in_next_q;
    std::vector<int> parent_trunk, twin_idx, explained_by_gen, eval_tests, last_gen_ver, anc_count, twin_revisions;
    std::vector<int> src_claim_id, dual_dirty, nbr, nbr_cnt, q_curr, q_next;
    std::vector<float> rho, r2_ema, doubt, refractory, raw_sbi, modg_sbi, modg_spr2, src_claim_sign;
    std::vector<float> center, b_mean, anc_x, anc_y, alpha, gate_w, source_cred;
    std::vector<uint64_t> anc_occ;
    std::vector<ch::Generator> c16_gens;
    std::vector<ch::InquiryRequest> c16_inq;
    std::array<float, D> h_live{}, last_z{};
    int has_last_z = 0;
    uint64_t next_req_id = 1, next_occ_id = 1, total_obs = 0, total_endo_rounds = 0, total_endo_active_units = 0;
    double phys_ms = 0.0;
    uint32_t qc_len = 0, qn_len = 0;
    uint64_t cap_exh = 0, buried_exp = 0, curv_exp = 0, twin_rev_tot = 0, exc_prom = 0, inq_em = 0;

    bool ok = true;
    ok &= r.get(c16_cfg);
    ok &= r.get(num_trunks) && r.get(tr_mismatch_streak) && r.get_vec(c16_trunks, ch::P_MAX);
    ok &= r.get_vec(role, K) && r.get_vec(grounded, K) && r.get_vec(ep_class, K);
    ok &= r.get_vec(parent_trunk, K) && r.get_vec(twin_idx, K) && r.get_vec(explained_by_gen, K);
    ok &= r.get_vec(eval_tests, K) && r.get_vec(last_gen_ver, K) && r.get_vec(anc_count, K) && r.get_vec(twin_revisions, K);
    ok &= r.get_vec(rho, K) && r.get_vec(r2_ema, K) && r.get_vec(doubt, K) && r.get_vec(refractory, K);
    ok &= r.get_vec(raw_sbi, K) && r.get_vec(modg_sbi, K) && r.get_vec(modg_spr2, K);
    ok &= r.get_vec(src_claim_sign, K) && r.get_vec(src_claim_id, K);
    ok &= r.get_vec(center, (size_t)K * D) && r.get_vec(b_mean, (size_t)K * D);
    ok &= r.get_vec(anc_x, (size_t)K * ch::N_ANC * D) && r.get_vec(anc_y, (size_t)K * ch::N_ANC * D);
    ok &= r.get_vec(anc_occ, (size_t)K * ch::N_ANC) && r.get_vec(alpha, (size_t)K * ch::N_ANC * D);
    ok &= r.get_vec(gate_w, (size_t)K * D) && r.get_vec(dual_dirty, K);
    ok &= r.get_vec(nbr, (size_t)K * ch::MAX_NBR) && r.get_vec(nbr_cnt, K);
    ok &= r.get(num_gens) && r.get(gen_version) && r.get_vec(c16_gens, ch::MAX_GENS);
    ok &= r.get_vec(c16_inq, ch::MAX_INQ) && r.get_vec(source_cred, ch::MAX_SOURCES);
    ok &= r.get(h_live) && r.get(last_z) && r.get(has_last_z);
    ok &= r.get(next_req_id) && r.get(next_occ_id) && r.get(phys_ms);
    ok &= r.get(qc_len);
    if (!ok || qc_len > (uint32_t)K) { if (err) *err = "ch01 q_curr invalid"; return false; }
    ok &= r.get_vec(q_curr, qc_len);
    ok &= r.get(qn_len);
    if (!ok || qn_len > (uint32_t)K) { if (err) *err = "ch01 q_next invalid"; return false; }
    ok &= r.get_vec(q_next, qn_len);
    ok &= r.get_vec(in_curr_q, K) && r.get_vec(in_next_q, K);
    ok &= r.get(total_obs) && r.get(total_endo_rounds) && r.get(total_endo_active_units);
    ok &= r.get(cap_exh) && r.get(buried_exp) && r.get(curv_exp);
    ok &= r.get(twin_rev_tot) && r.get(exc_prom) && r.get(inq_em);
    if (!ok || !r.at_eof()) { if (err) *err = "ch01 payload EOF mismatch"; return false; }

    CQHostSnapshot dst;
    dst.resize_for_K(K);
    dst.cfg.K = K;
    dst.cfg.seed = 160501u;
    dst.cfg.ridge_lambda = 0.15f;
    dst.obs_count = total_obs;
    dst.endo_rounds = total_endo_rounds;
    dst.next_req_id = next_req_id;
    dst.phys_time_s = phys_ms / 1000.0;
    dst.cap_exhausted = (int)cap_exh;
    dst.num_gens = std::min(num_gens, MAX_GENS);
    dst.migrated_from_ch01 = 1;
    for (int d = 0; d < D; ++d) dst.h_live[d] = h_live[d];
    for (int s = 0; s < MAX_SOURCES && s < (int)source_cred.size(); ++s) dst.source_cred[s] = source_cred[s];

    std::mt19937 lsh_rng(170777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < 6 * D; ++i) dst.lsh_proj[i] = nd(lsh_rng);

    dst.role = role;
    dst.trunk_id = parent_trunk;
    dst.twin_idx = twin_idx;
    for (int k = 0; k < K; ++k) {
        int ac = anc_count[k];
        dst.anc_count[k] = std::min(ac, N_ANC);
        dst.anc_head[k] = ac % N_ANC;
    }
    dst.center = center;
    dst.b_mean = b_mean;
    dst.anc_x = anc_x;
    dst.anc_y = anc_y;
    dst.anc_occ = anc_occ;
    dst.alpha = alpha;
    dst.gate_w = gate_w;
    dst.gate_bias = src_claim_sign;
    dst.nbr_ids = nbr;
    dst.nbr_cnt = nbr_cnt;

    // Enqueue all active empirical charts for closed-silence DETF reconsideration immediately post-transition!
    dst.q_curr_len = 0;
    dst.q_next_len = 0;
    for (int k = 0; k < K; ++k) {
        if (dst.role[k] == CHART_EMPIRICAL && dst.anc_count[k] >= 12) {
            dst.q_next[dst.q_next_len++] = k;
            dst.in_q_next[k] = 1;
        }
    }

    for (int p = 0; p < P_MAX && p < ch::P_MAX; ++p) {
        dst.trunks[p].active = c16_trunks[p].active;
        dst.trunks[p].rho = c16_trunks[p].rho;
        dst.trunks[p].err_ema = c16_trunks[p].err_ema;
        std::memcpy(dst.trunks[p].b, c16_trunks[p].b, sizeof(float) * D);
        std::memcpy(dst.trunks[p].W, c16_trunks[p].W, sizeof(float) * D * D);
        for (int k = 0; k < K; ++k) {
            if (dst.role[k] == CHART_EMPIRICAL && dst.trunk_id[k] == p) {
                std::memcpy(dst.trunks[p].center, &dst.center[k * D], sizeof(float) * D);
                break;
            }
        }
    }

    for (int g = 0; g < MAX_GENS && g < ch::MAX_GENS; ++g) {
        dst.gens[g].kind = c16_gens[g].kind;
        dst.gens[g].grounded = c16_gens[g].grounded;
        dst.gens[g].src_a = c16_gens[g].src_a;
        dst.gens[g].src_b = c16_gens[g].src_b;
        dst.gens[g].depth = c16_gens[g].depth;
        dst.gens[g].support = c16_gens[g].support;
        dst.gens[g].confirm_count = c16_gens[g].confirm_count;
        dst.gens[g].refute_count = c16_gens[g].refute_count;
        dst.gens[g].gain = c16_gens[g].gain;
        dst.gens[g].created_ms = c16_gens[g].created_ms;
        std::memcpy(dst.gens[g].dc, c16_gens[g].dc, sizeof(float) * D);
        std::memcpy(dst.gens[g].db, c16_gens[g].db, sizeof(float) * D);
        dst.gens[g].db_norm = c16_gens[g].db_norm;
    }

    for (int i = 0; i < MAX_INQ && i < ch::MAX_INQ; ++i) {
        const auto& src = c16_inq[i];
        if (src.status == ch::REQ_EMPTY) continue;
        auto& q = dst.inq[i];
        q.req_id = src.req_id;
        q.chart_id = src.chart_id;
        q.twin_id = src.twin_id;
        q.origin = INQ_BURIED_EXCEPTION;
        q.status = src.status;
        q.urgency = src.urgency;
        q.doubt = src.doubt;
        q.created_ms = src.created_ms;
        q.last_asked_ms = src.last_asked_ms;
        q.resolved_ms = src.resolved_ms;
        q.source_id = src.source_id;
        std::memcpy(q.query_x, src.center, sizeof(float) * D);
        std::memcpy(q.query_dir, src.query_dir, sizeof(float) * D);
    }

    if (!validate_snapshot(dst, K, err)) return false;
    out = std::move(dst);
    return true;
}

} // namespace cq
