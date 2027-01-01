#pragma once
// Campaign 17 — Continuum-Q (DETF)
// Module 5: Single Shared Fail-Closed "CH02" Checkpoint Serializer & Validator (<250 lines).
// Used identically by both CPU validation tests AND live GPU runtime load/save!
// Validates: magic, version, exact file length, FNV-1a64 checksum, cfg.K == K,
// all index bounds, queue membership/flag consistency, and full float finiteness.

#include "cq_types.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace cq {

struct CQHostSnapshot {
    CQConfig cfg;
    uint64_t obs_count = 0;
    uint64_t endo_rounds = 0;
    uint64_t next_req_id = 1;
    uint64_t next_lineage_seq = 1;
    double phys_time_s = 0.0;
    int cap_exhausted = 0;
    int num_gens = 0;
    int q_curr_len = 0;
    int q_next_len = 0;
    int rashomon_opens_total = 0;
    int retro_refutes_total = 0;
    int reopen_cascades_total = 0;
    uint8_t migrated_from_ch01 = 0;
    float h_live[D] = {0};
    float source_cred[MAX_SOURCES] = {0};
    float lsh_proj[6 * D] = {0};

    std::vector<uint8_t> role;
    std::vector<uint8_t> kmode;
    std::vector<int> trunk_id;
    std::vector<int> twin_idx;
    std::vector<int> adopted_peer;
    std::vector<int> anc_count;
    std::vector<int> anc_head;
    std::vector<float> center;
    std::vector<float> b_mean;
    std::vector<float> anc_x;
    std::vector<float> anc_y;
    std::vector<uint64_t> anc_occ;
    std::vector<float> alpha;
    std::vector<float> Kinv;
    std::vector<float> train_mse;
    std::vector<float> loo_r2;
    std::vector<float> transfer_conf;
    std::vector<float> transfer_ref;
    std::vector<float> gate_w;
    std::vector<float> gate_bias;
    std::vector<RashomonRival> rivals;
    std::vector<int> nbr_ids;
    std::vector<int> nbr_cnt;
    std::vector<int> q_curr;
    std::vector<int> q_next;
    std::vector<uint8_t> in_q_next;
    std::vector<RegionalTrunk> trunks;
    std::vector<Generator> gens;
    std::vector<InquiryRequest> inq;

    void resize_for_K(int K) {
        cfg.K = K;
        role.assign(K, CHART_FREE);
        kmode.assign(K, KERN_LINEAR);
        trunk_id.assign(K, -1);
        twin_idx.assign(K, -1);
        adopted_peer.assign(K, -1);
        anc_count.assign(K, 0);
        anc_head.assign(K, 0);
        center.assign((size_t)K * D, 0.0f);
        b_mean.assign((size_t)K * D, 0.0f);
        anc_x.assign((size_t)K * N_ANC * D, 0.0f);
        anc_y.assign((size_t)K * N_ANC * D, 0.0f);
        anc_occ.assign((size_t)K * N_ANC, 0ull);
        alpha.assign((size_t)K * N_ANC * D, 0.0f);
        Kinv.assign((size_t)K * N_ANC * N_ANC, 0.0f);
        train_mse.assign(K, 0.0f);
        loo_r2.assign(K, 0.0f);
        transfer_conf.assign(K, 0.0f);
        transfer_ref.assign(K, 0.0f);
        gate_w.assign((size_t)K * D, 0.0f);
        gate_bias.assign(K, 0.0f);
        rivals.assign((size_t)K * MAX_RIVALS, RashomonRival{});
        nbr_ids.assign((size_t)K * MAX_NBR, -1);
        nbr_cnt.assign(K, 0);
        q_curr.assign(K, -1);
        q_next.assign(K, -1);
        in_q_next.assign(K, 0);
        trunks.assign(P_MAX, RegionalTrunk{});
        gens.assign(MAX_GENS, Generator{});
        inq.assign(MAX_INQ, InquiryRequest{});
    }
};

inline uint64_t fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline bool all_finite_f(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

// Single shared fail-closed structural + finiteness validator!
inline bool validate_snapshot(const CQHostSnapshot& s, int expected_K, std::string* err = nullptr) {
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };
    int K = s.cfg.K;
    if (K <= 0 || K > 16384) return fail("invalid K");
    if (expected_K > 0 && K != expected_K) return fail("cfg.K mismatch");
    if (!std::isfinite(s.phys_time_s) || s.phys_time_s < 0.0) return fail("invalid phys_time_s");
    if (s.num_gens < 0 || s.num_gens > MAX_GENS) return fail("num_gens out of bounds");
    if (s.q_curr_len < 0 || s.q_curr_len > K) return fail("q_curr_len out of bounds");
    if (s.q_next_len < 0 || s.q_next_len > K) return fail("q_next_len out of bounds");
    if (!std::isfinite(s.cfg.new_chart_dist2) || !(s.cfg.new_chart_dist2 > 0.0f) ||
        !std::isfinite(s.cfg.ridge_lambda) || !(s.cfg.ridge_lambda > 0.0f) ||
        !std::isfinite(s.cfg.rbf_beta) || s.cfg.rbf_beta < 0.0f ||
        !std::isfinite(s.cfg.rbf_sigma) || !(s.cfg.rbf_sigma > 0.0f) ||
        !std::isfinite(s.cfg.rashomon_fit_tol) || !std::isfinite(s.cfg.rashomon_disagree_min) ||
        !std::isfinite(s.cfg.loo_r2_struct_min) || !std::isfinite(s.cfg.buried_var_thresh) ||
        !std::isfinite(s.cfg.twin_cos_thresh) || !std::isfinite(s.cfg.claim_half_life_s) ||
        !std::isfinite(s.cfg.h_decay_tau_s) || !(s.cfg.h_decay_tau_s > 0.0f))
        return fail("invalid or non-finite CQConfig");
    if (!all_finite_f(s.h_live, D) || !all_finite_f(s.source_cred, MAX_SOURCES) || !all_finite_f(s.lsh_proj, 6 * D))
        return fail("non-finite scalar/context arrays");

    // Verify ALL vector sizes BEFORE indexing any element!
    const size_t ksz = (size_t)K;
    if (s.role.size() != ksz || s.kmode.size() != ksz || s.trunk_id.size() != ksz ||
        s.twin_idx.size() != ksz || s.adopted_peer.size() != ksz ||
        s.anc_count.size() != ksz || s.anc_head.size() != ksz ||
        s.center.size() != ksz * D || s.b_mean.size() != ksz * D ||
        s.anc_x.size() != ksz * N_ANC * D || s.anc_y.size() != ksz * N_ANC * D ||
        s.anc_occ.size() != ksz * N_ANC ||
        s.alpha.size() != ksz * N_ANC * D || s.Kinv.size() != ksz * N_ANC * N_ANC ||
        s.train_mse.size() != ksz || s.loo_r2.size() != ksz ||
        s.transfer_conf.size() != ksz || s.transfer_ref.size() != ksz ||
        s.gate_w.size() != ksz * D || s.gate_bias.size() != ksz ||
        s.rivals.size() != ksz * MAX_RIVALS ||
        s.nbr_ids.size() != ksz * MAX_NBR || s.nbr_cnt.size() != ksz ||
        s.q_curr.size() != ksz || s.q_next.size() != ksz || s.in_q_next.size() != ksz ||
        s.trunks.size() != (size_t)P_MAX || s.gens.size() != (size_t)MAX_GENS ||
        s.inq.size() != (size_t)MAX_INQ)
        return fail("vector size mismatch");
    if (!all_finite_f(s.center.data(), s.center.size()) || !all_finite_f(s.b_mean.data(), s.b_mean.size()) ||
        !all_finite_f(s.anc_x.data(), s.anc_x.size()) || !all_finite_f(s.anc_y.data(), s.anc_y.size()) ||
        !all_finite_f(s.alpha.data(), s.alpha.size()) || !all_finite_f(s.Kinv.data(), s.Kinv.size()) ||
        !all_finite_f(s.train_mse.data(), K) || !all_finite_f(s.loo_r2.data(), K) ||
        !all_finite_f(s.transfer_conf.data(), K) || !all_finite_f(s.transfer_ref.data(), K) ||
        !all_finite_f(s.gate_w.data(), s.gate_w.size()) || !all_finite_f(s.gate_bias.data(), K))
        return fail("non-finite chart arrays");

    for (int k = 0; k < K; ++k) {
        if (s.role[k] > CHART_RETRO_TWIN) return fail("invalid chart role");
        if (s.kmode[k] > KERN_HYBRID_RBF) return fail("invalid kmode");
        if (s.trunk_id[k] < -1 || s.trunk_id[k] >= P_MAX) return fail("trunk_id out of bounds");
        if (s.twin_idx[k] < -1 || s.twin_idx[k] >= K) return fail("twin_idx out of bounds");
        if (s.adopted_peer[k] < -1 || s.adopted_peer[k] >= K) return fail("adopted_peer out of bounds");
        if (s.anc_count[k] < 0 || s.anc_count[k] > N_ANC) return fail("anc_count out of bounds");
        if (s.anc_head[k] < 0 || s.anc_head[k] >= N_ANC) return fail("anc_head out of bounds");
        if (s.nbr_cnt[k] < 0 || s.nbr_cnt[k] > MAX_NBR) return fail("nbr_cnt out of bounds");
        for (int ni = 0; ni < s.nbr_cnt[k]; ++ni) {
            int nb = s.nbr_ids[k * MAX_NBR + ni];
            if (nb < 0 || nb >= K) return fail("nbr_id out of bounds");
        }
        for (int r = 0; r < MAX_RIVALS; ++r) {
            const auto& rv = s.rivals[k * MAX_RIVALS + r];
            if (rv.active && (rv.peer_chart < 0 || rv.peer_chart >= K)) return fail("rival peer_chart out of bounds");
            if (!std::isfinite(rv.fit_mse) || !std::isfinite(rv.cf_disagree) || !std::isfinite(rv.dvoi_score) ||
                !all_finite_f(rv.cf_query, D))
                return fail("non-finite rival");
        }
    }

    // Queue membership & flag consistency (pending-work boundary invariant!)
    std::vector<uint8_t> seen_next(K, 0);
    for (int i = 0; i < s.q_curr_len; ++i) {
        if (s.q_curr[i] < 0 || s.q_curr[i] >= K) return fail("q_curr index out of bounds");
    }
    for (int i = 0; i < s.q_next_len; ++i) {
        int id = s.q_next[i];
        if (id < 0 || id >= K) return fail("q_next index out of bounds");
        if (s.in_q_next[id] == 0) return fail("q_next entry missing in_q_next flag");
        if (seen_next[id]) return fail("duplicate entry in q_next");
        seen_next[id] = 1;
    }
    for (int k = 0; k < K; ++k) {
        if (s.in_q_next[k] && !seen_next[k]) return fail("dangling in_q_next flag");
    }

    for (int p = 0; p < P_MAX; ++p) {
        if (s.trunks[p].active > 1 || !std::isfinite(s.trunks[p].rho) || !std::isfinite(s.trunks[p].err_ema) ||
            !all_finite_f(s.trunks[p].center, D) || !all_finite_f(s.trunks[p].b, D) ||
            !all_finite_f(s.trunks[p].W, D * D))
            return fail("invalid or non-finite trunk");
    }
    for (int g = 0; g < MAX_GENS; ++g) {
        if (s.gens[g].kind > GEN_EXC || s.gens[g].grounded > 1 ||
            s.gens[g].src_a < -1 || s.gens[g].src_a >= K || s.gens[g].src_b < -1 || s.gens[g].src_b >= K ||
            !all_finite_f(s.gens[g].dc, D) || !all_finite_f(s.gens[g].db, D) ||
            !std::isfinite(s.gens[g].gain) || !std::isfinite(s.gens[g].db_norm) || !std::isfinite(s.gens[g].created_ms))
            return fail("invalid or non-finite generator");
    }
    for (int i = 0; i < MAX_INQ; ++i) {
        const auto& q = s.inq[i];
        if (q.status > REQ_RESOLVED_INTERNALLY || q.origin > INQ_COMP_GAP) return fail("invalid inquiry enum");
        if (q.status != REQ_EMPTY) {
            if (q.chart_id < 0 || q.chart_id >= K) return fail("inquiry chart_id out of bounds");
            if (q.rival_peer < -1 || q.rival_peer >= K) return fail("inquiry rival_peer out of bounds");
            if (q.twin_id < -1 || q.twin_id >= K) return fail("inquiry twin_id out of bounds");
            if (!std::isfinite(q.urgency) || !std::isfinite(q.doubt) ||
                !std::isfinite(q.created_ms) || !std::isfinite(q.last_asked_ms) || !std::isfinite(q.resolved_ms) ||
                !all_finite_f(q.query_x, D) || !all_finite_f(q.query_dir, D) || !all_finite_f(q.resp_y, D))
                return fail("non-finite inquiry fields");
        }
    }
    return true;
}

inline void serialize_snapshot(const CQHostSnapshot& s, std::vector<uint8_t>& buf) {
    buf.clear();
    auto put = [&](const void* p, size_t n) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    uint32_t magic = CQ_MAGIC, ver = CQ_VERSION, dim = (uint32_t)D;
    put(&magic, 4); put(&ver, 4); put(&dim, 4);
    put(&s.cfg, sizeof(CQConfig));
    put(&s.obs_count, 8); put(&s.endo_rounds, 8);
    put(&s.next_req_id, 8); put(&s.next_lineage_seq, 8);
    put(&s.phys_time_s, 8);
    put(&s.cap_exhausted, 4); put(&s.num_gens, 4);
    put(&s.q_curr_len, 4); put(&s.q_next_len, 4);
    put(&s.rashomon_opens_total, 4); put(&s.retro_refutes_total, 4); put(&s.reopen_cascades_total, 4);
    put(&s.migrated_from_ch01, 1);
    put(s.h_live, sizeof(s.h_live));
    put(s.source_cred, sizeof(s.source_cred));
    put(s.lsh_proj, sizeof(s.lsh_proj));

    auto put_vec = [&](const auto& v) { put(v.data(), v.size() * sizeof(v[0])); };
    put_vec(s.role); put_vec(s.kmode); put_vec(s.trunk_id); put_vec(s.twin_idx); put_vec(s.adopted_peer);
    put_vec(s.anc_count); put_vec(s.anc_head); put_vec(s.center); put_vec(s.b_mean);
    put_vec(s.anc_x); put_vec(s.anc_y); put_vec(s.anc_occ);
    put_vec(s.alpha); put_vec(s.Kinv);
    put_vec(s.train_mse); put_vec(s.loo_r2);
    put_vec(s.transfer_conf); put_vec(s.transfer_ref);
    put_vec(s.gate_w); put_vec(s.gate_bias);
    put_vec(s.rivals); put_vec(s.nbr_ids); put_vec(s.nbr_cnt);
    put_vec(s.q_curr); put_vec(s.q_next); put_vec(s.in_q_next);
    put_vec(s.trunks); put_vec(s.gens); put_vec(s.inq);
}

inline uint64_t snapshot_hash(const CQHostSnapshot& s) {
    std::vector<uint8_t> buf;
    serialize_snapshot(s, buf);
    return fnv1a64(buf.data(), buf.size());
}

// Atomic tmp -> fsync -> rename write with trailing FNV-1a64 checksum
inline bool save_ch02_atomic(const std::string& path, const CQHostSnapshot& s, std::string* err = nullptr) {
    if (!validate_snapshot(s, s.cfg.K, err)) return false;
    std::vector<uint8_t> buf;
    serialize_snapshot(s, buf);
    uint64_t cksum = fnv1a64(buf.data(), buf.size());
    const uint8_t* cb = reinterpret_cast<const uint8_t*>(&cksum);
    buf.insert(buf.end(), cb, cb + 8);

    std::string tmp = path + ".tmp";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { if (err) *err = "open tmp failed"; return false; }
    size_t off = 0;
    while (off < buf.size()) {
        ssize_t w = ::write(fd, buf.data() + off, buf.size() - off);
        if (w <= 0) { ::close(fd); ::unlink(tmp.c_str()); if (err) *err = "write failed"; return false; }
        off += (size_t)w;
    }
    if (::fsync(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); if (err) *err = "fsync failed"; return false; }
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); if (err) *err = "rename failed"; return false; }
    return true;
}

// Fail-closed load: validates checksum, exact length, and full structural invariants BEFORE writing out!
inline bool load_ch02_verified(const std::string& path, CQHostSnapshot& out, int expected_K = -1, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { if (err) *err = "open failed"; return false; }
    std::streamsize sz = f.tellg();
    if (sz < 24) { if (err) *err = "file too small"; return false; }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t)sz);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) { if (err) *err = "read failed"; return false; }

    uint64_t stored_ck = 0;
    std::memcpy(&stored_ck, raw.data() + raw.size() - 8, 8);
    uint64_t calc_ck = fnv1a64(raw.data(), raw.size() - 8);
    if (stored_ck != calc_ck) { if (err) *err = "checksum mismatch"; return false; }

    size_t pos = 0;
    size_t lim = raw.size() - 8;
    auto get = [&](void* dst, size_t n) -> bool {
        if (pos + n > lim) return false;
        std::memcpy(dst, raw.data() + pos, n);
        pos += n;
        return true;
    };

    uint32_t magic = 0, ver = 0, dim = 0;
    if (!get(&magic, 4) || !get(&ver, 4) || !get(&dim, 4)) return false;
    if (magic != CQ_MAGIC || ver != CQ_VERSION || dim != (uint32_t)D) {
        if (err) *err = "header magic/version/dim mismatch";
        return false;
    }

    CQHostSnapshot tmp;
    if (!get(&tmp.cfg, sizeof(CQConfig))) return false;
    if (tmp.cfg.K <= 0 || tmp.cfg.K > 16384) { if (err) *err = "bad K in header"; return false; }
    if (expected_K > 0 && tmp.cfg.K != expected_K) { if (err) *err = "cfg.K mismatch"; return false; }
    tmp.resize_for_K(tmp.cfg.K);

    if (!get(&tmp.obs_count, 8) || !get(&tmp.endo_rounds, 8) ||
        !get(&tmp.next_req_id, 8) || !get(&tmp.next_lineage_seq, 8) ||
        !get(&tmp.phys_time_s, 8) ||
        !get(&tmp.cap_exhausted, 4) || !get(&tmp.num_gens, 4) ||
        !get(&tmp.q_curr_len, 4) || !get(&tmp.q_next_len, 4) ||
        !get(&tmp.rashomon_opens_total, 4) || !get(&tmp.retro_refutes_total, 4) || !get(&tmp.reopen_cascades_total, 4) ||
        !get(&tmp.migrated_from_ch01, 1) ||
        !get(tmp.h_live, sizeof(tmp.h_live)) ||
        !get(tmp.source_cred, sizeof(tmp.source_cred)) ||
        !get(tmp.lsh_proj, sizeof(tmp.lsh_proj))) {
        if (err) *err = "truncated scalar header";
        return false;
    }

    auto get_vec = [&](auto& v) -> bool { return get(v.data(), v.size() * sizeof(v[0])); };
    if (!get_vec(tmp.role) || !get_vec(tmp.kmode) || !get_vec(tmp.trunk_id) || !get_vec(tmp.twin_idx) || !get_vec(tmp.adopted_peer) ||
        !get_vec(tmp.anc_count) || !get_vec(tmp.anc_head) || !get_vec(tmp.center) || !get_vec(tmp.b_mean) ||
        !get_vec(tmp.anc_x) || !get_vec(tmp.anc_y) || !get_vec(tmp.anc_occ) ||
        !get_vec(tmp.alpha) || !get_vec(tmp.Kinv) ||
        !get_vec(tmp.train_mse) || !get_vec(tmp.loo_r2) ||
        !get_vec(tmp.transfer_conf) || !get_vec(tmp.transfer_ref) ||
        !get_vec(tmp.gate_w) || !get_vec(tmp.gate_bias) ||
        !get_vec(tmp.rivals) || !get_vec(tmp.nbr_ids) || !get_vec(tmp.nbr_cnt) ||
        !get_vec(tmp.q_curr) || !get_vec(tmp.q_next) || !get_vec(tmp.in_q_next) ||
        !get_vec(tmp.trunks) || !get_vec(tmp.gens) || !get_vec(tmp.inq)) {
        if (err) *err = "truncated payload";
        return false;
    }
    if (pos != lim) { if (err) *err = "exact length mismatch (trailing bytes)"; return false; }
    if (!validate_snapshot(tmp, expected_K, err)) return false;
    out = std::move(tmp);
    return true;
}

} // namespace cq
