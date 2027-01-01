#pragma once
// Campaign 18 — Continuum-I Atomic Fail-Closed "CH03" Checkpoint Format
// Hardened from day 1: validates magic, version, config finiteness/bounds,
// ALL vector sizes BEFORE indexing any element, enum ranges, and deterministic FNV-1a64 hash!

#include "ci_types.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace c18 {

static constexpr uint32_t CH03_MAGIC = 0x33304843u; // "CH03"
static constexpr uint32_t CH03_VERSION = 1u;

struct CISnapshot {
    CIConfig cfg;
    uint64_t obs_count = 0;
    uint64_t endo_rounds = 0;
    double phys_time_s = 0.0;
    int32_t n_active = 0;

    // Multi-timescale leaky temporal context (tau = {2, 6, 18})
    std::vector<float> h_fast; // [CI_D]
    std::vector<float> h_mid;  // [CI_D]
    std::vector<float> h_slow; // [CI_D]

    // Compact active list & chart arrays
    std::vector<int32_t> active_ids;
    std::vector<int32_t> is_active;
    std::vector<int32_t> anc_count;
    std::vector<int32_t> core_head;
    std::vector<int32_t> res_head;
    std::vector<int32_t> res_count;
    std::vector<int32_t> dirty;
    std::vector<int32_t> last_depth;
    std::vector<int32_t> is_structured;
    std::vector<int32_t> promoted_slot;
    std::vector<int32_t> just_resolved;

    std::vector<float> anc_x;
    std::vector<float> anc_y;
    std::vector<uint64_t> anc_occ;

    std::vector<float> mu_x;
    std::vector<float> mu_y;
    std::vector<float> alpha;
    std::vector<float> cov_local;
    std::vector<float> loo_r2;
    std::vector<float> train_mse;

    std::vector<float> cov_global;
    std::vector<float> mu_global;
    int64_t obs_global = 0;

    std::vector<float> u_null;
    std::vector<float> null_ratio;
    std::vector<float> res_vec;
    std::vector<float> tension;
    std::vector<float> last_resolved_u;

    std::vector<int32_t> hyp_status;
    std::vector<int32_t> hyp_origin;
    std::vector<int32_t> hyp_src_a;
    std::vector<int32_t> hyp_src_b;
    std::vector<int32_t> hyp_ev_cnt;
    std::vector<float> hyp_energy;
    std::vector<float> hyp_log_ev;
    std::vector<float> hyp_u_dir;
    std::vector<float> hyp_delta_s;

    // Pending GPU queue state for exact mid-flight restoration!
    std::vector<int32_t> q_next;
    int32_t q_next_n = 0;

    // Lifetime stats
    uint64_t stat_imag_opened = 0;
    uint64_t stat_superposed = 0;
    uint64_t stat_confirmed = 0;
    uint64_t stat_refuted = 0;
    uint64_t stat_revoked = 0;
    uint64_t stat_satiated = 0;
    uint64_t stat_reverse_renewals = 0;
    uint64_t stat_commutators = 0;
};

inline bool validate_snapshot(const CISnapshot& s, std::string* err_out = nullptr) {
    auto fail = [&](const char* msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    const int K = s.cfg.K;
    if (K <= 0 || K > CI_MAX_K) return fail("invalid cfg.K");
    if (s.cfg.D != CI_D) return fail("invalid cfg.D");
    if (!std::isfinite(s.cfg.ridge_lambda) || s.cfg.ridge_lambda <= 0.0f) return fail("bad ridge_lambda");
    if (!std::isfinite(s.cfg.nullspace_ratio_thresh) || s.cfg.nullspace_ratio_thresh <= 0.0f) return fail("bad nullspace_ratio_thresh");
    if (!std::isfinite(s.phys_time_s) || s.phys_time_s < 0.0) return fail("bad phys_time_s");
    if (s.n_active < 0 || s.n_active > K) return fail("bad n_active");
    if (s.q_next_n < 0 || s.q_next_n > CI_Q_CAP) return fail("bad q_next_n");

    // Check ALL vector sizes BEFORE indexing any element!
    if ((int)s.h_fast.size() != CI_D || (int)s.h_mid.size() != CI_D || (int)s.h_slow.size() != CI_D)
        return fail("bad h_live size");
    if ((int)s.active_ids.size() != K || (int)s.is_active.size() != K ||
        (int)s.anc_count.size() != K || (int)s.core_head.size() != K ||
        (int)s.res_head.size() != K || (int)s.res_count.size() != K ||
        (int)s.dirty.size() != K || (int)s.last_depth.size() != K ||
        (int)s.is_structured.size() != K || (int)s.promoted_slot.size() != K ||
        (int)s.just_resolved.size() != K)
        return fail("bad per-chart int vector size");

    size_t k_anc_d = (size_t)K * CI_MAX_ANC * CI_D;
    size_t k_d = (size_t)K * CI_D;
    size_t k_dd = (size_t)K * CI_D * CI_D;
    size_t k_im = (size_t)K * CI_MAX_IMAG;
    size_t k_im_d = k_im * CI_D;

    if (s.anc_x.size() != k_anc_d || s.anc_y.size() != k_anc_d ||
        s.anc_occ.size() != (size_t)K * CI_MAX_ANC || s.alpha.size() != k_anc_d)
        return fail("bad anchor/alpha size");
    if (s.mu_x.size() != k_d || s.mu_y.size() != k_d || s.cov_local.size() != k_dd ||
        s.loo_r2.size() != (size_t)K || s.train_mse.size() != (size_t)K)
        return fail("bad grounded model size");
    if (s.cov_global.size() != (size_t)CI_D * CI_D || s.mu_global.size() != (size_t)CI_D)
        return fail("bad global cov size");
    if (s.u_null.size() != k_d || s.null_ratio.size() != (size_t)K ||
        s.res_vec.size() != k_d || s.tension.size() != (size_t)K || s.last_resolved_u.size() != k_d)
        return fail("bad nullspace/resonance size");
    if (s.hyp_status.size() != k_im || s.hyp_origin.size() != k_im ||
        s.hyp_src_a.size() != k_im || s.hyp_src_b.size() != k_im ||
        s.hyp_ev_cnt.size() != k_im || s.hyp_energy.size() != k_im ||
        s.hyp_log_ev.size() != k_im || s.hyp_u_dir.size() != k_im_d || s.hyp_delta_s.size() != k_im_d)
        return fail("bad shadow hypothesis size");
    if ((int)s.q_next.size() != CI_Q_CAP) return fail("bad q_next size");

    // Check enum & index bounds
    for (int i = 0; i < s.n_active; ++i)
        if (s.active_ids[i] < 0 || s.active_ids[i] >= K) return fail("active_ids out of range");
    for (int k = 0; k < K; ++k) {
        if (s.anc_count[k] < 0 || s.anc_count[k] > CI_MAX_ANC) return fail("anc_count out of range");
        if (s.promoted_slot[k] < -1 || s.promoted_slot[k] >= CI_MAX_IMAG) return fail("promoted_slot out of range");
    }
    for (size_t i = 0; i < k_im; ++i) {
        if (s.hyp_status[i] < HYP_EMPTY || s.hyp_status[i] > HYP_REFUTED) return fail("hyp_status enum bad");
        if (s.hyp_origin[i] < ORIG_NONE || s.hyp_origin[i] > ORIG_IMAGINED_COMMUTATOR) return fail("hyp_origin enum bad");
        if (!std::isfinite(s.hyp_energy[i]) || !std::isfinite(s.hyp_log_ev[i])) return fail("non-finite hyp float");
    }
    for (int i = 0; i < s.q_next_n; ++i)
        if (s.q_next[i] < 0 || s.q_next[i] >= K) return fail("q_next entry out of range");

    return true;
}

inline uint64_t hash_snapshot(const CISnapshot& s) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* ptr, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
    };
    auto mix_vec = [&](const auto& v) {
        if (!v.empty()) mix_bytes(v.data(), v.size() * sizeof(v[0]));
    };
    mix_bytes(&s.cfg, sizeof(s.cfg));
    mix_bytes(&s.obs_count, sizeof(s.obs_count));
    mix_bytes(&s.endo_rounds, sizeof(s.endo_rounds));
    mix_bytes(&s.n_active, sizeof(s.n_active));
    mix_vec(s.h_fast); mix_vec(s.h_mid); mix_vec(s.h_slow);
    mix_vec(s.active_ids); mix_vec(s.is_active); mix_vec(s.anc_count);
    mix_vec(s.anc_x); mix_vec(s.anc_y); mix_vec(s.anc_occ);
    mix_vec(s.mu_x); mix_vec(s.mu_y); mix_vec(s.alpha);
    mix_vec(s.loo_r2); mix_vec(s.u_null); mix_vec(s.res_vec); mix_vec(s.tension);
    mix_vec(s.hyp_status); mix_vec(s.hyp_origin); mix_vec(s.hyp_log_ev);
    mix_vec(s.hyp_u_dir); mix_vec(s.hyp_delta_s); mix_vec(s.promoted_slot);
    mix_bytes(&s.q_next_n, sizeof(s.q_next_n));
    if (s.q_next_n > 0) mix_bytes(s.q_next.data(), s.q_next_n * sizeof(int32_t));
    return h;
}

inline bool save_ch03_atomic(const std::string& path, const CISnapshot& s, std::string* err = nullptr) {
    if (!validate_snapshot(s, err)) return false;
    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) { if (err) *err = "failed to open tmp file"; return false; }

    auto wr = [&](const void* p, size_t n) { ofs.write(reinterpret_cast<const char*>(p), n); };
    auto wr_vec = [&](const auto& v) {
        uint64_t sz = v.size();
        wr(&sz, sizeof(sz));
        if (sz > 0) wr(v.data(), sz * sizeof(v[0]));
    };

    uint32_t magic = CH03_MAGIC, ver = CH03_VERSION;
    wr(&magic, 4); wr(&ver, 4);
    wr(&s.cfg, sizeof(s.cfg));
    wr(&s.obs_count, 8); wr(&s.endo_rounds, 8); wr(&s.phys_time_s, 8);
    wr(&s.n_active, 4); wr(&s.obs_global, 8); wr(&s.q_next_n, 4);
    wr(&s.stat_imag_opened, 8); wr(&s.stat_superposed, 8);
    wr(&s.stat_confirmed, 8); wr(&s.stat_refuted, 8); wr(&s.stat_revoked, 8);
    wr(&s.stat_satiated, 8); wr(&s.stat_reverse_renewals, 8); wr(&s.stat_commutators, 8);

    wr_vec(s.h_fast); wr_vec(s.h_mid); wr_vec(s.h_slow);
    wr_vec(s.active_ids); wr_vec(s.is_active); wr_vec(s.anc_count);
    wr_vec(s.core_head); wr_vec(s.res_head); wr_vec(s.res_count);
    wr_vec(s.dirty); wr_vec(s.last_depth); wr_vec(s.is_structured);
    wr_vec(s.promoted_slot); wr_vec(s.just_resolved);
    wr_vec(s.anc_x); wr_vec(s.anc_y); wr_vec(s.anc_occ);
    wr_vec(s.mu_x); wr_vec(s.mu_y); wr_vec(s.alpha); wr_vec(s.cov_local);
    wr_vec(s.loo_r2); wr_vec(s.train_mse);
    wr_vec(s.cov_global); wr_vec(s.mu_global);
    wr_vec(s.u_null); wr_vec(s.null_ratio); wr_vec(s.res_vec);
    wr_vec(s.tension); wr_vec(s.last_resolved_u);
    wr_vec(s.hyp_status); wr_vec(s.hyp_origin); wr_vec(s.hyp_src_a);
    wr_vec(s.hyp_src_b); wr_vec(s.hyp_ev_cnt); wr_vec(s.hyp_energy);
    wr_vec(s.hyp_log_ev); wr_vec(s.hyp_u_dir); wr_vec(s.hyp_delta_s);
    wr_vec(s.q_next);

    uint64_t h = hash_snapshot(s);
    wr(&h, 8);
    ofs.flush();
    if (!ofs.good()) { if (err) *err = "write error"; return false; }
    ofs.close();
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        if (err) *err = "atomic rename failed";
        return false;
    }
    return true;
}

inline bool load_ch03(const std::string& path, CISnapshot& s, std::string* err = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { if (err) *err = "cannot open file"; return false; }

    auto rd = [&](void* p, size_t n) -> bool {
        ifs.read(reinterpret_cast<char*>(p), n);
        return (bool)ifs;
    };
    auto rd_vec = [&](auto& v, uint64_t max_elems = (1ULL << 26)) -> bool {
        uint64_t sz = 0;
        if (!rd(&sz, 8) || sz > max_elems) return false;
        v.resize(sz);
        if (sz > 0 && !rd(v.data(), sz * sizeof(v[0]))) return false;
        return true;
    };

    uint32_t magic = 0, ver = 0;
    if (!rd(&magic, 4) || !rd(&ver, 4) || magic != CH03_MAGIC || ver != CH03_VERSION) {
        if (err) *err = "bad magic/version";
        return false;
    }
    if (!rd(&s.cfg, sizeof(s.cfg)) || !rd(&s.obs_count, 8) || !rd(&s.endo_rounds, 8) ||
        !rd(&s.phys_time_s, 8) || !rd(&s.n_active, 4) || !rd(&s.obs_global, 8) || !rd(&s.q_next_n, 4) ||
        !rd(&s.stat_imag_opened, 8) || !rd(&s.stat_superposed, 8) ||
        !rd(&s.stat_confirmed, 8) || !rd(&s.stat_refuted, 8) || !rd(&s.stat_revoked, 8) ||
        !rd(&s.stat_satiated, 8) || !rd(&s.stat_reverse_renewals, 8) || !rd(&s.stat_commutators, 8)) {
        if (err) *err = "truncated header";
        return false;
    }

    bool ok = rd_vec(s.h_fast) && rd_vec(s.h_mid) && rd_vec(s.h_slow) &&
              rd_vec(s.active_ids) && rd_vec(s.is_active) && rd_vec(s.anc_count) &&
              rd_vec(s.core_head) && rd_vec(s.res_head) && rd_vec(s.res_count) &&
              rd_vec(s.dirty) && rd_vec(s.last_depth) && rd_vec(s.is_structured) &&
              rd_vec(s.promoted_slot) && rd_vec(s.just_resolved) &&
              rd_vec(s.anc_x) && rd_vec(s.anc_y) && rd_vec(s.anc_occ) &&
              rd_vec(s.mu_x) && rd_vec(s.mu_y) && rd_vec(s.alpha) && rd_vec(s.cov_local) &&
              rd_vec(s.loo_r2) && rd_vec(s.train_mse) &&
              rd_vec(s.cov_global) && rd_vec(s.mu_global) &&
              rd_vec(s.u_null) && rd_vec(s.null_ratio) && rd_vec(s.res_vec) &&
              rd_vec(s.tension) && rd_vec(s.last_resolved_u) &&
              rd_vec(s.hyp_status) && rd_vec(s.hyp_origin) && rd_vec(s.hyp_src_a) &&
              rd_vec(s.hyp_src_b) && rd_vec(s.hyp_ev_cnt) && rd_vec(s.hyp_energy) &&
              rd_vec(s.hyp_log_ev) && rd_vec(s.hyp_u_dir) && rd_vec(s.hyp_delta_s) &&
              rd_vec(s.q_next);
    if (!ok) { if (err) *err = "truncated payload"; return false; }

    uint64_t stored_h = 0;
    if (!rd(&stored_h, 8)) { if (err) *err = "missing checksum"; return false; }
    if (!validate_snapshot(s, err)) return false;
    if (hash_snapshot(s) != stored_h) { if (err) *err = "checksum mismatch"; return false; }
    return true;
}

} // namespace c18
