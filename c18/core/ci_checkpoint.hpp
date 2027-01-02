#pragma once
// Campaign 18 — Continuum-I Atomic Fail-Closed "CH03" Checkpoint Format (v2 + legacy v1 reader)
// Post-review hardening (P0-4):
//   - Versioned format: CH03_VERSION = 2 protects the COMPLETE serialized byte payload
//     with FNV-1a64 and persists all future-affecting state (including stat_resonance_captures,
//     committed fit basis fit_anc_x/fit_anc_count, and staged depth_next).
//   - Legacy v1 archives (e.g., archived Imagina-01 checkpoints from archive/c18-initial-tip-7b16baa)
//     remain 100% readable via the explicit versioned v1 reader and are tagged format_version = 1
//     (never silently reinterpreted as v2!).
//   - Validates ALL vector sizes, ring head non-negativity, occupancy invariants, active/queue
//     membership uniqueness, enum bounds, and finiteness of ALL float arrays BEFORE indexing.
//   - Note on durability: save_ch03_atomic() provides POSIX rename atomicity on the same filesystem
//     (not fsync-guaranteed power-loss durability).

#include "ci_types.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace c18 {

static constexpr uint32_t CH03_MAGIC = 0x33304843u; // "CH03"
static constexpr uint32_t CH03_VERSION_V1 = 1u;     // Legacy initial-tip archive format
static constexpr uint32_t CH03_VERSION = 2u;        // Hardened full-payload format

struct CISnapshot {
    uint32_t format_version = CH03_VERSION;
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
    std::vector<int32_t> depth_next;    // v2: staged atomicMin proposals
    std::vector<int32_t> is_structured;
    std::vector<int32_t> promoted_slot;
    std::vector<int32_t> just_resolved;

    std::vector<float> anc_x;
    std::vector<float> anc_y;
    std::vector<uint64_t> anc_occ;

    // v2: committed grounded-fit anchor basis (P0-2 coherence across settles!)
    std::vector<float> fit_anc_x;
    std::vector<int32_t> fit_anc_count;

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

    // Pending GPU queue state for exact mid-flight restoration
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
    uint64_t stat_resonance_captures = 0; // v2: persisted!
};

inline bool validate_snapshot(const CISnapshot& s, std::string* err_out = nullptr) {
    auto fail = [&](const char* msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    if (s.format_version != CH03_VERSION_V1 && s.format_version != CH03_VERSION)
        return fail("unsupported format_version");

    const int K = s.cfg.K;
    if (K <= 0 || K > CI_MAX_K) return fail("invalid cfg.K");
    if (s.cfg.D != CI_D) return fail("invalid cfg.D");
    if (!std::isfinite(s.cfg.ridge_lambda) || s.cfg.ridge_lambda <= 0.0f) return fail("bad ridge_lambda");
    if (!std::isfinite(s.cfg.struct_r2_floor)) return fail("bad struct_r2_floor");
    if (!std::isfinite(s.cfg.nullspace_ratio_thresh) || s.cfg.nullspace_ratio_thresh <= 0.0f) return fail("bad nullspace_ratio_thresh");
    if (!std::isfinite(s.cfg.route_cos_thresh) || !std::isfinite(s.cfg.resonance_thresh) ||
        !std::isfinite(s.cfg.promote_log_ev) || !std::isfinite(s.cfg.refute_log_ev) ||
        !std::isfinite(s.cfg.energy_decay) || s.cfg.energy_decay < 0.0f || s.cfg.energy_decay > 1.0f)
        return fail("bad cfg float");
    if (s.cfg.min_ev_count < 1 || s.cfg.max_renewal_depth < 0) return fail("bad cfg int");
    if (!std::isfinite(s.phys_time_s) || s.phys_time_s < 0.0) return fail("bad phys_time_s");
    if (s.obs_global < 0) return fail("negative obs_global");
    if (s.n_active < 0 || s.n_active > K) return fail("bad n_active");
    if (s.q_next_n < 0 || s.q_next_n > CI_Q_CAP) return fail("bad q_next_n");

    // Check ALL vector sizes BEFORE indexing any element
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
    if (s.format_version >= CH03_VERSION) {
        if ((int)s.depth_next.size() != K || (int)s.fit_anc_count.size() != K || s.fit_anc_x.size() != k_anc_d)
            return fail("bad v2 staged/fit_anc size");
    }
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

    // Active set membership & uniqueness consistency
    std::vector<uint8_t> seen_active(K, 0);
    for (int i = 0; i < s.n_active; ++i) {
        int id = s.active_ids[i];
        if (id < 0 || id >= K) return fail("active_ids out of range");
        if (seen_active[id]) return fail("duplicate active_ids entry");
        if (s.is_active[id] != 1) return fail("active_ids entry not marked is_active");
        seen_active[id] = 1;
    }
    int active_sum = 0;
    for (int k = 0; k < K; ++k) {
        if (s.is_active[k] != 0 && s.is_active[k] != 1) return fail("is_active not 0/1");
        active_sum += s.is_active[k];
        if (s.anc_count[k] < 0 || s.anc_count[k] > CI_MAX_ANC) return fail("anc_count out of range");
        if (s.core_head[k] < 0 || s.res_head[k] < 0) return fail("negative ring head");
        if (s.res_count[k] < 0 || s.res_count[k] > (CI_MAX_ANC - CI_CORE_ANC)) return fail("res_count out of range");
        if (s.last_depth[k] < 0) return fail("negative last_depth");
        if (s.promoted_slot[k] < -1 || s.promoted_slot[k] >= CI_MAX_IMAG) return fail("promoted_slot out of range");
        if (s.dirty[k] != 0 && s.dirty[k] != 1) return fail("dirty not 0/1");
        if (s.is_structured[k] != 0 && s.is_structured[k] != 1) return fail("is_structured not 0/1");
        if (s.just_resolved[k] != 0 && s.just_resolved[k] != 1) return fail("just_resolved not 0/1");
        if (s.format_version >= CH03_VERSION) {
            constexpr int RES_CAP = CI_MAX_ANC - CI_CORE_ANC;
            if (s.core_head[k] == INT32_MAX || s.res_head[k] == INT32_MAX) return fail("exhausted ring head (overflow risk)");
            if (s.res_count[k] != std::min(s.res_head[k], RES_CAP)) return fail("res_count != min(res_head, RES_CAP)");
            int expected_anc = std::min(s.core_head[k], CI_CORE_ANC) + s.res_count[k];
            if (s.anc_count[k] != expected_anc) return fail("anc_count inconsistent with core_head + res_count");
            if (s.res_count[k] > 0 && s.core_head[k] < CI_CORE_ANC) return fail("res_count > 0 before core full");
            if (s.fit_anc_count[k] < 0 || s.fit_anc_count[k] > CI_MAX_ANC) return fail("fit_anc_count out of range");
            if (s.depth_next[k] < 0) return fail("negative depth_next");
            if (s.promoted_slot[k] >= 0) {
                if (s.is_active[k] != 1) return fail("promoted_slot set on inactive chart");
                int hs = k * CI_MAX_IMAG + s.promoted_slot[k];
                if (s.hyp_status[hs] != HYP_CONFIRMED) return fail("promoted_slot does not point to HYP_CONFIRMED");
            }
        }
    }
    if (active_sum != s.n_active) return fail("n_active != sum(is_active)");

    // Queue bounds, uniqueness, & (for v2) active membership
    std::vector<uint8_t> seen_q(K, 0);
    for (int i = 0; i < s.q_next_n; ++i) {
        int qk = s.q_next[i];
        if (qk < 0 || qk >= K) return fail("q_next entry out of range");
        if (seen_q[qk]) return fail("duplicate q_next entry");
        if (s.format_version >= CH03_VERSION && s.is_active[qk] != 1) return fail("inactive chart in q_next");
        seen_q[qk] = 1;
    }

    // Hypothesis enums & bounds
    for (size_t i = 0; i < k_im; ++i) {
        if (s.hyp_status[i] < HYP_EMPTY || s.hyp_status[i] > HYP_REFUTED) return fail("hyp_status enum bad");
        if (s.hyp_origin[i] < ORIG_NONE || s.hyp_origin[i] > ORIG_IMAGINED_COMMUTATOR) return fail("hyp_origin enum bad");
        if (s.hyp_ev_cnt[i] < 0) return fail("negative hyp_ev_cnt");
    }

    // Finiteness check across ALL float arrays
    auto all_finite = [](const std::vector<float>& v) {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    if (!all_finite(s.h_fast) || !all_finite(s.h_mid) || !all_finite(s.h_slow) ||
        !all_finite(s.anc_x) || !all_finite(s.anc_y) ||
        !all_finite(s.mu_x) || !all_finite(s.mu_y) || !all_finite(s.alpha) ||
        !all_finite(s.cov_local) || !all_finite(s.loo_r2) || !all_finite(s.train_mse) ||
        !all_finite(s.cov_global) || !all_finite(s.mu_global) ||
        !all_finite(s.u_null) || !all_finite(s.null_ratio) || !all_finite(s.res_vec) ||
        !all_finite(s.tension) || !all_finite(s.last_resolved_u) ||
        !all_finite(s.hyp_energy) || !all_finite(s.hyp_log_ev) ||
        !all_finite(s.hyp_u_dir) || !all_finite(s.hyp_delta_s))
        return fail("non-finite float in snapshot");
    if (s.format_version >= CH03_VERSION && !all_finite(s.fit_anc_x))
        return fail("non-finite float in fit_anc_x");

    return true;
}

// Legacy v1 partial hash (retained strictly for reading immutable archived v1 checkpoints)
inline uint64_t hash_snapshot_v1_legacy(const CISnapshot& s) {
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

// Complete full-payload FNV-1a64 hash covering EVERY serialized byte (v2)
inline uint64_t fnv1a64_bytes(const void* ptr, size_t n, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t hash_snapshot(const CISnapshot& s) {
    if (s.format_version == CH03_VERSION_V1) return hash_snapshot_v1_legacy(s);
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void* p, size_t n) { h = fnv1a64_bytes(p, n, h); };
    auto mix_vec = [&](const auto& v) {
        uint64_t sz = v.size();
        mix(&sz, sizeof(sz));
        if (sz > 0) mix(v.data(), sz * sizeof(v[0]));
    };
    uint32_t magic = CH03_MAGIC, ver = CH03_VERSION;
    mix(&magic, 4); mix(&ver, 4);
    mix(&s.cfg, sizeof(s.cfg));
    mix(&s.obs_count, 8); mix(&s.endo_rounds, 8); mix(&s.phys_time_s, 8);
    mix(&s.n_active, 4); mix(&s.obs_global, 8); mix(&s.q_next_n, 4);
    mix(&s.stat_imag_opened, 8); mix(&s.stat_superposed, 8);
    mix(&s.stat_confirmed, 8); mix(&s.stat_refuted, 8); mix(&s.stat_revoked, 8);
    mix(&s.stat_satiated, 8); mix(&s.stat_reverse_renewals, 8); mix(&s.stat_commutators, 8);
    mix(&s.stat_resonance_captures, 8);

    mix_vec(s.h_fast); mix_vec(s.h_mid); mix_vec(s.h_slow);
    mix_vec(s.active_ids); mix_vec(s.is_active); mix_vec(s.anc_count);
    mix_vec(s.core_head); mix_vec(s.res_head); mix_vec(s.res_count);
    mix_vec(s.dirty); mix_vec(s.last_depth); mix_vec(s.depth_next);
    mix_vec(s.is_structured); mix_vec(s.promoted_slot); mix_vec(s.just_resolved);
    mix_vec(s.anc_x); mix_vec(s.anc_y); mix_vec(s.anc_occ);
    mix_vec(s.fit_anc_x); mix_vec(s.fit_anc_count);
    mix_vec(s.mu_x); mix_vec(s.mu_y); mix_vec(s.alpha); mix_vec(s.cov_local);
    mix_vec(s.loo_r2); mix_vec(s.train_mse);
    mix_vec(s.cov_global); mix_vec(s.mu_global);
    mix_vec(s.u_null); mix_vec(s.null_ratio); mix_vec(s.res_vec);
    mix_vec(s.tension); mix_vec(s.last_resolved_u);
    mix_vec(s.hyp_status); mix_vec(s.hyp_origin); mix_vec(s.hyp_src_a);
    mix_vec(s.hyp_src_b); mix_vec(s.hyp_ev_cnt); mix_vec(s.hyp_energy);
    mix_vec(s.hyp_log_ev); mix_vec(s.hyp_u_dir); mix_vec(s.hyp_delta_s);
    mix_vec(s.q_next);
    return h;
}

inline bool save_ch03_atomic(const std::string& path, const CISnapshot& s_in, std::string* err = nullptr) {
    CISnapshot s = s_in;
    s.format_version = CH03_VERSION;
    if (!validate_snapshot(s, err)) return false;

    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) { if (err) *err = "failed to open tmp file"; return false; }

    uint64_t running_h = 14695981039346656037ULL;
    auto wr = [&](const void* p, size_t n) {
        running_h = fnv1a64_bytes(p, n, running_h);
        ofs.write(reinterpret_cast<const char*>(p), n);
    };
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
    wr(&s.stat_resonance_captures, 8);

    wr_vec(s.h_fast); wr_vec(s.h_mid); wr_vec(s.h_slow);
    wr_vec(s.active_ids); wr_vec(s.is_active); wr_vec(s.anc_count);
    wr_vec(s.core_head); wr_vec(s.res_head); wr_vec(s.res_count);
    wr_vec(s.dirty); wr_vec(s.last_depth); wr_vec(s.depth_next);
    wr_vec(s.is_structured); wr_vec(s.promoted_slot); wr_vec(s.just_resolved);
    wr_vec(s.anc_x); wr_vec(s.anc_y); wr_vec(s.anc_occ);
    wr_vec(s.fit_anc_x); wr_vec(s.fit_anc_count);
    wr_vec(s.mu_x); wr_vec(s.mu_y); wr_vec(s.alpha); wr_vec(s.cov_local);
    wr_vec(s.loo_r2); wr_vec(s.train_mse);
    wr_vec(s.cov_global); wr_vec(s.mu_global);
    wr_vec(s.u_null); wr_vec(s.null_ratio); wr_vec(s.res_vec);
    wr_vec(s.tension); wr_vec(s.last_resolved_u);
    wr_vec(s.hyp_status); wr_vec(s.hyp_origin); wr_vec(s.hyp_src_a);
    wr_vec(s.hyp_src_b); wr_vec(s.hyp_ev_cnt); wr_vec(s.hyp_energy);
    wr_vec(s.hyp_log_ev); wr_vec(s.hyp_u_dir); wr_vec(s.hyp_delta_s);
    wr_vec(s.q_next);

    ofs.write(reinterpret_cast<const char*>(&running_h), 8);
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

    uint64_t running_h = 14695981039346656037ULL;
    auto rd = [&](void* p, size_t n) -> bool {
        ifs.read(reinterpret_cast<char*>(p), n);
        if (!ifs) return false;
        running_h = fnv1a64_bytes(p, n, running_h);
        return true;
    };
    auto rd_vec = [&](auto& v, uint64_t max_elems = (1ULL << 26)) -> bool {
        uint64_t sz = 0;
        if (!rd(&sz, 8) || sz > max_elems) return false;
        v.resize(sz);
        if (sz > 0 && !rd(v.data(), sz * sizeof(v[0]))) return false;
        return true;
    };

    uint32_t magic = 0, ver = 0;
    if (!rd(&magic, 4) || !rd(&ver, 4) || magic != CH03_MAGIC ||
        (ver != CH03_VERSION_V1 && ver != CH03_VERSION)) {
        if (err) *err = "bad magic/version";
        return false;
    }
    s.format_version = ver;

    bool hdr_ok = rd(&s.cfg, sizeof(s.cfg)) && rd(&s.obs_count, 8) && rd(&s.endo_rounds, 8) &&
                  rd(&s.phys_time_s, 8) && rd(&s.n_active, 4) && rd(&s.obs_global, 8) && rd(&s.q_next_n, 4) &&
                  rd(&s.stat_imag_opened, 8) && rd(&s.stat_superposed, 8) &&
                  rd(&s.stat_confirmed, 8) && rd(&s.stat_refuted, 8) && rd(&s.stat_revoked, 8) &&
                  rd(&s.stat_satiated, 8) && rd(&s.stat_reverse_renewals, 8) && rd(&s.stat_commutators, 8);
    if (ver >= CH03_VERSION) hdr_ok = hdr_ok && rd(&s.stat_resonance_captures, 8);
    else s.stat_resonance_captures = 0;
    if (!hdr_ok) { if (err) *err = "truncated header"; return false; }

    bool ok = rd_vec(s.h_fast) && rd_vec(s.h_mid) && rd_vec(s.h_slow) &&
              rd_vec(s.active_ids) && rd_vec(s.is_active) && rd_vec(s.anc_count) &&
              rd_vec(s.core_head) && rd_vec(s.res_head) && rd_vec(s.res_count) &&
              rd_vec(s.dirty) && rd_vec(s.last_depth);
    if (ver >= CH03_VERSION) ok = ok && rd_vec(s.depth_next);
    ok = ok && rd_vec(s.is_structured) && rd_vec(s.promoted_slot) && rd_vec(s.just_resolved) &&
         rd_vec(s.anc_x) && rd_vec(s.anc_y) && rd_vec(s.anc_occ);
    if (ver >= CH03_VERSION) ok = ok && rd_vec(s.fit_anc_x) && rd_vec(s.fit_anc_count);
    ok = ok && rd_vec(s.mu_x) && rd_vec(s.mu_y) && rd_vec(s.alpha) && rd_vec(s.cov_local) &&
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
    ifs.read(reinterpret_cast<char*>(&stored_h), 8);
    if (!ifs) { if (err) *err = "missing checksum"; return false; }
    // Ensure no trailing garbage bytes
    char extra = 0;
    if (ifs.read(&extra, 1)) { if (err) *err = "trailing bytes after checksum"; return false; }

    if (!validate_snapshot(s, err)) return false;
    uint64_t expected_h = (ver == CH03_VERSION_V1) ? hash_snapshot_v1_legacy(s) : running_h;
    if (expected_h != stored_h) { if (err) *err = "checksum mismatch"; return false; }

    // For legacy v1 archives, synthesize coherent v2 defaults for newly added fields
    if (ver == CH03_VERSION_V1) {
        s.depth_next.assign(s.cfg.K, 0x7fffffff);
        s.fit_anc_x = s.anc_x;
        s.fit_anc_count = s.anc_count;
    }
    return true;
}

} // namespace c18
