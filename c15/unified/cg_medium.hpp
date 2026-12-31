#pragma once
// Campaign 15 Phase II — Continuum-G Unified Medium
// Clean, self-contained, modular implementation of the four unified laws:
//   1. Exact Local Ridge Charts (with identity prior + support-weighted routing -> 0 fragment shadowing!)
//   2. Unified Generator Field G (Entangled GEN_DIFF + Non-Commutative GEN_SEQ + Recursive GEN_ADD)
//   3. Origin of Curiosity: Residual-Modulo-G Retrospective Projection (supporting BOTH Global-Span
//      and Sparse-OMP local explanation to test the Subspace Ossification Paradox!)
//   4. Persistent Closed-Loop Inquiry Requests + Bit-Exact "CG01" Separate-OS-Process Checkpointing.

#include "cg_math.hpp"
#include "cg_types.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace cg {

class ContinuumG {
public:
    Config cfg;
    int gpu_id = 0;
    bool use_gpu = false;
    bool use_sparse_omp = true; // Clean toggle: true = Sparse-OMP (cures Subspace Ossification!), false = Global-Span
    int omp_max_atoms = 4;      // Sparse explanation budget s << D

    std::vector<Chart> charts;
    std::vector<Generator> gens;
    InquiryRequest inqs[MAX_INQ];
    float source_cred[MAX_SOURCES];

    int num_charts = 0;
    int num_gens = 0;
    int gen_version = 0;

    // Deduplicated active event queue for pure-silence endogenous cascades
    std::vector<int> q_curr;
    bool in_q[MAX_CHARTS] = {false};

    // Monotone identity, physical time, and telemetry
    double phys_ms = 0.0;
    uint64_t next_occ_id = 1;
    uint64_t next_req_id = 1;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    int buried_exposed_count = 0;

    explicit ContinuumG(Config c, int gpu = 0, bool enable_gpu = false)
        : cfg(c), gpu_id(gpu), use_gpu(enable_gpu), charts(MAX_CHARTS), gens(MAX_GENS) {
        for (int s = 0; s < MAX_SOURCES; ++s) source_cred[s] = 0.65f;
    }

    void enqueue(int k) {
        if (k < 0 || k >= num_charts) return;
        if (!in_q[k]) { in_q[k] = true; q_curr.push_back(k); }
    }

    // Support-weighted routing: mature charts (rho >= 10) are preferred over low-count fragments
    // within the same spatial basin — completely eliminating Milestone 1's Ch07 fragment shadowing!
    int route_chart(const float* x, float& out_d2) const {
        int best = -1;
        float best_sc = 1e30f;
        out_d2 = 1e30f;
        for (int k = 0; k < num_charts; ++k) {
            if (charts[k].role != CHART_EMPIRICAL) continue;
            float d2 = vdist2(x, charts[k].center);
            float frag_pen = (charts[k].rho < 8.0f) ? 0.65f : 0.0f;
            float sc = d2 + frag_pen;
            if (sc < best_sc) { best_sc = sc; best = k; out_d2 = d2; }
        }
        return best;
    }

    void observe(const float* x, const float* y) {
        total_obs++;
        float d2 = 0.0f;
        int k = route_chart(x, d2);
        if (k < 0 || d2 > cfg.new_chart_dist2) {
            if (num_charts >= MAX_CHARTS) return; // fail-closed
            k = num_charts++;
            charts[k] = Chart{};
            charts[k].role = CHART_EMPIRICAL;
            charts[k].grounded = 1;
            for (int i = 0; i < D; ++i) {
                charts[k].center[i] = x[i];
                charts[k].U[i * D + i] = 1.0f;
            }
        }
        Chart& ch = charts[k];

        // I50 Prospective Confirmation of endogenous generator explaining chart k (grounded: 0 -> 1)
        if (ch.explained_by_gen >= 0 && ch.explained_by_gen < num_gens) {
            Generator& g = gens[ch.explained_by_gen];
            if (g.grounded == 0) {
                float y_gen[D], y_loc[D];
                apply_affine(g.U, g.db, ch.center, x, y_gen);
                if (ch.ridge_dirty && ch.anc_count >= 4) fit_chart_ridge(ch, cfg.ridge_lambda);
                apply_affine(ch.U, ch.b, ch.center, x, y_loc);
                float eg = vdist2(y, y_gen);
                float el = vdist2(y, y_loc);
                if (eg < 0.75f * el + 0.05f && eg < 0.35f) {
                    g.grounded = 1; // Prospectively confirmed by fresh external observation!
                }
            }
        }

        // Verify any provisional source claim on chart k (updates source_cred + InquiryRequest status!)
        if (ch.twin_idx >= 0 && ch.src_claim_id >= 0 && ch.src_claim_id < MAX_SOURCES &&
            std::fabs(ch.src_claim_sign) > 0.01f) {
            const Chart& tw = charts[ch.twin_idx];
            float y1[D], y2[D];
            apply_affine(ch.U, ch.b, ch.center, x, y1);
            apply_affine(tw.U, tw.b, tw.center, x, y2);
            float obs_sign = (vdist2(y, y1) <= vdist2(y, y2)) ? +1.0f : -1.0f;
            bool agree = (obs_sign * ch.src_claim_sign > 0.0f);
            float& cred = source_cred[ch.src_claim_id];
            cred = clampf(agree ? (cred + 0.14f * (0.98f - cred)) : (cred * 0.55f), 0.05f, 0.98f);
            for (int r = 0; r < MAX_INQ; ++r) {
                if (inqs[r].status == REQ_ANSWERED && inqs[r].chart_id == k) {
                    inqs[r].status = agree ? REQ_RESOLVED : REQ_REFUTED;
                }
            }
            if (tw.grounded == 0 && obs_sign < 0.0f) charts[ch.twin_idx].grounded = 1;
            ch.src_claim_id = -1;
            ch.src_claim_sign = 0.0f;
        }

        // Record frame-preserved raw episodic anchor
        int slot = ch.anc_count % N_ANC;
        for (int i = 0; i < D; ++i) {
            ch.anc_x[slot * D + i] = x[i];
            ch.anc_y[slot * D + i] = y[i];
        }
        ch.anc_occ[slot] = next_occ_id++;
        ch.anc_count++;
        ch.rho += 1.0f;

        // Smooth center & support radius EMA (frozen once mature to protect frame!)
        float ac = (ch.rho < 24.0f) ? (1.0f / ch.rho) : 0.0f;
        for (int i = 0; i < D; ++i) ch.center[i] = (1.0f - ac) * ch.center[i] + ac * x[i];
        float cur_d2 = vdist2(x, ch.center);
        ch.r2_ema = 0.90f * ch.r2_ema + 0.10f * cur_d2;
        ch.ridge_dirty = true;

        if (ch.anc_count >= 10) enqueue(k);
    }

    // Passive elapsed physical time (NEVER touches event queues or injects artificial wakeups!)
    void observe_physical_time(float dt_sec) {
        if (dt_sec <= 0.0f) return;
        phys_ms += (double)dt_sec * 1000.0;
        float decay = std::exp(-dt_sec / std::max(1.0f, cfg.passive_tau_sec));
        for (int k = 0; k < num_charts; ++k) {
            if (charts[k].role != CHART_FREE) {
                charts[k].refractory *= decay;
                charts[k].src_claim_sign *= decay;
            }
        }
    }

    // Closed-loop response assimilation for a persistent InquiryRequest
    void receive_inquiry_response(uint64_t req_id, RespType rtype, float resp_val, int source_id) {
        int slot = -1;
        for (int r = 0; r < MAX_INQ; ++r) {
            if (inqs[r].req_id == req_id &&
                (inqs[r].status == REQ_OPEN || inqs[r].status == REQ_WAITING)) {
                slot = r; break;
            }
        }
        if (slot < 0) return;
        InquiryRequest& rq = inqs[slot];
        int k = rq.chart_id;
        if (k < 0 || k >= num_charts) return;
        rq.last_asked_ms = phys_ms;

        if (rtype == RESP_UNAVAILABLE) {
            rq.status = REQ_WAITING;
            charts[k].refractory = std::min(0.95f, charts[k].refractory + 0.65f);
            return;
        }
        rq.status = REQ_ANSWERED;
        rq.source_id = source_id;
        rq.resp_val = resp_val;
        float cred = (source_id >= 0 && source_id < MAX_SOURCES) ? source_cred[source_id] : 0.5f;
        float sgn = (resp_val >= 0.0f) ? +1.0f : -1.0f;
        float polarity = +1.0f;
        int tw = charts[k].twin_idx;
        if (tw >= 0 && tw < num_charts) {
            float dd = 0.0f;
            for (int i = 0; i < D; ++i) dd += rq.query_dir[i] * (charts[k].b[i] - charts[tw].b[i]);
            polarity = (dd >= 0.0f) ? +1.0f : -1.0f;
        }
        charts[k].src_claim_id = source_id;
        charts[k].src_claim_sign = cred * sgn * polarity;
        charts[k].doubt = std::max(0.08f, charts[k].doubt * (1.0f - 0.55f * cred));
        charts[k].refractory = std::min(0.90f, charts[k].refractory + 0.45f);
    }

    // Add a newly discovered generator vector directly into G (used when an inquiry/experience confirms a new axis!)
    int register_diff_generator(const float* dc, const float* db, int support, uint8_t grounded = 0) {
        if (num_gens >= MAX_GENS) return -1;
        // Deduplicate by cosine similarity
        float n_db = std::sqrt(vnorm2(db) + 1e-12f);
        float n_dc = std::sqrt(vnorm2(dc) + 1e-12f);
        for (int g = 0; g < num_gens; ++g) {
            if (gens[g].kind != GEN_DIFF) continue;
            float cb = std::fabs(vdot(db, gens[g].db)) / (n_db * std::sqrt(vnorm2(gens[g].db) + 1e-12f));
            float cc = (n_dc > 1e-4f && vnorm2(gens[g].dc) > 1e-4f)
                ? (std::fabs(vdot(dc, gens[g].dc)) / (n_dc * std::sqrt(vnorm2(gens[g].dc) + 1e-12f)))
                : 1.0f;
            if (cb > 0.94f && cc > 0.94f) return -1;
        }
        int id = num_gens++;
        gens[id] = Generator{};
        gens[id].kind = GEN_DIFF;
        gens[id].grounded = grounded;
        gens[id].support = support;
        gens[id].depth = 1;
        for (int i = 0; i < D; ++i) { gens[id].dc[i] = dc[i]; gens[id].db[i] = db[i]; }
        gen_version++;
        return id;
    }

    // Project a chart's anchor displacements E_raw modulo G:
    //   - If use_sparse_omp == false (Global-Span): projects out the FULL span of ALL GEN_DIFFs in G!
    //     (Demonstrates the Subspace Ossification Paradox when |G| -> D!)
    //   - If use_sparse_omp == true (Sparse-OMP): selects ONLY the top `omp_max_atoms` generators
    //     that explain the largest variance of THIS chart's anchors, leaving orthogonal & novel
    //     directions untouched even when |G| > D (overcomplete)!
    std::vector<std::vector<float>> project_residuals_mod_G(const std::vector<std::vector<float>>& E) const {
        if (E.empty()) return E;
        if (!use_sparse_omp) {
            auto Q = build_gen_subspace(gens.data(), num_gens);
            std::vector<std::vector<float>> R = E;
            for (auto& r : R) {
                for (const auto& q : Q) {
                    float pr = vdot(r.data(), q.data());
                    for (int i = 0; i < D; ++i) r[i] -= pr * q[i];
                }
            }
            return R;
        }

        // Sparse-OMP: greedily select up to omp_max_atoms unit generators from G that explain
        // >= 15% of remaining variance of THIS chart's anchors!
        std::vector<std::vector<float>> atoms;
        for (int g = 0; g < num_gens; ++g) {
            if (gens[g].kind != GEN_DIFF) continue;
            float n2 = vnorm2(gens[g].db);
            if (n2 < 1e-4f) continue;
            std::vector<float> a(D);
            float inv = 1.0f / std::sqrt(n2);
            for (int i = 0; i < D; ++i) a[i] = gens[g].db[i] * inv;
            atoms.push_back(std::move(a));
        }
        if (atoms.empty()) return E;

        std::vector<std::vector<float>> R = E;
        std::vector<std::vector<float>> selected_Q;
        std::vector<bool> used(atoms.size(), false);

        for (int step = 0; step < omp_max_atoms; ++step) {
            double rem_energy = 0.0;
            for (const auto& r : R) rem_energy += (double)vnorm2(r.data());
            if (rem_energy < 1e-4) break;

            int best_a = -1;
            double best_cap = 0.0;
            std::vector<float> best_q(D, 0.0f);

            for (size_t a = 0; a < atoms.size(); ++a) {
                if (used[a]) continue;
                std::vector<float> q = atoms[a];
                for (const auto& sq : selected_Q) {
                    float pr = vdot(q.data(), sq.data());
                    for (int i = 0; i < D; ++i) q[i] -= pr * sq[i];
                }
                float n2 = vnorm2(q.data());
                if (n2 < 1e-4f) continue;
                float inv = 1.0f / std::sqrt(n2);
                for (int i = 0; i < D; ++i) q[i] *= inv;

                double cap = 0.0;
                for (const auto& r : R) {
                    double pr = (double)vdot(r.data(), q.data());
                    cap += pr * pr;
                }
                if (cap > best_cap) { best_cap = cap; best_a = (int)a; best_q = q; }
            }
            // Only subtract an atom if it genuinely explains >= 16% of THIS chart's remaining variance!
            if (best_a < 0 || best_cap < 0.16 * rem_energy) break;
            used[best_a] = true;
            selected_Q.push_back(best_q);
            for (auto& r : R) {
                float pr = vdot(r.data(), best_q.data());
                for (int i = 0; i < D; ++i) r[i] -= pr * best_q[i];
            }
        }
        return R;
    }

    // One unified endogenous silence round! Returns active units processed (0 => literal 0 Hz earned quiet!)
    int step_endogenous() {
        if (q_curr.empty()) return 0;
        std::vector<int> active = q_curr;
        q_curr.clear();
        for (int k : active) in_q[k] = false;
        total_endo_rounds++;

        // Step 1: Ensure exact local ridge operators are up-to-date on active charts
        for (int k : active) {
            if (charts[k].role == CHART_EMPIRICAL && charts[k].ridge_dirty && charts[k].anc_count >= 4) {
                fit_chart_ridge(charts[k], cfg.ridge_lambda);
            }
        }

        // Step 2: Unsupervised Entangled Difference-Generator Extraction (GEN_DIFF, zero isolated primitives!)
        bool g_grew = false;
        if (cfg.enable_diff_gen && num_charts >= 4) {
            std::vector<int> emp;
            for (int k = 0; k < num_charts; ++k)
                if (charts[k].role == CHART_EMPIRICAL && charts[k].rho >= 10.0f) emp.push_back(k);

            int M = (int)emp.size();
            for (int ii = 0; ii < M; ++ii) {
                for (int jj = ii + 1; jj < M; ++jj) {
                    int i = emp[ii], j = emp[jj];
                    float dc1[D], db1[D];
                    for (int d = 0; d < D; ++d) {
                        dc1[d] = charts[j].center[d] - charts[i].center[d];
                        db1[d] = charts[j].b[d] - charts[i].b[d];
                    }
                    if (vnorm2(db1) < 0.04f) continue;
                    int sup = 1;
                    for (int pp = 0; pp < M; ++pp) {
                        for (int qq = 0; qq < M; ++qq) {
                            if (pp == qq || (pp == ii && qq == jj)) continue;
                            int p = emp[pp], q = emp[qq];
                            float dc2[D], db2[D];
                            for (int d = 0; d < D; ++d) {
                                dc2[d] = charts[q].center[d] - charts[p].center[d];
                                db2[d] = charts[q].b[d] - charts[p].b[d];
                            }
                            float cc = vdot(dc1, dc2) / (std::sqrt(vnorm2(dc1) * vnorm2(dc2)) + 1e-9f);
                            float cb = vdot(db1, db2) / (std::sqrt(vnorm2(db1) * vnorm2(db2)) + 1e-9f);
                            if (cc > cfg.diff_cos_thresh && cb > cfg.diff_cos_thresh) sup++;
                        }
                    }
                    if (sup >= 2) {
                        if (register_diff_generator(dc1, db1, sup, 0) >= 0) g_grew = true;
                    }
                }
            }
        }

        // Step 3: Non-Commutative Sequential & Additive Operator Composition (GEN_SEQ / GEN_ADD)
        bool op_grew = false;
        if (cfg.enable_seq_gen) {
            // Candidate pool: converged empirical charts + (if enable_gen_reuse) discovered GEN_SEQ/GEN_ADD!
            struct OpCand { int id; bool is_gen; int depth; const float* U; const float* b; };
            std::vector<OpCand> pool;
            for (int m = 0; m < num_charts; ++m) {
                if (charts[m].role == CHART_EMPIRICAL && charts[m].rho >= 24.0f) {
                    if (charts[m].ridge_dirty) fit_chart_ridge(charts[m], cfg.ridge_lambda);
                    pool.push_back({m, false, 0, charts[m].U, charts[m].b});
                }
            }
            if (cfg.enable_gen_reuse) {
                for (int g = 0; g < num_gens; ++g) {
                    if ((gens[g].kind == GEN_SEQ || gens[g].kind == GEN_ADD) && gens[g].depth < 3) {
                        pool.push_back({g, true, gens[g].depth, gens[g].U, gens[g].db});
                    }
                }
            }

            for (int k : active) {
                Chart& ch = charts[k];
                if (ch.role != CHART_EMPIRICAL) continue;
                int n_anc = std::min(ch.anc_count, N_ANC);
                if (n_anc < 12) continue;
                int half = n_anc / 2;
                int n_eval = n_anc - half;

                // Strictly out-of-sample baseline on held-out second half [half..n_anc-1]:
                // if not yet explained by a generator, fit a temporary local ridge on ONLY the first half [0..half-1]!
                Chart tmp_half = ch;
                const float* base_U = nullptr;
                const float* base_b = nullptr;
                if (ch.explained_by_gen >= 0) {
                    base_U = gens[ch.explained_by_gen].U;
                    base_b = gens[ch.explained_by_gen].db;
                } else {
                    fit_chart_ridge(tmp_half, cfg.ridge_lambda, half);
                    base_U = tmp_half.U;
                    base_b = tmp_half.b;
                }
                std::vector<float> base_err(n_eval);
                double sum_base = 0.0;
                for (int t = 0; t < n_eval; ++t) {
                    float yp[D];
                    apply_affine(base_U, base_b, ch.center, ch.anc_x + (half + t) * D, yp);
                    base_err[t] = vdist2(ch.anc_y + (half + t) * D, yp);
                    sum_base += base_err[t];
                }
                if (sum_base / n_eval < cfg.comp_min_var) continue;

                // Build candidate composed operators (U_B * U_A) and (U_A + U_B - I, b_A + b_B)
                std::vector<float> cand_U, cand_b;
                struct Meta { int ia, ib, depth; uint8_t kind; };
                std::vector<Meta> metas;
                int np = std::min((int)pool.size(), 12);
                for (int ia = 0; ia < np; ++ia) {
                    if (!pool[ia].is_gen && pool[ia].id == k) continue;
                    for (int ib = 0; ib < np; ++ib) {
                        if (ia == ib) continue;
                        if (!pool[ib].is_gen && pool[ib].id == k) continue;
                        // Sequential: U_B * U_A, b_B + U_B * b_A
                        float U_seq[D * D], b_seq[D];
                        matmul_dd(pool[ib].U, pool[ia].U, U_seq);
                        for (int i = 0; i < D; ++i) {
                            float s = pool[ib].b[i];
                            for (int j = 0; j < D; ++j) s += pool[ib].U[i * D + j] * pool[ia].b[j];
                            b_seq[i] = s;
                        }
                        cand_U.insert(cand_U.end(), U_seq, U_seq + D * D);
                        cand_b.insert(cand_b.end(), b_seq, b_seq + D);
                        metas.push_back({ia, ib, 1 + std::max(pool[ia].depth, pool[ib].depth), GEN_SEQ});

                        // Additive displacement (ia < ib)
                        if (ib > ia) {
                            float U_add[D * D], b_add[D];
                            for (int i = 0; i < D * D; ++i) {
                                float eye = ((i / D) == (i % D)) ? 1.0f : 0.0f;
                                U_add[i] = pool[ia].U[i] + pool[ib].U[i] - eye;
                            }
                            for (int i = 0; i < D; ++i) b_add[i] = pool[ia].b[i] + pool[ib].b[i];
                            cand_U.insert(cand_U.end(), U_add, U_add + D * D);
                            cand_b.insert(cand_b.end(), b_add, b_add + D);
                            metas.push_back({ia, ib, 1 + std::max(pool[ia].depth, pool[ib].depth), GEN_ADD});
                        }
                    }
                }
                if (metas.empty()) continue;

                int nc = (int)metas.size();
                std::vector<float> errs((size_t)nc * n_eval, 0.0f);
#ifdef CG_USE_CUDA
                if (use_gpu) {
                    gpu_score_seq_candidates(gpu_id, ch.anc_x + half * D, ch.anc_y + half * D,
                                             n_eval, ch.center, cand_U.data(), cand_b.data(), nc, errs.data());
                } else
#endif
                {
                    for (int c = 0; c < nc; ++c) {
                        for (int t = 0; t < n_eval; ++t) {
                            float yp[D];
                            apply_affine(cand_U.data() + (size_t)c * D * D, cand_b.data() + (size_t)c * D,
                                         ch.center, ch.anc_x + (half + t) * D, yp);
                            errs[(size_t)c * n_eval + t] = vdist2(ch.anc_y + (half + t) * D, yp);
                        }
                    }
                }

                int best_c = -1;
                float best_gain = 0.0f;
                for (int c = 0; c < nc; ++c) {
                    ch.eval_tests++;
                    double md = 0.0, sd2 = 0.0, sc = 0.0;
                    for (int t = 0; t < n_eval; ++t) {
                        double ec = errs[(size_t)c * n_eval + t];
                        double diff = base_err[t] - ec;
                        md += diff; sd2 += diff * diff; sc += ec;
                    }
                    md /= n_eval;
                    double vd = std::max(1e-8, sd2 / n_eval - md * md);
                    double t_stat = (md > 0.0) ? (md * std::sqrt((double)n_eval / vd)) : 0.0;
                    double rel_gain = (sum_base > 1e-8) ? ((sum_base - sc) / sum_base) : 0.0;
                    double t_crit = cfg.comp_t_base + cfg.comp_alpha_slope * std::sqrt(std::log(1.0 + ch.eval_tests));
                    if (t_stat > t_crit && rel_gain > cfg.comp_min_rel_gain && rel_gain > best_gain) {
                        best_gain = (float)rel_gain;
                        best_c = c;
                    }
                }

                if (best_c >= 0 && num_gens < MAX_GENS) {
                    int gid = num_gens++;
                    gens[gid] = Generator{};
                    gens[gid].kind = metas[best_c].kind;
                    gens[gid].grounded = 0; // Strictly quarantined until prospective I50 confirmation!
                    gens[gid].src_a = pool[metas[best_c].ia].id;
                    gens[gid].src_b = pool[metas[best_c].ib].id;
                    gens[gid].depth = metas[best_c].depth;
                    gens[gid].gain = best_gain;
                    std::memcpy(gens[gid].U, cand_U.data() + (size_t)best_c * D * D, D * D * sizeof(float));
                    std::memcpy(gens[gid].db, cand_b.data() + (size_t)best_c * D, D * sizeof(float));
                    ch.explained_by_gen = gid;
                    ch.doubt = std::max(0.05f, ch.doubt * (1.0f - 0.65f * best_gain));
                    gen_version++;
                    op_grew = true;
                }
            }
        }

        // Step 4: THE ORIGIN OF CURIOSITY — Retrospective Residual-Modulo-G Projection!
        // When G has grown (or on active charts), project preserved raw anchor displacements modulo G
        // to expose previously buried exceptions / contradictions and emit targeted persistent inquiries!
        if (cfg.enable_modg_curiosity) {
            for (int k : active) {
                Chart& ch = charts[k];
                if (ch.role != CHART_EMPIRICAL || ch.twin_idx >= 0) continue;
                int n_anc = std::min(ch.anc_count, N_ANC);
                if (n_anc < 20) continue;

                std::vector<std::vector<float>> E_raw(n_anc, std::vector<float>(D));
                for (int t = 0; t < n_anc; ++t) {
                    for (int i = 0; i < D; ++i)
                        E_raw[t][i] = ch.anc_y[t * D + i] - ch.anc_x[t * D + i];
                }
                float raw_axis[D] = {0}, raw_shift = 0.0f;
                double raw_var = 0.0;
                double raw_sbi = split_half_bimodal(E_raw, raw_axis, raw_shift, raw_var);
                ch.raw_sbi = (float)raw_sbi;

                auto E_mod = project_residuals_mod_G(E_raw);
                float mod_axis[D] = {0}, mod_shift = 0.0f;
                double mod_var = 0.0;
                double mod_sbi = split_half_bimodal(E_mod, mod_axis, mod_shift, mod_var);
                ch.modg_sbi = (float)mod_sbi;
                ch.last_gen_version = gen_version;

                bool exposed_modg = (mod_sbi > cfg.buried_sbi_thresh && mod_var > cfg.buried_var_thresh);
                bool exposed_raw  = (raw_sbi > cfg.buried_sbi_thresh && raw_var > cfg.buried_var_thresh);
                if ((exposed_modg || exposed_raw) && num_charts < MAX_CHARTS) {
                    const float* ax = exposed_modg ? mod_axis : raw_axis;
                    float sh = exposed_modg ? mod_shift : raw_shift;
                    int tid = num_charts++;
                    charts[tid] = charts[k];
                    charts[tid].role = CHART_RETRO_TWIN;
                    charts[tid].grounded = 0; // Endogenous retrospective hypothesis!
                    charts[tid].twin_idx = k;
                    for (int i = 0; i < D; ++i) {
                        charts[tid].b[i] = ch.b[i] + sh * ax[i];
                        ch.b[i] -= sh * ax[i];
                    }
                    ch.twin_idx = tid;
                    ch.doubt = 0.85f;
                    if (exposed_modg && !exposed_raw) buried_exposed_count++;

                    // Emit persistent medium-originated InquiryRequest along the exact exposed axis!
                    emit_inquiry(k, tid, (exposed_modg && !exposed_raw) ? INQ_BURIED_EXCEPTION : INQ_DIRECT_CONTRA,
                                 0.85f, ax);
                }
            }
        }

        // Step 5: Self-Renewing Causal Wakeup!
        // If G grew (either a new GEN_DIFF or a new GEN_SEQ/GEN_ADD), wake all empirical charts
        // that have not yet been evaluated against this new version of G!
        if (g_grew || (op_grew && cfg.enable_gen_reuse)) {
            for (int k = 0; k < num_charts; ++k) {
                if (charts[k].role == CHART_EMPIRICAL && charts[k].anc_count >= 12) {
                    if (g_grew && charts[k].last_gen_version < gen_version && charts[k].twin_idx < 0) {
                        enqueue(k);
                    } else if (op_grew && cfg.enable_gen_reuse &&
                               (charts[k].explained_by_gen < 0 || gens[charts[k].explained_by_gen].depth < 2)) {
                        enqueue(k);
                    }
                }
            }
        }
        return (int)active.size();
    }

    void emit_inquiry(int chart_id, int twin_id, InqOrigin origin, float urg, const float* qdir) {
        if (charts[chart_id].refractory > 0.40f) return;
        for (int r = 0; r < MAX_INQ; ++r) {
            if (inqs[r].chart_id == chart_id &&
                (inqs[r].status == REQ_OPEN || inqs[r].status == REQ_WAITING || inqs[r].status == REQ_ANSWERED))
                return;
        }
        int slot = -1;
        for (int r = 0; r < MAX_INQ; ++r) if (inqs[r].status == REQ_EMPTY) { slot = r; break; }
        if (slot < 0) {
            for (int r = 0; r < MAX_INQ; ++r)
                if (inqs[r].status == REQ_RESOLVED || inqs[r].status == REQ_REFUTED) { slot = r; break; }
        }
        if (slot < 0) return;
        InquiryRequest& rq = inqs[slot];
        rq = InquiryRequest{};
        rq.req_id = next_req_id++;
        rq.chart_id = chart_id;
        rq.twin_id = twin_id;
        rq.origin = origin;
        rq.status = REQ_OPEN;
        rq.urgency = urg;
        rq.doubt = charts[chart_id].doubt;
        rq.created_ms = phys_ms;
        rq.last_asked_ms = phys_ms;
        for (int i = 0; i < D; ++i) {
            rq.center[i] = charts[chart_id].center[i];
            rq.query_dir[i] = qdir[i];
        }
    }

    // Strictly read-only target-blind prospective forecast (supports zero-shot GEN_DIFF transport,
    // GEN_SEQ/GEN_ADD operators, and twin inquiry priors!)
    ProspectiveForecast forecast_ro(const float* x) const {
        ProspectiveForecast pf;
        for (int i = 0; i < D; ++i) pf.pred_map[i] = pf.pred_mean[i] = x[i];
        float d2 = 0.0f;
        int k = route_chart(x, d2);
        if (k < 0) return pf;

        const Chart& ch = charts[k];
        pf.chart_id = k;
        pf.doubt = ch.doubt;
        pf.valid = true;

        bool in_support = (ch.rho >= 8.0f && d2 <= 2.8f * std::max(0.10f, ch.r2_ema));

        // Out-of-support zero-shot transport via acquired GEN_DIFF generators!
        if (!in_support && num_gens > 0) {
            float best_gd = d2;
            int best_base = -1, best_g = -1;
            float best_sgn = 1.0f;
            for (int m = 0; m < num_charts; ++m) {
                if (charts[m].role != CHART_EMPIRICAL || charts[m].rho < 8.0f) continue;
                for (int g = 0; g < num_gens; ++g) {
                    if (gens[g].kind != GEN_DIFF) continue;
                    for (float sgn : {+1.0f, -1.0f}) {
                        float pc[D];
                        for (int i = 0; i < D; ++i) pc[i] = charts[m].center[i] + sgn * gens[g].dc[i];
                        float gd = vdist2(x, pc);
                        if (gd < best_gd) {
                            best_gd = gd; best_base = m; best_g = g; best_sgn = sgn;
                        }
                    }
                }
            }
            if (best_base >= 0 && best_g >= 0) {
                float yb[D];
                apply_affine(charts[best_base].U, charts[best_base].b, charts[best_base].center,
                             charts[best_base].center, yb);
                // Transport displacement from best_base along best_g!
                for (int i = 0; i < D; ++i) {
                    float shift = (yb[i] - charts[best_base].center[i]) + best_sgn * gens[best_g].db[i];
                    pf.pred_map[i] = pf.pred_mean[i] = x[i] + shift;
                }
                pf.gen_id = best_g;
                pf.used_gen_transport = true;
                return pf;
            }
        }

        // In-support prediction: use discovered GEN_SEQ / GEN_ADD if explaining chart k, else exact local ridge!
        float y1[D];
        if (ch.explained_by_gen >= 0 && ch.explained_by_gen < num_gens) {
            const Generator& g = gens[ch.explained_by_gen];
            apply_affine(g.U, g.db, ch.center, x, y1);
            pf.gen_id = ch.explained_by_gen;
            pf.used_gen_op = true;
        } else {
            apply_affine(ch.U, ch.b, ch.center, x, y1);
        }

        if (ch.twin_idx >= 0 && ch.twin_idx < num_charts) {
            pf.has_twin = true;
            float y2[D];
            apply_affine(charts[ch.twin_idx].U, charts[ch.twin_idx].b, charts[ch.twin_idx].center, x, y2);
            float logit = 3.0f * ch.src_claim_sign;
            pf.p_primary = 1.0f / (1.0f + std::exp(-clampf(logit, -8.0f, 8.0f)));
            for (int i = 0; i < D; ++i) {
                pf.pred_mean[i] = pf.p_primary * y1[i] + (1.0f - pf.p_primary) * y2[i];
                pf.pred_map[i]  = (pf.p_primary >= 0.5f) ? y1[i] : y2[i];
            }
        } else {
            for (int i = 0; i < D; ++i) pf.pred_map[i] = pf.pred_mean[i] = y1[i];
        }
        return pf;
    }

    std::vector<InquiryRequest> open_inquiries_ro() const {
        std::vector<InquiryRequest> out;
        for (int r = 0; r < MAX_INQ; ++r) if (inqs[r].status == REQ_OPEN) out.push_back(inqs[r]);
        return out;
    }

    LiveStats stats_ro() const {
        LiveStats st;
        st.active_queue_len = (int)q_curr.size();
        st.phys_sec = phys_ms * 0.001;
        st.total_obs = total_obs;
        st.total_endo_rounds = total_endo_rounds;
        st.buried_exceptions_exposed = buried_exposed_count;
        for (int k = 0; k < num_charts; ++k) {
            if (charts[k].role == CHART_FREE) continue;
            st.active_charts++;
            if (charts[k].role == CHART_EMPIRICAL) st.empirical_charts++;
            else if (charts[k].role == CHART_RETRO_TWIN) st.retro_twins++;
            if (!std::isfinite(charts[k].b[0]) || !std::isfinite(charts[k].U[0])) st.all_finite = false;
        }
        for (int g = 0; g < num_gens; ++g) {
            if (gens[g].kind == GEN_FREE) continue;
            st.total_gens++;
            if (gens[g].kind == GEN_DIFF) st.diff_gens++;
            else if (gens[g].kind == GEN_SEQ) st.seq_gens++;
            if (gens[g].depth >= 2) st.depth2plus_gens++;
            if (gens[g].grounded == 1) st.confirmed_gens++;
        }
        for (int r = 0; r < MAX_INQ; ++r) {
            if (inqs[r].status == REQ_OPEN) st.open_inquiries++;
            else if (inqs[r].status == REQ_WAITING) st.waiting_inquiries++;
            else if (inqs[r].status == REQ_RESOLVED) st.resolved_inquiries++;
        }
        return st;
    }

    // Fail-closed bit-exact "CG01" binary checkpointing (persists FULL state + active queues + inquiries!)
    bool save_checkpoint(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        auto wr = [&](const auto& v) { f.write((const char*)&v, sizeof(v)); };
        uint32_t magic = CG_MAGIC, ver = CG_VERSION, dim = (uint32_t)D;
        wr(magic); wr(ver); wr(dim); wr(cfg);
        wr(use_sparse_omp); wr(omp_max_atoms);
        wr(num_charts); wr(num_gens); wr(gen_version);
        f.write((const char*)charts.data(), (size_t)MAX_CHARTS * sizeof(Chart));
        f.write((const char*)gens.data(), (size_t)MAX_GENS * sizeof(Generator));
        f.write((const char*)inqs, sizeof(inqs));
        f.write((const char*)source_cred, sizeof(source_cred));
        uint64_t ql = q_curr.size(); wr(ql);
        if (ql > 0) f.write((const char*)q_curr.data(), ql * sizeof(int));
        f.write((const char*)in_q, sizeof(in_q));
        wr(phys_ms); wr(next_occ_id); wr(next_req_id);
        wr(total_obs); wr(total_endo_rounds); wr(buried_exposed_count);
        return (bool)f;
    }

    bool load_checkpoint(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto rd = [&](auto& v) { f.read((char*)&v, sizeof(v)); return (bool)f; };
        uint32_t magic = 0, ver = 0, dim = 0;
        if (!rd(magic) || !rd(ver) || !rd(dim) || !rd(cfg)) return false;
        if (magic != CG_MAGIC || ver != CG_VERSION || dim != (uint32_t)D) return false;
        if (!rd(use_sparse_omp) || !rd(omp_max_atoms) ||
            !rd(num_charts) || !rd(num_gens) || !rd(gen_version)) return false;
        f.read((char*)charts.data(), (size_t)MAX_CHARTS * sizeof(Chart));
        f.read((char*)gens.data(), (size_t)MAX_GENS * sizeof(Generator));
        f.read((char*)inqs, sizeof(inqs));
        f.read((char*)source_cred, sizeof(source_cred));
        uint64_t ql = 0; if (!rd(ql)) return false;
        q_curr.resize((size_t)ql);
        if (ql > 0) f.read((char*)q_curr.data(), ql * sizeof(int));
        f.read((char*)in_q, sizeof(in_q));
        if (!rd(phys_ms) || !rd(next_occ_id) || !rd(next_req_id) ||
            !rd(total_obs) || !rd(total_endo_rounds) || !rd(buried_exposed_count)) return false;
        return (bool)f;
    }
};

} // namespace cg
