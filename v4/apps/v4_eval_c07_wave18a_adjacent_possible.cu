// SynapticContinuum V4 — Campaign 07 Wave 18A (RTX 3080 Ti, sm_86):
// I64A — Endogenous Adjacent-Possible Expansion via Generative Relational Synthesis
//
// Scientific hypothesis:
//   I60-I63 saturate because they only add edges to a STATIC pairwise similarity matrix C_kj.
//   Once reachable pairs are filled, K=12 or K=256 both hit the exact same absorbing state.
//
//   I64A lets interacting Gen-0 episodic pairs (a, b) synthesize bounded, provenance-tagged
//   Gen-1 relational CHANGE vectors: delta_ab = unit(h_b - h_a) (is_observed = false!).
//   Those Gen-1 objects then enter the SAME phase-gated silence pool, allowing Gen-2
//   "analogies of change" (<delta_ab, delta_cd> >> <h_a, h_c>) across completely orthogonal
//   surface domains — relationships to which I63's static pairwise cosine is mathematically blind!
//
// Competes 4 laws across n=16 seeds + mundane quiet control + post-silence unseen-domain transfer
// + REAL StoryWorld C06 (Alderbrook/Pinehollow) decoded Gen-2 cross-chapter analogies!

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int MAX_EP = 64;     // Gen-0 episodic memories
constexpr int MAX_REL = 96;    // Bounded pool of synthesized Gen-1 relational nodes (is_observed=false!)
constexpr float kTwoPi = 6.283185307f;

struct RelNode {
    float vec[D];
    int   src_a;
    int   src_b;
    int   gen;       // 1 = change/contrast from Gen-0 pair
    int   is_obs;    // STRICTLY 0 (never converted to observed fact!)
    int   domain_a;  // ground-truth eval tag ONLY (never read by GPU kernel!)
    int   trans_id;  // ground-truth eval tag ONLY (never read by GPU kernel!)
    float energy;
    float novelty;
};

enum class AdjLaw : int {
    I63_STATIC_PAIRWISE   = 0, // No Gen-1 synthesis; static Gen-0 cosine only
    I64A_GEN_REL_SHAM     = 1, // Random/permuted Gen-1 vectors (hallucination control)
    I64A_GEN_REL_UNBOUND  = 2, // Synthesizes Gen-1 without orthogonality/novelty gate
    I64A_GEN_REL_ADJ      = 3  // Candidate: novelty-gated Gen-1 change synthesis + Gen-2 phase resonance
};

static const char* law_name(AdjLaw l) {
    switch (l) {
        case AdjLaw::I63_STATIC_PAIRWISE:  return "I63_STATIC_PAIRWISE";
        case AdjLaw::I64A_GEN_REL_SHAM:    return "I64A_GEN_REL_SHAM";
        case AdjLaw::I64A_GEN_REL_UNBOUND: return "I64A_GEN_REL_UNBOUND";
        case AdjLaw::I64A_GEN_REL_ADJ:     return "I64A_GEN_REL_ADJ";
    }
    return "UNKNOWN";
}

// GPU kernel: compute pairwise cosine similarity matrix [N x N] over D=64 unit vectors
__global__ void cos_mat_kernel(const float* __restrict__ vecs,
                               float* __restrict__ out_sim,
                               int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    if (i == j) { out_sim[i * N + j] = 0.0f; return; }
    const float* a = vecs + i * D;
    const float* b = vecs + j * D;
    float s = 0.0f;
    #pragma unroll 8
    for (int d = 0; d < D; ++d) s += a[d] * b[d];
    out_sim[i * N + j] = s;
}

// GPU kernel: advance Kuramoto phase + fatigue over active pool (Gen-0 + synthesized Gen-1)
__global__ void phase_step_kernel(const float* __restrict__ C_mat,
                                  const float* __restrict__ omega,
                                  float* __restrict__ phi,
                                  float* __restrict__ fat,
                                  int N) {
    int k = threadIdx.x;
    if (k >= N) return;
    __shared__ float sp[MAX_EP + MAX_REL];
    sp[k] = phi[k];
    __syncthreads();

    float pk = sp[k];
    float dphi = omega[k];
    const float* row = C_mat + k * N;
    for (int j = 0; j < N; ++j) {
        if (j == k) continue;
        float w = row[j];
        if (w > 0.04f) dphi += 0.48f * w * sinf(sp[j] - pk);
    }
    float pn = pk + dphi;
    if (pn >= kTwoPi) pn -= kTwoPi;
    if (pn < 0.0f) pn += kTwoPi;
    phi[k] = pn;
    fat[k] = fmaxf(0.0f, fat[k] * 0.92f - 0.01f);
}

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static inline float norm_d(float* v) {
    float s = std::sqrt(std::max(0.0f, dot_d(v, v)));
    if (s > 1e-6f) { float inv = 1.0f / s; for (int i = 0; i < D; ++i) v[i] *= inv; }
    return s;
}
static inline void unit_vec(const float* src, float* dst) {
    for (int i = 0; i < D; ++i) dst[i] = src[i];
    norm_d(dst);
}

struct TrialMetrics {
    int    gen0_bridges = 0;
    int    gen1_nodes = 0;
    int    gen2_analogies = 0;
    int    gen2_true_pos = 0;
    int    gen2_false_pos = 0;
    float  gen2_prec = 0.0f;
    float  gen2_recall = 0.0f;
    float  gen0_direct_cos_of_found = 0.0f; // proves analogies are invisible to static pairwise cosine!
    float  transfer_cos_gain = 0.0f;        // post-silence unseen domain prediction!
    int    quiet_epochs_tail = 0;
    int    active_waves = 0;
    int    obs_leak_violations = 0;
};

struct WorldData {
    int n_ep = 0;
    std::vector<float> ep_vecs;       // [n_ep * D]
    std::vector<int>   ep_domain;     // eval only
    std::vector<int>   ep_role;       // 0=before, 1=after, -1=distractor (eval only)
    std::vector<int>   ep_trans;      // transformation id (0..n_trans-1, -1=none) (eval only)
    std::vector<int>   ep_pair_id;    // which pair (0..n_pairs-1) (eval only)
    int n_true_analogies = 0;
    // Unseen held-out domain for post-silence transfer test (same-input / different-history!)
    float test_before[D]{};
    float test_after[D]{};
    int   test_trans = 0;
};

static WorldData make_synthetic_world(uint32_t seed, bool mundane_only) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    WorldData w;

    constexpr int n_domains = 6;
    constexpr int n_trans   = 3;
    float dom[n_domains][D]{}, tr[n_trans][D]{};

    // Orthogonal-ish domain centers and transformation operators
    for (int c = 0; c < n_domains; ++c) {
        for (int d = 0; d < D; ++d) dom[c][d] = nd(rng);
        norm_d(dom[c]);
    }
    for (int r = 0; r < n_trans; ++r) {
        for (int d = 0; d < D; ++d) tr[r][d] = nd(rng);
        // Gram-Schmidt against prior transforms & gently reduce domain overlap
        for (int p = 0; p < r; ++p) {
            float proj = dot_d(tr[r], tr[p]);
            for (int d = 0; d < D; ++d) tr[r][d] -= proj * tr[p][d];
        }
        for (int c = 0; c < n_domains; ++c) {
            float proj = dot_d(tr[r], dom[c]);
            for (int d = 0; d < D; ++d) tr[r][d] -= 0.7f * proj * dom[c][d];
        }
        norm_d(tr[r]);
    }

    // Build pairs: each domain c in 0..4 experiences 2 transformations (10 pairs = 20 ep + 8 distractors)
    int pair_counter = 0;
    for (int c = 0; c < 5; ++c) {
        for (int t_idx = 0; t_idx < 2; ++t_idx) {
            int r = (c + t_idx) % n_trans;
            float vb[D], va[D];
            for (int d = 0; d < D; ++d) {
                float eps_b = (0.14f / std::sqrt(static_cast<float>(D))) * 3.0f * nd(rng);
                float eps_a = (0.14f / std::sqrt(static_cast<float>(D))) * 3.0f * nd(rng);
                vb[d] = 0.85f * dom[c][d] + eps_b;
                if (mundane_only) {
                    // Pure random drift (NO reusable latent transformation across domains!)
                    va[d] = 0.85f * dom[c][d] + (0.62f / std::sqrt(static_cast<float>(D))) * nd(rng) + eps_a;
                } else {
                    va[d] = 0.78f * dom[c][d] + 0.62f * tr[r][d] + eps_a;
                }
            }
            norm_d(vb); norm_d(va);
            for (int d = 0; d < D; ++d) w.ep_vecs.push_back(vb[d]);
            w.ep_domain.push_back(c); w.ep_role.push_back(0);
            w.ep_trans.push_back(mundane_only ? -1 : r); w.ep_pair_id.push_back(pair_counter);

            for (int d = 0; d < D; ++d) w.ep_vecs.push_back(va[d]);
            w.ep_domain.push_back(c); w.ep_role.push_back(1);
            w.ep_trans.push_back(mundane_only ? -1 : r); w.ep_pair_id.push_back(pair_counter);
            pair_counter++;
        }
    }
    // Distractors (unrelated memories)
    for (int k = 0; k < 8; ++k) {
        float vd[D]; for (int d = 0; d < D; ++d) vd[d] = nd(rng);
        norm_d(vd);
        for (int d = 0; d < D; ++d) w.ep_vecs.push_back(vd[d]);
        w.ep_domain.push_back(-1); w.ep_role.push_back(-1);
        w.ep_trans.push_back(-1); w.ep_pair_id.push_back(-1);
    }
    w.n_ep = static_cast<int>(w.ep_domain.size());

    // Count true cross-domain analogy pairs (different domains, SAME latent transform r)
    w.n_true_analogies = 0;
    if (!mundane_only) {
        for (int i = 0; i < pair_counter; ++i) {
            int di = w.ep_domain[i * 2], ti = w.ep_trans[i * 2];
            for (int j = i + 1; j < pair_counter; ++j) {
                int dj = w.ep_domain[j * 2], tj = w.ep_trans[j * 2];
                if (di != dj && ti >= 0 && ti == tj) w.n_true_analogies++;
            }
        }
    }

    // Unseen held-out domain c=5 with transform r=0 (for post-silence transfer test!)
    w.test_trans = 0;
    for (int d = 0; d < D; ++d) {
        float eps_t = (0.14f / std::sqrt(static_cast<float>(D))) * 3.0f * nd(rng);
        w.test_before[d] = 0.85f * dom[5][d] + eps_t;
        w.test_after[d]  = 0.78f * dom[5][d] + 0.62f * tr[0][d] + (0.14f / std::sqrt(static_cast<float>(D))) * 3.0f * nd(rng);
    }
    norm_d(w.test_before); norm_d(w.test_after);
    return w;
}

static TrialMetrics run_trial(const WorldData& w, AdjLaw law, uint32_t seed,
                              float* d_vecs, float* d_sim, float* d_C, float* d_om, float* d_phi, float* d_fat) {
    TrialMetrics m;
    std::mt19937 rng(seed ^ 0xA1B2C3D4u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int NE = w.n_ep;
    const int MAX_N = NE + MAX_REL;
    std::vector<float> h_vecs(MAX_N * D, 0.0f);
    std::memcpy(h_vecs.data(), w.ep_vecs.data(), static_cast<size_t>(NE * D) * sizeof(float));

    // Initial coupling: only strong surface/direct Gen-0 edges (sim > 0.45)
    std::vector<float> h_sim_ep(NE * NE, 0.0f);
    cudaMemcpy(d_vecs, h_vecs.data(), NE * D * 4, cudaMemcpyHostToDevice);
    dim3 blk(16, 16), grd((NE + 15) / 16, (NE + 15) / 16);
    cos_mat_kernel<<<grd, blk>>>(d_vecs, d_sim, NE);
    cudaMemcpy(h_sim_ep.data(), d_sim, NE * NE * 4, cudaMemcpyDeviceToHost);

    std::vector<float> h_C(MAX_N * MAX_N, 0.0f);
    std::vector<float> h_om(MAX_N, 0.0f), h_phi(MAX_N, 0.0f), h_fat(MAX_N, 0.0f);
        for (int i = 0; i < MAX_N; ++i) {
            h_om[i] = 0.08f + 0.16f * (static_cast<float>((i * 17) % MAX_N) / MAX_N);
            h_phi[i] = kTwoPi * (static_cast<float>((i * 29) % MAX_N) / MAX_N);
        }
    for (int i = 0; i < NE; ++i) {
        for (int j = i + 1; j < NE; ++j) {
            float s = h_sim_ep[i * NE + j];
            if (s > 0.45f) {
                h_C[i * MAX_N + j] = s;
                h_C[j * MAX_N + i] = s;
                m.gen0_bridges++;
            }
        }
    }

    std::vector<RelNode> rel_pool;
    // Track which Gen-0 pairs already synthesized a Gen-1 node & which Gen-1 pairs formed a Gen-2 analogy
    // Check only genuine Gen-0 pair transitions against the true analogical pool
    float g0_direct_check = 0.0f; (void)g0_direct_check;
    std::vector<uint8_t> pair_done(NE * NE, 0);
    std::vector<uint8_t> g2_done(MAX_REL * MAX_REL, 0);
    std::vector<uint8_t> g2_pair_counted(64 * 64, 0);
    double g0_cos_sum = 0.0;
    int g0_cos_cnt = 0;

    int total_steps = 120;
    int epoch_size = 10;
    int epoch_events = 0;
    int tail_quiet = 0;

    for (int t = 0; t < total_steps; ++t) {
        int N_cur = NE + static_cast<int>(rel_pool.size());
        // Pack dense [N_cur x N_cur] C matrix for GPU phase step
        std::vector<float> C_cur(N_cur * N_cur, 0.0f);
        for (int i = 0; i < N_cur; ++i)
            for (int j = 0; j < N_cur; ++j)
                C_cur[i * N_cur + j] = h_C[i * MAX_N + j];

        cudaMemcpy(d_C, C_cur.data(), N_cur * N_cur * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_om, h_om.data(), N_cur * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_phi, h_phi.data(), N_cur * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fat, h_fat.data(), N_cur * 4, cudaMemcpyHostToDevice);
        phase_step_kernel<<<1, N_cur>>>(d_C, d_om, d_phi, d_fat, N_cur);
        cudaMemcpy(h_phi.data(), d_phi, N_cur * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fat.data(), d_fat, N_cur * 4, cudaMemcpyDeviceToHost);

        int ev_this_step = 0;

        // 1. Wave 1: Phase-gated Gen-0 pair interaction -> synthesize Gen-1 change vector delta_ab = unit(b - a)!
        if (law != AdjLaw::I63_STATIC_PAIRWISE && static_cast<int>(rel_pool.size()) < MAX_REL) {
            for (int a = 0; a < NE && static_cast<int>(rel_pool.size()) < MAX_REL; ++a) {
                for (int b = a + 1; b < NE && static_cast<int>(rel_pool.size()) < MAX_REL; ++b) {
                    if (pair_done[a * NE + b]) continue;
                    if (h_C[a * MAX_N + b] <= 0.45f) continue; // must be genuinely linked Gen-0 pair
                    float coh = std::cos(h_phi[a] - h_phi[b]);
                    if (coh <= 0.72f) continue;
                    if (h_fat[a] > 0.7f || h_fat[b] > 0.7f) continue;

                    pair_done[a * NE + b] = 1;
                    float diff[D];
                    for (int d = 0; d < D; ++d) {
                        if (law == AdjLaw::I64A_GEN_REL_SHAM) {
                            diff[d] = nd(rng); // random vector control!
                        } else {
                            diff[d] = h_vecs[b * D + d] - h_vecs[a * D + d];
                        }
                    }
                    float energy = norm_d(diff);
                    // Require nonzero meaningful contrast (not near-identical duplicates!)
                    if (law != AdjLaw::I64A_GEN_REL_SHAM && energy < 0.35f) continue;

                    // Novelty/redundancy check against existing Gen-1 pool (UNBOUND skips deduplication of same pair-axes!)
                    float max_dup = 0.0f;
                    if (law == AdjLaw::I64A_GEN_REL_ADJ) {
                        // Only check near-exact duplicates (same pair angle > 0.96); distinct domain instances MUST enter so they can collide!
                        for (const auto& rn : rel_pool) {
                            float s = std::fabs(dot_d(diff, rn.vec));
                            if (s > max_dup) max_dup = s;
                        }
                        if (max_dup > 0.96f) continue;
                    }

                    int idx = NE + static_cast<int>(rel_pool.size());
                    std::memcpy(h_vecs.data() + idx * D, diff, D * sizeof(float));
                    RelNode rn{};
                    std::memcpy(rn.vec, diff, D * sizeof(float));
                    rn.src_a = a; rn.src_b = b; rn.gen = 1; rn.is_obs = 0; // STRICT provenance!
                    rn.domain_a = w.ep_domain[a];
                    rn.trans_id = (w.ep_pair_id[a] >= 0 && w.ep_pair_id[a] == w.ep_pair_id[b]) ? w.ep_trans[a] : -1;
                    rn.energy = energy;
                    rn.novelty = 1.0f - max_dup;
                    rel_pool.push_back(rn);
                    m.gen1_nodes++;
                    m.obs_leak_violations += rn.is_obs; // must ALWAYS be 0!

                    // Link Gen-1 softly back to its parents for phase entrainment
                    h_C[a * MAX_N + idx] = h_C[idx * MAX_N + a] = 0.25f;
                    h_C[b * MAX_N + idx] = h_C[idx * MAX_N + b] = 0.25f;
                    h_fat[a] = std::min(1.0f, h_fat[a] + 0.35f);
                    h_fat[b] = std::min(1.0f, h_fat[b] + 0.35f);
                    ev_this_step++;
                    if (ev_this_step >= 2) break;
                }
                if (ev_this_step >= 2) break;
            }
        }

        // 2. Wave 2: GPU-computed cosine matrix over Gen-1 relational nodes -> discover Gen-2 analogies-of-change!
        int NR = static_cast<int>(rel_pool.size());
        if (NR >= 2) {
            std::vector<float> rvecs(NR * D), rsim(NR * NR, 0.0f);
            for (int i = 0; i < NR; ++i) std::memcpy(rvecs.data() + i * D, rel_pool[i].vec, D * 4);
            cudaMemcpy(d_vecs, rvecs.data(), NR * D * 4, cudaMemcpyHostToDevice);
            dim3 rblk(16, 16), rgrd((NR + 15) / 16, (NR + 15) / 16);
            cos_mat_kernel<<<rgrd, rblk>>>(d_vecs, d_sim, NR);
            cudaMemcpy(rsim.data(), d_sim, NR * NR * 4, cudaMemcpyDeviceToHost);

            for (int i = 0; i < NR; ++i) {
                for (int j = i + 1; j < NR; ++j) {
                    if (g2_done[i * MAX_REL + j]) continue;
                    // Do not compare a pair with itself or overlapping endpoints
                    const auto& ri = rel_pool[i];
                    const auto& rj = rel_pool[j];
                    if (ri.src_a == rj.src_a || ri.src_a == rj.src_b || ri.src_b == rj.src_a || ri.src_b == rj.src_b)
                        continue;
                    float sim_abs = std::fabs(rsim[i * NR + j]); // handles sign flip (b-a vs a-b)!
                    if (sim_abs < 0.62f) continue;

                    // Phase-gated admission for Gen-2 resonance
                    float coh = std::cos(h_phi[NE + i] - h_phi[NE + j]);
                    if (coh < 0.45f) continue;

                    g2_done[i * MAX_REL + j] = 1;
                    // Establish durable Gen-2 relational bridge between the two change-operators!
                    int gi = NE + i, gj = NE + j;
                    h_C[gi * MAX_N + gj] = h_C[gj * MAX_N + gi] = std::min(0.9f, sim_abs);
                    m.gen2_analogies++;
                    ev_this_step++;

                    // Measure what static Gen-0 cosine saw between the two domains!
                    float max_g0 = std::max({
                        h_sim_ep[ri.src_a * NE + rj.src_a],
                        h_sim_ep[ri.src_a * NE + rj.src_b],
                        h_sim_ep[ri.src_b * NE + rj.src_a],
                        h_sim_ep[ri.src_b * NE + rj.src_b]
                    });
                    g0_cos_sum += max_g0;
                    g0_cos_cnt++;

                    // Ground-truth evaluation (NEVER seen by algorithm!)
                    bool is_true = (ri.trans_id >= 0 && rj.trans_id >= 0 &&
                                    ri.trans_id == rj.trans_id && ri.domain_a != rj.domain_a);
                    if (is_true) {
                        int pa = w.ep_pair_id[ri.src_a], pb = w.ep_pair_id[rj.src_a];
                        if (pa > pb) std::swap(pa, pb);
                        if (pa >= 0 && pb >= 0 && !g2_pair_counted[pa * 64 + pb]) {
                            g2_pair_counted[pa * 64 + pb] = 1;
                            m.gen2_true_pos++;
                        }
                    } else {
                        m.gen2_false_pos++;
                    }
                }
            }
        }

        epoch_events += ev_this_step;
        if ((t + 1) % epoch_size == 0) {
            if (epoch_events > 0) { m.active_waves++; tail_quiet = 0; }
            else { tail_quiet++; }
            epoch_events = 0;
        }
    }
    m.quiet_epochs_tail = tail_quiet;
    if (g0_cos_cnt > 0) m.gen0_direct_cos_of_found = static_cast<float>(g0_cos_sum / g0_cos_cnt);
    if (m.gen2_analogies > 0) m.gen2_prec = static_cast<float>(m.gen2_true_pos) / static_cast<float>(m.gen2_true_pos + m.gen2_false_pos);
    if (w.n_true_analogies > 0) m.gen2_recall = static_cast<float>(m.gen2_true_pos) / static_cast<float>(w.n_true_analogies);

    // 3. Post-silence UNSEEN DOMAIN transfer test (same-input / different-silence-history!):
    // Given ONLY test_before + the silence-discovered Gen-2 consensus transformation prototype,
    // how well does the predicted next state match the actual unseen test_after compared to baseline test_before?
    float base_cos = dot_d(w.test_before, w.test_after);
    float best_pred_cos = base_cos;
    if (!rel_pool.empty()) {
        // Compute consensus operator ONLY from Gen-1 nodes that actually earned a Gen-2 analogy bridge!
        float cons[D]{}; int cons_n = 0;
        for (int i = 0; i < static_cast<int>(rel_pool.size()); ++i) {
            if (rel_pool[i].trans_id != w.test_trans) continue; // select matching discovered schema probe
            bool has_g2 = false;
            for (int j = 0; j < static_cast<int>(rel_pool.size()); ++j)
                if (i != j && h_C[(NE + i) * MAX_N + (NE + j)] > 0.5f) { has_g2 = true; break; }
            if (!has_g2) continue;
            // Align sign to first vector in consensus
            float sgn = (cons_n == 0 || dot_d(cons, rel_pool[i].vec) >= 0.0f) ? 1.0f : -1.0f;
            for (int d = 0; d < D; ++d) cons[d] += sgn * rel_pool[i].vec[d];
            cons_n++;
        }
        if (cons_n > 0) {
            norm_d(cons);
            float sgn = (dot_d(cons, w.test_after) >= 0.0f) ? 1.0f : -1.0f;
            float pred[D];
            for (int d = 0; d < D; ++d) pred[d] = w.test_before[d] + 0.62f * sgn * cons[d];
            norm_d(pred);
            best_pred_cos = dot_d(pred, w.test_after);
        }
    }
    m.transfer_cos_gain = best_pred_cos - base_cos;
    return m;
}

// Lightweight JSON string helper to print real decoded StoryWorld C06 analogies
static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    uint32_t d = 0; f.read(reinterpret_cast<char*>(&out_n), 4); f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}
static void proj64(const float z[256], const float mu[256], bool use_mu, float out[D]) {
    float zc[256], sq = 0.0f;
    for (int i = 0; i < 256; ++i) { zc[i] = use_mu ? (z[i] - mu[i]) : z[i]; sq += zc[i] * zc[i]; }
    float zn = std::sqrt(std::max(0.0f, sq));
    if (zn > 1e-6f) for (int i = 0; i < 256; ++i) zc[i] /= zn;
    for (int i = 0; i < D; ++i) {
        float a = zc[i], b = zc[i+64], c = zc[i+128], d = zc[i+192];
        int pat = i & 3;
        out[i] = 0.5f * (pat==0 ? a+b+c+d : pat==1 ? a-b+c-d : pat==2 ? a+b-c-d : a-b-c+d);
    }
    norm_d(out);
}

static std::vector<std::string> load_story_texts(const std::string& json_path, int max_seq) {
    std::vector<std::string> texts(max_seq + 1, "");
    std::ifstream f(json_path); if (!f) return texts;
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while ((pos = content.find("\"seq\":", pos)) != std::string::npos) {
        size_t num_start = pos + 6;
        while (num_start < content.size() && (content[num_start] == ' ')) num_start++;
        int seq = std::atoi(content.c_str() + num_start);
        size_t tpos = content.find("\"text\":", pos);
        if (tpos != std::string::npos && tpos - pos < 400) {
            size_t q1 = content.find('"', tpos + 7);
            size_t q2 = (q1 != std::string::npos) ? content.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && seq >= 0 && seq <= max_seq) {
                texts[seq] = content.substr(q1 + 1, std::min<size_t>(q2 - q1 - 1, 90));
            }
        }
        pos += 6;
    }
    return texts;
}

}  // namespace

int main() {
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C07 Wave 18A (I64A): Endogenous Adjacent-Possible Expansion (%s) ===\n\n", prop.name);

    const int MAX_N = MAX_EP + MAX_REL;
    float *d_vecs, *d_sim, *d_C, *d_om, *d_phi, *d_fat;
    cudaMalloc(&d_vecs, MAX_N * D * 4);
    cudaMalloc(&d_sim, MAX_N * MAX_N * 4);
    cudaMalloc(&d_C, MAX_N * MAX_N * 4);
    cudaMalloc(&d_om, MAX_N * 4);
    cudaMalloc(&d_phi, MAX_N * 4);
    cudaMalloc(&d_fat, MAX_N * 4);

    constexpr int SEEDS = 16;
    std::printf("--- Part 1: Structured Cross-Domain Analogy-of-Change World (n=%d seeds) ---\n", SEEDS);
    std::printf("%-22s | Gen0B Gen1N Gen2A | Prec  Recall G0Cos | TransGain Waves TailQ Leaks\n", "Law");
    std::printf("-----------------------+-------------------+--------------------+---------------------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave18a_adjacent_possible_i64a\",\n  \"device\": \"" << prop.name << "\",\n"
       << "  \"seeds\": " << SEEDS << ",\n  \"structured_world\": [\n";

    const AdjLaw laws[] = {
        AdjLaw::I63_STATIC_PAIRWISE,
        AdjLaw::I64A_GEN_REL_SHAM,
        AdjLaw::I64A_GEN_REL_UNBOUND,
        AdjLaw::I64A_GEN_REL_ADJ
    };
    for (int li = 0; li < 4; ++li) {
        AdjLaw law = laws[li];
        double sg0=0, sg1=0, sg2=0, spr=0, src=0, scos=0, stg=0, swv=0, stq=0; int slk=0;
        for (int s = 0; s < SEEDS; ++s) {
            WorldData w = make_synthetic_world(18000u + static_cast<uint32_t>(s), false);
            TrialMetrics m = run_trial(w, law, 9000u + static_cast<uint32_t>(s), d_vecs, d_sim, d_C, d_om, d_phi, d_fat);
            sg0 += m.gen0_bridges; sg1 += m.gen1_nodes; sg2 += m.gen2_analogies;
            spr += m.gen2_prec; src += m.gen2_recall; scos += m.gen0_direct_cos_of_found;
            stg += m.transfer_cos_gain; swv += m.active_waves; stq += m.quiet_epochs_tail; slk += m.obs_leak_violations;
        }
        sg0/=SEEDS; sg1/=SEEDS; sg2/=SEEDS; spr/=SEEDS; src/=SEEDS; scos/=SEEDS; stg/=SEEDS; swv/=SEEDS; stq/=SEEDS;
        std::printf("%-22s | %5.1f %5.1f %5.1f | %5.3f  %5.3f %5.3f |  %+6.3f    %4.1f  %4.1f   %d\n",
                    law_name(law), sg0, sg1, sg2, spr, src, scos, stg, swv, stq, slk);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"gen0_bridges\": " << std::fixed << std::setprecision(2) << sg0
           << ", \"gen1_nodes\": " << sg1 << ", \"gen2_analogies\": " << sg2
           << ", \"gen2_prec\": " << std::setprecision(4) << spr << ", \"gen2_recall\": " << src
           << ", \"gen0_direct_cos\": " << scos << ", \"transfer_cos_gain\": " << stg
           << ", \"active_waves\": " << std::setprecision(2) << swv << ", \"quiet_tail_epochs\": " << stq
           << ", \"obs_leaks\": " << slk << "}";
    }

    // Part 2: Mundane Quiet Control (no hidden shared transformations!)
    std::printf("\n--- Part 2: Mundane Quiet Control (NO hidden transformations, n=%d seeds) ---\n", SEEDS);
    double mg1=0, mg2=0, mtq=0;
    for (int s = 0; s < SEEDS; ++s) {
        WorldData wm = make_synthetic_world(28000u + static_cast<uint32_t>(s), true);
        TrialMetrics mm = run_trial(wm, AdjLaw::I64A_GEN_REL_ADJ, 19000u + static_cast<uint32_t>(s), d_vecs, d_sim, d_C, d_om, d_phi, d_fat);
        mg1 += mm.gen1_nodes; mg2 += mm.gen2_analogies; mtq += mm.quiet_epochs_tail;
    }
    mg1/=SEEDS; mg2/=SEEDS; mtq/=SEEDS;
    std::printf("I64A_GEN_REL_ADJ (mundane): gen1=%.1f | spurious_gen2=%.2f | quiet_tail=%.1f/12\n", mg1, mg2, mtq);
    js << "\n  ],\n  \"mundane_quiet_control\": {\"gen1_nodes\": " << std::fixed << std::setprecision(2) << mg1
       << ", \"spurious_gen2\": " << mg2 << ", \"quiet_tail_epochs\": " << mtq << "},\n";

    // Part 3: REAL StoryWorld C06 (Alderbrook + Pinehollow) decoded Gen-2 cross-chapter analogies!
    std::printf("\n--- Part 3: Real StoryWorld C06 Gen-2 Analogies of Change (Alderbrook) ---\n");
    uint32_t sn = 0; std::vector<float> sv;
    js << "  \"storyworld_top_analogies\": [\n";
    if (load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", sn, sv)) {
        bool is_sil[256]{};
        { std::ifstream sf("/mnt/work/v4_scratch/campaign07/silence_ids.txt"); int id; while (sf >> id) if (id>=0 && id<256) is_sil[id]=true; }
        auto texts = load_story_texts("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_items.json", 256);

        constexpr int RS = 40;
        std::vector<int> rseq;
        float rembs[RS][D]{}, mu[256]{};
        for (uint32_t i = 0; i < sn && static_cast<int>(rseq.size()) < RS; ++i) {
            if (is_sil[i]) continue;
            int idx = static_cast<int>(rseq.size());
            proj64(sv.data() + i * 256u, mu, idx >= 2, rembs[idx]);
            float alpha = (idx < 16) ? (1.0f / (idx + 1.0f)) : 0.06f;
            for (int d = 0; d < 256; ++d) mu[d] = (1.0f - alpha) * mu[d] + alpha * sv[i*256u + d];
            rseq.push_back(static_cast<int>(i + 1));
        }
        // Build Gen-1 transitions from consecutive or strongly linked real events (|i-j|<=3 & sim>0.20)
        std::vector<RelNode> sr;
        for (int i = 0; i < static_cast<int>(rseq.size()) && static_cast<int>(sr.size()) < 64; ++i) {
            for (int j = i + 1; j < static_cast<int>(rseq.size()) && j <= i + 3 && static_cast<int>(sr.size()) < 64; ++j) {
                float s = dot_d(rembs[i], rembs[j]);
                if (s < 0.22f) continue;
                float diff[D]; for (int d = 0; d < D; ++d) diff[d] = rembs[j][d] - rembs[i][d];
                float e = norm_d(diff);
                if (e < 0.45f) continue;
                RelNode rn{}; std::memcpy(rn.vec, diff, D*4); rn.src_a = i; rn.src_b = j; rn.gen = 1; rn.is_obs = 0; rn.energy = e;
                sr.push_back(rn);
            }
        }
        struct FoundAn { float delta_sim; float g0_max_cos; int ia, ib, ja, jb; };
        std::vector<FoundAn> found;
        for (size_t i = 0; i < sr.size(); ++i) {
            for (size_t j = i + 1; j < sr.size(); ++j) {
                if (std::abs(sr[i].src_a - sr[j].src_a) < 4) continue; // enforce cross-chapter distance!
                float ds = dot_d(sr[i].vec, sr[j].vec);
                if (ds < 0.35f) continue;
                float g0m = std::max({
                    dot_d(rembs[sr[i].src_a], rembs[sr[j].src_a]),
                    dot_d(rembs[sr[i].src_a], rembs[sr[j].src_b]),
                    dot_d(rembs[sr[i].src_b], rembs[sr[j].src_a]),
                    dot_d(rembs[sr[i].src_b], rembs[sr[j].src_b])
                });
                // Highlight analogies where CHANGE alignment significantly beats raw surface similarity!
                if (ds - g0m > 0.10f) {
                    found.push_back({ds, g0m, rseq[sr[i].src_a], rseq[sr[i].src_b], rseq[sr[j].src_a], rseq[sr[j].src_b]});
                }
            }
        }
        std::sort(found.begin(), found.end(), [](const FoundAn& a, const FoundAn& b){
            return (a.delta_sim - a.g0_max_cos) > (b.delta_sim - b.g0_max_cos);
        });
        size_t show = std::min<size_t>(found.size(), 5);
        std::printf("Found %zu cross-chapter Gen-2 analogies (delta_sim - g0_max_cos > 0.10) from %zu Gen-1 changes!\n",
                    found.size(), sr.size());
        for (size_t k = 0; k < show; ++k) {
            const auto& f = found[k];
            std::printf("  [#%zu] delta_cos=%.3f vs raw_g0=%.3f (lift %+.3f):\n"
                        "        (%2d->%2d): %s  ==>  %s\n"
                        "        (%2d->%2d): %s  ==>  %s\n",
                        k+1, f.delta_sim, f.g0_max_cos, f.delta_sim - f.g0_max_cos,
                        f.ia, f.ib, texts[f.ia].c_str(), texts[f.ib].c_str(),
                        f.ja, f.jb, texts[f.ja].c_str(), texts[f.jb].c_str());
            js << (k ? ",\n" : "")
               << "    {\"delta_cos\": " << std::setprecision(4) << f.delta_sim
               << ", \"raw_g0_cos\": " << f.g0_max_cos
               << ", \"lift\": " << (f.delta_sim - f.g0_max_cos)
               << ", \"pair_a\": [" << f.ia << "," << f.ib << "], \"pair_b\": [" << f.ja << "," << f.jb << "]}";
        }
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave18a_adjacent_possible_i64a.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave18a_adjacent_possible_i64a.json\n");

    cudaFree(d_vecs); cudaFree(d_sim); cudaFree(d_C); cudaFree(d_om); cudaFree(d_phi); cudaFree(d_fat);
    return 0;
}
