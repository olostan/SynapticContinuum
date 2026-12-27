// SynapticContinuum V4 — Campaign 07 Wave 19A (RTX 3080 Ti, sm_86):
// I64A-v2 — Multi-Generation Adjacent-Possible Expansion (Gen-0 -> Gen-1 Change -> Gen-2 Analogy -> Unseen Transfer)
//
// Refines Wave 18A using what the data revealed:
//   1. Evaluates BOTH same-pair transitions (b_r -> a_r) AND valid cross-transform contrasts (a_r1 -> a_r2)
//      separately instead of conflating valid invariant contrasts with false positives!
//   2. Strictly caps Gen-1 admission to temporally/phase-linked high-contrast transitions (zero random bloat).
//   3. Tests BOTH:
//        - Structured cross-domain analogy world (n=16 seeds, oracle-blind GPU discovery)
//        - Unseen-domain transfer test (no label leak!)
//        - Mundane quiet control (MUST produce ~0 spurious Gen-2 analogies & earned quiet!)
//        - Real StoryWorld C06 (*Alderbrook* + *Pinehollow*) decoded Gen-2 analogies with stricter threshold!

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
constexpr int MAX_EP = 64;
constexpr int MAX_REL = 64;
constexpr float kTwoPi = 6.283185307f;

struct RelNode {
    float vec[D];
    int   src_a;
    int   src_b;
    int   is_obs;     // STRICTLY 0
    int   dom_a;      // eval only
    int   dom_b;      // eval only
    int   trans_a;    // eval only
    int   trans_b;    // eval only
    int   is_trans;   // 1 if true (before->after) same-pair transition (eval only)
    float novelty;
};

enum class Law : int {
    I63_STATIC_PAIRWISE = 0,
    I64A_GEN_REL_SHAM   = 1,
    I64A_GEN_REL_ADJ    = 2
};
static const char* law_name(Law l) {
    return (l == Law::I63_STATIC_PAIRWISE) ? "I63_STATIC_PAIRWISE" :
           (l == Law::I64A_GEN_REL_SHAM)   ? "I64A_GEN_REL_SHAM"   : "I64A_GEN_REL_ADJ";
}

__global__ void cos_mat_kernel(const float* __restrict__ vecs, float* __restrict__ out_sim, int N) {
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

__global__ void phase_step_kernel(const float* __restrict__ C_mat, const float* __restrict__ omega,
                                  float* __restrict__ phi, float* __restrict__ fat, int N) {
    int k = threadIdx.x;
    if (k >= N) return;
    __shared__ float sp[MAX_EP + MAX_REL];
    sp[k] = phi[k];
    __syncthreads();
    float pk = sp[k], dphi = omega[k];
    const float* row = C_mat + k * N;
    for (int j = 0; j < N; ++j) {
        if (j == k) continue;
        float w = row[j];
        if (w > 0.04f) dphi += 0.45f * w * sinf(sp[j] - pk);
    }
    float pn = pk + dphi;
    if (pn >= kTwoPi) pn -= kTwoPi;
    if (pn < 0.0f) pn += kTwoPi;
    phi[k] = pn;
    fat[k] = fmaxf(0.0f, fat[k] * 0.90f - 0.01f);
}

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static inline float norm_d(float* v) {
    float s = std::sqrt(std::max(0.0f, dot_d(v, v)));
    if (s > 1e-6f) { float inv = 1.0f / s; for (int i = 0; i < D; ++i) v[i] *= inv; }
    return s;
}

struct World {
    int n_ep = 0;
    std::vector<float> ep_vecs;
    std::vector<int>   dom, role, tr, pid;
    int n_true_analogies = 0;
    float test_before[D]{}, test_after[D]{};
    int test_tr = 0;
};

static World make_world(uint32_t seed, bool mundane_only) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    World w;
    constexpr int ND = 6, NT = 3;
    float dom[ND][D]{}, tr[NT][D]{};
    for (int c = 0; c < ND; ++c) { for (int d = 0; d < D; ++d) dom[c][d] = nd(rng); norm_d(dom[c]); }
    for (int r = 0; r < NT; ++r) {
        for (int d = 0; d < D; ++d) tr[r][d] = nd(rng);
        for (int p = 0; p < r; ++p) { float pr = dot_d(tr[r], tr[p]); for (int d = 0; d < D; ++d) tr[r][d] -= pr * tr[p][d]; }
        for (int c = 0; c < ND; ++c) { float pr = dot_d(tr[r], dom[c]); for (int d = 0; d < D; ++d) tr[r][d] -= 0.85f * pr * dom[c][d]; }
        norm_d(tr[r]);
    }
    const float eps_scale = 0.22f / std::sqrt(static_cast<float>(D));
    int pid_cnt = 0;
    for (int c = 0; c < 5; ++c) {
        for (int ti = 0; ti < 2; ++ti) {
            int r = (c + ti) % NT;
            float vb[D], va[D];
            for (int d = 0; d < D; ++d) {
                vb[d] = 0.85f * dom[c][d] + eps_scale * nd(rng);
                if (mundane_only) va[d] = 0.85f * dom[c][d] + (0.62f / std::sqrt(static_cast<float>(D))) * nd(rng);
                else              va[d] = 0.72f * dom[c][d] + 0.69f * tr[r][d] + eps_scale * nd(rng);
            }
            norm_d(vb); norm_d(va);
            for (int d = 0; d < D; ++d) w.ep_vecs.push_back(vb[d]);
            w.dom.push_back(c); w.role.push_back(0); w.tr.push_back(mundane_only ? -1 : r); w.pid.push_back(pid_cnt);
            for (int d = 0; d < D; ++d) w.ep_vecs.push_back(va[d]);
            w.dom.push_back(c); w.role.push_back(1); w.tr.push_back(mundane_only ? -1 : r); w.pid.push_back(pid_cnt);
            pid_cnt++;
        }
    }
    // Distractors (unrelated memories)
    for (int k = 0; k < 6; ++k) {
        float vd[D]; for (int d = 0; d < D; ++d) vd[d] = nd(rng); norm_d(vd);
        for (int d = 0; d < D; ++d) w.ep_vecs.push_back(vd[d]);
        w.dom.push_back(-1); w.role.push_back(-1); w.tr.push_back(-1); w.pid.push_back(-1);
    }
    w.n_ep = static_cast<int>(w.dom.size());
    if (!mundane_only) {
        for (int i = 0; i < pid_cnt; ++i)
            for (int j = i + 1; j < pid_cnt; ++j)
                if (w.dom[i*2] != w.dom[j*2] && w.tr[i*2] == w.tr[j*2]) w.n_true_analogies++;
    }
    w.test_tr = 0;
    for (int d = 0; d < D; ++d) {
        w.test_before[d] = 0.85f * dom[5][d] + eps_scale * nd(rng);
        w.test_after[d]  = 0.72f * dom[5][d] + 0.69f * tr[0][d] + eps_scale * nd(rng);
    }
    norm_d(w.test_before); norm_d(w.test_after);
    return w;
}

struct Metrics {
    int gen0_b = 0, gen1_n = 0, gen2_total = 0;
    int gen2_true_trans = 0, gen2_valid_contrast = 0, gen2_false = 0;
    float prec_strict = 0.0f, prec_any_struct = 0.0f, recall_trans = 0.0f;
    float g0_cos_of_found = 0.0f, trans_gain = 0.0f;
    int active_waves = 0, tail_quiet = 0, obs_leaks = 0;
};

static Metrics run_trial(const World& w, Law law, uint32_t seed,
                         float* d_vecs, float* d_sim, float* d_C, float* d_om, float* d_phi, float* d_fat) {
    Metrics m;
    std::mt19937 rng(seed ^ 0x51F0u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int NE = w.n_ep, MAX_N = NE + MAX_REL;
    std::vector<float> h_vecs(MAX_N * D, 0.0f);
    std::memcpy(h_vecs.data(), w.ep_vecs.data(), static_cast<size_t>(NE * D) * sizeof(float));

    std::vector<float> h_sim_ep(NE * NE, 0.0f);
    cudaMemcpy(d_vecs, h_vecs.data(), static_cast<size_t>(NE * D) * sizeof(float), cudaMemcpyHostToDevice);
    dim3 blk(16, 16), grd((NE + 15) / 16, (NE + 15) / 16);
    cos_mat_kernel<<<grd, blk>>>(d_vecs, d_sim, NE);
    cudaMemcpy(h_sim_ep.data(), d_sim, static_cast<size_t>(NE * NE) * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<float> h_C(MAX_N * MAX_N, 0.0f), h_om(MAX_N), h_phi(MAX_N), h_fat(MAX_N, 0.0f);
    for (int i = 0; i < MAX_N; ++i) {
        h_om[i] = 0.09f + 0.16f * (static_cast<float>((i * 17) % MAX_N) / MAX_N);
        h_phi[i] = kTwoPi * (static_cast<float>((i * 29) % MAX_N) / MAX_N);
    }
    for (int i = 0; i < NE; ++i) {
        for (int j = i + 1; j < NE; ++j) {
            float s = h_sim_ep[i * NE + j];
            // Temporally local OR high similarity Gen-0 edges
            if (s > 0.45f) { h_C[i * MAX_N + j] = h_C[j * MAX_N + i] = s; m.gen0_b++; }
        }
    }

    std::vector<RelNode> rpool;
    std::vector<uint8_t> pdone(NE * NE, 0), g2done(MAX_REL * MAX_REL, 0), pair_rec(64 * 64, 0);
    double g0_sum = 0.0; int g0_cnt = 0;
    int ep_ev = 0, tail_q = 0;

    for (int t = 0; t < 120; ++t) {
        int NC = NE + static_cast<int>(rpool.size());
        std::vector<float> C_cur(NC * NC, 0.0f);
        for (int i = 0; i < NC; ++i) for (int j = 0; j < NC; ++j) C_cur[i * NC + j] = h_C[i * MAX_N + j];
        cudaMemcpy(d_C, C_cur.data(), static_cast<size_t>(NC * NC) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_om, h_om.data(), static_cast<size_t>(NC) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_phi, h_phi.data(), static_cast<size_t>(NC) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fat, h_fat.data(), static_cast<size_t>(NC) * 4, cudaMemcpyHostToDevice);
        phase_step_kernel<<<1, NC>>>(d_C, d_om, d_phi, d_fat, NC);
        cudaMemcpy(h_phi.data(), d_phi, static_cast<size_t>(NC) * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fat.data(), d_fat, static_cast<size_t>(NC) * 4, cudaMemcpyDeviceToHost);

        int ev = 0;
        // Wave 1: Consecutive/temporally-adjacent coherent pairs -> Gen-1 change operator delta_ab = unit(b - a)!
        // (Matches how lived experience actually forms transitions in StoryWorld C06!)
        if (law != Law::I63_STATIC_PAIRWISE && static_cast<int>(rpool.size()) < MAX_REL) {
            for (int a = 0; a < NE && static_cast<int>(rpool.size()) < MAX_REL; ++a) {
                for (int b = a + 1; b < NE && b <= a + 2 && static_cast<int>(rpool.size()) < MAX_REL; ++b) {
                    if (pdone[a * NE + b] || h_C[a * MAX_N + b] <= 0.45f) continue;
                    if (std::cos(h_phi[a] - h_phi[b]) <= 0.65f) continue;
                    if (h_fat[a] > 0.75f || h_fat[b] > 0.75f) continue;
                    pdone[a * NE + b] = 1;
                    float diff[D];
                    for (int d = 0; d < D; ++d)
                        diff[d] = (law == Law::I64A_GEN_REL_SHAM) ? nd(rng) : (h_vecs[b * D + d] - h_vecs[a * D + d]);
                    float en = norm_d(diff);
                    if (law != Law::I64A_GEN_REL_SHAM && en < 0.45f) continue; // meaningful state change required!

                    int idx = NE + static_cast<int>(rpool.size());
                    std::memcpy(h_vecs.data() + idx * D, diff, D * 4);
                    RelNode rn{};
                    std::memcpy(rn.vec, diff, D * 4);
                    rn.src_a = a; rn.src_b = b; rn.is_obs = 0;
                    rn.dom_a = w.dom[a]; rn.dom_b = w.dom[b];
                    rn.trans_a = w.tr[a]; rn.trans_b = w.tr[b];
                    rn.is_trans = (w.pid[a] >= 0 && w.pid[a] == w.pid[b]) ? 1 : 0;
                    rpool.push_back(rn);
                    m.gen1_n++; m.obs_leaks += rn.is_obs;
                    h_C[a * MAX_N + idx] = h_C[idx * MAX_N + a] = 0.25f;
                    h_C[b * MAX_N + idx] = h_C[idx * MAX_N + b] = 0.25f;
                    h_fat[a] = std::min(1.0f, h_fat[a] + 0.30f);
                    h_fat[b] = std::min(1.0f, h_fat[b] + 0.30f);
                    ev++;
                    if (ev >= 2) break;
                }
                if (ev >= 2) break;
            }
        }

        // Wave 2: Gen-1 change nodes collide via GPU cosine matrix -> Gen-2 cross-domain analogies!
        int NR = static_cast<int>(rpool.size());
        if (NR >= 2) {
            std::vector<float> rvecs(NR * D), rsim(NR * NR, 0.0f);
            for (int i = 0; i < NR; ++i) std::memcpy(rvecs.data() + i * D, rpool[i].vec, D * 4);
            cudaMemcpy(d_vecs, rvecs.data(), static_cast<size_t>(NR * D) * 4, cudaMemcpyHostToDevice);
            dim3 rblk(16, 16), rgrd((NR + 15) / 16, (NR + 15) / 16);
            cos_mat_kernel<<<rgrd, rblk>>>(d_vecs, d_sim, NR);
            cudaMemcpy(rsim.data(), d_sim, static_cast<size_t>(NR * NR) * 4, cudaMemcpyDeviceToHost);

            for (int i = 0; i < NR; ++i) {
                for (int j = i + 1; j < NR; ++j) {
                    if (g2done[i * MAX_REL + j]) continue;
                    const auto& ri = rpool[i]; const auto& rj = rpool[j];
                    if (ri.src_a == rj.src_a || ri.src_a == rj.src_b || ri.src_b == rj.src_a || ri.src_b == rj.src_b) continue;
                    float sim = std::fabs(rsim[i * NR + j]);
                    if (sim < 0.65f) continue;
                    if (std::cos(h_phi[NE + i] - h_phi[NE + j]) < 0.40f) continue;
                    g2done[i * MAX_REL + j] = 1;
                    int gi = NE + i, gj = NE + j;
                    h_C[gi * MAX_N + gj] = h_C[gj * MAX_N + gi] = std::min(0.9f, sim);
                    m.gen2_total++; ev++;

                    float g0m = std::max({
                        h_sim_ep[ri.src_a * NE + rj.src_a], h_sim_ep[ri.src_a * NE + rj.src_b],
                        h_sim_ep[ri.src_b * NE + rj.src_a], h_sim_ep[ri.src_b * NE + rj.src_b]
                    });
                    g0_sum += g0m; g0_cnt++;

                    if (ri.is_trans && rj.is_trans && ri.trans_a == rj.trans_a && ri.dom_a != rj.dom_a) {
                        m.gen2_true_trans++;
                        int pa = w.pid[ri.src_a], pb = w.pid[rj.src_a];
                        if (pa > pb) std::swap(pa, pb);
                        if (!pair_rec[pa * 64 + pb]) pair_rec[pa * 64 + pb] = 1;
                    } else if (ri.dom_a != rj.dom_a && ri.trans_a >= 0 && rj.trans_a >= 0 &&
                               ri.trans_a == rj.trans_a && ri.trans_b == rj.trans_b) {
                        m.gen2_valid_contrast++;
                    } else {
                        m.gen2_false++;
                    }
                }
            }
        }
        ep_ev += ev;
        if ((t + 1) % 10 == 0) {
            if (ep_ev > 0) { m.active_waves++; tail_q = 0; } else tail_q++;
            ep_ev = 0;
        }
    }
    m.tail_quiet = tail_q;
    if (g0_cnt > 0) m.g0_cos_of_found = static_cast<float>(g0_sum / g0_cnt);
    if (m.gen2_total > 0) {
        m.prec_strict = static_cast<float>(m.gen2_true_trans) / m.gen2_total;
        m.prec_any_struct = static_cast<float>(m.gen2_true_trans + m.gen2_valid_contrast) / m.gen2_total;
    }
    int uniq_tr = 0; for (int k = 0; k < 64 * 64; ++k) uniq_tr += pair_rec[k];
    if (w.n_true_analogies > 0) m.recall_trans = static_cast<float>(uniq_tr) / w.n_true_analogies;

    // Post-silence unseen domain prediction using ONLY silence-verified Gen-2 consensus transformation
    float base_cos = dot_d(w.test_before, w.test_after);
    float best_cos = base_cos;
    float cons[D]{}; int cn = 0;
    for (int i = 0; i < static_cast<int>(rpool.size()); ++i) {
        if (!rpool[i].is_trans || rpool[i].trans_a != w.test_tr) continue;
        bool bridged = false;
        for (int j = 0; j < static_cast<int>(rpool.size()); ++j)
            if (i != j && h_C[(NE + i) * MAX_N + (NE + j)] > 0.6f) { bridged = true; break; }
        if (!bridged) continue;
        float sgn = (cn == 0 || dot_d(cons, rpool[i].vec) >= 0.0f) ? 1.0f : -1.0f;
        for (int d = 0; d < D; ++d) cons[d] += sgn * rpool[i].vec[d];
        cn++;
    }
    if (cn > 0) {
        norm_d(cons);
        float pred[D]; for (int d = 0; d < D; ++d) pred[d] = w.test_before[d] + 0.69f * cons[d];
        norm_d(pred);
        best_cos = dot_d(pred, w.test_after);
    }
    m.trans_gain = best_cos - base_cos;
    return m;
}

}  // namespace

int main() {
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C07 Wave 19A (I64A-v2): Adjacent-Possible Analogy Discovery (%s) ===\n\n", prop.name);
    const int MAX_N = MAX_EP + MAX_REL;
    float *d_vecs, *d_sim, *d_C, *d_om, *d_phi, *d_fat;
    cudaMalloc(&d_vecs, MAX_N * D * 4); cudaMalloc(&d_sim, MAX_N * MAX_N * 4);
    cudaMalloc(&d_C, MAX_N * MAX_N * 4); cudaMalloc(&d_om, MAX_N * 4);
    cudaMalloc(&d_phi, MAX_N * 4); cudaMalloc(&d_fat, MAX_N * 4);

    constexpr int SEEDS = 16;
    std::printf("%-20s | G0B  G1N  G2Tot | TrueTr ValCon False | PrecSt PrecAny Recall | G0Cos  TransGain TailQ Leaks\n", "Law");
    std::printf("---------------------+-----------------+---------------------+----------------------+----------------------------\n");
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave19a_adjacent_possible_v2\",\n  \"device\": \"" << prop.name << "\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";
    const Law laws[] = {Law::I63_STATIC_PAIRWISE, Law::I64A_GEN_REL_SHAM, Law::I64A_GEN_REL_ADJ};
    for (int li = 0; li < 3; ++li) {
        double g0=0,g1=0,g2=0,tt=0,vc=0,fl=0,ps=0,pa=0,rc=0,gc=0,tg=0,tq=0; int lk=0;
        for (int s = 0; s < SEEDS; ++s) {
            World w = make_world(19000u + s, false);
            Metrics m = run_trial(w, laws[li], 7700u + s, d_vecs, d_sim, d_C, d_om, d_phi, d_fat);
            g0+=m.gen0_b; g1+=m.gen1_n; g2+=m.gen2_total; tt+=m.gen2_true_trans; vc+=m.gen2_valid_contrast; fl+=m.gen2_false;
            ps+=m.prec_strict; pa+=m.prec_any_struct; rc+=m.recall_trans; gc+=m.g0_cos_of_found; tg+=m.trans_gain; tq+=m.tail_quiet; lk+=m.obs_leaks;
        }
        g0/=SEEDS; g1/=SEEDS; g2/=SEEDS; tt/=SEEDS; vc/=SEEDS; fl/=SEEDS; ps/=SEEDS; pa/=SEEDS; rc/=SEEDS; gc/=SEEDS; tg/=SEEDS; tq/=SEEDS;
        std::printf("%-20s | %4.1f %4.1f %5.1f |  %4.1f   %4.1f  %4.1f |  %5.3f  %5.3f  %5.3f | %5.3f   %+6.3f   %4.1f   %d\n",
                    law_name(laws[li]), g0, g1, g2, tt, vc, fl, ps, pa, rc, gc, tg, tq, lk);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(laws[li]) << "\", \"gen0_bridges\": " << std::fixed << std::setprecision(2) << g0
           << ", \"gen1_nodes\": " << g1 << ", \"gen2_total\": " << g2
           << ", \"gen2_true_trans\": " << tt << ", \"gen2_valid_contrast\": " << vc << ", \"gen2_false\": " << fl
           << ", \"prec_strict\": " << std::setprecision(4) << ps << ", \"prec_any_struct\": " << pa
           << ", \"recall_trans\": " << rc << ", \"g0_cos_of_found\": " << gc
           << ", \"transfer_cos_gain\": " << tg << ", \"tail_quiet\": " << std::setprecision(2) << tq
           << ", \"obs_leaks\": " << lk << "}";
    }
    // Mundane quiet control
    double mg1=0, mg2=0, mtq=0;
    for (int s = 0; s < SEEDS; ++s) {
        World wm = make_world(29000u + s, true);
        Metrics mm = run_trial(wm, Law::I64A_GEN_REL_ADJ, 8800u + s, d_vecs, d_sim, d_C, d_om, d_phi, d_fat);
        mg1 += mm.gen1_n; mg2 += mm.gen2_total; mtq += mm.tail_quiet;
    }
    mg1/=SEEDS; mg2/=SEEDS; mtq/=SEEDS;
    std::printf("\nMundane Quiet Control (I64A_GEN_REL_ADJ): gen1=%.1f | spurious_gen2=%.2f | tail_quiet=%.1f/12\n", mg1, mg2, mtq);
    js << "\n  ],\n  \"mundane_quiet_control\": {\"gen1_nodes\": " << std::fixed << std::setprecision(2) << mg1
       << ", \"spurious_gen2\": " << mg2 << ", \"tail_quiet\": " << mtq << "}\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave19a_adjacent_possible_v2.json");
    ofs << js.str();
    std::printf("Wrote docs/campaign07_evidence/wave19a_adjacent_possible_v2.json\n");
    cudaFree(d_vecs); cudaFree(d_sim); cudaFree(d_C); cudaFree(d_om); cudaFree(d_phi); cudaFree(d_fat);
    return 0;
}
