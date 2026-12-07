#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace so07_traj {

using exp0012::PersistentPool;
using exp0012::Rng;

// ============================================================================
// SO-07 Phase 2: Falsifiable Dynamical Inheritance ("Shape of Thought") Probe
// Compares at matched data / dose / edge budget:
//   - ORDERED_TEACHER_TRAJ (RKD turning-angle + lagged transition prior)
//   - SHUFFLED_TEACHER_TRAJ (exact same marginal vectors, temporally shuffled)
//   - STATIC_GEOM (pairwise static similarity prior only)
//   - SC_INNATE_SELF_STAB (Laje & Buonomano 2013: reinforce SC's own motifs)
//   - MATCHED_RANDOM (matched-dose random modulation)
// Teacher is 100% withdrawn before few-shot novel relation family evaluation.
// ============================================================================

struct TrajDataset {
    int32_t n_seq = 0;
    int32_t n_steps = 0;
    int32_t dim = 0;
    std::vector<float> ordered;  // n_seq * n_steps * dim
    std::vector<float> shuffled; // n_seq * n_steps * dim
    std::vector<uint8_t> is_edu; // n_seq

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&n_seq), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&n_steps), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        if (!ifs || n_seq <= 0 || n_steps <= 0 || dim <= 0) return false;
        size_t tot = static_cast<size_t>(n_seq) * n_steps * dim;
        ordered.resize(tot);
        shuffled.resize(tot);
        is_edu.resize(n_seq);
        ifs.read(reinterpret_cast<char*>(ordered.data()), tot * sizeof(float));
        ifs.read(reinterpret_cast<char*>(shuffled.data()), tot * sizeof(float));
        ifs.read(reinterpret_cast<char*>(is_edu.data()), n_seq * sizeof(uint8_t));
        return static_cast<bool>(ifs);
    }

    const float* get_ord(int seq, int step) const {
        return &ordered[(static_cast<size_t>(seq) * n_steps + step) * dim];
    }
    const float* get_shuf(int seq, int step) const {
        return &shuffled[(static_cast<size_t>(seq) * n_steps + step) * dim];
    }
};

enum class TrajArm {
    ORDERED_TEACHER_TRAJ = 0,
    SHUFFLED_TEACHER_TRAJ,
    STATIC_GEOM,
    SC_INNATE_SELF_STAB,
    MATCHED_RANDOM,
    NUM_ARMS
};

static const char* arm_name(TrajArm a) {
    switch (a) {
        case TrajArm::ORDERED_TEACHER_TRAJ: return "ORDERED_TEACHER_TRAJ";
        case TrajArm::SHUFFLED_TEACHER_TRAJ: return "SHUFFLED_TEACHER_TRAJ";
        case TrajArm::STATIC_GEOM: return "STATIC_GEOM";
        case TrajArm::SC_INNATE_SELF_STAB: return "SC_INNATE_SELF_STAB";
        case TrajArm::MATCHED_RANDOM: return "MATCHED_RANDOM";
        default: return "UNKNOWN";
    }
}

struct Medium {
    uint32_t w_pa = 64;
    uint32_t h_pa = 32;
    uint32_t n_pa = 2048;
    uint32_t k_rec = 128;
    uint32_t kwta_k = 192;
    int32_t dim = 1024;

    std::vector<float> W_sens;
    std::vector<float> drive;

    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n;

    uint64_t idle_sw = 0;
    bool finite_ok = true;

    void init(const TrajDataset& ds, PersistentPool& pool, uint64_t seed) {
        dim = ds.dim;
        idle_sw = 0;
        finite_ok = true;
        Rng rng(seed + 11);

        W_sens.resize(static_cast<size_t>(n_pa) * dim);
        for (uint32_t i = 0; i < n_pa; ++i) {
            float* w = &W_sens[static_cast<size_t>(i) * dim];
            double n2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                w[d] = v;
                n2 += v * v;
            }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int32_t d = 0; d < dim; ++d) w[d] *= inv;
        }

        // Unsupervised k-WTA adaptation on unordered education vectors (identical for all arms)
        std::vector<const float*> edu_vecs;
        for (int s = 0; s < ds.n_seq; ++s) {
            if (!ds.is_edu[s]) continue;
            for (int t = 0; t < ds.n_steps; ++t) edu_vecs.push_back(ds.get_ord(s, t));
        }
        std::vector<float> dots(n_pa);
        std::vector<uint32_t> idx(n_pa);
        for (int ep = 0; ep < 4; ++ep) {
            float eta = 0.10f * (1.0f - 0.5f * ep / 4.0f);
            for (const float* x : edu_vecs) {
                pool.parallel_for(n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                    for (uint32_t i = lo; i < hi; ++i) {
                        const float* w = &W_sens[static_cast<size_t>(i) * dim];
                        float d = 0.0f;
                        for (int32_t k = 0; k < dim; ++k) d += w[k] * x[k];
                        dots[i] = d;
                    }
                });
                std::iota(idx.begin(), idx.end(), 0u);
                std::nth_element(idx.begin(), idx.begin() + kwta_k, idx.end(),
                                 [&](uint32_t a, uint32_t b) { return dots[a] > dots[b]; });
                for (uint32_t r = 0; r < kwta_k; ++r) {
                    float* w = &W_sens[static_cast<size_t>(idx[r]) * dim];
                    double n2 = 0.0;
                    for (int32_t k = 0; k < dim; ++k) { w[k] += eta * x[k]; n2 += w[k] * w[k]; }
                    float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
                    for (int32_t k = 0; k < dim; ++k) w[k] *= inv;
                }
            }
        }

        drive.assign(n_pa, 0.0f);
        pa_rec_src.resize(static_cast<size_t>(n_pa) * k_rec);
        pa_rec_w.assign(static_cast<size_t>(n_pa) * k_rec, 0.001f);
        pa_rec_w_cons.assign(static_cast<size_t>(n_pa) * k_rec, 0.001f);
        pa_rec_w_fast.assign(static_cast<size_t>(n_pa) * k_rec, 0.0f);
        for (uint32_t i = 0; i < n_pa; ++i) {
            for (uint32_t k = 0; k < k_rec; ++k) {
                uint32_t j = rng.next_u32() % n_pa;
                if (j == i) j = (j + 1) % n_pa;
                pa_rec_src[static_cast<size_t>(i) * k_rec + k] = j;
            }
        }

        pa_a.assign(n_pa, 0.0f);
        pa_q.assign(n_pa, 0.0f);
        pa_efast.assign(n_pa, 0.0f);
        pa_eslow.assign(n_pa, 0.0f);
        pa_xstp.assign(n_pa, 1.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast;
        pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
    }

    void project(const float* x, std::vector<float>& out, PersistentPool& pool) const {
        std::vector<float> dots(n_pa);
        pool.parallel_for(n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                const float* w = &W_sens[static_cast<size_t>(i) * dim];
                float d = 0.0f;
                for (int32_t k = 0; k < dim; ++k) d += w[k] * x[k];
                dots[i] = d;
            }
        });
        std::vector<uint32_t> idx(n_pa);
        std::iota(idx.begin(), idx.end(), 0u);
        std::nth_element(idx.begin(), idx.begin() + kwta_k, idx.end(),
                         [&](uint32_t a, uint32_t b) { return dots[a] > dots[b]; });
        float kth = dots[idx[kwta_k - 1]];
        out.assign(n_pa, 0.0f);
        for (uint32_t r = 0; r < kwta_k; ++r) {
            uint32_t i = idx[r];
            out[i] = 1.90f * std::max(0.0f, dots[i] - 0.5f * kth);
        }
    }

    void reset_activity() {
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f);
        std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
    }

    void step(const float* sens_vec, float plast_mod, bool allow_plast, bool is_idle, PersistentPool& pool) {
        if (sens_vec) project(sens_vec, drive, pool);
        else std::fill(drive.begin(), drive.end(), 0.0f);

        if (is_idle && allow_plast) ++idle_sw;

        double sum_a = 0.0;
        for (uint32_t i = 0; i < n_pa; ++i) sum_a += pa_a[i];
        float inh = 8.40f * static_cast<float>(sum_a / n_pa);

        pool.parallel_for(n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                uint32_t x = i % w_pa, y = i / w_pa;
                float loc = pa_a[y * w_pa + ((x + 1) % w_pa)]
                          + pa_a[y * w_pa + ((x + w_pa - 1) % w_pa)]
                          + pa_a[((y + 1) % h_pa) * w_pa + x]
                          + pa_a[((y + h_pa - 1) % h_pa) * w_pa + x];
                loc *= 0.25f * 0.90f;

                float rec = 0.0f;
                size_t base = static_cast<size_t>(i) * k_rec;
                for (uint32_t k = 0; k < k_rec; ++k) {
                    uint32_t j = pa_rec_src[base + k];
                    float aj = pa_a[j];
                    if (aj > 0.0f) rec += pa_rec_w[base + k] * aj * pa_xstp[j];
                }
                rec *= 2.40f;

                float net = drive[i] + 0.60f * pa_a[i] + loc + rec - inh - 0.40f * pa_q[i];
                float a_new = std::max(0.0f, (net - 0.16f) / (1.0f + 0.65f * std::max(0.0f, net)));
                if (a_new > 1.5f) a_new = 1.5f;

                float q_new = std::clamp(pa_q[i] + 0.06f * std::max(0.0f, a_new - 0.12f) - 0.015f * pa_q[i], 0.0f, 1.0f);
                float x_new = std::clamp(pa_xstp[i] + 0.012f * (1.0f - pa_xstp[i]) - 0.14f * pa_xstp[i] * a_new, 0.05f, 1.0f);
                float act = std::max(0.0f, a_new - 0.13f);
                float ef_new = 0.925f * pa_efast[i] + 0.35f * act;
                float es_new = std::max(0.10f * act, 0.980f * pa_eslow[i] + 0.15f * act);

                pa_a_n[i] = a_new;
                pa_q_n[i] = q_new;
                pa_xstp_n[i] = x_new;
                pa_efast_n[i] = ef_new;
                pa_eslow_n[i] = es_new;
            }
        });

        std::swap(pa_a, pa_a_n);
        std::swap(pa_q, pa_q_n);
        std::swap(pa_xstp, pa_xstp_n);
        std::swap(pa_efast, pa_efast_n);
        std::swap(pa_eslow, pa_eslow_n);

        if (allow_plast) {
            pool.parallel_for(n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    float post_a = pa_a[i];
                    size_t base = static_cast<size_t>(i) * k_rec;
                    float sum_fast = 0.0f, sum_cons = 0.0f;
                    for (uint32_t k = 0; k < k_rec; ++k) {
                        uint32_t j = pa_rec_src[base + k];
                        float wf = pa_rec_w_fast[base + k];
                        float wc = pa_rec_w_cons[base + k];
                        if (post_a > 0.21f) {
                            float post_exc = post_a - 0.21f;
                            float w_tot = wf + wc;
                            if (pa_a[j] >= 0.13f) {
                                wf += plast_mod * 0.20f * (pa_a[j] - 0.13f) * post_exc * std::max(0.0f, 0.035f - w_tot);
                            } else {
                                float ef = pa_efast[j];
                                float es = std::max(0.0f, pa_eslow[j] - 0.10f);
                                if (ef > 0.08f) wf += plast_mod * 7.50f * ef * post_exc * std::max(0.0f, 0.25f - w_tot);
                                if (es > 0.0f)  wf += plast_mod * 3.00f * es * post_exc * std::max(0.0f, 0.25f - w_tot);
                            }
                            if (w_tot < 0.026f) wf -= 0.015f * post_exc * wf;
                        }
                        wf = std::clamp(wf * (1.0f - 0.00005f), 0.0f, 0.25f);
                        if (wf > 0.026f) wc = std::min(0.14f, wc + 0.035f * (wf - 0.026f));
                        pa_rec_w_fast[base + k] = wf;
                        pa_rec_w_cons[base + k] = wc;
                        sum_fast += wf;
                        sum_cons += wc;
                    }
                    if (sum_fast > 1.15f) {
                        float s = 1.15f / sum_fast;
                        for (uint32_t k = 0; k < k_rec; ++k) pa_rec_w_fast[base + k] *= s;
                    }
                    if (sum_cons > 2.40f) {
                        float s = 2.40f / sum_cons;
                        for (uint32_t k = 0; k < k_rec; ++k) pa_rec_w_cons[base + k] *= s;
                    }
                    for (uint32_t k = 0; k < k_rec; ++k) {
                        pa_rec_w[base + k] = std::min(0.25f, pa_rec_w_cons[base + k] + pa_rec_w_fast[base + k]);
                    }
                }
            });
        }

        for (uint32_t i = 0; i < n_pa; ++i) {
            if (!std::isfinite(pa_a[i])) { finite_ok = false; break; }
        }
    }
};

static float cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / (std::sqrt(std::max(1e-12, na)) * std::sqrt(std::max(1e-12, nb))));
}

// Compute RKD turning-angle coherence at step t of a trajectory
static float rkd_step_mod(const TrajDataset& ds, int seq, int t, bool shuffled) {
    auto get = [&](int s, int k) { return shuffled ? ds.get_shuf(s, k) : ds.get_ord(s, k); };
    if (t < 2) return 1.0f;
    const float* h0 = get(seq, t - 2);
    const float* h1 = get(seq, t - 1);
    const float* h2 = get(seq, t);
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int d = 0; d < ds.dim; ++d) {
        float d1 = h1[d] - h0[d];
        float d2 = h2[d] - h1[d];
        dot += d1 * d2;
        n1 += d1 * d1;
        n2 += d2 * d2;
    }
    float cos_turn = static_cast<float>(dot / (std::sqrt(std::max(1e-12, n1)) * std::sqrt(std::max(1e-12, n2))));
    return std::clamp(1.0f + 0.45f * cos_turn, 0.5f, 1.5f);
}

static float static_geom_mod(const TrajDataset& ds, int seq, int t) {
    if (t < 1) return 1.0f;
    const float* h1 = ds.get_ord(seq, t - 1);
    const float* h2 = ds.get_ord(seq, t);
    double dot = 0.0;
    for (int d = 0; d < ds.dim; ++d) dot += h1[d] * h2[d];
    return std::clamp(1.0f + 0.45f * static_cast<float>(dot), 0.5f, 1.5f);
}

struct TrajMetrics {
    double novel_synth_acc = 0.0; // Few-shot novel family A -> silent C synthesis accuracy (6-way)
    double novel_c_cos = 0.0;     // Mean cosine similarity to target C during silent synthesis
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static TrajMetrics run_arm(TrajArm arm, uint64_t seed, const TrajDataset& ds, PersistentPool& pool) {
    Medium med;
    med.init(ds, pool, seed);
    Rng rng(seed + 555);

    std::vector<int> edu_seqs, novel_seqs;
    for (int s = 0; s < ds.n_seq; ++s) {
        if (ds.is_edu[s]) edu_seqs.push_back(s);
        else novel_seqs.push_back(s);
    }

    // Phase A: Education on 12 education sequences (6 epochs, matched data/dose/edge budget)
    for (int ep = 0; ep < 6; ++ep) {
        for (int s : edu_seqs) {
            med.reset_activity();
            for (int t = 0; t < ds.n_steps; ++t) {
                const float* vec = (arm == TrajArm::SHUFFLED_TEACHER_TRAJ) ? ds.get_shuf(s, t) : ds.get_ord(s, t);
                float mod = 1.0f;
                if (arm == TrajArm::ORDERED_TEACHER_TRAJ) {
                    mod = rkd_step_mod(ds, s, t, false);
                } else if (arm == TrajArm::SHUFFLED_TEACHER_TRAJ) {
                    mod = rkd_step_mod(ds, s, t, true);
                } else if (arm == TrajArm::STATIC_GEOM) {
                    mod = static_geom_mod(ds, s, t);
                } else if (arm == TrajArm::SC_INNATE_SELF_STAB) {
                    // Laje & Buonomano: reinforce SC's own productive activity stability
                    double act_norm = 0.0;
                    for (uint32_t i = 0; i < med.n_pa; ++i) act_norm += med.pa_a[i];
                    mod = std::clamp(0.85f + 0.002f * static_cast<float>(act_norm), 0.7f, 1.4f);
                } else {
                    mod = rng.uniform_f(0.65f, 1.35f);
                }
                for (int k = 0; k < 2; ++k) med.step(vec, mod, true, false, pool);
            }
            for (int k = 0; k < 6; ++k) med.step(nullptr, 1.0f, true, true, pool);
        }
    }

    // Phase B: COMPLETE TEACHER WITHDRAWAL — Few-shot novel relation families (3 exposures of A->B->C)
    // Pure local online plasticity (plast_mod = 1.0f, zero teacher prior)
    for (int rep = 0; rep < 3; ++rep) {
        for (int s : novel_seqs) {
            med.reset_activity();
            const float* va = ds.get_ord(s, 0);
            const float* vb = ds.get_ord(s, 3);
            const float* vc = ds.get_ord(s, 7);
            for (int k = 0; k < 3; ++k) med.step(va, 1.0f, true, false, pool);
            for (int k = 0; k < 2; ++k) med.step(nullptr, 1.0f, true, false, pool);
            for (int k = 0; k < 3; ++k) med.step(vb, 1.0f, true, false, pool);
            for (int k = 0; k < 2; ++k) med.step(nullptr, 1.0f, true, false, pool);
            for (int k = 0; k < 3; ++k) med.step(vc, 1.0f, true, false, pool);
            for (int k = 0; k < 6; ++k) med.step(nullptr, 1.0f, true, true, pool);
        }
    }

    // Build target prototypes in L_assoc for the 6 novel C states (step 7)
    std::vector<std::vector<float>> c_protos(novel_seqs.size());
    for (size_t ni = 0; ni < novel_seqs.size(); ++ni) {
        med.project(ds.get_ord(novel_seqs[ni], 7), c_protos[ni], pool);
    }

    // Test silent synthesis: cue A (step 0) -> silence -> 6-way accuracy on target C
    int correct = 0;
    double sum_cos = 0.0;
    for (size_t ni = 0; ni < novel_seqs.size(); ++ni) {
        med.reset_activity();
        const float* va = ds.get_ord(novel_seqs[ni], 0);
        for (int k = 0; k < 3; ++k) med.step(va, 1.0f, false, false, pool);
        std::vector<double> scores(novel_seqs.size(), 0.0);
        for (int t = 0; t < 16; ++t) {
            med.step(nullptr, 1.0f, false, false, pool);
            for (size_t cj = 0; cj < novel_seqs.size(); ++cj) {
                scores[cj] += cosine_vec(med.pa_a, c_protos[cj]);
            }
        }
        size_t best_j = 0;
        for (size_t cj = 1; cj < novel_seqs.size(); ++cj) {
            if (scores[cj] > scores[best_j]) best_j = cj;
        }
        if (best_j == ni) ++correct;
        sum_cos += scores[ni] / 16.0;
    }

    TrajMetrics out;
    out.novel_synth_acc = static_cast<double>(correct) / std::max<size_t>(1, novel_seqs.size());
    out.novel_c_cos = sum_cos / std::max<size_t>(1, novel_seqs.size());
    out.idle_sw = med.idle_sw;
    out.finite_audit = med.finite_ok;
    return out;
}

} // namespace so07_traj

int main(int argc, char** argv) {
    using namespace so07_traj;
    std::string cache_bin = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO07/traj_cache/qwen_traj_cache.bin";
    std::string out_json = "";
    std::vector<uint64_t> roots = {17001, 17002, 17003, 17004};
    int threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cache-bin" && i + 1 < argc) cache_bin = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--roots" && i + 1 < argc) {
            roots.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) roots.push_back(std::stoull(tok));
            }
        }
    }

    TrajDataset ds;
    if (!ds.load(cache_bin)) {
        std::cerr << "Failed to load trajectory cache from " << cache_bin << "\n";
        return 1;
    }

    PersistentPool pool(threads);
    auto t0 = std::chrono::steady_clock::now();

    std::ostringstream json;
    json << std::fixed << std::setprecision(4);
    json << "{\n  \"experiment\": \"SO07_PHASE2_DYNAMICAL_INHERIT\",\n  \"per_seed\": [\n";
    bool all_finite = true;
    for (size_t ri = 0; ri < roots.size(); ++ri) {
        uint64_t root = roots[ri];
        json << "    {\n      \"seed\": " << root << ",\n      \"arms\": {\n";
        for (int ai = 0; ai < static_cast<int>(TrajArm::NUM_ARMS); ++ai) {
            TrajArm arm = static_cast<TrajArm>(ai);
            TrajMetrics m = run_arm(arm, root, ds, pool);
            if (!m.finite_audit) all_finite = false;
            json << "        \"" << arm_name(arm) << "\": {"
                 << "\"novel_synth_acc\": " << m.novel_synth_acc
                 << ", \"novel_c_cos\": " << m.novel_c_cos
                 << ", \"idle_sw\": " << m.idle_sw
                 << ", \"finite_audit\": " << (m.finite_audit ? "true" : "false")
                 << "}" << (ai + 1 < static_cast<int>(TrajArm::NUM_ARMS) ? "," : "") << "\n";
        }
        json << "      }\n    }" << (ri + 1 < roots.size() ? "," : "") << "\n";
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json << "  ],\n"
         << "  \"finite_audit\": " << (all_finite ? "true" : "false") << ",\n"
         << "  \"commit_sha\": \"worktree\",\n"
         << "  \"wall_s\": " << wall_s << "\n}\n";

    std::string result = json.str();
    std::cout << result;
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << result;
    }
    return all_finite ? 0 : 2;
}
