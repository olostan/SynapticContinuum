// SynapticContinuum V4 — Campaign 11 Wave 4B (I110):
// Recursive Depth-2 Reflective Chain in Pure Silence:
//   "Can an internal resolution (Pass 1: discovering c1* and mutually transforming Ta/Tb)
//    unlock a SECOND deeper internal conflict (Pass 2: discovering c2* inside Ta') that was
//    mathematically invisible before Pass 1 — with ZERO new external observations?"
//
// World 1 (DEPTH2_HIERARCHICAL_CONFLICT, n=32, D=64):
//   - When c1 < 0: dy = -v_cue * u_base
//   - When c1 > 0 AND c2 > 0: dy = +v_cue * u_a1
//   - When c1 > 0 AND c2 < 0: dy = +v_cue * u_a2  (where u_a2 = -u_a1, orthogonal to u_base!)
//   Notice: on the full archive, c2 has ZERO marginal correlation with dy if averaged across c1,
//   and even inside c1>0, u_a1 vs u_a2 cancel unless Pass 1 first isolates the c1>0 branch!
//
// World 2 (DEPTH1_ONLY_CONTROL): Only c1 conflict exists (no c2!) -> Pass 2 MUST abstain (0% FP)!
// World 3 (NOISY_TV_NULL): Pure noise -> Pass 1 & Pass 2 MUST both abstain (0% FP)!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

inline float dot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
inline float norm2(const float* a) { return std::sqrt(std::max(1e-12f, dot(a, a))); }
inline void normalize(float* a) {
    float inv = 1.0f / norm2(a);
    for (int i = 0; i < D; ++i) a[i] *= inv;
}
inline float cos_sim(const float* a, const float* b) {
    float na = std::sqrt(dot(a, a)), nb = std::sqrt(dot(b, b));
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot(a, b) / (na * nb);
}

struct Trans {
    float x[D];
    float dy[D];
    int   branch; // 0: c1<0, 1: c1>0 & c2>0, 2: c1>0 & c2<0 (eval only!)
};

struct Op {
    float v[D]{};
    float u[D]{};
    float sigma = 0.0f;
};

Op extract_top(const std::vector<Trans>& data) {
    float M[D][D]{};
    const float invN = 1.0f / static_cast<float>(std::max<size_t>(1, data.size()));
    for (const auto& tr : data)
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                M[i][j] += tr.dy[i] * tr.x[j] * invN;
    Op op{};
    for (int d = 0; d < D; ++d) op.v[d] = (d % 2 == 0) ? 1.0f : -0.5f;
    normalize(op.v);
    for (int it = 0; it < 25; ++it) {
        for (int i = 0; i < D; ++i) op.u[i] = dot(M[i], op.v);
        float nu = norm2(op.u);
        if (nu < 1e-8f) break;
        for (int i = 0; i < D; ++i) op.u[i] /= nu;
        for (int j = 0; j < D; ++j) {
            float s = 0.0f;
            for (int i = 0; i < D; ++i) s += M[i][j] * op.u[i];
            op.v[j] = s;
        }
        op.sigma = norm2(op.v);
        if (op.sigma < 1e-8f) break;
        for (int j = 0; j < D; ++j) op.v[j] /= op.sigma;
    }
    return op;
}

inline void eval_op(const Op& op, const float* x, float* out) {
    float coeff = op.sigma * dot(op.v, x);
    for (int d = 0; d < D; ++d) out[d] = coeff * op.u[d];
}

// Generic I104 Archive Self-Inquiry on (Ta, Tb) over a subset of archive items
bool i104_discover_sep(const Op& Ta, const Op& Tb, const std::vector<Trans>& sub,
                       const std::vector<std::vector<float>>& forbid_axes,
                       float c_out[D], float& t_oof_out) {
    const size_t N = sub.size();
    if (N < 32) { t_oof_out = 0.0f; return false; }

    std::vector<float> sp(N, 0.0f);
    float sum_dis = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        float pa[D], pb[D], diff[D], err[D];
        eval_op(Ta, sub[i].x, pa);
        eval_op(Tb, sub[i].x, pb);
        for (int d = 0; d < D; ++d) {
            diff[d] = pa[d] - pb[d];
            err[d]  = sub[i].dy[d] - 0.5f * (pa[d] + pb[d]);
        }
        float dm = norm2(diff);
        float pm = std::max(1e-6f, 0.5f * (norm2(pa) + norm2(pb)));
        sum_dis += dm / pm;
        if (dm > 1e-4f) sp[i] = dot(err, diff) / dm;
    }
    if (sum_dis / N < 0.40f) { t_oof_out = 0.0f; return false; }

    auto proj_perp = [&](const float* x, float* xp) {
        std::copy(x, x + D, xp);
        for (const auto& ax : forbid_axes) {
            float p = dot(xp, ax.data());
            for (int d = 0; d < D; ++d) xp[d] -= p * ax[d];
        }
    };

    float c_tr[D]{};
    for (size_t i = 0; i < N; i += 2) {
        float xp[D]; proj_perp(sub[i].x, xp);
        for (int d = 0; d < D; ++d) c_tr[d] += sp[i] * xp[d];
    }
    if (norm2(c_tr) < 1e-6f) { t_oof_out = 0.0f; return false; }
    normalize(c_tr);

    double sz = 0, sz2 = 0; int nte = 0;
    for (size_t i = 1; i < N; i += 2) {
        float xp[D]; proj_perp(sub[i].x, xp);
        double pr = static_cast<double>(dot(c_tr, xp)) * static_cast<double>(sp[i]);
        sz += pr; sz2 += pr * pr; ++nte;
    }
    double mz = sz / std::max(1, nte);
    double vz = std::max(1e-12, sz2 / std::max(1, nte) - mz * mz);
    t_oof_out = static_cast<float>(mz / std::sqrt(vz / std::max(1, nte)));
    if (t_oof_out >= 3.2f) {
        float c_full[D]{};
        for (size_t i = 0; i < N; ++i) {
            float xp[D]; proj_perp(sub[i].x, xp);
            for (int d = 0; d < D; ++d) c_full[d] += sp[i] * xp[d];
        }
        normalize(c_full);
        std::copy(c_full, c_full + D, c_out);
        return true;
    }
    return false;
}

struct ChainStats {
    double pass1_rate = 0, pass2_rate = 0;
    double c1_cos = 0, c2_cos = 0;
    double d2_cos = 0, d1_only_cos = 0, flat_avg_cos = 0, d2_branch_cos = 0, d1_branch_cos = 0;
};

} // namespace

int main() {
    const int N_SEEDS = 32;
    const char* wnames[3] = {
        "W1_DEPTH2_HIERARCHICAL",
        "W2_DEPTH1_ONLY_CTRL",
        "W3_NOISY_TV_NULL"
    };
    std::printf("=== Campaign 11 Wave 4B (I110): Recursive Depth-2 Reflective Chain in Pure Silence (n=%d, D=%d) ===\n",
                N_SEEDS, D);

    ChainStats cs[3]{};

    for (int wi = 0; wi < 3; ++wi) {
        for (int seed = 0; seed < N_SEEDS; ++seed) {
            std::mt19937 rng(111000u + wi * 1000u + seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);

            std::vector<std::vector<float>> B(6, std::vector<float>(D, 0.0f));
            for (int b = 0; b < 6; ++b) {
                for (int d = 0; d < D; ++d) B[b][d] = nd(rng);
                for (int j = 0; j < b; ++j) {
                    float p = dot(B[b].data(), B[j].data());
                    for (int d = 0; d < D; ++d) B[b][d] -= p * B[j][d];
                }
                normalize(B[b].data());
            }
            const float* v_cue  = B[0].data();
            const float* c1_ax  = B[1].data();
            const float* c2_ax  = B[2].data();
            const float* u_base = B[3].data();
            const float* u_sub  = B[4].data(); // orthogonal sub-conflict inside c1>0!

            auto gen = [&](int br) {
                Trans tr{}; tr.branch = br;
                float qc = nd(rng);
                float q1 = (br == 0 ? -1.0f : +1.0f) * (1.0f + 0.25f * std::fabs(nd(rng)));
                float q2 = (br == 1 ? +1.0f : (br == 2 ? -1.0f : (nd(rng) >= 0 ? +1.0f : -1.0f))) * (1.0f + 0.25f * std::fabs(nd(rng)));
                for (int d = 0; d < D; ++d) {
                    tr.x[d] = 0.18f * nd(rng) + qc * v_cue[d] + q1 * c1_ax[d] + q2 * c2_ax[d];
                    if (wi == 2) {
                        tr.dy[d] = 0.7f * nd(rng);
                    } else if (br == 0) {
                        tr.dy[d] = -1.2f * qc * u_base[d] + 0.10f * nd(rng);
                    } else if (wi == 1) {
                        // Depth-1 only: no c2 sub-conflict!
                        tr.dy[d] = +1.2f * qc * u_base[d] + 0.10f * nd(rng);
                    } else {
                        // Depth-2: c1>0 has +u_base AND sub-conflict +/- u_sub depending on c2!
                        float s2 = (br == 1) ? +1.0f : -1.0f;
                        tr.dy[d] = 0.9f * qc * u_base[d] + 1.1f * qc * s2 * u_sub[d] + 0.10f * nd(rng);
                    }
                }
                return tr;
            };

            std::vector<Trans> e0, e1_a, e1_b, arch, test_set;
            for (int i = 0; i < 100; ++i) { auto t = gen(0); e0.push_back(t); arch.push_back(t); }
            for (int i = 0; i < 60;  ++i) { auto t = gen(1); e1_a.push_back(t); arch.push_back(t); }
            for (int i = 0; i < 60;  ++i) { auto t = gen(2); e1_b.push_back(t); arch.push_back(t); }
            for (int i = 0; i < 90;  ++i) test_set.push_back(gen(i % 3));

            std::vector<Trans> e1_all = e1_a;
            e1_all.insert(e1_all.end(), e1_b.begin(), e1_b.end());

            Op T_neg = extract_top(e0);
            Op T_pos = extract_top(e1_all);
            if (wi == 2) {
                std::copy(v_cue, v_cue + D, T_neg.v); std::copy(u_base, u_base + D, T_neg.u); T_neg.sigma = 1.0f;
                std::copy(v_cue, v_cue + D, T_pos.v); for (int d = 0; d < D; ++d) T_pos.u[d] = -u_base[d]; T_pos.sigma = 1.0f;
            }

            // PASS 1 (Pure Silence): Discover c1* separating T_pos vs T_neg!
            float c1_est[D]{}, t1 = 0.0f;
            std::vector<std::vector<float>> forb1 = { std::vector<float>(T_pos.v, T_pos.v + D) };
            bool p1_ok = i104_discover_sep(T_pos, T_neg, arch, forb1, c1_est, t1);

            bool p2_ok = false;
            float c2_est[D]{}, t2 = 0.0f;
            Op T_a1{}, T_a2{};
            if (p1_ok) {
                cs[wi].pass1_rate += 1.0 / N_SEEDS;
                cs[wi].c1_cos += std::fabs(cos_sim(c1_est, c1_ax)) / N_SEEDS;

                // PASS 2 (Pure Silence, ZERO new observations!):
                // Partition archive into newly isolated T_pos branch (c1_est > 0), subtract T_pos,
                // and check if residual inside T_pos has a SECOND internal conflict!
                std::vector<Trans> sub_pos;
                for (const auto& tr : arch) {
                    if (dot(c1_est, tr.x) > 0.0f) {
                        Trans rt = tr;
                        float pp[D]; eval_op(T_pos, tr.x, pp);
                        for (int d = 0; d < D; ++d) rt.dy[d] -= pp[d];
                        sub_pos.push_back(rt);
                    }
                }
                // Check if sub_pos has structured residual conflict between its two sub-poles (unsupervised via top residual axis!)
                if (sub_pos.size() >= 48) {
                    // Find top residual axis r_ax in sub_pos
                    float r_ax[D]{};
                    for (int d = 0; d < D; ++d) r_ax[d] = (d % 3 == 0) ? 1.0f : -0.4f;
                    normalize(r_ax);
                    for (int it = 0; it < 20; ++it) {
                        float nxt[D]{};
                        for (const auto& tr : sub_pos) {
                            float pr = dot(tr.dy, r_ax);
                            for (int d = 0; d < D; ++d) nxt[d] += pr * tr.dy[d];
                        }
                        if (norm2(nxt) < 1e-7f) break;
                        normalize(nxt);
                        std::copy(nxt, nxt + D, r_ax);
                    }
                    // Split sub_pos by signed alignment of <v_cue, x> * <dy, r_ax> (breaks parity symmetry!)
                    std::vector<Trans> sp_a, sp_b;
                    for (const auto& tr : sub_pos) {
                        float prod = dot(T_pos.v, tr.x) * dot(tr.dy, r_ax);
                        if (prod >= 0.0f) sp_a.push_back(tr);
                        else              sp_b.push_back(tr);
                    }
                    if (sp_a.size() >= 16 && sp_b.size() >= 16) {
                        T_a1 = extract_top(sp_a);
                        T_a2 = extract_top(sp_b);
                        std::vector<std::vector<float>> forb2 = {
                            std::vector<float>(T_pos.v, T_pos.v + D),
                            std::vector<float>(c1_est, c1_est + D)
                        };
                        p2_ok = i104_discover_sep(T_a1, T_a2, sub_pos, forb2, c2_est, t2);
                    }
                }
            }
            if (p2_ok) {
                cs[wi].pass2_rate += 1.0 / N_SEEDS;
                cs[wi].c2_cos += std::fabs(cos_sim(c2_est, c2_ax)) / N_SEEDS;
            }

            // Evaluate on 90 unseen test samples
            double sc_d2 = 0, sc_d1 = 0, sc_avg = 0, sc_d2_b = 0, sc_d1_b = 0;
            int nb12 = 0;
            for (const auto& te : test_set) {
                float p_neg[D], p_pos[D], p_avg[D], p_d1[D], p_d2[D];
                eval_op(T_neg, te.x, p_neg);
                eval_op(T_pos, te.x, p_pos);
                for (int d = 0; d < D; ++d) p_avg[d] = 0.5f * (p_neg[d] + p_pos[d]);

                float g1 = p1_ok ? (1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, 3.5f * dot(c1_est, te.x)))))) : 0.5f;
                for (int d = 0; d < D; ++d) p_d1[d] = g1 * p_pos[d] + (1.0f - g1) * p_neg[d];

                std::copy(p_d1, p_d1 + D, p_d2);
                if (p2_ok) {
                    float g2 = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, 3.5f * dot(c2_est, te.x)))));
                    float pa1[D], pa2[D];
                    eval_op(T_a1, te.x, pa1); eval_op(T_a2, te.x, pa2);
                    for (int d = 0; d < D; ++d) p_d2[d] += g1 * (g2 * pa1[d] + (1.0f - g2) * pa2[d]);
                }
                sc_avg += cos_sim(p_avg, te.dy);
                sc_d1  += cos_sim(p_d1, te.dy);
                sc_d2  += cos_sim(p_d2, te.dy);
                if (te.branch == 1 || te.branch == 2) {
                    sc_d1_b += cos_sim(p_d1, te.dy);
                    sc_d2_b += cos_sim(p_d2, te.dy);
                    ++nb12;
                }
            }
            cs[wi].flat_avg_cos  += (sc_avg / test_set.size()) / N_SEEDS;
            cs[wi].d1_only_cos   += (sc_d1  / test_set.size()) / N_SEEDS;
            cs[wi].d2_cos        += (sc_d2  / test_set.size()) / N_SEEDS;
            cs[wi].d1_branch_cos += (sc_d1_b / std::max(1, nb12)) / N_SEEDS;
            cs[wi].d2_branch_cos += (sc_d2_b / std::max(1, nb12)) / N_SEEDS;
        }
        const auto& s = cs[wi];
        std::printf("  [%-22s] Pass1=%5.1f%% (c1Cos=%.4f) | Pass2=%5.1f%% (c2Cos=%.4f) | AllCos: Avg=%+.4f D1=%+.4f D2=%+.4f | SubBranch: D1=%+.4f -> D2=%+.4f\n",
                    wnames[wi], 100.0 * s.pass1_rate, s.c1_cos, 100.0 * s.pass2_rate, s.c2_cos,
                    s.flat_avg_cos, s.d1_only_cos, s.d2_cos, s.d1_branch_cos, s.d2_branch_cos);
    }

    std::ofstream jf("docs/campaign11_evidence/wave4b_i110_recursive_reflective_chain.json");
    jf << "{\n  \"experiment\": \"c11_wave4b_i110_recursive_reflective_chain\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"worlds\": [\n";
    for (int wi = 0; wi < 3; ++wi) {
        const auto& s = cs[wi];
        jf << "    {\"world\": \"" << wnames[wi] << "\", \"pass1_rate\": " << s.pass1_rate
           << ", \"c1_cos\": " << s.c1_cos << ", \"pass2_rate\": " << s.pass2_rate
           << ", \"c2_cos\": " << s.c2_cos << ", \"flat_avg_cos\": " << s.flat_avg_cos
           << ", \"d1_only_cos\": " << s.d1_only_cos << ", \"d2_cos\": " << s.d2_cos
           << ", \"d1_branch_cos\": " << s.d1_branch_cos << ", \"d2_branch_cos\": " << s.d2_branch_cos << "}"
           << (wi < 2 ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
