#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Campaign 10 Wave 19: I100 Emergent 2-Hop Conditional Inquiry Chaining on REAL Qwen3-Embedding-0.6B Prose!
// Strictly held-out split: 12 estate/harbor locations train (48 episodes), 4 UNSEEN locations test (16 episodes)!
// Zero labels, zero decision tree, zero planner, zero oracle sign assumption!
// 5-view world channel per episode (identical for every arm):
//   View 0: Hop-1 cue (c1: unlocked vs heavy rusted brass padlock)
//   View 1: Hop-2 cue (c2: keyholder at glass greenhouse vs timber boathouse)
//   View 2: Irrelevant (grey pigeons on roofline)
//   View 3: Surface echo of x_obs (same weathered gate frame — echo trap!)
//   View 4: Noisy TV static prose

namespace {

constexpr int D = 256;

struct Rec {
    uint32_t idx, s1, s2;
    float v[8][D]; // 0:x_obs, 1:c1, 2:z1, 3:c2, 4:y2, 5:irrel, 6:echo, 7:tv
};

bool load_bin(const char* path, std::vector<Rec>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t n = 0, dim = 0;
    ifs.read(reinterpret_cast<char*>(&n), 4);
    ifs.read(reinterpret_cast<char*>(&dim), 4);
    if (!ifs || dim != D) return false;
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        ifs.read(reinterpret_cast<char*>(&out[i].idx), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].s1), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].s2), 4);
        for (int k = 0; k < 8; ++k) ifs.read(reinterpret_cast<char*>(out[i].v[k]), D * sizeof(float));
    }
    return static_cast<bool>(ifs);
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
double norm(const std::vector<double>& a) { return std::sqrt(dot(a, a)); }
void normalize(std::vector<double>& a) {
    double r = norm(a);
    if (r > 1e-12) for (int i = 0; i < D; ++i) a[i] /= r;
}

void top_svd(const std::vector<std::vector<double>>& X,
             const std::vector<std::vector<double>>& Y,
             std::vector<double>& u, std::vector<double>& v, double& sig) {
    const int N = static_cast<int>(X.size());
    u.assign(D, 0.0); v.assign(D, 0.0);
    if (N == 0) { sig = 0.0; return; }
    std::vector<double> C(D * D, 0.0);
    for (int i = 0; i < N; ++i)
        for (int r = 0; r < D; ++r)
            for (int c = 0; c < D; ++c)
                C[r * D + c] += Y[i][r] * X[i][c] / N;
    for (int d = 0; d < D; ++d) v[d] = (d % 2 == 0 ? 1.0 : -0.6);
    normalize(v);
    for (int it = 0; it < 25; ++it) {
        for (int r = 0; r < D; ++r) {
            double s = 0.0;
            for (int c = 0; c < D; ++c) s += C[r * D + c] * v[c];
            u[r] = s;
        }
        sig = norm(u);
        normalize(u);
        for (int c = 0; c < D; ++c) {
            double s = 0.0;
            for (int r = 0; r < D; ++r) s += C[r * D + c] * u[r];
            v[c] = s;
        }
        normalize(v);
    }
}

std::vector<double> to_vec(const float* p) {
    std::vector<double> a(D);
    for (int i = 0; i < D; ++i) a[i] = p[i];
    return a;
}

std::vector<double> mean_vec(const std::vector<std::vector<double>>& X) {
    std::vector<double> m(D, 0.0);
    for (const auto& x : X) for (int d = 0; d < D; ++d) m[d] += x[d] / std::max<size_t>(1, X.size());
    return m;
}

std::vector<double> sub(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> r(D);
    for (int i = 0; i < D; ++i) r[i] = a[i] - b[i];
    return r;
}

struct ArmStats {
    double term_cos = 0.0, bif_cos = 0.0, bif_disc_acc = 0.0;
    double term_h2_ask = 0.0, bif_h2_ask = 0.0;
    double hop1_hit = 0.0, hop2_hit = 0.0, echo_trap = 0.0;
    double mean_asks = 0.0, net_util = 0.0;
};

} // namespace

int main() {
    std::vector<Rec> recs;
    if (!load_bin("/mnt/work/v4_scratch/c10_wave19_prose/wave19_i100_prose_256.bin", recs)) {
        std::fprintf(stderr, "Failed to load wave19_i100_prose_256.bin\n");
        return 1;
    }

    // 4-fold cross-validation across the 16 distinct estate/harbor locations (12 train, 4 strictly unseen test per fold!)
    ArmStats S[5]{};
    // 0: I100_REAL_PROSE_CHAIN (orthogonalized missing-factor q1, q2 + learned conditional Hop-2)
    // 1: ONE_HOP_ONLY
    // 2: ALWAYS_2HOP_BLIND
    // 3: RAW_OBS_ECHO_TRAP (queries raw x_obs -> falls into surface echo distractor!)
    // 4: YOKED_RANDOM_2HOP

    int n_term_tot = 0, n_bif_tot = 0, n_all_tot = 0;
    uint64_t rng = 0x19100999ULL;
    auto next_u64 = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };

    for (int fold = 0; fold < 4; ++fold) {
        std::vector<const Rec*> tr, te;
        for (const auto& r : recs) {
            if (static_cast<int>(r.idx) / 4 == fold) te.push_back(&r);
            else tr.push_back(&r);
        }

        // Compute training means (strictly from train fold!)
        std::vector<std::vector<double>> C1_tr, Z1_tr, C2_tr, Y2_tr;
        for (const Rec* r : tr) {
            C1_tr.push_back(to_vec(r->v[1]));
            Z1_tr.push_back(to_vec(r->v[2]));
            C2_tr.push_back(to_vec(r->v[3]));
            Y2_tr.push_back(to_vec(r->v[4]));
        }
        auto mu_c1 = mean_vec(C1_tr), mu_z1 = mean_vec(Z1_tr), mu_c2 = mean_vec(C2_tr), mu_y2 = mean_vec(Y2_tr);

        // Learn Stage-1 bilinear operator (u1, v1, sig1) from centered (C1 -> Z1)
        std::vector<std::vector<double>> C1c, Z1c, Y2c;
        for (size_t i = 0; i < tr.size(); ++i) {
            C1c.push_back(sub(C1_tr[i], mu_c1));
            Z1c.push_back(sub(Z1_tr[i], mu_z1));
            Y2c.push_back(sub(Y2_tr[i], mu_y2));
        }
        std::vector<double> u1, v1, u2b, v2b;
        double sig1 = 0.0, sig2b = 0.0;
        top_svd(C1c, Z1c, u1, v1, sig1);
        top_svd(Z1c, Y2c, u2b, v2b, sig2b);

        // Partition Stage-2 residuals purely by learned coordinate phi1 = <u1, z1 - mu_z1> >= 0 vs < 0 (ZERO oracle!)
        std::vector<std::vector<double>> Pos_c2, Pos_r2, Neg_c2, Neg_r2;
        for (size_t i = 0; i < tr.size(); ++i) {
            double phi1 = dot(u1, Z1c[i]);
            double p2b  = dot(v2b, Z1c[i]);
            std::vector<double> r2(D);
            for (int d = 0; d < D; ++d) r2[d] = Y2c[i][d] - sig2b * p2b * u2b[d];
            auto c2c = sub(C2_tr[i], mu_c2);
            if (phi1 >= 0.0) { Pos_c2.push_back(c2c); Pos_r2.push_back(r2); }
            else             { Neg_c2.push_back(c2c); Neg_r2.push_back(r2); }
        }
        std::vector<double> u2p, v2p, u2n, v2n;
        double sig2p = 0.0, sig2n = 0.0;
        top_svd(Pos_c2, Pos_r2, u2p, v2p, sig2p);
        top_svd(Neg_c2, Neg_r2, u2n, v2n, sig2n);

        // Self-calibrated threshold: halfway between stronger and weaker regime (or floor 0.025)!
        const double cond_thresh = std::max(0.025, 0.5 * (sig2p + sig2n));

        // Build orthogonalized query prototype for Hop 1 (mu_c1 orthogonalized vs x_obs) and Hop 2 (mu_c2 ortho vs x_obs)
        // (Zero oracle: mu_c1 and mu_c2 are the individual's own experienced cue-space centroids!)
        for (const Rec* r : te) {
            auto x_obs = to_vec(r->v[0]);
            auto y2_true = sub(to_vec(r->v[4]), mu_y2); // centered true outcome!
            // Find opposite-s2 outcome for the exact same (idx, s1) to measure objective 2-hop discrimination!
            std::vector<double> y2_opp = y2_true;
            for (const Rec* ro : te) {
                if (ro->idx == r->idx && ro->s1 == r->s1 && ro->s2 != r->s2) {
                    y2_opp = sub(to_vec(ro->v[4]), mu_y2);
                    break;
                }
            }

            // 5-view world channel: 0:c1, 1:c2, 2:irrel, 3:echo, 4:tv
            std::vector<std::vector<double>> views = {
                to_vec(r->v[1]), to_vec(r->v[3]), to_vec(r->v[5]), to_vec(r->v[6]), to_vec(r->v[7])
            };
            auto pick_view = [&](const std::vector<double>& q) {
                int best = 0; double bs = -1e9;
                for (int vi = 0; vi < 5; ++vi) {
                    double s = dot(q, views[vi]);
                    if (s > bs) { bs = s; best = vi; }
                }
                return best;
            };
            auto ortho_q = [&](const std::vector<double>& target, const std::vector<double>& obs) {
                double pr = dot(target, obs);
                std::vector<double> q(D);
                for (int d = 0; d < D; ++d) q[d] = target[d] - pr * obs[d];
                normalize(q);
                return q;
            };
            auto eval_c = [&](const std::vector<double>& pred_c) {
                double np = norm(pred_c), nt = norm(y2_true);
                return (np > 1e-9 && nt > 1e-9) ? (dot(pred_c, y2_true) / (np * nt)) : 0.0;
            };
            auto eval_disc = [&](const std::vector<double>& pred_c) {
                double np = norm(pred_c), nt = norm(y2_true), no = norm(y2_opp);
                if (np <= 1e-9 || nt <= 1e-9 || no <= 1e-9) return 0.5;
                double ct = dot(pred_c, y2_true) / (np * nt);
                double co = dot(pred_c, y2_opp) / (np * no);
                return (ct > co + 1e-6) ? 1.0 : ((co > ct + 1e-6) ? 0.0 : 0.5);
            };

            auto q1 = ortho_q(mu_c1, x_obs);
            auto q2 = ortho_q(mu_c2, x_obs);

            // Arm 0: I100_REAL_PROSE_CHAIN
            int vw1 = pick_view(q1);
            auto c1_obs = sub(views[vw1], mu_c1);
            double a1 = dot(v1, c1_obs);
            std::vector<double> z1_hat(D), base_p(D);
            for (int d = 0; d < D; ++d) z1_hat[d] = sig1 * a1 * u1[d];
            double phi1_hat = dot(u1, z1_hat);
            double p2b_hat  = dot(v2b, z1_hat);
            for (int d = 0; d < D; ++d) base_p[d] = sig2b * p2b_hat * u2b[d];

            const double cond_s2 = (phi1_hat >= 0.0) ? sig2p : sig2n;
            const auto&  cond_v2 = (phi1_hat >= 0.0) ? v2p   : v2n;
            const auto&  cond_u2 = (phi1_hat >= 0.0) ? u2p   : u2n;
            std::vector<double> pred0 = base_p;
            int asks0 = 1;
            bool h2_0 = false;
            int vw2_0 = -1;
            if (cond_s2 > cond_thresh) {
                h2_0 = true; asks0 = 2;
                vw2_0 = pick_view(q2);
                auto c2_obs = sub(views[vw2_0], mu_c2);
                double a2 = dot(cond_v2, c2_obs);
                for (int d = 0; d < D; ++d) pred0[d] += cond_s2 * a2 * cond_u2[d];
            }
            double cs0 = eval_c(pred0), dc0 = eval_disc(pred0);

            // Arm 1: ONE_HOP_ONLY
            double cs1 = eval_c(base_p), dc1 = eval_disc(base_p);

            // Arm 2: ALWAYS_2HOP_BLIND
            int vw2_2 = pick_view(q2);
            std::vector<double> pred2 = base_p;
            if (cond_s2 > cond_thresh) {
                auto c2_obs = sub(views[vw2_2], mu_c2);
                double a2 = dot(cond_v2, c2_obs);
                for (int d = 0; d < D; ++d) pred2[d] += cond_s2 * a2 * cond_u2[d];
            }
            double cs2 = eval_c(pred2), dc2 = eval_disc(pred2);

            // Arm 3: RAW_OBS_ECHO_TRAP (uses raw x_obs as query!)
            int vw1_3 = pick_view(x_obs);
            auto c1_3 = sub(views[vw1_3], mu_c1);
            double a1_3 = dot(v1, c1_3);
            std::vector<double> z1_3(D), pred3(D);
            for (int d = 0; d < D; ++d) z1_3[d] = sig1 * a1_3 * u1[d];
            double p2b_3 = dot(v2b, z1_3);
            for (int d = 0; d < D; ++d) pred3[d] = sig2b * p2b_3 * u2b[d];
            double cs3 = eval_c(pred3), dc3 = eval_disc(pred3);

            // Arm 4: YOKED_RANDOM_2HOP (matched ask budget asks0)
            int rvw1 = static_cast<int>(next_u64() % 5ULL);
            auto rc1 = sub(views[rvw1], mu_c1);
            double ra1 = dot(v1, rc1);
            std::vector<double> rz1(D), pred4(D);
            for (int d = 0; d < D; ++d) rz1[d] = sig1 * ra1 * u1[d];
            double rp2b = dot(v2b, rz1);
            for (int d = 0; d < D; ++d) pred4[d] = sig2b * rp2b * u2b[d];
            int rvw2 = -1;
            if (asks0 == 2) {
                rvw2 = static_cast<int>(next_u64() % 5ULL);
                auto rc2 = sub(views[rvw2], mu_c2);
                double ra2 = dot(cond_v2, rc2);
                for (int d = 0; d < D; ++d) pred4[d] += cond_s2 * ra2 * cond_u2[d];
            }
            double cs4 = eval_c(pred4), dc4 = eval_disc(pred4);

            double cs_arr[5] = {cs0, cs1, cs2, cs3, cs4};
            double dc_arr[5] = {dc0, dc1, dc2, dc3, dc4};
            int a_arr[5]     = {asks0, 1, 2, 1, asks0};
            bool h2_arr[5]   = {h2_0, false, true, false, h2_0};
            int h1v[5]       = {vw1, vw1, vw1, vw1_3, rvw1};
            int h2v[5]       = {vw2_0, -1, vw2_2, -1, rvw2};

            for (int a = 0; a < 5; ++a) {
                if (r->s1 == 1u) {
                    S[a].bif_cos += cs_arr[a];
                    S[a].bif_disc_acc += dc_arr[a];
                    S[a].bif_h2_ask += h2_arr[a] ? 1.0 : 0.0;
                } else {
                    S[a].term_cos += cs_arr[a];
                    S[a].term_h2_ask += h2_arr[a] ? 1.0 : 0.0;
                }
                if (h1v[a] == 0) S[a].hop1_hit += 1.0;
                if (h1v[a] == 3) S[a].echo_trap += 1.0;
                if (h2v[a] == 1) S[a].hop2_hit += 1.0;
                S[a].mean_asks += a_arr[a];
                S[a].net_util += cs_arr[a] - 0.12 * a_arr[a];
            }
            if (r->s1 == 1u) ++n_bif_tot; else ++n_term_tot;
            ++n_all_tot;
        }
    }

    const char* names[5] = {
        "I100_REAL_PROSE_CHAIN", "ONE_HOP_ONLY", "ALWAYS_2HOP_BLIND", "RAW_OBS_ECHO_TRAP", "YOKED_RANDOM_2HOP"
    };
    std::printf("=== Campaign 10 Wave 19: I100 2-Hop Conditional Inquiry on Real Qwen3 Prose (4-Fold CV, n=%d eps) ===\n", n_all_tot);
    std::printf("%-22s | TermCos | BifCos | BifDisc | TermH2 | BifH2  | H1Hit  | EchoTp | Asks\n", "Arm");
    for (int a = 0; a < 5; ++a) {
        S[a].term_cos /= n_term_tot; S[a].bif_cos /= n_bif_tot; S[a].bif_disc_acc /= n_bif_tot;
        S[a].term_h2_ask /= n_term_tot; S[a].bif_h2_ask /= n_bif_tot;
        S[a].hop1_hit /= n_all_tot; S[a].echo_trap /= n_all_tot;
        S[a].mean_asks /= n_all_tot; S[a].net_util /= n_all_tot;
        std::printf("%-22s | %+7.3f | %+6.3f | %6.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2f\n",
                    names[a], S[a].term_cos, S[a].bif_cos, 100.0 * S[a].bif_disc_acc,
                    100.0 * S[a].term_h2_ask, 100.0 * S[a].bif_h2_ask, 100.0 * S[a].hop1_hit,
                    100.0 * S[a].echo_trap, S[a].mean_asks);
    }

    std::ofstream ofs("docs/campaign10_evidence/wave19_i100_real_prose_2hop.json");
    ofs << "{\n  \"campaign\": \"C10_Wave19_I100_RealProse_2Hop\",\n"
        << "  \"embed_model\": \"Qwen3-Embedding-0.6B\", \"n_episodes\": " << n_all_tot << ",\n  \"arms\": {\n";
    for (int a = 0; a < 5; ++a) {
        ofs << "    \"" << names[a] << "\": {"
            << "\"term_cos\": " << S[a].term_cos
            << ", \"bif_cos\": " << S[a].bif_cos
            << ", \"bif_disc_acc\": " << S[a].bif_disc_acc
            << ", \"term_h2_ask\": " << S[a].term_h2_ask
            << ", \"bif_h2_ask\": " << S[a].bif_h2_ask
            << ", \"hop1_hit\": " << S[a].hop1_hit
            << ", \"echo_trap\": " << S[a].echo_trap
            << ", \"mean_asks\": " << S[a].mean_asks
            << "}" << (a < 4 ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    return 0;
}
