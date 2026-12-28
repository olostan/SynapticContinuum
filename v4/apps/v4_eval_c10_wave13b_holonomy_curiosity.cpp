#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 256;

struct HoloRec {
    uint32_t pair_id;
    uint32_t commutes;
    uint32_t noisy;
    uint32_t idx;
    float x0[D], xA[D], xB[D], xAB[D], xBA[D];
};

bool load_holo(const char* path, std::vector<HoloRec>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t n = 0, dim = 0;
    ifs.read(reinterpret_cast<char*>(&n), 4);
    ifs.read(reinterpret_cast<char*>(&dim), 4);
    if (!ifs || dim != D) return false;
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        ifs.read(reinterpret_cast<char*>(&out[i].pair_id), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].commutes), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].noisy), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].idx), 4);
        ifs.read(reinterpret_cast<char*>(out[i].x0),  D * sizeof(float));
        ifs.read(reinterpret_cast<char*>(out[i].xA),  D * sizeof(float));
        ifs.read(reinterpret_cast<char*>(out[i].xB),  D * sizeof(float));
        ifs.read(reinterpret_cast<char*>(out[i].xAB), D * sizeof(float));
        ifs.read(reinterpret_cast<char*>(out[i].xBA), D * sizeof(float));
    }
    return static_cast<bool>(ifs);
}

double dot_d(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double norm2_d(const std::vector<double>& a) { return dot_d(a, a); }

// Learn ridge-regularized linear operator M such that M * x_in ~= x_out (using dual kernel trick for N << D)
struct KernelOp {
    int N = 0;
    std::vector<std::vector<double>> X; // N x D
    std::vector<std::vector<double>> W; // N x D: (K + lam I)^{-1} Y
    void fit(const std::vector<std::vector<double>>& Xin,
             const std::vector<std::vector<double>>& Yin, double lam) {
        N = static_cast<int>(Xin.size());
        X = Xin;
        std::vector<std::vector<double>> A(N, std::vector<double>(N, 0.0));
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) A[i][j] = dot_d(X[i], X[j]);
            A[i][i] += lam;
        }
        // Solve A * W = Yin via Gaussian elimination with partial pivoting
        W = Yin;
        for (int i = 0; i < N; ++i) {
            int piv = i;
            for (int r = i + 1; r < N; ++r)
                if (std::fabs(A[r][i]) > std::fabs(A[piv][i])) piv = r;
            std::swap(A[i], A[piv]);
            std::swap(W[i], W[piv]);
            double diag = A[i][i];
            if (std::fabs(diag) < 1e-12) continue;
            for (int c = i; c < N; ++c) A[i][c] /= diag;
            for (int d = 0; d < D; ++d) W[i][d] /= diag;
            for (int r = 0; r < N; ++r) {
                if (r == i) continue;
                double f = A[r][i];
                for (int c = i; c < N; ++c) A[r][c] -= f * A[i][c];
                for (int d = 0; d < D; ++d) W[r][d] -= f * W[i][d];
            }
        }
    }
    std::vector<double> apply(const std::vector<double>& x) const {
        std::vector<double> y(D, 0.0);
        for (int i = 0; i < N; ++i) {
            double k = dot_d(X[i], x);
            for (int d = 0; d < D; ++d) y[d] += k * W[i][d];
        }
        return y;
    }
};

struct PairMetrics {
    uint32_t pair_id;
    const char* name;
    uint32_t commutes;
    uint32_t noisy;
    double raw_holo_energy;      // E[||xAB - xBA||^2] / E[||dA||^2 + ||dB||^2]
    double loo_holo_coherence;   // Leave-one-out directional coherence of h_s = xAB_s - xBA_s
    double i98_holonomy_score;   // Native I98 = raw_holo_energy * max(0, loo_holo_coherence)
    double pred_comm_energy;     // Zero-loop predicted Lie commutator ||[A_hat, B_hat] x0||^2 / step_energy
    double pred_comm_loo_coh;    // Leave-one-out coherence of predicted commutator
    double query_order_cos;      // Alignment of holonomy dipole with true (xAB - xBA) on held-out scenarios
};

} // namespace

int main(int argc, char** argv) {
    const char* bin_path = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/c10_wave13_prose/wave13b_holonomy_256.bin";
    const char* out_path = (argc > 2) ? argv[2] : "docs/campaign10_evidence/wave13b_holonomy_curiosity.json";

    std::vector<HoloRec> recs;
    if (!load_holo(bin_path, recs)) {
        std::fprintf(stderr, "Failed to load %s\n", bin_path);
        return 1;
    }

    const char* names[5] = {
        "NONCOMM_LOCK_OPEN", "NONCOMM_FREEZE_POUR",
        "COMM_PAINT_WEIGH", "COMM_DIM_CELLO", "NOISY_TV_STATIC"
    };

    std::vector<PairMetrics> results;
    for (uint32_t pid = 0; pid < 5u; ++pid) {
        std::vector<const HoloRec*> pr;
        for (const auto& r : recs) if (r.pair_id == pid) pr.push_back(&r);
        const int K = static_cast<int>(pr.size());

        // Compute centered vectors per pair
        std::vector<std::vector<double>> X0(K, std::vector<double>(D)), XA(K, std::vector<double>(D)),
            XB(K, std::vector<double>(D)), XAB(K, std::vector<double>(D)), XBA(K, std::vector<double>(D));
        for (int i = 0; i < K; ++i) {
            for (int d = 0; d < D; ++d) {
                X0[i][d]  = pr[i]->x0[d];
                XA[i][d]  = pr[i]->xA[d];
                XB[i][d]  = pr[i]->xB[d];
                XAB[i][d] = pr[i]->xAB[d];
                XBA[i][d] = pr[i]->xBA[d];
            }
        }

        // 1) Observed Path-Holonomy vectors h_i = xAB_i - xBA_i
        std::vector<std::vector<double>> H(K, std::vector<double>(D));
        double h_e_sum = 0.0, step_e_sum = 0.0;
        for (int i = 0; i < K; ++i) {
            std::vector<double> dA(D), dB(D);
            for (int d = 0; d < D; ++d) {
                H[i][d] = XAB[i][d] - XBA[i][d];
                dA[d]   = XA[i][d]  - X0[i][d];
                dB[d]   = XB[i][d]  - X0[i][d];
            }
            h_e_sum += norm2_d(H[i]);
            step_e_sum += norm2_d(dA) + norm2_d(dB);
        }
        const double raw_e = h_e_sum / std::max(1e-12, step_e_sum);

        // Leave-one-out directional coherence of h_i (distinguishes genuine non-commutativity from Noisy TV!)
        double loo_cos_sum = 0.0;
        for (int i = 0; i < K; ++i) {
            std::vector<double> mu_rest(D, 0.0);
            for (int j = 0; j < K; ++j) if (j != i)
                for (int d = 0; d < D; ++d) mu_rest[d] += H[j][d];
            double na = std::sqrt(norm2_d(H[i])), nb = std::sqrt(norm2_d(mu_rest));
            if (na > 1e-12 && nb > 1e-12) loo_cos_sum += dot_d(H[i], mu_rest) / (na * nb);
        }
        const double loo_coh = loo_cos_sum / K;
        const double i98_score = raw_e * std::max(0.0, loo_coh);

        // 2) Held-out train/test split (first 8 train, last 4 test):
        //    Does the learned holonomy dipole mu_H_train predict the order-separation direction on UNSEEN objects?
        std::vector<double> mu_h_tr(D, 0.0);
        for (int i = 0; i < 8; ++i)
            for (int d = 0; d < D; ++d) mu_h_tr[d] += H[i][d];
        double q_cos_sum = 0.0;
        double n_mu = std::sqrt(norm2_d(mu_h_tr));
        for (int i = 8; i < K; ++i) {
            double nh = std::sqrt(norm2_d(H[i]));
            if (n_mu > 1e-12 && nh > 1e-12) q_cos_sum += dot_d(mu_h_tr, H[i]) / (n_mu * nh);
        }
        const double q_order_cos = q_cos_sum / std::max(1, K - 8);

        // 3) Zero-loop predicted Lie commutator [A_hat, B_hat] x0 from ONLY single-step (x0->xA) and (x0->xB)!
        KernelOp opA, opB;
        std::vector<std::vector<double>> X0_tr(X0.begin(), X0.begin() + 8);
        std::vector<std::vector<double>> XA_tr(XA.begin(), XA.begin() + 8);
        std::vector<std::vector<double>> XB_tr(XB.begin(), XB.begin() + 8);
        opA.fit(X0_tr, XA_tr, 0.25);
        opB.fit(X0_tr, XB_tr, 0.25);
        std::vector<std::vector<double>> C_pred(K - 8, std::vector<double>(D));
        double cp_e = 0.0, st_te = 0.0;
        for (int i = 8; i < K; ++i) {
            auto ab = opB.apply(opA.apply(X0[i]));
            auto ba = opA.apply(opB.apply(X0[i]));
            for (int d = 0; d < D; ++d) C_pred[i - 8][d] = ab[d] - ba[d];
            cp_e += norm2_d(C_pred[i - 8]);
            std::vector<double> dA(D), dB(D);
            for (int d = 0; d < D; ++d) { dA[d] = XA[i][d] - X0[i][d]; dB[d] = XB[i][d] - X0[i][d]; }
            st_te += norm2_d(dA) + norm2_d(dB);
        }
        double cp_loo = 0.0;
        for (int i = 0; i < K - 8; ++i) {
            std::vector<double> mr(D, 0.0);
            for (int j = 0; j < K - 8; ++j) if (j != i)
                for (int d = 0; d < D; ++d) mr[d] += C_pred[j][d];
            double na = std::sqrt(norm2_d(C_pred[i])), nb = std::sqrt(norm2_d(mr));
            if (na > 1e-12 && nb > 1e-12) cp_loo += dot_d(C_pred[i], mr) / (na * nb);
        }
        cp_loo /= std::max(1, K - 8);

        results.push_back({
            pid, names[pid], pr[0]->commutes, pr[0]->noisy,
            raw_e, loo_coh, i98_score, cp_e / std::max(1e-12, st_te), cp_loo, q_order_cos
        });
    }

    std::printf("=== Campaign 10 Wave 13B: I98 Path-Holonomy / Non-Commutativity Curiosity on Real Qwen3 Prose ===\n");
    std::printf("%-22s | Type     | RawHoloE | LOO_Coh | I98_Score | HeldOutCos | PredCommE\n", "Operator Pair");
    for (const auto& m : results) {
        const char* tp = m.noisy ? "NOISY_TV" : (m.commutes ? "COMMUTES" : "NON_COMM");
        std::printf("%-22s | %-8s | %8.4f | %+7.4f | %9.4f | %+10.4f | %9.4f\n",
                    m.name, tp, m.raw_holo_energy, m.loo_holo_coherence,
                    m.i98_holonomy_score, m.query_order_cos, m.pred_comm_energy);
    }

    std::ofstream ofs(out_path);
    ofs << "{\n  \"campaign\": \"C10_Wave13B_I98_Holonomy_RealProse\",\n"
        << "  \"embed_model\": \"Qwen3-Embedding-0.6B\",\n"
        << "  \"pairs\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& m = results[i];
        ofs << "    {\"pair_id\": " << m.pair_id
            << ", \"name\": \"" << m.name << "\""
            << ", \"commutes\": " << m.commutes
            << ", \"noisy\": " << m.noisy
            << ", \"raw_holo_energy\": " << m.raw_holo_energy
            << ", \"loo_holo_coherence\": " << m.loo_holo_coherence
            << ", \"i98_holonomy_score\": " << m.i98_holonomy_score
            << ", \"heldout_order_cos\": " << m.query_order_cos
            << ", \"pred_comm_energy\": " << m.pred_comm_energy
            << ", \"pred_comm_loo_coh\": " << m.pred_comm_loo_coh
            << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return 0;
}
