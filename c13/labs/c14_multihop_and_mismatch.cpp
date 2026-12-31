// Campaign 14 — Experiment 5: 2-Hop Transitive Silence Transport (C -> B -> A) & Large-Mismatch Failure Boundary
// Tests whether an acquired lens in C can travel across TWO endogenous bridges (C->B->A) in pure silence
// to trigger retrospective hypothesis bifurcation in early A, and maps the exact large-mismatch failure boundary.

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_world_gen.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace cf;

static int drain_sil(ContinuumF& m, int max_r) {
    int rr = 0;
    for (int r = 0; r < max_r; ++r) {
        if (m.step_endogenous() == 0) break;
        rr++;
    }
    return rr;
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
    ck(cudaSetDevice(gpu_id), "set device");

    std::printf("=== Campaign 14 Exp 5a: 2-Hop Transitive Silence Transport (C -> B -> A) (n=6 seeds) ===\n");
    int twohop_lens_ok = 0, twohop_retro_ok = 0;
    double mean_a_subres = 0.0, mean_a_lw = 0.0;
    for (int s = 0; s < 6; ++s) {
        uint32_t sd = 147001u + s * 53u;
        std::mt19937 rng(sd);
        Vec64 cA = rand_unit_vec(rng), cB = rand_unit_vec(rng), cC = rand_unit_vec(rng);
        for (int i = 0; i < D; ++i) { cA.v[i] *= 4.5f; cB.v[i] *= 4.5f; cC.v[i] *= 4.5f; }
        // 3 mutually orthogonal 8D subspaces QA, QB, QC
        float Q24[D * 24], QA[D * R], QB[D * R], QC[D * R];
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < 24; ++c) {
            float v[D]; for (int j = 0; j < D; ++j) v[j] = nd(rng);
            for (int p = 0; p < c; ++p) {
                float dp = 0; for (int j = 0; j < D; ++j) dp += v[j] * Q24[j * 24 + p];
                for (int j = 0; j < D; ++j) v[j] -= dp * Q24[j * 24 + p];
            }
            float inv = 1.0f / (vec_norm(v) + 1e-8f);
            for (int j = 0; j < D; ++j) Q24[j * 24 + c] = v[j] * inv;
        }
        for (int i = 0; i < D; ++i) for (int j = 0; j < R; ++j) {
            QA[i * R + j] = Q24[i * 24 + j];
            QB[i * R + j] = Q24[i * 24 + R + j];
            QC[i * R + j] = Q24[i * 24 + 2 * R + j];
        }
        WorldOp AA = make_op_on_basis(QA, 0.82f, 0.90f, 0.92f);
        WorldOp AB = make_op_on_basis(QB, 0.82f, 0.90f, 0.92f);
        WorldOp AC = make_op_on_basis(QC, 0.82f, 0.90f, 0.92f);
        Vec64 vA, vC;
        for (int i = 0; i < D; ++i) { vA.v[i] = QA[i * R + 0]; vC.v[i] = QC[i * R + 0]; }

        MediumConfig cfg; cfg.K = 128; cfg.seed = sd;
        ContinuumF m(cfg);
        // Era A: subtle +-0.65 vA buried in nuisance (unsplit)
        for (int t = 0; t < 720; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, x, y; AA.apply(dx.v, dy.v);
            float sh = (t >= 560) ? ((t % 2) ? 0.65f : -0.65f) : 0.0f;
            Vec64 nuis = rand_gauss_vec(rng, (t >= 560) ? 0.22f : 0.03f);
            float p = vec_dot(nuis.v, vA.v);
            for (int i = 0; i < D; ++i) { x.v[i] = cA.v[i] + dx.v[i]; y.v[i] = cA.v[i] + dy.v[i] + sh * vA.v[i] + (nuis.v[i] - p * vA.v[i]); }
            m.observe(x.v, y.v);
        }
        // Era B: clean consistent bridge-relay locale (NO contradiction, NO lens!)
        for (int t = 0; t < 600; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y; AB.apply(dx.v, dy.v);
            for (int i = 0; i < D; ++i) { x.v[i] = cB.v[i] + dx.v[i]; y.v[i] = cB.v[i] + dy.v[i] + eps.v[i]; }
            m.observe(x.v, y.v);
        }
        // Era C: clear grounded contradiction along vC -> acquires lens qC!
        for (int t = 0; t < 780; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y; AC.apply(dx.v, dy.v);
            float sh = (t >= 560) ? (((t / 6) % 2) ? 1.15f : -1.15f) : 0.0f;
            for (int i = 0; i < D; ++i) { x.v[i] = cC.v[i] + dx.v[i]; y.v[i] = cC.v[i] + dy.v[i] + sh * vC.v[i] + eps.v[i]; }
            m.observe(x.v, y.v);
        }
        int sr = drain_sil(m, 1600);
        HostSnapshot sn = m.snapshot_ro();
        LiveStats st = PassiveObservatory::summarize_ro(sn);
        double a_lw = 0, a_sub = 0;
        int a_ret = 0;
        for (int k = 0; k < sn.K; ++k) {
            if (sn.role[k] == ROLE_EMPIRICAL && vec_dist2(cA.v, &sn.center[k * D]) < 12.0f) {
                a_lw = sn.lens_w[k];
                double p2 = 0;
                for (int j = 0; j < R; ++j) {
                    float dp = 0; for (int i = 0; i < D; ++i) dp += sn.lens_q[k * D + i] * QA[i * R + j];
                    p2 += dp * dp;
                }
                a_sub = std::sqrt(p2);
            }
            if (sn.role[k] == ROLE_FIBER_TWIN && sn.grounded[k] == 0 && vec_dist2(cA.v, &sn.center[k * D]) < 12.0f) a_ret++;
        }
        if (a_sub > 0.55) twohop_lens_ok++;
        if (a_ret > 0) twohop_retro_ok++;
        mean_a_lw += a_lw; mean_a_subres += a_sub;
        std::printf("  seed=%u | sil_rnds=%4d inter=%d | A_lw=%.3f A_QA_align=%.3f | A_retro_twin=%d\n",
            sd, sr, st.intertwiners, a_lw, a_sub, a_ret);
    }
    std::printf("  2-Hop Aggregate: QA_subspace_reached=%d/6 (mean=%.3f, lw=%.3f) | A_retro_spawn=%d/6\n\n",
        twohop_lens_ok, mean_a_subres / 6.0, mean_a_lw / 6.0, twohop_retro_ok);

    std::printf("=== Campaign 14 Exp 5b: Large Spectral/Scalar Mismatch Failure Boundary (n=4 seeds/point) ===\n");
    for (float dm : {0.30f, 0.45f, 0.60f, 0.80f}) {
        int br_ok = 0;
        double mean_sd = 0;
        for (int s = 0; s < 4; ++s) {
            uint32_t sd = 148501u + s * 43u;
            std::mt19937 rng(sd);
            Vec64 c1 = rand_unit_vec(rng), c2 = rand_unit_vec(rng);
            for (int i = 0; i < D; ++i) { c1.v[i] *= 4.5f; c2.v[i] *= 4.5f; }
            float Q1[D * R], Q2[D * R];
            make_orth_basis(rng, Q1); make_orth_basis(rng, Q2);
            WorldOp A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
            WorldOp A2 = make_op_on_basis(Q2, std::max(0.15f, 0.82f - dm), std::max(0.05f, 0.90f - 1.1f * dm), std::max(0.20f, 0.92f - dm));
            MediumConfig cfg; cfg.K = 64; cfg.seed = sd;
            ContinuumF m(cfg);
            for (int t = 0; t < 480; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y; A1.apply(dx.v, dy.v);
                for (int i = 0; i < D; ++i) { x.v[i] = c1.v[i] + dx.v[i]; y.v[i] = c1.v[i] + dy.v[i] + eps.v[i]; }
                m.observe(x.v, y.v);
            }
            for (int t = 0; t < 480; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y; A2.apply(dx.v, dy.v);
                for (int i = 0; i < D; ++i) { x.v[i] = c2.v[i] + dx.v[i]; y.v[i] = c2.v[i] + dy.v[i] + eps.v[i]; }
                m.observe(x.v, y.v);
            }
            drain_sil(m, 400);
            HostSnapshot sn = m.snapshot_ro();
            LiveStats st = PassiveObservatory::summarize_ro(sn);
            if (st.intertwiners > 0) br_ok++;
            mean_sd += sig_dist2(&sn.sig[0], &sn.sig[SIG_DIM]);
        }
        std::printf("  mismatch=%.2f | mean sig_dist2=%.4f | bridges=%d/4\n", dm, mean_sd / 4.0, br_ok);
    }
    return 0;
}
