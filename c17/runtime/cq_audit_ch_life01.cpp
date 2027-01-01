// Campaign 17 — Diagnostic Audit of CH-Life-01's 205 Archived Charts under DETF
// Answers honestly WHY CH-Life-01-Trans opened 0 Rashomon rivals in closed silence!
#include "../core/cq_runtime.hpp"
#include "../core/cq_migration_ch01.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    cq::CQHostSnapshot mig;
    std::string err;
    if (!cq::migrate_ch01_to_ch02("/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_final.ch01", mig, &err)) {
        fprintf(stderr, "migrate fail: %s\n", err.c_str());
        return 1;
    }
    cq::CQRuntime rt;
    rt.import_snapshot(mig);
    rt.step_endogenous();
    cq::CQHostSnapshot post;
    rt.export_snapshot(post);

    int n_emp = 0, n_ge12 = 0, n_r2_pos = 0, n_r2_gt12 = 0, n_rbf = 0;
    std::vector<float> r2s, trs;
    for (int k = 0; k < post.cfg.K; ++k) {
        if (post.role[k] != cq::CHART_EMPIRICAL) continue;
        n_emp++;
        if (post.anc_count[k] >= 12) {
            n_ge12++;
            r2s.push_back(post.loo_r2[k]);
            trs.push_back(post.train_mse[k]);
            if (post.loo_r2[k] > 0.0f) n_r2_pos++;
            if (post.loo_r2[k] >= 0.12f) n_r2_gt12++;
            if (post.kmode[k] == cq::KERN_HYBRID_RBF) n_rbf++;
        }
    }
    std::sort(r2s.begin(), r2s.end());
    std::sort(trs.begin(), trs.end());
    printf("=== CH-Life-01 Archived 205-Chart DETF Audit ===\n");
    printf("Empirical=%d  anc>=12=%d  r2>0=%d  r2>=0.12=%d  rbf=%d\n", n_emp, n_ge12, n_r2_pos, n_r2_gt12, n_rbf);
    if (!r2s.empty()) {
        printf("LOO R^2 quantiles: min=%.3f  p25=%.3f  med=%.3f  p75=%.3f  max=%.3f\n",
               r2s.front(), r2s[r2s.size()/4], r2s[r2s.size()/2], r2s[3*r2s.size()/4], r2s.back());
        printf("Train MSE quant:   min=%.4f  p25=%.4f  med=%.4f  p75=%.4f  max=%.4f\n",
               trs.front(), trs[trs.size()/4], trs[trs.size()/2], trs[3*trs.size()/4], trs.back());
    }
    return 0;
}
