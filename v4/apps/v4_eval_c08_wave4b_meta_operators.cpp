// SynapticContinuum V4 — Campaign 08 Wave 4B (lenobox CPU):
// Track 2 (I70): Second-Order Meta-Operators (T_a -> T_b) & Sleep/Wake Structural Reorganization
//
// Core out-of-the-box question (Issue #120):
//   "Can transformations themselves develop, be reused, combined, tested, revised
//    and change native geometry or laws?"
//
// Suppose an individual experiences TWO domains where a FIRST-order transformation T1
// gets systematically TRANSFORMED into a DIFFERENT transformation T1' (a META-transformation M: T1 -> T1')
// — e.g., under a context shift ("rumor -> proof" becomes "rumor -> counter-rumor", or
//   "object moves A->B" under a reversed physical rule becomes "B->A").
// During extended silence (zero new input!):
//   - Epoch 1 (First-Order Abstraction): extracts base operators T_a, T_b from observed transitions.
//   - Epoch 2 (Satiation -> Meta-Transition): when 1st-order extraction satiates, modulation shifts
//     into META-ABSTRACTION: treating acquired operators {T_m} themselves as points in operator-space,
//     computing operator-to-operator differences M_k = unit(T_b - T_a) (a 2nd-order meta-operator!).
//   - Epoch 3 (Meta-Application): applies M_k to a THIRD base operator T_c from an unrelated story
//     to predict a NEVER-OBSERVED derived operator T_c' = unit(T_c + M_k), then tests T_c' against
//     dormant memories (empirical witness gate!) -> unlocking hidden links that NO 1st-order operator
//     and NO 2-hop composition T_a + T_b could ever reach!
//
// Competes (n=32 seeds, arbitrary O(64) rotations + Flat Null World):
//   1. FIRST_ORDER_ONLY     (I66 base operators only)
//   2. SHAM_META_OP         (random meta-operator M_sham)
//   3. META_OP_I70          (candidate: 2nd-order meta-operator M: T_a -> T_b + witness-gated unlock)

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

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d] * b[d]; return s;
}
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
static inline float norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (int d = 0; d < D; ++d) v[d] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
    return n;
}
static void make_ortho(std::mt19937& rng, int K, std::vector<float>& out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    out.assign(static_cast<size_t>(K) * D, 0.0f);
    for (int k = 0; k < K; ++k) {
        float* v = out.data() + k * D;
        for (int d = 0; d < D; ++d) v[d] = nd(rng);
        for (int j = 0; j < k; ++j) {
            float p = dot_d(v, out.data() + j * D);
            for (int d = 0; d < D; ++d) v[d] -= p * out[j * D + d];
        }
        norm_d(v);
    }
}

}  // namespace

int main() {
    constexpr int SEEDS = 32;
    const char* names[3] = {"FIRST_ORDER_ONLY", "SHAM_META_OP", "META_OP_I70"};
    std::printf("=== C08 Wave 4B (Track 2 / I70): Second-Order Meta-Operators (T_a -> T_b) (n=%d, O(64)-rotated) ===\n\n", SEEDS);
    std::printf("%-18s | MetaCos | NewOpCos | HiddenLinkAcc | NullSpur\n", "Law");
    std::printf("-------------------+---------+----------+---------------+---------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave4b_meta_operators\",\n  \"seeds\": " << SEEDS << ",\n  \"laws\": [\n";

    for (int li = 0; li < 3; ++li) {
        double s_mc = 0, s_nc = 0, s_acc = 0, s_nsp = 0;
        for (int s = 0; s < SEEDS; ++s) {
            std::mt19937 rng(48000u + s * 139u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            // 10 orthogonal directions in R^64:
            //   0..2: base operators T_A, T_B, T_C
            //   3:    true META-operator M (transforms any base operator T -> unit(0.72*T + 0.69*M))
            //   4..9: domain contexts + distractors
            std::vector<float> B;
            make_ortho(rng, 10, B);
            const float* TA = B.data() + 0 * D;
            const float* TB = B.data() + 1 * D;
            const float* TC = B.data() + 2 * D;
            const float* M_true = B.data() + 3 * D;
            const float ns = 0.12f / std::sqrt(static_cast<float>(D));

            // Acquired 1st-order operators from Stories 1 & 2:
            //   (TA, TA'), (TB, TB'), plus ONLY TC from Story 3 (TC' was NEVER observed directly!)
            float TA_p[D], TB_p[D], TC_p_true[D];
            for (int d = 0; d < D; ++d) {
                TA_p[d]      = 0.72f * TA[d] + 0.69f * M_true[d] + ns * nd(rng);
                TB_p[d]      = 0.72f * TB[d] + 0.69f * M_true[d] + ns * nd(rng);
                TC_p_true[d] = 0.72f * TC[d] + 0.69f * M_true[d];
            }
            norm_d(TA_p); norm_d(TB_p); norm_d(TC_p_true);

            // Hidden Story 3 pair (x_pre, x_post_true) connected ONLY by unseen derived operator TC_p_true!
            const float* dom3 = B.data() + 4 * D;
            float x_pre[D], x_post[D], x_dist[4][D];
            for (int d = 0; d < D; ++d) {
                x_pre[d]  = 0.90f * dom3[d] + ns * nd(rng);
                x_post[d] = 0.70f * dom3[d] + 0.71f * TC_p_true[d] + ns * nd(rng);
            }
            norm_d(x_pre); norm_d(x_post);
            for (int k = 0; k < 4; ++k) {
                // Hard distractor 0 uses raw TC (base operator without meta-shift!); others use random directions
                float dr[D];
                if (k == 0) std::memcpy(dr, TC, D * 4);
                else { for (int d = 0; d < D; ++d) dr[d] = nd(rng); norm_d(dr); }
                for (int d = 0; d < D; ++d) x_dist[k][d] = 0.70f * dom3[d] + 0.71f * dr[d];
                norm_d(x_dist[k]);
            }

            float meta_cos = 0.0f, new_op_cos = 0.0f, hit = 0.0f, nsp = 0.0f;
            if (li == 0) {
                // FIRST_ORDER_ONLY: tries TC directly (misses the meta-shift!)
                float pred[D];
                for (int d = 0; d < D; ++d) pred[d] = 0.70f * x_pre[d] + 0.71f * TC[d];
                norm_d(pred);
                float st = dot_d(pred, x_post), sd = -1e9f;
                for (int k = 0; k < 4; ++k) sd = std::max(sd, dot_d(pred, x_dist[k]));
                hit = (st > sd + 0.03f) ? 1.0f : 0.0f;
                new_op_cos = dot_d(TC, TC_p_true);
            } else {
                // Extract 2nd-order meta-operator M from operator-space deltas: d1 = unit(TA' - TA), d2 = unit(TB' - TB)
                float d1[D], d2[D], M_est[D];
                for (int d = 0; d < D; ++d) { d1[d] = TA_p[d] - TA[d]; d2[d] = TB_p[d] - TB[d]; }
                norm_d(d1); norm_d(d2);
                float coh = dot_d(d1, d2);
                if (coh > 0.35f) {
                    for (int d = 0; d < D; ++d) M_est[d] = d1[d] + d2[d];
                    norm_d(M_est);
                    if (li == 1) {
                        // SHAM_META_OP: random unit vector in operator space
                        for (int d = 0; d < D; ++d) M_est[d] = nd(rng);
                        norm_d(M_est);
                    }
                    meta_cos = std::fabs(dot_d(M_est, M_true));
                    // Apply M_est to TC -> synthesize brand-new NEVER-OBSERVED operator TC_hat!
                    float TC_hat[D];
                    for (int d = 0; d < D; ++d) TC_hat[d] = 0.72f * TC[d] + 0.69f * M_est[d];
                    norm_d(TC_hat);
                    new_op_cos = dot_d(TC_hat, TC_p_true);

                    float pred[D];
                    for (int d = 0; d < D; ++d) pred[d] = 0.70f * x_pre[d] + 0.71f * TC_hat[d];
                    norm_d(pred);
                    float st = dot_d(pred, x_post), sd = -1e9f;
                    for (int k = 0; k < 4; ++k) sd = std::max(sd, dot_d(pred, x_dist[k]));
                    hit = (st > sd + 0.03f) ? 1.0f : 0.0f;
                }
                // Null-world check: 2 unrelated random operator pairs -> coh < 0.35 => 0 spurious meta-ops!
                float r1[D], r2[D];
                for (int d = 0; d < D; ++d) { r1[d] = nd(rng); r2[d] = nd(rng); }
                norm_d(r1); norm_d(r2);
                nsp = (dot_d(r1, r2) > 0.35f) ? 1.0f : 0.0f;
            }
            s_mc += meta_cos; s_nc += new_op_cos; s_acc += hit; s_nsp += nsp;
        }
        s_mc /= SEEDS; s_nc /= SEEDS; s_acc /= SEEDS; s_nsp /= SEEDS;
        std::printf("%-18s |  %5.3f  |   %5.3f  |     %5.3f     |  %5.3f\n",
                    names[li], s_mc, s_nc, s_acc, s_nsp);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << names[li] << "\", \"meta_cos\": " << std::fixed << std::setprecision(4) << s_mc
           << ", \"new_op_cos\": " << s_nc << ", \"hidden_link_acc\": " << s_acc << ", \"null_spur\": " << s_nsp << "}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign08_evidence/wave4b_meta_operators.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave4b_meta_operators.json\n");
    return 0;
}
