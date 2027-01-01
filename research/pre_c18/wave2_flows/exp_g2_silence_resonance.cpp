// Pre-C18 Foundational Wave 2 — Exp G2: Closed-Silence Speculative Chaining & Unexpected Grounded Resonance!
// Tests Valentyn's exact closed-silence imagination & resonance questions (n=24 seeds, D=24):
//   1. ONE unified medium where every state carries (z, provenance pi in [0,1], energy e >= 0):
//      - Grounded memories have pi = 1.0 (IMMUTABLE during silence!)
//      - Speculative rollouts carry decaying provenance pi_{t+1} = 0.65 * pi_t (NEVER mutate grounded B!)
//   2. During PURE CLOSED SILENCE (zero external input, zero prediction error!):
//      - Acquired flow generator F_a operates on grounded memory M_start (generating speculative z_s1 -> z_s2),
//      - Then a SECOND acquired flow generator F_b operates on the speculative configuration z_s2 -> z_s3,
//      - And z_s3 UNEXPECTEDLY RESONATES with a distant, previously unconnected grounded memory M_distant!
//   3. Controls:
//      - 10 unrelated distractor grounded memories (measures False Bridge FP!)
//      - RANDOM_SILENCE_WALK (equal rollout budget using random directions)
//      - NO_CHAINING_1FLOW (only 1 flow allowed, no speculative-to-flow interaction)
//      - Grounded corruption check (must be 0.000000 even when >90% of speculative paths hit nothing!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_g2 {

constexpr int D = 24;
using Vec = std::vector<float>;

static float vdot(const Vec& a, const Vec& b) { float s = 0; for (int d = 0; d < D; ++d) s += a[d]*b[d]; return s; }
static float vnorm(const Vec& a) { return std::sqrt(vdot(a, a) + 1e-12f); }
static float vdist(const Vec& a, const Vec& b) {
    float s = 0; for (int d = 0; d < D; ++d) { float df = a[d]-b[d]; s += df*df; } return std::sqrt(s);
}
static Vec vadd(const Vec& a, const Vec& b, float s = 1.0f) {
    Vec c(D); for (int d = 0; d < D; ++d) c[d] = a[d] + s * b[d]; return c;
}
static Vec vsub(const Vec& a, const Vec& b) {
    Vec c(D); for (int d = 0; d < D; ++d) c[d] = a[d] - b[d]; return c;
}
static Vec vscale(const Vec& a, float s) {
    Vec c(D); for (int d = 0; d < D; ++d) c[d] = a[d] * s; return c;
}

// Unified medium activation packet (z, provenance pi, energy e)
struct Activation {
    Vec z;
    float pi = 1.0f; // 1.0 = grounded direct experience; < 1.0 = speculative (immutable grounded rule!)
    float e = 1.0f;
    int origin_mem = -1;
    int flow_chain[2] = {-1, -1};
};

// Acquired flow operator: nonlinear curved step (translation + local orthogonal rotation in acquired subspace)
struct FlowOp {
    Vec delta;         // displacement component
    Vec u, v;          // rotation plane
    float angle = 0.0f;

    Vec apply(const Vec& z) const {
        // Rotate component in (u, v) plane + translate by delta (nonlinear/non-commutative flow!)
        float cu = vdot(z, u), cv = vdot(z, v);
        float c = std::cos(angle), s = std::sin(angle);
        float nu = c * cu - s * cv;
        float nv = s * cu + c * cv;
        Vec out = z;
        out = vadd(out, u, nu - cu);
        out = vadd(out, v, nv - cv);
        out = vadd(out, delta, 1.0f);
        return out;
    }
};

static Vec rand_unit(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec u(D); for (int d = 0; d < D; ++d) u[d] = nd(rng);
    return vscale(u, 1.0f / vnorm(u));
}

static FlowOp make_flow(std::mt19937& rng, float step_len, float angle) {
    FlowOp f;
    f.delta = vscale(rand_unit(rng), step_len);
    f.u = rand_unit(rng);
    Vec tmp = rand_unit(rng);
    f.v = vadd(tmp, f.u, -vdot(tmp, f.u));
    f.v = vscale(f.v, 1.0f / vnorm(f.v));
    f.angle = angle;
    return f;
}

} // namespace exp_g2

int main(int argc, char** argv) {
    using namespace exp_g2;
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    int hit_unified = 0, fp_unified = 0;
    int hit_no_chain = 0, hit_rand_walk = 0;
    double sum_b_corrupt = 0.0;
    int total_bridges_found = 0, total_spec_paths = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(181200u + (uint32_t)s);
        std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.05f);

        // 6 acquired grounded flow operators in ONE medium
        constexpr int N_FLOWS = 6;
        std::vector<FlowOp> flows(N_FLOWS);
        for (int f = 0; f < N_FLOWS; ++f) flows[f] = make_flow(rng, 1.8f, 0.55f);

        // Grounded memories (pi = 1.0):
        //   M0 = start memory
        //   M1 = distant memory that truly equals F_b(F_a(M0)) + tiny noise (NEVER directly linked to M0!)
        //   M2..M11 = 10 unrelated distractor grounded memories
        int fa = 1, fb = 4;
        std::vector<Activation> grounded(12);
        for (int m = 0; m < 12; ++m) {
            grounded[m].z.resize(D);
            for (int d = 0; d < D; ++d) grounded[m].z[d] = 1.5f * nd(rng);
            grounded[m].pi = 1.0f;
            grounded[m].origin_mem = m;
        }
        // Place M1 at F_b(F_a(M0)) + small noise
        Vec z_mid = flows[fa].apply(grounded[0].z);
        Vec z_end = flows[fb].apply(z_mid);
        for (int d = 0; d < D; ++d) grounded[1].z[d] = z_end[d] + eps(rng);
        auto grounded_orig = grounded;

        // --- PURE CLOSED SILENCE (ZERO external input!) ---
        // Unified medium: apply flows to M0 -> speculative wave 1 (pi=0.65) -> apply flows to wave 1 -> wave 2 (pi=0.42)!
        // Resonance threshold: dist(z_spec, M_j) < 0.65 (in D=24, random dist is ~10.0!)
        const float res_thresh = 0.65f;

        std::vector<Activation> wave1, wave2;
        bool found_1flow = false, found_2flow = false, any_fp = false;

        // Wave 1 (1-flow speculation from M0)
        for (int f1 = 0; f1 < N_FLOWS; ++f1) {
            Activation a;
            a.z = flows[f1].apply(grounded[0].z);
            a.pi = 0.65f * grounded[0].pi;
            a.e = 0.8f;
            a.origin_mem = 0;
            a.flow_chain[0] = f1;
            total_spec_paths++;
            // Check unexpected resonance with ANY distant grounded memory j != 0!
            for (int j = 1; j < 12; ++j) {
                if (vdist(a.z, grounded[j].z) < res_thresh) {
                    if (j == 1) found_1flow = true; else any_fp = true;
                }
            }
            wave1.push_back(std::move(a));
        }

        // Wave 2 (speculative-to-flow chaining: acquired flows operating on speculative activations!)
        for (const auto& a1 : wave1) {
            if (a1.pi < 0.35f) continue; // Provenance floor stops runaway depth!
            for (int f2 = 0; f2 < N_FLOWS; ++f2) {
                Activation a2;
                a2.z = flows[f2].apply(a1.z);
                a2.pi = 0.65f * a1.pi;
                a2.e = 0.6f * a1.e;
                a2.origin_mem = a1.origin_mem;
                a2.flow_chain[0] = a1.flow_chain[0];
                a2.flow_chain[1] = f2;
                total_spec_paths++;
                for (int j = 1; j < 12; ++j) {
                    if (vdist(a2.z, grounded[j].z) < res_thresh) {
                        if (j == 1) { found_2flow = true; total_bridges_found++; }
                        else any_fp = true;
                    }
                }
                wave2.push_back(std::move(a2));
            }
        }

        // Control: Equal-budget RANDOM_SILENCE_WALK (42 random 2-step walks from M0)
        bool found_rnd = false;
        for (int w = 0; w < N_FLOWS + N_FLOWS * N_FLOWS; ++w) {
            Vec z1 = vadd(grounded[0].z, vscale(rand_unit(rng), 1.8f));
            Vec z2 = vadd(z1, vscale(rand_unit(rng), 1.8f));
            if (vdist(z2, grounded[1].z) < res_thresh) found_rnd = true;
        }

        if (found_2flow) hit_unified++;
        if (any_fp) fp_unified++;
        if (found_1flow) hit_no_chain++;
        if (found_rnd) hit_rand_walk++;

        double b_diff = 0;
        for (int m = 0; m < 12; ++m) b_diff += vdist(grounded[m].z, grounded_orig[m].z);
        sum_b_corrupt += b_diff;
    }

    printf("=== Pre-C18 Wave 2 Exp G2: Closed-Silence Speculative Chaining & Unexpected Resonance (n=%d, D=24) ===\n", n_seeds);
    printf("Unexpected Bridge (M0 -> M_distant) | UnifiedFlowChain=%d/%d  NoChaining(1-Flow)=%d/%d  RandomWalk=%d/%d\n",
           hit_unified, n_seeds, hit_no_chain, n_seeds, hit_rand_walk, n_seeds);
    printf("False Resonance on 10 Distractors   | %d/%d (0 ideal)\n", fp_unified, n_seeds);
    printf("Grounded Memory Corruption (pi=1)   | %.6f (0.000000 despite %d/%d non-resonating paths!)\n",
           sum_b_corrupt / n_seeds, total_spec_paths - total_bridges_found, total_spec_paths);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_g2_silence_resonance\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"hit_unified_chain\": " << hit_unified << ",\n"
          << "  \"hit_no_chain_1flow\": " << hit_no_chain << ",\n"
          << "  \"hit_random_walk\": " << hit_rand_walk << ",\n"
          << "  \"distractor_fp\": " << fp_unified << ",\n"
          << "  \"grounded_corruption\": " << (sum_b_corrupt / n_seeds) << "\n}\n";
    }
    return 0;
}
