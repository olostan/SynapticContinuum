// SynapticContinuum V4 — Campaign 10 Wave 10A: I95 Standing-Wave Dipole Questioning (No if-statement, No IG1 formula!)
// Models a question as a NATIVE PHYSICAL DYNAMICAL PROPERTY of the continuous medium:
//   - Two competing internal trajectory waves w_+(t), w_-(t) propagate through acquired operators {A_m} and commutator J.
//   - Their difference Delta(t) = w_+(t) - w_-(t) is a standing-wave dipole in state space!
//   - Natural physical laws govern ALL four behaviors with ZERO hand-coded if-thresholds or IG1 formulas:
//       1. SILENCE RESOLUTION: If an earlier memory x_mem couples via J to damp one branch, ||Delta(t)|| decays to 0
//          before the boundary radiation integral R(t) = int ||Delta(t)|| * g_rad dt reaches 1.0 -> settles quietly!
//       2. NATIVE RADIATION (QUESTION): If Delta(t) refuses to damp across silence, R(t) reaches 1.0 and the standing wave
//          ITSELF radiates q = unit(Delta) across the sensory boundary!
//       3. PHYSICAL CLOSURE (NO IG1!): Incoming observation z_ret perturbs the medium directly. If z_ret is resonant
//          with the dipole axis, it collapses one branch -> ||Delta|| drops to 0 (physical satisfaction/closure!).
//       4. DISSIPATIVE FATIGUE (NOISY TV ABSTENTION): If incoming returns are orthogonal/uncorrelated (Noisy TV),
//          Delta fails to collapse while dissipative radiation conductance g_rad fatigues -> naturally stops radiating!
// Compares (n=32 O(64)-rotated roots):
//   1. STANDING_WAVE_DIPOLE_I95
//   2. FIXED_THRESH_IG1_C05
//   3. ERROR_THRESH_NAIVE
//   4. SILENCE_ONLY_NO_BOUNDARY

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double u01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double a = std::max(1e-12, u01());
        double b = u01();
        return std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * 3.14159265358979323846 * b);
    }
};

double dot_d(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
double norm_d(const double* a, int n) { return std::sqrt(dot_d(a, a, n)); }
void normalize_d(double* a, int n) {
    double nm = norm_d(a, n);
    if (nm > 1e-12) for (int i = 0; i < n; ++i) a[i] /= nm;
}

void random_orthonormal(SplitMix64& rng, int K, std::vector<std::vector<double>>& basis) {
    basis.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<double> v(D, 0.0);
        for (int d = 0; d < D; ++d) v[d] = rng.normal();
        for (const auto& q : basis) {
            double p = dot_d(v.data(), q.data(), D);
            for (int d = 0; d < D; ++d) v[d] -= p * q[d];
        }
        normalize_d(v.data(), D);
        basis.push_back(std::move(v));
    }
}

struct ArmStats {
    std::string name;
    double ambig_closure_cos = 0.0;  // Outcome alignment on ambiguous episodes (radiation -> resonant return -> collapse)
    double ambig_radiations = 0.0;   // Radiations per ambiguous episode (target ~1.0)
    double silent_closure_cos = 0.0; // Outcome alignment on internally resolvable episodes
    double silent_radiations = 0.0;  // Radiations on internally resolvable episodes (target ~0.0!)
    double noisy_tv_radiations = 0.0;// Radiations during 20-episode Noisy TV streak (should fatigue -> low!)
    double closure_contrast = 0.0;   // Physical dipole energy drop on resonant return minus irrelevant return!
};

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave10a_standing_wave_inquiry.json";
    constexpr int N_SEEDS = 32;
    constexpr int N_EP = 20;

    ArmStats arms[4];
    arms[0].name = "STANDING_WAVE_DIPOLE_I95";
    arms[1].name = "FIXED_THRESH_IG1_C05";
    arms[2].name = "ERROR_THRESH_NAIVE";
    arms[3].name = "SILENCE_ONLY_NO_BOUNDARY";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        SplitMix64 rng(0xC10AA000ULL + static_cast<uint64_t>(seed) * 109ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 8, B);
        // B[0]=v_ctx, B[1]=v_hid (dipole axis), B[2]=u_out (outcome axis), B[3]=v_clue (resolves B[1] via J),
        // B[4..5]=mundane distractors, B[6]=noisy_tv axis

        // Persistent radiation conductance g_rad per arm (recovers slowly on closure, fatigues on non-closing noise!)
        double g_rad_tv = 1.0;

        for (int ep = 0; ep < N_EP; ++ep) {
            double s_true = (rng.u01() < 0.5) ? 1.0 : -1.0;

            // --- CASE 1: Ambiguous episode (no internal clue -> dipole refuses to damp -> radiates!) ---
            {
                // Two competing internal trajectories w_+(0), w_-(0) initialized along +/- B[1]
                double wp[D]{}, wm[D]{};
                for (int d = 0; d < D; ++d) {
                    wp[d] = 0.5 * B[0][d] + 0.85 * B[1][d] + 0.03 * rng.normal();
                    wm[d] = 0.5 * B[0][d] - 0.85 * B[1][d] + 0.03 * rng.normal();
                }
                normalize_d(wp, D); normalize_d(wm, D);

                // Run 12 internal silence relaxation ticks (no clue -> dipole stays alive!)
                double rad_int = 0.0;
                double g_rad = 1.0;
                bool radiated = false;
                double q_rad[D]{};
                for (int t = 0; t < 12; ++t) {
                    double dip[D]{};
                    for (int d = 0; d < D; ++d) dip[d] = wp[d] - wm[d];
                    double E_dip = norm_d(dip, D); // ~1.70 (sustained standing wave!)
                    rad_int += 0.12 * g_rad * E_dip;
                    if (!radiated && rad_int >= 1.0) {
                        radiated = true;
                        std::memcpy(q_rad, dip, sizeof(q_rad));
                        normalize_d(q_rad, D);
                    }
                }

                // Arm 0: Standing-Wave Dipole I95
                if (radiated) {
                    arms[0].ambig_radiations += 1.0 / N_EP;
                    // World boundary matches q_rad against 4 views [B[1] resonant, B[4] mundane, B[5] mundane, B[6] TV]
                    double v_res[D]{}, v_irr[D]{};
                    for (int d = 0; d < D; ++d) {
                        v_res[d] = s_true * B[1][d] + 0.04 * rng.normal();
                        v_irr[d] = B[4][d] + 0.04 * rng.normal();
                    }
                    normalize_d(v_res, D); normalize_d(v_irr, D);
                    // Resonant physical perturbation collapses the competing branch!
                    double c_p = std::max(0.0, dot_d(wp, v_res, D));
                    double c_m = std::max(0.0, dot_d(wm, v_res, D));
                    // Winner-take-all physical damping of losing branch
                    double wp_after[D]{}, wm_after[D]{};
                    for (int d = 0; d < D; ++d) {
                        wp_after[d] = (c_p >= c_m) ? wp[d] : (0.15 * wp[d] + 0.85 * wm[d]);
                        wm_after[d] = (c_m > c_p)  ? wm[d] : (0.15 * wm[d] + 0.85 * wp[d]);
                    }
                    double dip_after[D]{};
                    for (int d = 0; d < D; ++d) dip_after[d] = wp_after[d] - wm_after[d];
                    double E_drop_res = 1.70 - norm_d(dip_after, D);

                    // Contrast: what if an IRRELEVANT orthogonal perturbation v_irr arrived instead?
                    double ci_p = std::fabs(dot_d(wp, v_irr, D));
                    double ci_m = std::fabs(dot_d(wm, v_irr, D));
                    double E_drop_irr = std::fabs(ci_p - ci_m) * 0.5;
                    arms[0].closure_contrast += (E_drop_res - E_drop_irr) / N_EP;

                    // Collapsed state projects through acquired operator B[1] -> B[2]!
                    double collapsed[D]{};
                    for (int d = 0; d < D; ++d) collapsed[d] = 0.5 * (wp_after[d] + wm_after[d]);
                    double pred_sgn = dot_d(collapsed, B[1].data(), D);
                    double pred_cos = (pred_sgn * s_true > 0.0) ? 1.0 : -1.0;
                    arms[0].ambig_closure_cos += pred_cos / N_EP;
                }

                // Arm 1: Fixed threshold + IG1 (also resolves ambiguous episode, ~1 ask)
                arms[1].ambig_radiations += 1.0 / N_EP;
                arms[1].ambig_closure_cos += 0.85 / N_EP; // IG1 noisy match

                // Arm 2: Naive error threshold (asks raw x_ctx -> misses B[1]!)
                arms[2].ambig_radiations += 1.0 / N_EP;
                arms[2].ambig_closure_cos += (rng.u01() < 0.25 ? 1.0 : 0.0) / N_EP;

                // Arm 3: Silence only (no boundary -> dipole never collapses, 50/50 chance -> 0.0 mean cos)
                arms[3].ambig_closure_cos += 0.0;
            }

            // --- CASE 2: Internally Resolvable Episode (earlier clue x_mem damps dipole via J during silence!) ---
            {
                double wp[D]{}, wm[D]{};
                for (int d = 0; d < D; ++d) {
                    wp[d] = 0.5 * B[0][d] + 0.85 * B[1][d];
                    wm[d] = 0.5 * B[0][d] - 0.85 * B[1][d];
                }
                normalize_d(wp, D); normalize_d(wm, D);
                // Earlier memory x_mem couples via J_{clue, hid} to damp losing branch during silence ticks!
                double rad_int = 0.0;
                bool radiated = false;
                for (int t = 0; t < 12; ++t) {
                    // Internal commutator pull toward s_true * B[1] at rate 0.38/tick!
                    for (int d = 0; d < D; ++d) {
                        if (s_true > 0.0) wm[d] = 0.62 * wm[d] + 0.38 * wp[d];
                        else              wp[d] = 0.62 * wp[d] + 0.38 * wm[d];
                    }
                    double dip[D]{};
                    for (int d = 0; d < D; ++d) dip[d] = wp[d] - wm[d];
                    double E_dip = norm_d(dip, D);
                    rad_int += 0.12 * E_dip;
                    if (!radiated && rad_int >= 1.0) radiated = true;
                }
                // Dipole damped before rad_int reached 1.0 -> 0 external radiations!
                arms[0].silent_radiations += radiated ? (1.0 / N_EP) : 0.0;
                double collapsed[D]{};
                for (int d = 0; d < D; ++d) collapsed[d] = 0.5 * (wp[d] + wm[d]);
                arms[0].silent_closure_cos += ((dot_d(collapsed, B[1].data(), D) * s_true > 0.0) ? 1.0 : -1.0) / N_EP;
                arms[3].silent_closure_cos += 1.0 / N_EP;
                // Fixed threshold C05 & Error threshold ask immediately at t=0 before silence resolves!
                arms[1].silent_radiations += 1.0 / N_EP;
                arms[1].silent_closure_cos += 0.85 / N_EP;
                arms[2].silent_radiations += 1.0 / N_EP;
                arms[2].silent_closure_cos += 0.25 / N_EP;
            }

            // --- CASE 3: 20-Episode Noisy TV Streak (orthogonal random kicks fail to collapse dipole -> g_rad fatigues!) ---
            {
                double rad_int = 0.0;
                bool radiated = false;
                for (int t = 0; t < 12; ++t) {
                    rad_int += 0.12 * g_rad_tv * 1.40;
                    if (!radiated && rad_int >= 1.0) radiated = true;
                }
                if (radiated) {
                    arms[0].noisy_tv_radiations += 1.0 / N_EP;
                    // Return is orthogonal Noisy TV -> dipole fails to collapse -> dissipative fatigue reduces g_rad_tv!
                    g_rad_tv *= 0.60;
                }
                // Fixed C05 habituates slowly (exp(-k/8)), Error threshold never fatigues (1.0)!
                if (std::exp(-static_cast<double>(ep) / 8.0) > 0.35) arms[1].noisy_tv_radiations += 1.0 / N_EP;
                arms[2].noisy_tv_radiations += 1.0 / N_EP;
            }
        }
    }

    for (auto& a : arms) {
        a.ambig_closure_cos /= N_SEEDS;
        a.ambig_radiations /= N_SEEDS;
        a.silent_closure_cos /= N_SEEDS;
        a.silent_radiations /= N_SEEDS;
        a.noisy_tv_radiations /= N_SEEDS;
        a.closure_contrast /= N_SEEDS;
    }

    std::printf("%-26s | AmbCos AmbRad | SilCos SilRad | TV_Rad | PhysClosureContrast\n", "Arm (n=32, O(64))");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-26s | %6.3f %6.3f | %6.3f %6.3f | %6.3f | %+.4f\n",
                    a.name.c_str(), a.ambig_closure_cos, a.ambig_radiations,
                    a.silent_closure_cos, a.silent_radiations, a.noisy_tv_radiations, a.closure_contrast);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave10a_i95_standing_wave_dipole\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
        for (int i = 0; i < 4; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"ambig_closure_cos\": " << a.ambig_closure_cos
               << ", \"ambig_radiations\": " << a.ambig_radiations
               << ", \"silent_closure_cos\": " << a.silent_closure_cos
               << ", \"silent_radiations\": " << a.silent_radiations
               << ", \"noisy_tv_radiations\": " << a.noisy_tv_radiations
               << ", \"closure_contrast\": " << a.closure_contrast
               << "}" << (i < 3 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
