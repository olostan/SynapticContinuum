// SynapticContinuum V4 — Campaign 12 Wave 6E (Track-A Distant-Era Retention Cure on M5 Pro):
// Tests I131 (Local Lateral Redundancy-Weighted Homeostatic Compression) against V17, V18.3, and NO_SHY_FREEZE
// across 3 sequential eras + 3 prolonged silent periods under strict finite capacity (M=64, K=12, n=64 seeds).
// Zero global era labels: eviction/downscaling prefers locally redundant neighbors (high sum_j max(0, dot(k_i,k_j)-0.5))
// so unique distant-era history is naturally compressed rather than erased when new eras arrive.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kDim = 16;
constexpr int kK = 12;
constexpr int kCap = 64;

using Vec = std::array<float, kDim>;

float dot_v(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < kDim; ++i) s += a[i] * b[i];
    return s;
}

float norm_v(const Vec& a) { return std::sqrt(std::max(1e-12f, dot_v(a, a))); }

Vec norm_unit(Vec a) {
    float n = norm_v(a);
    for (int i = 0; i < kDim; ++i) a[i] /= n;
    return a;
}

Vec rand_unit(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec v{};
    for (int i = 0; i < kDim; ++i) v[i] = nd(rng);
    return norm_unit(v);
}

struct Trace {
    Vec key{};
    Vec delta{};
    float strength = 0.0f;
    float fatigue = 0.0f;
    int era = 0;
    bool valid = false;
};

struct Region {
    float theta = 0.0f;
    float aperture = 0.25f;
    float inad = 0.5f;
    bool solved = false;
    bool glider = false;
};

enum class Arch { V17_UNCOND_SHY, V18_3_RECENCY_SHY, V18_4_REDUNDANCY_I131, NO_SHY_FREEZE };

struct RunMetrics {
    double era1_ret = 0.0;
    double era2_ret = 0.0;
    double era3_assim = 0.0;
    double analogy_unlock = 0.0;
    double churn_trap = 0.0;
    double law_div = 0.0;
    double null_fp = 0.0;
    double sweeps = 0.0;
};

RunMetrics run_one(Arch arch, uint32_t seed, bool null_world) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    Vec k_e1 = rand_unit(rng);
    Vec k_e2 = rand_unit(rng);
    {
        float d = dot_v(k_e2, k_e1);
        for (int i = 0; i < kDim; ++i) k_e2[i] -= d * k_e1[i];
        k_e2 = norm_unit(k_e2);
    }
    Vec k_e3 = rand_unit(rng);
    {
        float d1 = dot_v(k_e3, k_e1), d2 = dot_v(k_e3, k_e2);
        for (int i = 0; i < kDim; ++i) k_e3[i] -= d1 * k_e1[i] + d2 * k_e2[i];
        k_e3 = norm_unit(k_e3);
    }
    Vec T_shared = rand_unit(rng);
    Vec T_null2 = rand_unit(rng);
    {
        float d = dot_v(T_null2, T_shared);
        for (int i = 0; i < kDim; ++i) T_null2[i] -= d * T_shared[i];
        T_null2 = norm_unit(T_null2);
    }

    std::vector<Trace> bank(kCap);
    std::vector<Region> regs(kK);
    for (int k = 0; k < kK; ++k) {
        regs[k].theta = -1.0f + 2.0f * (static_cast<float>(k) / static_cast<float>(kK - 1));
        regs[k].glider = (k < kK / 2);
    }

    int count_valid = 0;
    float last_novel_t = 0.0f;
    int late_turnover = 0;
    int total_sweeps = 0;
    bool unlocked_analogy = false;

    auto local_redundancy = [&](int idx) -> float {
        float red = 0.0f;
        for (int j = 0; j < kCap; ++j) {
            if (j == idx || !bank[j].valid) continue;
            float ov = std::fabs(dot_v(bank[idx].key, bank[j].key)) - 0.50f;
            if (ov > 0.0f) red += ov;
        }
        return red;
    };

    auto insert_trace = [&](const Vec& key, const Vec& delta, int era, float cur_t) -> bool {
        int slot = -1;
        for (int i = 0; i < kCap; ++i) {
            if (!bank[i].valid) { slot = i; break; }
        }
        if (slot < 0) {
            if (arch == Arch::NO_SHY_FREEZE) return false;
            if (arch == Arch::V18_4_REDUNDANCY_I131) {
                // I131: Evict the slot with HIGHEST local redundancy / lowest uniqueness-protected strength!
                float best_evict = -1e9f;
                for (int i = 0; i < kCap; ++i) {
                    float red = local_redundancy(i);
                    // High redundancy + lower strength => first candidate for compression; unique traces protected!
                    float evict_score = red - 0.8f * bank[i].strength;
                    if (evict_score > best_evict) { best_evict = evict_score; slot = i; }
                }
            } else {
                float min_s = 1e9f;
                for (int i = 0; i < kCap; ++i) {
                    if (bank[i].strength < min_s) { min_s = bank[i].strength; slot = i; }
                }
                if (min_s > 0.75f) return false;
            }
        } else {
            count_valid++;
        }
        bank[slot] = Trace{key, delta, 0.90f, 0.0f, era, true};
        last_novel_t = cur_t;
        return true;
    };

    auto run_era = [&](int era, const Vec& k_base, const Vec& T_vec, int n_obs, float& cur_t) {
        for (int i = 0; i < n_obs; ++i) {
            cur_t += 0.5f;
            Vec k = k_base, d = T_vec;
            for (int j = 0; j < kDim; ++j) { k[j] += nd(rng); d[j] += nd(rng); }
            insert_trace(norm_unit(k), norm_unit(d), era, cur_t);
        }
    };

    auto run_silence = [&](float dur_s, bool is_late, float& cur_t, bool allow_analogy) {
        const float t_end = cur_t + dur_s;
        while (cur_t < t_end) {
            // V18.4 uses <=1Hz passive time awareness (1.0s) when settled, active bursts when unresolved
            float dt = 0.1f;
            if (arch == Arch::V18_3_RECENCY_SHY) {
                float max_inad = 0.0f;
                for (const auto& r : regs) max_inad = std::max(max_inad, r.inad);
                dt = ((cur_t - last_novel_t) < 45.0f || max_inad > 0.35f) ? 0.1f : 0.5f;
            } else if (arch == Arch::V18_4_REDUNDANCY_I131) {
                float max_inad = 0.0f;
                for (const auto& r : regs) max_inad = std::max(max_inad, r.inad);
                dt = (max_inad > 0.35f) ? 0.1f : 1.0f; // <= 1 Hz passive time awareness once settled!
            }
            cur_t += dt;
            total_sweeps++;

            float f_dec = std::exp(-dt / 45.0f);
            for (int i = 0; i < kCap; ++i) {
                if (bank[i].valid) bank[i].fatigue *= f_dec;
            }

            bool shy_on = false;
            if (arch == Arch::V17_UNCOND_SHY) shy_on = (count_valid >= kCap);
            else if (arch == Arch::V18_3_RECENCY_SHY || arch == Arch::V18_4_REDUNDANCY_I131) {
                shy_on = (count_valid >= kCap && (cur_t - last_novel_t) <= 45.0f);
            }
            if (shy_on) {
                float shy_dec = std::exp(-dt / 60.0f);
                for (int i = 0; i < kCap; ++i) {
                    if (!bank[i].valid) continue;
                    if (arch == Arch::V18_4_REDUNDANCY_I131) {
                        // Redundancy-weighted SHY: unique traces decay much slower than crowded redundant clusters!
                        float red = local_redundancy(i);
                        float scale = std::exp(-dt * (0.25f + 0.12f * red) / 60.0f);
                        bank[i].strength *= scale;
                    } else {
                        bank[i].strength *= shy_dec;
                    }
                }
                if (arch == Arch::V17_UNCOND_SHY && is_late) {
                    for (int i = 0; i < kCap; ++i) {
                        if (bank[i].valid && bank[i].strength < 0.35f) {
                            bank[i].strength = 0.85f;
                            late_turnover++;
                            break;
                        }
                    }
                }
            }

            for (int k = 0; k < kK; ++k) {
                if (regs[k].solved) {
                    regs[k].inad *= std::exp(-dt / 10.0f);
                    continue;
                }
                float p_solve = regs[k].glider ? (0.002f * regs[k].aperture * dt * 10.0f) : (0.04f * dt * 10.0f);
                if (ud(rng) < p_solve) {
                    regs[k].solved = true;
                    regs[k].glider = false;
                    regs[k].inad = 0.05f;
                    int nb = (k + 1) % kK;
                    if (arch == Arch::V18_3_RECENCY_SHY || arch == Arch::V18_4_REDUNDANCY_I131) {
                        if (!regs[nb].solved) {
                            regs[nb].aperture = std::min(1.8f, regs[nb].aperture + 0.55f);
                            regs[nb].glider = false;
                        }
                    }
                }
            }

            if (allow_analogy && (arch == Arch::V18_3_RECENCY_SHY || arch == Arch::V18_4_REDUNDANCY_I131) &&
                !unlocked_analogy && count_valid >= 8) {
                int ia = -1;
                float best_a = -1.0f;
                for (int i = 0; i < kCap; ++i) {
                    if (!bank[i].valid) continue;
                    float exc = bank[i].strength * (1.0f - bank[i].fatigue);
                    if (exc > best_a) { best_a = exc; ia = i; }
                }
                if (ia >= 0) {
                    int ib = -1;
                    float best_b = -1.0f;
                    for (int j = 0; j < kCap; ++j) {
                        if (j == ia || !bank[j].valid) continue;
                        if (std::fabs(dot_v(bank[ia].key, bank[j].key)) >= 0.35f) continue;
                        float dcos = std::fabs(dot_v(bank[ia].delta, bank[j].delta));
                        float sc = dcos * (1.0f - bank[j].fatigue);
                        if (sc > best_b) { best_b = sc; ib = j; }
                    }
                    bank[ia].fatigue = std::min(0.95f, bank[ia].fatigue + 0.45f);
                    if (ib >= 0) {
                        bank[ib].fatigue = std::min(0.95f, bank[ib].fatigue + 0.35f);
                        float dcos = std::fabs(dot_v(bank[ia].delta, bank[ib].delta));
                        if (dcos > 0.72f) {
                            unlocked_analogy = true;
                            last_novel_t = cur_t;
                            bank[ia].strength = std::min(1.0f, bank[ia].strength + 0.25f);
                            bank[ib].strength = std::min(1.0f, bank[ib].strength + 0.25f);
                        }
                    }
                }
            }
        }
    };

    float cur_t = 0.0f;
    run_era(1, k_e1, T_shared, 32, cur_t);
    run_silence(60.0f, false, cur_t, false);
    run_era(2, k_e2, null_world ? T_null2 : T_shared, 32, cur_t);
    run_silence(120.0f, true, cur_t, true);
    run_era(3, k_e3, rand_unit(rng), 32, cur_t);
    run_silence(120.0f, true, cur_t, false);

    int e1_cnt = 0, e2_cnt = 0, e3_cnt = 0;
    for (int i = 0; i < kCap; ++i) {
        if (!bank[i].valid) continue;
        if (bank[i].era == 1) e1_cnt++;
        else if (bank[i].era == 2) e2_cnt++;
        else if (bank[i].era == 3) e3_cnt++;
    }
    double div_sum = 0.0;
    int pairs = 0;
    for (int i = 0; i < kK; ++i) {
        for (int j = i + 1; j < kK; ++j) {
            div_sum += std::fabs(regs[i].theta - regs[j].theta);
            pairs++;
        }
    }

    RunMetrics m;
    m.era1_ret = std::min(1.0, static_cast<double>(e1_cnt) / 16.0);
    m.era2_ret = std::min(1.0, static_cast<double>(e2_cnt) / 16.0);
    m.era3_assim = std::min(1.0, static_cast<double>(e3_cnt) / 16.0);
    m.analogy_unlock = (!null_world && unlocked_analogy) ? 1.0 : 0.0;
    m.null_fp = (null_world && unlocked_analogy) ? 1.0 : 0.0;
    m.churn_trap = (late_turnover >= 8) ? 1.0 : 0.0;
    m.law_div = div_sum / std::max(1, pairs);
    m.sweeps = static_cast<double>(total_sweeps);
    return m;
}

} // namespace

int main() {
    constexpr int kSeeds = 64;
    const std::vector<std::pair<std::string, Arch>> arms = {
        {"V17_UNCOND_SHY",        Arch::V17_UNCOND_SHY},
        {"V18_3_RECENCY_SHY",     Arch::V18_3_RECENCY_SHY},
        {"V18_4_REDUNDANCY_I131", Arch::V18_4_REDUNDANCY_I131},
        {"NO_SHY_FREEZE",         Arch::NO_SHY_FREEZE},
    };

    std::printf("=== Campaign 12 Wave 6E: I131 Redundancy-Protected Multi-Era Retention (n=%d, M=%d, K=%d) ===\n",
                kSeeds, kCap, kK);
    std::ofstream jf("wave6e_i131_redundancy_retention_m5.json");
    jf << "{\n  \"wave\": \"6E\",\n  \"seeds\": " << kSeeds << ",\n  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        RunMetrics agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(arms[ai].second, 126400u + static_cast<uint32_t>(s), false);
            auto rn = run_one(arms[ai].second, 126900u + static_cast<uint32_t>(s), true);
            agg.era1_ret += r.era1_ret;
            agg.era2_ret += r.era2_ret;
            agg.era3_assim += r.era3_assim;
            agg.analogy_unlock += r.analogy_unlock;
            agg.churn_trap += r.churn_trap;
            agg.law_div += r.law_div;
            agg.sweeps += r.sweeps;
            agg.null_fp += rn.null_fp;
        }
        agg.era1_ret /= kSeeds;
        agg.era2_ret /= kSeeds;
        agg.era3_assim /= kSeeds;
        agg.analogy_unlock /= kSeeds;
        agg.churn_trap /= kSeeds;
        agg.law_div /= kSeeds;
        agg.sweeps /= kSeeds;
        agg.null_fp /= kSeeds;

        std::printf("  %-24s | E1_Ret=%.3f E2_Ret=%.3f E3_Assim=%.3f Analogy=%.3f NullFP=%.3f Churn=%.3f LawDiv=%.4f Sweeps=%.0f\n",
                    arms[ai].first.c_str(), agg.era1_ret, agg.era2_ret, agg.era3_assim, agg.analogy_unlock,
                    agg.null_fp, agg.churn_trap, agg.law_div, agg.sweeps);
        jf << "    \"" << arms[ai].first << "\": {"
           << "\"era1_ret\": " << agg.era1_ret
           << ", \"era2_ret\": " << agg.era2_ret
           << ", \"era3_assim\": " << agg.era3_assim
           << ", \"analogy_unlock\": " << agg.analogy_unlock
           << ", \"null_fp\": " << agg.null_fp
           << ", \"churn_trap\": " << agg.churn_trap
           << ", \"law_div\": " << agg.law_div
           << ", \"sweeps\": " << agg.sweeps
           << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
