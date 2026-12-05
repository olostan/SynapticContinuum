#pragma once

#include "common.hpp"
#include <queue>
#include <unordered_set>

namespace exp0012 {

enum class TopologyKind {
    T0_LATTICE_2D,
    T1_RAND_REG,     // Fixed uniform in-degree random directed graph (Poisson out-degree)
    T2_SMALL_WORLD,  // Local ring +/- d/2 + nonlocal rewiring p
    T3_MODULAR,      // Modular directed graph with strictly cross-module inter edges
    T4_DEGREE_HET,   // Heavy-tailed bounded in-degree (documented out-degree & matched null)
    T5_RECEPTIVE     // Bounded candidate pool with dynamic content-gated edge transport
};

inline const char* topology_name(TopologyKind k) {
    switch (k) {
        case TopologyKind::T0_LATTICE_2D: return "T0_LATTICE_2D";
        case TopologyKind::T1_RAND_REG: return "T1_RAND_REG";
        case TopologyKind::T2_SMALL_WORLD: return "T2_SMALL_WORLD";
        case TopologyKind::T3_MODULAR: return "T3_MODULAR";
        case TopologyKind::T4_DEGREE_HET: return "T4_DEGREE_HET";
        case TopologyKind::T5_RECEPTIVE: return "T5_RECEPTIVE";
    }
    return "UNKNOWN";
}

struct GraphStats {
    uint32_t N = 0;
    uint64_t E = 0;
    double mean_in_deg = 0.0;
    uint32_t p50_in_deg = 0;
    uint32_t p95_in_deg = 0;
    uint32_t max_in_deg = 0;
    uint32_t p95_out_deg = 0;
    uint32_t max_out_deg = 0;
    uint64_t self_loops = 0;
    uint64_t duplicate_edges = 0;
    double realized_inter_mod_frac = -1.0; // -1 if not modular
    double sampled_clustering = 0.0;
    double sampled_mean_path = -1.0;       // -1 = unavailable (BFS skipped at huge N)
    int64_t sampled_directed_reach = -1;   // -1 = unavailable (never fabricated as N)
    double build_sec = 0.0;
    uint64_t csr_bytes = 0;
};

struct CSRGraph {
    TopologyKind kind = TopologyKind::T1_RAND_REG;
    uint32_t N = 0;
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    uint32_t num_modules = 1;
    std::vector<uint64_t> row_ptr; // size N + 1 (incoming edges)
    std::vector<uint32_t> src;     // size E
    std::vector<float> weight;     // size E (empty if unit_weights == true)
    // For T5_RECEPTIVE: static receptor key per node (2D unit vector) so candidate edges are
    // dynamically gated by receptor-state compatibility during propagation
    std::vector<float> receptor_x;
    std::vector<float> receptor_y;
    bool unit_weights = false;

    uint64_t num_edges() const { return src.size(); }

    uint64_t memory_bytes() const {
        return row_ptr.capacity() * sizeof(uint64_t) +
               src.capacity() * sizeof(uint32_t) +
               weight.capacity() * sizeof(float) +
               receptor_x.capacity() * sizeof(float) +
               receptor_y.capacity() * sizeof(float);
    }
};

struct GraphConfig {
    TopologyKind kind = TopologyKind::T1_RAND_REG;
    uint32_t N = 16384;
    uint32_t mean_deg = 16;
    float rewiring_p = 0.15f;     // T2_SMALL_WORLD
    uint32_t num_modules = 16;    // T3_MODULAR
    float inter_mod_frac = 0.12f; // T3_MODULAR (strictly cross-module)
    float het_alpha = 2.2f;       // T4_DEGREE_HET
    uint32_t max_deg_cap = 128;   // T4_DEGREE_HET
    float inh_frac = 0.20f;
    bool unit_weights = false;
    uint64_t seed = 42;
};

inline CSRGraph build_graph(const GraphConfig& cfg, GraphStats* out_stats = nullptr,
                            uint64_t rss_cap = kDefaultRssCapBytes) {
    double t0 = now_sec();
    CSRGraph g;
    g.kind = cfg.kind;
    g.N = cfg.N;
    g.unit_weights = cfg.unit_weights;
    g.num_modules = (cfg.kind == TopologyKind::T3_MODULAR) ? std::max(2u, cfg.num_modules) : 1u;

    uint32_t N = cfg.N;
    uint32_t D = std::max(1u, std::min(cfg.mean_deg, N > 1 ? N - 1 : 1u));
    g.row_ptr.resize(N + 1, 0);

    std::vector<uint32_t> deg(N, D);
    if (cfg.kind == TopologyKind::T0_LATTICE_2D) {
        uint32_t w = static_cast<uint32_t>(std::round(std::sqrt(static_cast<double>(N))));
        while (w > 1 && N % w != 0) --w;
        uint32_t h = N / w;
        g.grid_w = w;
        g.grid_h = h;
        uint32_t lat_d = (D >= 8) ? 8u : 4u;
        std::fill(deg.begin(), deg.end(), lat_d);
    } else if (cfg.kind == TopologyKind::T4_DEGREE_HET) {
        Rng rng(cfg.seed ^ 0x4444ULL);
        uint32_t kmin = std::max(2u, D / 2);
        uint32_t kmax = std::min(cfg.max_deg_cap, N > 1 ? N - 1 : 1u);
        if (kmax <= kmin) kmax = kmin + 1;
        double sum = 0.0;
        std::vector<double> raw(N);
        double inv_a = 1.0 / std::max(0.5, static_cast<double>(cfg.het_alpha - 1.0));
        for (uint32_t i = 0; i < N; ++i) {
            double u = std::max(1e-6, 1.0 - rng.uniform01());
            double v = std::pow(u, -inv_a);
            raw[i] = std::min(static_cast<double>(kmax), static_cast<double>(kmin) * v);
            sum += raw[i];
        }
        double scale = (static_cast<double>(D) * N) / std::max(1.0, sum);
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t d = static_cast<uint32_t>(std::round(raw[i] * scale));
            deg[i] = std::clamp(d, 2u, kmax);
        }
    }

    uint64_t total_E = 0;
    for (uint32_t i = 0; i < N; ++i) {
        g.row_ptr[i] = total_E;
        total_E += deg[i];
    }
    g.row_ptr[N] = total_E;

    uint64_t planned_bytes = total_E * sizeof(uint32_t) +
                             (cfg.unit_weights ? 0ULL : total_E * sizeof(float)) +
                             (cfg.kind == TopologyKind::T5_RECEPTIVE ? 2ULL * N * sizeof(float) : 0ULL);
    if (!check_memory_safe(planned_bytes, rss_cap)) {
        throw std::runtime_error("Graph allocation would exceed RSS safety cap");
    }

    g.src.resize(total_E);
    if (!cfg.unit_weights) g.weight.resize(total_E);
    if (cfg.kind == TopologyKind::T5_RECEPTIVE) {
        g.receptor_x.resize(N);
        g.receptor_y.resize(N);
        Rng rrng(cfg.seed ^ 0x55551234ULL);
        for (uint32_t i = 0; i < N; ++i) {
            float ang = rrng.uniform_f(0.0f, 6.2831853f);
            g.receptor_x[i] = std::cos(ang);
            g.receptor_y[i] = std::sin(ang);
        }
    }

    uint32_t num_threads = default_num_threads();
    std::atomic<uint64_t> inter_mod_cnt{0};

    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t /*tid*/) {
        uint64_t local_inter = 0;
        std::vector<uint32_t> picked;
        picked.reserve(128);

        for (uint32_t i = lo; i < hi; ++i) {
            uint64_t r0 = g.row_ptr[i];
            uint32_t d = static_cast<uint32_t>(g.row_ptr[i + 1] - r0);
            uint64_t node_seed = splitmix64(cfg.seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
            Rng lrng(node_seed);
            picked.clear();

            auto add_unique = [&](uint32_t cand, uint32_t fallback_lo, uint32_t fallback_hi) {
                if (cand == i) cand = (cand + 1 < fallback_hi) ? cand + 1 : fallback_lo;
                // Deduplicate small in-degree lists cleanly
                for (int tries = 0; tries < 8; ++tries) {
                    bool dup = false;
                    for (uint32_t p : picked) {
                        if (p == cand) { dup = true; break; }
                    }
                    if (!dup && cand != i) break;
                    uint32_t span = std::max(1u, fallback_hi - fallback_lo);
                    cand = fallback_lo + lrng.randint(span);
                }
                picked.push_back(cand);
                return cand;
            };

            if (cfg.kind == TopologyKind::T0_LATTICE_2D) {
                uint32_t w = g.grid_w;
                uint32_t h = g.grid_h;
                int x = static_cast<int>(i % w);
                int y = static_cast<int>(i / w);
                static const int dx8[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
                static const int dy8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
                for (uint32_t e = 0; e < d; ++e) {
                    int nx = (x + dx8[e] + static_cast<int>(w)) % static_cast<int>(w);
                    int ny = (y + dy8[e] + static_cast<int>(h)) % static_cast<int>(h);
                    g.src[r0 + e] = static_cast<uint32_t>(ny * static_cast<int>(w) + nx);
                }
            } else if (cfg.kind == TopologyKind::T1_RAND_REG ||
                       cfg.kind == TopologyKind::T4_DEGREE_HET ||
                       cfg.kind == TopologyKind::T5_RECEPTIVE) {
                for (uint32_t e = 0; e < d; ++e) {
                    uint32_t s = lrng.randint(N - 1);
                    if (s >= i) ++s;
                    g.src[r0 + e] = add_unique(s, 0, N);
                }
            } else if (cfg.kind == TopologyKind::T2_SMALL_WORLD) {
                int half = static_cast<int>(d / 2);
                for (uint32_t e = 0; e < d; ++e) {
                    if (lrng.uniform01_f() < cfg.rewiring_p) {
                        uint32_t s = lrng.randint(N - 1);
                        if (s >= i) ++s;
                        g.src[r0 + e] = add_unique(s, 0, N);
                    } else {
                        int offset = static_cast<int>(e) - half;
                        if (offset >= 0) offset += 1;
                        int s = (static_cast<int>(i) + offset) % static_cast<int>(N);
                        if (s < 0) s += static_cast<int>(N);
                        g.src[r0 + e] = add_unique(static_cast<uint32_t>(s), 0, N);
                    }
                }
            } else if (cfg.kind == TopologyKind::T3_MODULAR) {
                uint32_t M = g.num_modules;
                uint32_t mod_size = std::max(2u, (N + M - 1) / M);
                uint32_t my_mod = std::min(M - 1, i / mod_size);
                uint32_t m_lo = my_mod * mod_size;
                uint32_t m_hi = std::min(N, m_lo + mod_size);
                uint32_t m_len = m_hi - m_lo;
                for (uint32_t e = 0; e < d; ++e) {
                    if (m_len > d + 1 && lrng.uniform01_f() >= cfg.inter_mod_frac) {
                        uint32_t s = m_lo + lrng.randint(m_len - 1);
                        if (s >= i && s + 1 < m_hi) ++s;
                        g.src[r0 + e] = add_unique(s, m_lo, m_hi);
                    } else {
                        // Strictly sample from a DIFFERENT module (PI §4 fix)
                        uint32_t other_mod = lrng.randint(M - 1);
                        if (other_mod >= my_mod) ++other_mod;
                        uint32_t o_lo = other_mod * mod_size;
                        uint32_t o_hi = std::min(N, o_lo + mod_size);
                        uint32_t o_len = std::max(1u, o_hi - o_lo);
                        uint32_t s = o_lo + lrng.randint(o_len);
                        g.src[r0 + e] = add_unique(s, o_lo, o_hi);
                        ++local_inter;
                    }
                }
            }

            if (!cfg.unit_weights) {
                float inv_d = 1.0f / static_cast<float>(d);
                for (uint32_t e = 0; e < d; ++e) {
                    float sign = (lrng.uniform01_f() < cfg.inh_frac) ? -1.0f : 1.0f;
                    float mag = (0.6f + 0.8f * lrng.uniform01_f()) * inv_d;
                    g.weight[r0 + e] = sign * mag;
                }
            }
        }
        inter_mod_cnt.fetch_add(local_inter, std::memory_order_relaxed);
    });

    double build_sec = now_sec() - t0;

    if (out_stats) {
        out_stats->N = N;
        out_stats->E = total_E;
        out_stats->mean_in_deg = static_cast<double>(total_E) / std::max(1u, N);
        out_stats->build_sec = build_sec;
        out_stats->csr_bytes = g.memory_bytes();
        if (cfg.kind == TopologyKind::T3_MODULAR && total_E > 0) {
            out_stats->realized_inter_mod_frac = static_cast<double>(inter_mod_cnt.load()) / static_cast<double>(total_E);
        }

        // In-degree stats
        uint32_t stride = (N > 200000) ? (N / 100000) : 1;
        std::vector<uint32_t> deg_sample;
        deg_sample.reserve((N + stride - 1) / stride);
        uint32_t maxd = 0;
        for (uint32_t i = 0; i < N; i += stride) {
            uint32_t d = static_cast<uint32_t>(g.row_ptr[i + 1] - g.row_ptr[i]);
            deg_sample.push_back(d);
            if (d > maxd) maxd = d;
        }
        std::sort(deg_sample.begin(), deg_sample.end());
        out_stats->p50_in_deg = deg_sample[deg_sample.size() / 2];
        out_stats->p95_in_deg = deg_sample[(deg_sample.size() * 95) / 100];
        out_stats->max_in_deg = maxd;

        // Out-degree stats + self-loop & duplicate check (exact for N <= 300k)
        if (N <= 300000) {
            std::vector<uint32_t> out_deg(N, 0);
            uint64_t sl = 0, dups = 0;
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t s = g.src[e];
                    if (s == i) ++sl;
                    if (s < N) out_deg[s]++;
                    for (uint64_t e2 = e0; e2 < e; ++e2) {
                        if (g.src[e2] == s) { ++dups; break; }
                    }
                }
            }
            out_stats->self_loops = sl;
            out_stats->duplicate_edges = dups;
            std::sort(out_deg.begin(), out_deg.end());
            out_stats->p95_out_deg = out_deg[(N * 95) / 100];
            out_stats->max_out_deg = out_deg.back();
        }

        // Sampled local clustering
        Rng srng(cfg.seed ^ 0xbeefULL);
        uint32_t clust_samples = std::min(N, 256u);
        double clust_sum = 0.0;
        for (uint32_t s = 0; s < clust_samples; ++s) {
            uint32_t u = srng.randint(N);
            uint64_t a0 = g.row_ptr[u], a1 = g.row_ptr[u + 1];
            uint32_t du = static_cast<uint32_t>(a1 - a0);
            if (du < 2) continue;
            std::unordered_set<uint32_t> nbrs;
            nbrs.reserve(du * 2);
            for (uint64_t e = a0; e < a1; ++e) nbrs.insert(g.src[e]);
            uint32_t tri = 0, pairs = 0;
            uint32_t check_cap = std::min(du, 16u);
            for (uint32_t j = 0; j < check_cap; ++j) {
                uint32_t v = g.src[a0 + j];
                uint64_t b0 = g.row_ptr[v], b1 = g.row_ptr[v + 1];
                for (uint64_t e2 = b0; e2 < b1; ++e2) {
                    if (nbrs.count(g.src[e2])) ++tri;
                }
                pairs += (du - 1);
            }
            if (pairs > 0) clust_sum += static_cast<double>(tri) / static_cast<double>(pairs);
        }
        out_stats->sampled_clustering = clust_sum / std::max(1u, clust_samples);

        // Sampled directed reachability & mean path length (explicitly unavailable = -1 for N > 300k; never fabricated!)
        if (N <= 300000) {
            std::vector<int32_t> dist(N, -1);
            uint32_t bfs_roots = 4;
            double path_sum = 0.0;
            uint64_t path_cnt = 0;
            uint32_t max_vis = 0;
            for (uint32_t r = 0; r < bfs_roots; ++r) {
                std::fill(dist.begin(), dist.end(), -1);
                uint32_t root = srng.randint(N);
                std::queue<uint32_t> q;
                q.push(root);
                dist[root] = 0;
                uint32_t vis = 0;
                while (!q.empty()) {
                    uint32_t u = q.front();
                    q.pop();
                    ++vis;
                    int32_t du = dist[u];
                    if (du > 0) {
                        path_sum += du;
                        ++path_cnt;
                    }
                    uint64_t e0 = g.row_ptr[u], e1 = g.row_ptr[u + 1];
                    for (uint64_t e = e0; e < e1; ++e) {
                        uint32_t v = g.src[e];
                        if (dist[v] < 0) {
                            dist[v] = du + 1;
                            q.push(v);
                        }
                    }
                }
                if (vis > max_vis) max_vis = vis;
            }
            out_stats->sampled_mean_path = path_cnt > 0 ? (path_sum / path_cnt) : -1.0;
            out_stats->sampled_directed_reach = static_cast<int64_t>(max_vis);
        } else {
            out_stats->sampled_mean_path = -1.0;
            out_stats->sampled_directed_reach = -1;
        }
    }

    return g;
}

} // namespace exp0012
