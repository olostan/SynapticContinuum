#pragma once

#include "common.hpp"
#include "m1_stream.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace exp0008 {

enum class PacketProvenance : uint8_t {
    OBS = 0,
    INT = 1,
    ACT = 2
};

struct C3Codelet {
    std::array<uint8_t, 64> kappa{};
    uint8_t len{16};
    uint32_t tag{0};
    uint64_t lineage_id{0}; // unique persistent lineage ID (distinct from content hash tag!)
    std::array<uint8_t, 4> rho{0, 0, 0, 0};
    double energy{0.0};
    double age{0.0};

    void recompute_tag() noexcept {
        uint8_t k = std::min<uint8_t>(8, len);
        tag = fnv1a_32(kappa.data(), k);
    }
};

struct C3Packet {
    std::array<uint8_t, 16> payload{};
    uint8_t len{4};
    PacketProvenance prov{PacketProvenance::INT};
    double t_stamp{0.0};
    double energy{0.0};
    uint32_t emitter_tag{0};
    uint64_t emitter_lineage_id{0}; // exact lineage attribution (prevents unrelated copies sharing credit)
};

struct C3Site {
    uint64_t u_monomers{0};
    std::vector<C3Codelet> codelets;
    std::vector<C3Packet> packets;
    std::array<double, 2> m{0.5, 0.5}; // [breadth, cadence]
    uint32_t tick_new_tags{0};
    uint32_t tick_obs_arrivals{0};
    uint32_t exec_count{0};
};

struct C3Config {
    uint32_t V_sites{64}; // 16, 64, or 256 (square 2D torus)
    uint32_t P_init{16};
    uint32_t P_max{64};
    uint32_t S_max{64};
    uint64_t u_init_per_site{1024};
    uint8_t init_tape_len{16};
    uint32_t T_max_fuel{64};

    double init_codelet_energy{2.0};
    double E_cap_per_slot{8.0};
    double e_obs_endow{1.5};
    double c_min{0.05};
    double c_op{0.01};
    double c_emit{0.10};
    double c_split{0.30};
    double delta_match{4.0};
    double pkt_expire{20.0};

    // SSA & diffusion rates
    double k_cc{0.6};
    double k_pkt{0.8};
    double D_p{0.08};
    double D_s{0.12};
    double dt_diff{0.5};
    double gamma_m{0.25};
    double D_m{0.15};
    std::array<double, 2> m_base{0.5, 0.5};

    // Variant / intervention flags
    bool frozen_tape{false};
    bool random_mutation{false};
    bool decoupled_mod{false};
    bool enable_recycling{false}; // R3 optional bounded turnover of depleted/old codelets (exact M_tot!)
    bool disable_copy_split{false}; // PI #3: bilateral STORE_PKT rewrite arm without built-in COPY_SPLIT
    bool strict_causal_harvest{false}; // PI #3: strict pre-obs INT (t < t_obs, len>=4, chance-corrected, zero free rho)
    double ambient_energy_inflow{0.0}; // PI #3: bounded unstructured ambient inflow per site per diff tick (capped by E_cap)
    double max_unfunded_age{50.0};
    bool monitor_enabled{true};
    double t_horizon{5000.0};
    double t_novel{3000.0}; // independent of t_horizon (R2 prefix stability)
    std::string variant_name{"default"};
};

class C3Engine {
public:
    C3Config cfg{};
    uint32_t grid_side{8};
    uint64_t root_seed{101};
    uint64_t cond_id{0};
    Xoshiro256SS rng{};
    M1Stream stream{};
    WorkCounters counters{};
    LineageRingBuffer lineage{};
    OnlineDetector detector{};
    StatusCode status{StatusCode::RUNNING};
    std::string stop_witness{};

    std::vector<C3Site> sites;
    uint64_t M_tot_initial{0};
    double E_cap{0.0};
    double E_tot{0.0};
    double t_now{0.0};
    double next_diff_tick{0.5};

    // Per-class SSA counters & operator telemetry (R3: never conflate diffusion with VM executions!)
    uint64_t next_lineage_id{1};
    uint64_t n_vm_cc{0};
    uint64_t n_vm_pkt{0};
    uint64_t n_vm_opcodes{0};
    uint64_t n_diff_p{0};
    uint64_t n_diff_s{0};
    uint64_t recycled_count{0};
    uint64_t copy_split_count{0};
    uint64_t rewrite_op_count{0};
    uint64_t emit_op_count{0};
    uint64_t sensory_harvest_count{0};
    double sensory_harvest_energy{0.0};
    uint64_t causal_int_harvest_count{0};
    double causal_int_harvest_energy{0.0};
    double causal_int_match_sum{0.0};
    uint64_t rho_harvest_count{0};
    double rho_harvest_energy{0.0};
    double ambient_inflow_energy_total{0.0};
    bool monoculture_flagged{false};

    // Telemetry accumulators (read-only)
    uint64_t win_mutations{0};
    uint64_t next_tel_exec{1000};

    inline uint64_t compute_total_mass() const noexcept {
        uint64_t m = 0;
        for (const auto& st : sites) {
            m += st.u_monomers;
            for (const auto& p : st.codelets) m += p.len;
            for (const auto& s : st.packets) m += s.len;
        }
        return m;
    }

    inline double compute_total_energy() const noexcept {
        double e = 0.0;
        for (const auto& st : sites) {
            for (const auto& p : st.codelets) e += p.energy;
            for (const auto& s : st.packets) e += s.energy;
        }
        return e;
    }

    inline uint32_t neighbor_site(uint32_t v, int dir) const noexcept {
        uint32_t r = v / grid_side;
        uint32_t c = v % grid_side;
        if (dir == 0) r = (r + grid_side - 1) % grid_side;
        else if (dir == 1) r = (r + 1) % grid_side;
        else if (dir == 2) c = (c + grid_side - 1) % grid_side;
        else c = (c + 1) % grid_side;
        return r * grid_side + c;
    }

    void init(const C3Config& c, uint64_t seed, uint64_t cid, InputMode imode) {
        double t0 = monotonic_now_sec();
        cfg = c;
        root_seed = seed;
        cond_id = cid;
        grid_side = static_cast<uint32_t>(std::lround(std::sqrt(double(cfg.V_sites))));
        if (grid_side * grid_side != cfg.V_sites) {
            grid_side = std::max<uint32_t>(2, grid_side);
            cfg.V_sites = grid_side * grid_side;
        }

        // R2 paired initialization: initial codelets depend ONLY on (root_seed, 0), NOT cond_id!
        rng.seed(derive_seed(seed, 0ULL, 0x43334C4FULL));
        stream.init(imode, seed, 0ULL, cfg.t_horizon, cfg.t_novel);
        counters = WorkCounters{};
        lineage = LineageRingBuffer{};
        detector = OnlineDetector{};
        status = StatusCode::RUNNING;
        stop_witness.clear();

        E_cap = cfg.E_cap_per_slot * double(cfg.V_sites) * double(cfg.P_max);
        sites.assign(cfg.V_sites, C3Site{});
        E_tot = 0.0;
        next_lineage_id = 1;
        n_vm_cc = n_vm_pkt = n_vm_opcodes = n_diff_p = n_diff_s = recycled_count = 0;
        causal_int_harvest_count = rho_harvest_count = 0;
        causal_int_harvest_energy = causal_int_match_sum = rho_harvest_energy = ambient_inflow_energy_total = 0.0;

        for (uint32_t v = 0; v < cfg.V_sites; ++v) {
            sites[v].u_monomers = cfg.u_init_per_site;
            sites[v].m = cfg.m_base;
            sites[v].codelets.reserve(cfg.P_max);
            sites[v].packets.reserve(cfg.S_max);
            for (uint32_t k = 0; k < cfg.P_init; ++k) {
                C3Codelet p;
                p.len = cfg.init_tape_len;
                for (uint8_t b = 0; b < p.len; ++b) {
                    p.kappa[b] = static_cast<uint8_t>(rng.next_u64() & 0xffu);
                }
                p.recompute_tag();
                p.lineage_id = next_lineage_id++;
                p.energy = cfg.init_codelet_energy;
                p.age = 0.0;
                E_tot += p.energy;
                sites[v].codelets.push_back(p);
            }
        }
        M_tot_initial = compute_total_mass();
        t_now = 0.0;
        next_diff_tick = cfg.dt_diff;
        copy_split_count = 0;
        rewrite_op_count = 0;
        emit_op_count = 0;
        sensory_harvest_count = 0;
        sensory_harvest_energy = 0.0;
        monoculture_flagged = false;
        win_mutations = 0;
        next_tel_exec = 1000;
        counters.t_init_sec = monotonic_now_sec() - t0;
    }

    static inline double prefix_match(const uint8_t* a, uint8_t la, const uint8_t* b, uint8_t lb) noexcept {
        uint8_t L = std::min(la, lb);
        if (L == 0) return 0.0;
        double acc = 0.0;
        for (uint8_t i = 0; i < L; ++i) {
            double diff = std::abs(double(a[i]) - double(b[i])) / 255.0;
            acc += (1.0 - diff);
        }
        return acc / double(L);
    }

    // Bounded 11-op deterministic VM execution for one codelet interacting with either a partner tape or a packet
    void run_vm(uint32_t v, size_t p_idx, uint8_t* partner_buf, uint8_t partner_len,
                bool partner_writable, uint32_t fuel_budget, double mut_rate) {
        auto& st = sites[v];
        // Note: COPY_SPLIT may append to st.codelets, so access st.codelets[p_idx] by index!
        uint8_t pc = 0;
        uint8_t A = 0;
        uint8_t ptr = 0;
        uint8_t pkt_ptr = 0;
        std::array<uint8_t, 16> out_buf{};
        uint8_t out_len = 0;

        for (uint32_t step = 0; step < fuel_budget; ++step) {
            C3Codelet& p = st.codelets[p_idx];
            if (p.energy < cfg.c_op) break;
            p.energy -= cfg.c_op;
            E_tot -= cfg.c_op;
            n_vm_opcodes++;

            uint8_t len = p.len;
            uint8_t op = p.kappa[pc % len] % 11;
            uint8_t arg = p.kappa[(pc + 1) % len];

            switch (op) {
                case 0: // NOP
                    pc = static_cast<uint8_t>((pc + 1) % len);
                    break;
                case 1: // LOAD_A
                    A = p.rho[arg & 3u];
                    pc = static_cast<uint8_t>((pc + 2) % len);
                    break;
                case 2: // STORE_A
                    p.rho[arg & 3u] = A;
                    pc = static_cast<uint8_t>((pc + 2) % len);
                    break;
                case 3: // LOAD_PKT (reads packet or partner tape)
                    if (partner_buf && partner_len > 0) {
                        A = partner_buf[pkt_ptr % partner_len];
                        pkt_ptr++;
                    }
                    pc = static_cast<uint8_t>((pc + 1) % len);
                    break;
                case 4: // STORE_PKT (writes out_buf OR rewrites partner tape in bimolecular reaction)
                    if (partner_writable && partner_buf && partner_len > 0 && !cfg.frozen_tape) {
                        uint8_t idx = ptr % partner_len;
                        if (partner_buf[idx] != A) {
                            partner_buf[idx] = A;
                            rewrite_op_count++;
                            counters.n_plasticity_updates++;
                            win_mutations++;
                        }
                        ptr++;
                    } else if (out_len < 16) {
                        out_buf[out_len++] = A;
                    }
                    pc = static_cast<uint8_t>((pc + 1) % len);
                    break;
                case 5: // ADD
                    A = static_cast<uint8_t>(A + arg);
                    pc = static_cast<uint8_t>((pc + 2) % len);
                    break;
                case 6: // XOR
                    A = static_cast<uint8_t>(A ^ arg);
                    pc = static_cast<uint8_t>((pc + 2) % len);
                    break;
                case 7: // CMP_EQ
                    A = (A == p.rho[arg & 3u]) ? 1 : 0;
                    pc = static_cast<uint8_t>((pc + 2) % len);
                    break;
                case 8: // JNZ
                    if (A != 0) pc = static_cast<uint8_t>((pc + 1 + (arg % 8u)) % len);
                    else pc = static_cast<uint8_t>((pc + 2) % len);
                    break;
                case 9: { // EMIT (strictly draws mass from u_v, VM enforces INT provenance!)
                    if (out_len >= 1 && st.u_monomers >= out_len && st.packets.size() < cfg.S_max && p.energy >= cfg.c_emit) {
                        st.u_monomers -= out_len;
                        p.energy -= cfg.c_emit;
                        double pkt_e = 0.5 * cfg.c_emit;
                        E_tot -= 0.5 * cfg.c_emit; // 50% dissipated
                        C3Packet pkt;
                        pkt.len = out_len;
                        std::memcpy(pkt.payload.data(), out_buf.data(), out_len);
                        pkt.prov = PacketProvenance::INT; // non-forgeable provenance!
                        pkt.t_stamp = t_now;
                        pkt.energy = pkt_e;
                        pkt.emitter_tag = p.tag;
                        pkt.emitter_lineage_id = p.lineage_id;
                        st.packets.push_back(pkt);
                        out_len = 0;
                        emit_op_count++;
                    }
                    pc = static_cast<uint8_t>((pc + 1) % len);
                    break;
                }
                case 10: { // COPY_SPLIT (strictly draws mass from u_v)
                    if (!cfg.frozen_tape && !cfg.disable_copy_split && st.u_monomers >= len && st.codelets.size() < cfg.P_max && p.energy >= cfg.c_split) {
                        st.u_monomers -= len;
                        C3Codelet child = p;
                        child.age = 0.0;
                        child.lineage_id = next_lineage_id++;
                        child.rho = {0, 0, 0, 0};
                        double e_child = 0.45 * p.energy;
                        double e_diss = 0.10 * p.energy;
                        p.energy = 0.45 * p.energy;
                        child.energy = e_child;
                        E_tot -= e_diss;
                        uint32_t parent_tag = p.tag;
                        for (uint8_t b = 0; b < child.len; ++b) {
                            if (rng.next_uniform() < mut_rate) {
                                child.kappa[b] = static_cast<uint8_t>(rng.next_u64() & 0xffu);
                                win_mutations++;
                            }
                        }
                        child.recompute_tag();
                        if (child.tag != parent_tag) st.tick_new_tags++;
                        lineage.record(parent_tag, child.tag, v, 1, t_now);
                        st.codelets.push_back(child); // may reallocate st.codelets; next iter re-fetches reference
                        copy_split_count++;
                        counters.n_plasticity_updates++;
                    }
                    pc = static_cast<uint8_t>((pc + 1) % len);
                    break;
                }
            }
        }
    }

    // Compute per-site propensities (piecewise-constant between diffusion/mod ticks)
    struct SiteRates {
        double r_cc{0.0};
        double r_pkt{0.0};
        double r_dp{0.0};
        double r_ds{0.0};
        double total() const noexcept { return r_cc + r_pkt + r_dp + r_ds; }
    };

    SiteRates compute_site_rates(uint32_t v) const noexcept {
        const auto& st = sites[v];
        SiteRates sr;
        uint32_t n_p = static_cast<uint32_t>(st.codelets.size());
        uint32_t n_funded = 0;
        for (const auto& p : st.codelets) {
            if (p.energy >= cfg.c_min) n_funded++;
        }
        uint32_t n_s_funded = 0;
        uint32_t n_s_active = 0;
        for (const auto& s : st.packets) {
            if (s.energy > 0.0) n_s_active++;
            if ((s.prov == PacketProvenance::OBS && s.energy >= cfg.c_min) || n_funded > 0) {
                n_s_funded++;
            }
        }
        double cad = 0.5 + st.m[1];
        if (n_funded > 0 && n_p >= 2) {
            sr.r_cc = cfg.k_cc * cad * double(n_funded) * double(n_p - 1) / double(cfg.P_max);
        }
        if (n_p > 0 && n_s_funded > 0) {
            sr.r_pkt = cfg.k_pkt * cad * double(n_p) * double(n_s_funded) / double(cfg.P_max);
        }
        if (n_funded > 0) {
            sr.r_dp = cfg.D_p * double(n_funded);
        }
        if (n_s_active > 0) {
            sr.r_ds = cfg.D_s * double(n_s_active);
        }
        return sr;
    }

    // Scheduled diffusion/modulation tick + packet expiration + exact mass-conserving monomer diffusion
    void do_diff_tick(double t) {
        t_now = t;
        counters.t_sim = t_now;
        counters.n_ticks++;
        const uint32_t V = cfg.V_sites;
        std::vector<std::array<double, 2>> m_next(V);

        for (uint32_t v = 0; v < V; ++v) {
            auto& st = sites[v];
            // Age codelets & optional bounded recycling of depleted/old codelets (exact mass return to u_monomers!)
            if (cfg.enable_recycling) {
                size_t wp = 0;
                for (size_t i = 0; i < st.codelets.size(); ++i) {
                    st.codelets[i].age += cfg.dt_diff;
                    if (st.codelets[i].energy < cfg.c_min && st.codelets[i].age > cfg.max_unfunded_age && st.codelets.size() > 2) {
                        st.u_monomers += st.codelets[i].len;
                        E_tot -= st.codelets[i].energy;
                        recycled_count++;
                    } else {
                        if (wp != i) st.codelets[wp] = st.codelets[i];
                        wp++;
                    }
                }
                st.codelets.resize(wp);
            } else {
                for (auto& p : st.codelets) p.age += cfg.dt_diff;
            }
            // Expire old packets returning exact byte mass to u_monomers
            size_t write_i = 0;
            for (size_t i = 0; i < st.packets.size(); ++i) {
                if (t_now - st.packets[i].t_stamp > cfg.pkt_expire) {
                    st.u_monomers += st.packets[i].len;
                    E_tot -= st.packets[i].energy;
                } else {
                    if (write_i != i) st.packets[write_i] = st.packets[i];
                    write_i++;
                }
            }
            st.packets.resize(write_i);

            if (cfg.decoupled_mod) {
                m_next[v] = cfg.m_base;
            } else {
                std::array<double, 2> lap{0.0, 0.0};
                for (int d = 0; d < 4; ++d) {
                    uint32_t nb = neighbor_site(v, d);
                    lap[0] += sites[nb].m[0] - st.m[0];
                    lap[1] += sites[nb].m[1] - st.m[1];
                }
                double src0 = 0.2 * std::min(1.0, double(st.tick_new_tags) / 4.0);
                double src1 = 0.2 * std::min(1.0, double(st.tick_obs_arrivals) / 2.0);
                m_next[v][0] = std::clamp(st.m[0] + cfg.dt_diff * (-cfg.gamma_m * (st.m[0] - cfg.m_base[0]) + cfg.D_m * lap[0] + src0), 0.0, 1.0);
                m_next[v][1] = std::clamp(st.m[1] + cfg.dt_diff * (-cfg.gamma_m * (st.m[1] - cfg.m_base[1]) + cfg.D_m * lap[1] + src1), 0.0, 1.0);
            }
            st.tick_new_tags = 0;
            st.tick_obs_arrivals = 0;
        }
        for (uint32_t v = 0; v < V; ++v) sites[v].m = m_next[v];

        // Exact integer mass-conserving monomer diffusion across torus neighbors
        // (prevents irreversible mass pumping out of sensory sites)
        for (uint32_t v = 0; v < V; ++v) {
            for (int d : {1, 3}) { // right and down edges once each
                uint32_t nb = neighbor_site(v, d);
                if (sites[v].u_monomers > sites[nb].u_monomers + 1) {
                    uint64_t flux = (sites[v].u_monomers - sites[nb].u_monomers) / 8;
                    if (flux > 0) {
                        sites[v].u_monomers -= flux;
                        sites[nb].u_monomers += flux;
                    }
                } else if (sites[nb].u_monomers > sites[v].u_monomers + 1) {
                    uint64_t flux = (sites[nb].u_monomers - sites[v].u_monomers) / 8;
                    if (flux > 0) {
                        sites[nb].u_monomers -= flux;
                        sites[v].u_monomers += flux;
                    }
                }
            }
        }

        if (E_tot < 0.0) E_tot = 0.0;
        // PI #3 bounded unstructured ambient energy inflow (independent of sensory skill, capped by E_cap)
        if (cfg.ambient_energy_inflow > 0.0 && E_tot < E_cap) {
            double total_budget = std::min(cfg.ambient_energy_inflow * double(V), E_cap - E_tot);
            double per_site = total_budget / double(V);
            for (uint32_t v = 0; v < V; ++v) {
                auto& st = sites[v];
                if (st.codelets.empty()) continue;
                double per_c = per_site / double(st.codelets.size());
                for (auto& p : st.codelets) p.energy += per_c;
                E_tot += per_site;
                ambient_inflow_energy_total += per_site;
            }
        }
        next_diff_tick += cfg.dt_diff;
    }

    // Inject M1 OBS packet at site (ch % V_sites) preserving exact M_tot & E_cap
    void inject_obs(const M1Event& ev) {
        t_now = ev.t;
        counters.t_sim = t_now;
        counters.n_ticks++;
        uint32_t v = static_cast<uint32_t>(ev.channel) % cfg.V_sites;
        auto& st = sites[v];
        st.tick_obs_arrivals++;
        if (st.u_monomers < 4 || st.packets.size() >= cfg.S_max) return;

        double endow = std::max(0.0, std::min(cfg.e_obs_endow, E_cap - E_tot));
        st.u_monomers -= 4;
        uint8_t b1 = static_cast<uint8_t>(std::clamp((ev.value + 1.0) * 127.5, 0.0, 255.0));
        C3Packet pkt;
        pkt.len = 4;
        pkt.payload[0] = static_cast<uint8_t>(ev.channel);
        pkt.payload[1] = b1;
        pkt.payload[2] = static_cast<uint8_t>(ev.channel * 21);
        pkt.payload[3] = static_cast<uint8_t>(255u - b1);
        pkt.prov = PacketProvenance::OBS;
        pkt.t_stamp = t_now;
        pkt.energy = endow;
        pkt.emitter_tag = 0;
        E_tot += endow;
        st.packets.push_back(pkt);
    }

    // Execute one Gillespie SSA event at chosen site & channel
    void execute_ssa_event(uint32_t v, int channel_kind) {
        auto& st = sites[v];
        double mut_rate = cfg.random_mutation ? 0.25 : (0.005 + 0.04 * st.m[0]);

        if (channel_kind == 0) {
            // Bimolecular codelet-codelet reaction: BOTH codelets interact & rewrite each other's tapes!
            std::vector<size_t> funded;
            for (size_t i = 0; i < st.codelets.size(); ++i) {
                if (st.codelets[i].energy >= cfg.c_min) funded.push_back(i);
            }
            if (funded.empty() || st.codelets.size() < 2) return;
            size_t i = funded[static_cast<size_t>(rng.next_bounded(funded.size()))];
            size_t j = static_cast<size_t>(rng.next_bounded(st.codelets.size() - 1));
            if (j >= i) j++;

            // Snapshot partner j's tape pointer safely by index (note: run_vm might push_back a child!)
            // First i executes on j's tape, then j executes on i's tape (fuel = T_max / 2 each)
            std::array<uint8_t, 64> tmp_j = st.codelets[j].kappa;
            uint8_t len_j = st.codelets[j].len;
            run_vm(v, i, tmp_j.data(), len_j, true, cfg.T_max_fuel / 2, mut_rate);
            st.codelets[j].kappa = tmp_j;
            st.codelets[j].recompute_tag();

            std::array<uint8_t, 64> tmp_i = st.codelets[i].kappa;
            uint8_t len_i = st.codelets[i].len;
            run_vm(v, j, tmp_i.data(), len_i, true, cfg.T_max_fuel / 2, mut_rate);
            st.codelets[i].kappa = tmp_i;
            st.codelets[i].recompute_tag();

            st.exec_count++;
            n_vm_cc++;
            counters.n_executed++;
        } else if (channel_kind == 1) {
            // Codelet-packet reaction + purely local CAUSAL OBS prefix-byte energy harvest
            if (st.codelets.empty() || st.packets.empty()) return;
            size_t p_idx = static_cast<size_t>(rng.next_bounded(st.codelets.size()));
            size_t s_idx = static_cast<size_t>(rng.next_bounded(st.packets.size()));

            if (st.packets[s_idx].prov == PacketProvenance::OBS) {
                auto& s_obs = st.packets[s_idx];
                if (cfg.strict_causal_harvest) {
                    // PI #3 strict prediction-specific arm:
                    // - ZERO free rho reward
                    // - Strict pre-observation emission: sp.t_stamp < s_obs.t_stamp
                    // - Lineage-attributed, within delta_match, full 4-byte payload (sp.len >= 4)
                    // - Chance-corrected sharper kernel: excess = max(0, (m - 2/3) / (1/3)), score = excess^2
                    double best_score = 0.0;
                    double best_raw_m = 0.0;
                    for (const auto& sp : st.packets) {
                        if (sp.prov == PacketProvenance::INT &&
                            sp.t_stamp < s_obs.t_stamp &&
                            (s_obs.t_stamp - sp.t_stamp) <= cfg.delta_match &&
                            sp.emitter_lineage_id == st.codelets[p_idx].lineage_id &&
                            sp.len >= 4) {
                            double m_val = prefix_match(sp.payload.data(), sp.len, s_obs.payload.data(), s_obs.len);
                            double excess = std::max(0.0, (m_val - (2.0 / 3.0)) / (1.0 / 3.0));
                            double sc = excess * excess;
                            if (sc > best_score) {
                                best_score = sc;
                                best_raw_m = m_val;
                            }
                        }
                    }
                    double dE = std::min(s_obs.energy, 1.0 * best_score);
                    if (dE > 0.0) {
                        s_obs.energy -= dE;
                        st.codelets[p_idx].energy += dE;
                        sensory_harvest_count++;
                        sensory_harvest_energy += dE;
                        causal_int_harvest_count++;
                        causal_int_harvest_energy += dE;
                        causal_int_match_sum += best_raw_m;
                    }
                } else {
                    // Original WP-01 continuity control (tracks rho vs INT attribution separately)
                    double rho_m = prefix_match(st.codelets[p_idx].rho.data(), 4, s_obs.payload.data(), s_obs.len) * 0.25;
                    double best_match = rho_m;
                    bool from_int = false;
                    double best_raw_int = 0.0;
                    for (const auto& sp : st.packets) {
                        if (sp.prov == PacketProvenance::INT &&
                            sp.t_stamp <= s_obs.t_stamp &&
                            (s_obs.t_stamp - sp.t_stamp) <= cfg.delta_match &&
                            sp.emitter_lineage_id == st.codelets[p_idx].lineage_id) {
                            double m_val = prefix_match(sp.payload.data(), sp.len, s_obs.payload.data(), s_obs.len);
                            if (m_val > best_match) {
                                best_match = m_val;
                                from_int = true;
                                best_raw_int = m_val;
                            }
                        }
                    }
                    double dE = std::min(s_obs.energy, 1.0 * best_match);
                    if (dE > 0.0) {
                        s_obs.energy -= dE;
                        st.codelets[p_idx].energy += dE;
                        sensory_harvest_count++;
                        sensory_harvest_energy += dE;
                        if (from_int) {
                            causal_int_harvest_count++;
                            causal_int_harvest_energy += dE;
                            causal_int_match_sum += best_raw_int;
                        } else {
                            rho_harvest_count++;
                            rho_harvest_energy += dE;
                        }
                    }
                }
            }

            if (st.codelets[p_idx].energy >= cfg.c_min) {
                std::array<uint8_t, 16> pbuf = st.packets[s_idx].payload;
                uint8_t plen = st.packets[s_idx].len;
                run_vm(v, p_idx, pbuf.data(), plen, false, cfg.T_max_fuel, mut_rate);
                st.exec_count++;
                n_vm_pkt++;
                counters.n_executed++;
            }
        } else if (channel_kind == 2) {
            // Codelet diffusion to random 4-neighbor
            std::vector<size_t> funded;
            for (size_t i = 0; i < st.codelets.size(); ++i) {
                if (st.codelets[i].energy >= cfg.c_min) funded.push_back(i);
            }
            if (funded.empty()) return;
            uint32_t nb = neighbor_site(v, static_cast<int>(rng.next_bounded(4)));
            if (sites[nb].codelets.size() >= cfg.P_max) return;
            size_t idx = funded[static_cast<size_t>(rng.next_bounded(funded.size()))];
            sites[nb].codelets.push_back(st.codelets[idx]);
            st.codelets[idx] = st.codelets.back();
            st.codelets.pop_back();
            st.exec_count++;
            n_diff_p++;
            counters.n_executed++;
        } else {
            // Packet diffusion to random 4-neighbor
            std::vector<size_t> active;
            for (size_t i = 0; i < st.packets.size(); ++i) {
                if (st.packets[i].energy > 0.0) active.push_back(i);
            }
            if (active.empty()) return;
            uint32_t nb = neighbor_site(v, static_cast<int>(rng.next_bounded(4)));
            if (sites[nb].packets.size() >= cfg.S_max) return;
            size_t idx = active[static_cast<size_t>(rng.next_bounded(active.size()))];
            sites[nb].packets.push_back(st.packets[idx]);
            st.packets[idx] = st.packets.back();
            st.packets.pop_back();
            st.exec_count++;
            n_diff_s++;
            counters.n_executed++;
        }
    }

    // Strict full-developmental-closure ABSORBING_EXTINCTION check (R3: also checks packets, m_v, and monomer uniformity!)
    bool check_absorbing_extinction(double lambda_tot) noexcept {
        if (!cfg.monitor_enabled) return false;
        if (lambda_tot > 0.0) return false;
        if (stream.has_future_events_after(t_now)) return false;
        uint64_t u_min = UINT64_MAX, u_max = 0;
        for (const auto& st : sites) {
            if (cfg.ambient_energy_inflow > 0.0 && !st.codelets.empty()) return false;
            if (!st.packets.empty()) return false; // pending packet expiry can change monomers
            if (std::abs(st.m[0] - cfg.m_base[0]) > 1e-12 || std::abs(st.m[1] - cfg.m_base[1]) > 1e-12) return false;
            if (st.u_monomers < u_min) u_min = st.u_monomers;
            if (st.u_monomers > u_max) u_max = st.u_monomers;
        }
        if (u_max > u_min + 7) return false; // monomer diffusion flux > 0 still active!
        return true;
    }

    void compute_pop_stats(uint64_t& n_codelets, uint64_t& n_funded, uint64_t& n_unique_tags, uint64_t& n_packets) const noexcept {
        n_codelets = 0; n_funded = 0; n_unique_tags = 0; n_packets = 0;
        std::vector<uint32_t> tags;
        for (const auto& st : sites) {
            n_codelets += st.codelets.size();
            n_packets += st.packets.size();
            for (const auto& p : st.codelets) {
                if (p.energy >= cfg.c_min) n_funded++;
                tags.push_back(p.tag);
            }
        }
        if (!tags.empty()) {
            std::sort(tags.begin(), tags.end());
            n_unique_tags = 1;
            for (size_t i = 1; i < tags.size(); ++i) {
                if (tags[i] != tags[i - 1]) n_unique_tags++;
            }
        }
    }

    void record_telemetry_if_due() {
        if (!cfg.monitor_enabled) return;
        if (counters.n_executed < next_tel_exec) return;
        next_tel_exec = counters.n_executed + 1000;

        TelemetryFrame tf;
        tf.n_executed = counters.n_executed;
        tf.t_sim = t_now;

        std::array<double, 8> occ{};
        occ.fill(0.0);
        uint64_t total_p = 0;
        std::vector<uint32_t> tags;
        double sum_e = 0.0;
        double sum_m = 0.0;
        for (uint32_t v = 0; v < cfg.V_sites; ++v) {
            const auto& st = sites[v];
            total_p += st.codelets.size();
            sum_m += (st.m[0] - 0.5) * (st.m[0] - 0.5) + (st.m[1] - 0.5) * (st.m[1] - 0.5);
            for (const auto& p : st.codelets) {
                tags.push_back(p.tag);
                sum_e += p.energy;
                int bin = std::min(7, static_cast<int>(p.energy * 2.0));
                occ[bin] += 1.0;
            }
        }
        if (total_p > 0) {
            for (double& x : occ) x /= double(total_p);
            std::sort(tags.begin(), tags.end());
            size_t uniq = 1, max_run = 1, cur_run = 1;
            for (size_t i = 1; i < tags.size(); ++i) {
                if (tags[i] == tags[i - 1]) {
                    if (++cur_run > max_run) max_run = cur_run;
                } else {
                    uniq++;
                    cur_run = 1;
                }
            }
            tf.lineage_unique_ratio = double(uniq) / double(total_p);
            tf.monoculture_top1 = double(max_run) / double(total_p);
            if (tf.monoculture_top1 > 0.85 && sensory_harvest_count < 10) {
                monoculture_flagged = true;
            }
        }
        tf.mean_activity = (total_p > 0) ? (sum_e / double(total_p)) : 0.0;
        double ent = 0.0;
        for (double p : occ) if (p > 1e-12) ent -= p * std::log(p);
        tf.active_entropy = ent;
        tf.slow_drift_rate = double(win_mutations) / std::max(1.0, double(cfg.V_sites));
        tf.mod_norm = std::sqrt(sum_m / double(cfg.V_sites));
        std::vector<double> exec_f(cfg.V_sites);
        for (uint32_t v = 0; v < cfg.V_sites; ++v) exec_f[v] = double(sites[v].exec_count);
        tf.compute_gini = compute_gini(exec_f);

        detector.update(tf, occ);
        win_mutations = 0;
    }

    void run(uint64_t E_target, double wall_deadline_sec) {
        double t_start = monotonic_now_sec();
        const uint32_t V = cfg.V_sites;
        std::vector<SiteRates> rates(V);
        uint64_t iter = 0;

        while (status == StatusCode::RUNNING && counters.n_executed < E_target && t_now < cfg.t_horizon) {
            if ((++iter & 255u) == 0u) {
                if (g_exp0008_stop_flag || monotonic_now_sec() >= wall_deadline_sec) {
                    status = StatusCode::ADMINISTRATIVE_CENSOR;
                    stop_witness = g_exp0008_stop_flag ? "SIGTERM received; clean checkpoint saved" : "Wall deadline reached";
                    break;
                }
                // Periodic exact mass conservation verification
                if (compute_total_mass() != M_tot_initial) {
                    status = StatusCode::INVALID_NUMERIC;
                    stop_witness = "Exact integer mass conservation violated in C3-local";
                    break;
                }
            }

            double lambda_tot = 0.0;
            for (uint32_t v = 0; v < V; ++v) {
                rates[v] = compute_site_rates(v);
                lambda_tot += rates[v].total();
            }

            M1Event next_obs;
            bool has_obs = stream.peek_next(next_obs);
            double t_obs = has_obs ? next_obs.t : std::numeric_limits<double>::infinity();
            double t_bound = std::min({t_obs, next_diff_tick, cfg.t_horizon});

            if (lambda_tot <= 0.0) {
                if (check_absorbing_extinction(lambda_tot)) {
                    status = StatusCode::ABSORBING_EXTINCTION;
                    stop_witness = "C3-local certified absorbing extinction (global Lambda_tot==0 AND no future OBS)";
                    break;
                }
                // QUIESCENT_WAIT: advance strictly to min(t_obs, next_diff_tick, t_horizon) (never jump over diffusion ticks!)
                counters.quiescent_jumps++;
                if (next_diff_tick <= t_obs && next_diff_tick <= cfg.t_horizon) {
                    do_diff_tick(next_diff_tick);
                } else if (has_obs && t_obs <= cfg.t_horizon) {
                    stream.pop_next(next_obs);
                    inject_obs(next_obs);
                } else {
                    t_now = cfg.t_horizon;
                    counters.t_sim = t_now;
                    status = StatusCode::COMPLETED_BUDGET;
                    stop_witness = "Reached t_horizon";
                    break;
                }
                continue;
            }

            // Piecewise-constant competing-time SSA draw (exact memoryless exponential rule)
            double tau = rng.next_exp(lambda_tot);
            counters.n_attempted++;
            if (t_now + tau < t_bound) {
                t_now += tau;
                counters.t_sim = t_now;
                double u_draw = rng.next_uniform() * lambda_tot;
                double acc = 0.0;
                uint32_t chosen_v = V - 1;
                int chosen_ch = 0;
                for (uint32_t v = 0; v < V; ++v) {
                    double rt = rates[v].total();
                    if (acc + rt >= u_draw) {
                        chosen_v = v;
                        double rem = u_draw - acc;
                        if (rem < rates[v].r_cc) chosen_ch = 0;
                        else if (rem < rates[v].r_cc + rates[v].r_pkt) chosen_ch = 1;
                        else if (rem < rates[v].r_cc + rates[v].r_pkt + rates[v].r_dp) chosen_ch = 2;
                        else chosen_ch = 3;
                        break;
                    }
                    acc += rt;
                }
                execute_ssa_event(chosen_v, chosen_ch);
                record_telemetry_if_due();
            } else {
                if (next_diff_tick <= t_obs && next_diff_tick <= cfg.t_horizon) {
                    do_diff_tick(next_diff_tick);
                } else if (has_obs && t_obs <= cfg.t_horizon) {
                    stream.pop_next(next_obs);
                    inject_obs(next_obs);
                } else {
                    t_now = cfg.t_horizon;
                    counters.t_sim = t_now;
                    status = StatusCode::COMPLETED_BUDGET;
                    stop_witness = "Reached t_horizon";
                    break;
                }
            }
        }

        if (status == StatusCode::RUNNING) {
            status = StatusCode::COMPLETED_BUDGET;
            stop_witness = (counters.n_executed >= E_target) ? "Reached E_target" : "Reached t_horizon";
        }
        counters.t_sim_pure_sec += monotonic_now_sec() - t_start;
    }

    std::string state_digest() const {
        SHA256 h;
        h.update_pod(t_now);
        h.update_pod(next_diff_tick);
        h.update_pod(E_tot);
        h.update_pod(M_tot_initial);
        h.update_pod(rng.s);
        for (const auto& st : sites) {
            h.update_pod(st.u_monomers);
            h.update_pod(st.m);
            h.update_pod(st.tick_new_tags);
            h.update_pod(st.tick_obs_arrivals);
            uint64_t np = st.codelets.size();
            h.update_pod(np);
            for (const auto& p : st.codelets) {
                h.update_pod(p.len);
                h.update(p.kappa.data(), p.len);
                h.update_pod(p.tag);
                h.update_pod(p.rho);
                h.update_pod(p.energy);
            }
            uint64_t ns = st.packets.size();
            h.update_pod(ns);
            for (const auto& s : st.packets) {
                h.update_pod(s.len);
                h.update(s.payload.data(), s.len);
                h.update_pod(s.prov);
                h.update_pod(s.t_stamp);
                h.update_pod(s.energy);
                h.update_pod(s.emitter_tag);
            }
        }
        stream.hash_state(h);
        return h.hex_digest();
    }

    std::string full_digest_with_telemetry() const {
        SHA256 h;
        std::string sd = state_digest();
        h.update(sd.data(), sd.size());
        lineage.hash_state(h);
        detector.hash_state(h);
        h.update_pod(counters.n_executed);
        h.update_pod(counters.n_ticks);
        h.update_pod(n_vm_cc); h.update_pod(n_vm_pkt); h.update_pod(n_vm_opcodes);
        h.update_pod(n_diff_p); h.update_pod(n_diff_s);
        h.update_pod(recycled_count);
        h.update_pod(causal_int_harvest_count); h.update_pod(rho_harvest_count);
        return h.hex_digest();
    }

    std::vector<uint8_t> serialize_checkpoint(const std::string& config_hash, const std::string& git_sha) const {
        BinaryWriter wtr;
        wtr.str("C3_LOCAL");
        wtr.str(config_hash);
        wtr.str(git_sha);
        wtr.pod(cfg.V_sites); wtr.pod(cfg.P_init); wtr.pod(cfg.P_max); wtr.pod(cfg.S_max);
        wtr.pod(cfg.u_init_per_site); wtr.pod(cfg.init_tape_len); wtr.pod(cfg.T_max_fuel);
        wtr.pod(cfg.init_codelet_energy); wtr.pod(cfg.E_cap_per_slot); wtr.pod(cfg.e_obs_endow);
        wtr.pod(cfg.c_min); wtr.pod(cfg.c_op); wtr.pod(cfg.c_emit); wtr.pod(cfg.c_split);
        wtr.pod(cfg.delta_match); wtr.pod(cfg.pkt_expire);
        wtr.pod(cfg.k_cc); wtr.pod(cfg.k_pkt); wtr.pod(cfg.D_p); wtr.pod(cfg.D_s);
        wtr.pod(cfg.dt_diff); wtr.pod(cfg.gamma_m); wtr.pod(cfg.D_m); wtr.pod(cfg.m_base);
        wtr.pod(cfg.frozen_tape); wtr.pod(cfg.random_mutation); wtr.pod(cfg.decoupled_mod);
        wtr.pod(cfg.enable_recycling); wtr.pod(cfg.disable_copy_split); wtr.pod(cfg.strict_causal_harvest);
        wtr.pod(cfg.ambient_energy_inflow); wtr.pod(cfg.max_unfunded_age);
        wtr.pod(cfg.monitor_enabled); wtr.pod(cfg.t_horizon); wtr.pod(cfg.t_novel); wtr.str(cfg.variant_name);

        wtr.pod(grid_side); wtr.pod(root_seed); wtr.pod(cond_id); wtr.pod(rng.s);
        stream.serialize(wtr);
        wtr.pod(counters); lineage.serialize(wtr); detector.serialize(wtr);
        wtr.pod(status); wtr.str(stop_witness);
        wtr.pod(M_tot_initial); wtr.pod(E_cap); wtr.pod(E_tot); wtr.pod(t_now); wtr.pod(next_diff_tick);
        wtr.pod(next_lineage_id); wtr.pod(n_vm_cc); wtr.pod(n_vm_pkt); wtr.pod(n_vm_opcodes);
        wtr.pod(n_diff_p); wtr.pod(n_diff_s); wtr.pod(recycled_count);
        wtr.pod(copy_split_count); wtr.pod(rewrite_op_count); wtr.pod(emit_op_count);
        wtr.pod(sensory_harvest_count); wtr.pod(sensory_harvest_energy);
        wtr.pod(causal_int_harvest_count); wtr.pod(causal_int_harvest_energy); wtr.pod(causal_int_match_sum);
        wtr.pod(rho_harvest_count); wtr.pod(rho_harvest_energy); wtr.pod(ambient_inflow_energy_total);
        wtr.pod(monoculture_flagged);
        wtr.pod(win_mutations); wtr.pod(next_tel_exec);

        for (const auto& st : sites) {
            wtr.pod(st.u_monomers); wtr.pod(st.m);
            wtr.pod(st.tick_new_tags); wtr.pod(st.tick_obs_arrivals); wtr.pod(st.exec_count);
            wtr.vec(st.codelets);
            wtr.vec(st.packets);
        }
        return wtr.buf;
    }

    void deserialize_checkpoint(const std::vector<uint8_t>& buf, std::string* out_cfg_hash = nullptr, std::string* out_git_sha = nullptr) {
        BinaryReader rdr{buf.data(), buf.size(), 0};
        std::string tag, chash, gsha;
        rdr.str(tag);
        if (tag != "C3_LOCAL") throw std::runtime_error("Checkpoint substrate mismatch: " + tag);
        rdr.str(chash); rdr.str(gsha);
        if (out_cfg_hash) *out_cfg_hash = chash;
        if (out_git_sha) *out_git_sha = gsha;

        rdr.pod(cfg.V_sites); rdr.pod(cfg.P_init); rdr.pod(cfg.P_max); rdr.pod(cfg.S_max);
        rdr.pod(cfg.u_init_per_site); rdr.pod(cfg.init_tape_len); rdr.pod(cfg.T_max_fuel);
        rdr.pod(cfg.init_codelet_energy); rdr.pod(cfg.E_cap_per_slot); rdr.pod(cfg.e_obs_endow);
        rdr.pod(cfg.c_min); rdr.pod(cfg.c_op); rdr.pod(cfg.c_emit); rdr.pod(cfg.c_split);
        rdr.pod(cfg.delta_match); rdr.pod(cfg.pkt_expire);
        rdr.pod(cfg.k_cc); rdr.pod(cfg.k_pkt); rdr.pod(cfg.D_p); rdr.pod(cfg.D_s);
        rdr.pod(cfg.dt_diff); rdr.pod(cfg.gamma_m); rdr.pod(cfg.D_m); rdr.pod(cfg.m_base);
        rdr.pod(cfg.frozen_tape); rdr.pod(cfg.random_mutation); rdr.pod(cfg.decoupled_mod);
        rdr.pod(cfg.enable_recycling); rdr.pod(cfg.disable_copy_split); rdr.pod(cfg.strict_causal_harvest);
        rdr.pod(cfg.ambient_energy_inflow); rdr.pod(cfg.max_unfunded_age);
        rdr.pod(cfg.monitor_enabled); rdr.pod(cfg.t_horizon); rdr.pod(cfg.t_novel); rdr.str(cfg.variant_name);

        rdr.pod(grid_side); rdr.pod(root_seed); rdr.pod(cond_id); rdr.pod(rng.s);
        stream.deserialize(rdr);
        rdr.pod(counters); lineage.deserialize(rdr); detector.deserialize(rdr);
        rdr.pod(status); rdr.str(stop_witness);
        rdr.pod(M_tot_initial); rdr.pod(E_cap); rdr.pod(E_tot); rdr.pod(t_now); rdr.pod(next_diff_tick);
        rdr.pod(next_lineage_id); rdr.pod(n_vm_cc); rdr.pod(n_vm_pkt); rdr.pod(n_vm_opcodes);
        rdr.pod(n_diff_p); rdr.pod(n_diff_s); rdr.pod(recycled_count);
        rdr.pod(copy_split_count); rdr.pod(rewrite_op_count); rdr.pod(emit_op_count);
        rdr.pod(sensory_harvest_count); rdr.pod(sensory_harvest_energy);
        rdr.pod(causal_int_harvest_count); rdr.pod(causal_int_harvest_energy); rdr.pod(causal_int_match_sum);
        rdr.pod(rho_harvest_count); rdr.pod(rho_harvest_energy); rdr.pod(ambient_inflow_energy_total);
        rdr.pod(monoculture_flagged);
        rdr.pod(win_mutations); rdr.pod(next_tel_exec);

        sites.resize(cfg.V_sites);
        for (auto& st : sites) {
            rdr.pod(st.u_monomers); rdr.pod(st.m);
            rdr.pod(st.tick_new_tags); rdr.pod(st.tick_obs_arrivals); rdr.pod(st.exec_count);
            rdr.vec(st.codelets);
            rdr.vec(st.packets);
        }
    }
};

} // namespace exp0008
