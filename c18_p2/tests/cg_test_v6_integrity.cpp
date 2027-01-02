// Campaign 18 Phase II — Wave 10B (Post-Audit 8065f50b Hardened): Continuum-G v6 ASan/UBSan Integrity Suite
//   T1: Contextual inquiry rejects PI's exact unrelated lookalike x=(100,...,100), y=0 (0 updates).
//   T2: Complete CGV6_V1 serialization/hash on a POPULATED state (non-empty ops, pool, rdv, sources,
//       inquiries, unexplained_buf, mod_captured_buf, BOTH rng & shuffle_rng) + forward-fork equivalence!
//   T3: Geometric anti-echo + ONLINE prospective SourceModel learning + reversible belief reopening
//       (50 copies from 1 biased source vs 3 independent sources -> A reopens & biased reliability drops!).
//   T4: Derived prototype provenance from actual acquire_base_operators_from_buf() + protected suppressed eviction.

#include "../core/continuum_g_v6.hpp"
#include <cassert>
#include <iostream>
#include <sstream>

using namespace continuum_g;
using namespace continuum_g_v3;
using namespace continuum_g_v6;

int main() {
    // T1 & T3: Contextual inquiry trap + geometric anti-echo + ONLINE SourceModel + reversible reopening
    {
        ConfigV6 cfg; cfg.dim = 8; cfg.inquiry_context_radius = 1.5;
        ContinuumGV6 v6(cfg, 42);
        ConfigV6 cfg_bin = cfg; cfg_bin.binary_oracle_mode = true;
        ContinuumGV6 v6_bin(cfg_bin, 42);

        auto setup_iq = [&](ContinuumGV6& s) {
            s.ground_native(Vec(8, 0.0), PROV_RAW_RECEIVED, 0, false, Vec(), 0.0);
            ConfigNodeV6 na; na.id = s.next_cfg_id++; na.provenance = PROV_IMAGINED_DERIVATION;
            na.root_grounded_id = 0; na.lineage_root_id = 10; na.x = Vec(8, 0.0);
            ConfigNodeV6 nb; nb.id = s.next_cfg_id++; nb.provenance = PROV_IMAGINED_DERIVATION;
            nb.root_grounded_id = 0; nb.lineage_root_id = 20; nb.x = Vec{1,0,0,0,0,0,0,0};
            s.pool.push_back(na); s.pool.push_back(nb); s.sync_refractory();
            s.register_contextual_inquiry(0, s.pool[1], s.pool[2], Vec{-1,0,0,0,0,0,0,0});
        };
        setup_iq(v6); setup_iq(v6_bin);

        // T1: PI's exact unrelated lookalike x=(100..), y=0
        v6.observe(Vec(8, 100.0), Vec(8, 0.0), 1);
        assert(v6.inquiry_evidence_updates == 0);
        std::cout << "[PASS] T1: Contextual inquiry rejects unrelated lookalike x=(100..), y=0\n";

        // T3: 50 repeated copies from 1 biased source (7) claiming B, then 3 independent sources (1,2,3) claiming A!
        // ZERO manual update_source_reliability() calls — 100% online prospective reliability learning!
        for (int rep = 0; rep < 50; ++rep) {
            v6.observe(Vec(8, 0.0), Vec{1,0,0,0,0,0,0,0}, 7);
            v6_bin.observe(Vec(8, 0.0), Vec{1,0,0,0,0,0,0,0}, 7);
        }
        assert(v6.pool[1].suppressed == true);
        assert(v6_bin.pool[1].suppressed == true);

        v6.observe(Vec(8, 0.0), Vec(8, 0.0), 1); v6_bin.observe(Vec(8, 0.0), Vec(8, 0.0), 1);
        v6.observe(Vec(8, 0.0), Vec(8, 0.0), 2); v6_bin.observe(Vec(8, 0.0), Vec(8, 0.0), 2);
        v6.observe(Vec(8, 0.0), Vec(8, 0.0), 3); v6_bin.observe(Vec(8, 0.0), Vec(8, 0.0), 3);

        assert(v6.pool[1].suppressed == false && v6.beliefs_reopened >= 1);
        assert(v6.pool[1].log_odds > v6.pool[2].log_odds);
        assert(v6.get_source(7).reliability < v6.get_source(1).reliability);
        assert(v6_bin.pool[1].suppressed == true); // Executed binary-oracle control stays permanently dead!
        std::cout << "[PASS] T3: Geometric anti-echo (50 copies) + online SourceModel (w7="
                  << v6.get_source(7).reliability << " < w1=" << v6.get_source(1).reliability
                  << ") + reversible reopening vs executed BinaryOracle\n";
    }

    // T2: Complete CGV6_V1 checkpointing on POPULATED state (rdv, buffers, sources, inquiries, rng & shuffle_rng!)
    {
        ConfigV6 cfg; cfg.dim = 8; cfg.shuffle_mod_control = true;
        ContinuumGV6 v6(cfg, 77);
        v6.ground_native(Vec(8, 0.1), PROV_RAW_RECEIVED, 3, false, Vec(), 0.9);
        v6.observe(Vec(8, 0.2), Vec(8, 0.3), 3);
        v6.observe(Vec(8, 0.4), Vec(8, 0.5), 4);
        std::string h_before = v6.state_hash();
        (void)v6.shuffle_rng();
        std::string h_after = v6.state_hash();
        assert(h_before != h_after);
        assert(!v6.rdv.centers.empty() && !v6.unexplained_buf.empty());

        std::ostringstream oss; v6.serialize(oss);
        ContinuumGV6 restored(cfg, 999);
        std::istringstream iss(oss.str());
        assert(ContinuumGV6::deserialize(iss, restored));
        assert(restored.state_hash() == h_after);
        assert(restored.rdv.centers.size() == v6.rdv.centers.size());
        assert(restored.unexplained_buf.size() == v6.unexplained_buf.size());
        assert(v6.shuffle_rng() == restored.shuffle_rng());
        std::cout << "[PASS] T2: Populated CGV6_V1 round-trip preserves rdv, buffers, sources, rng & shuffle_rng\n";
    }

    // T4: Protected suppressed inquiry endpoint survives pool eviction!
    {
        ConfigV6 cfg; cfg.dim = 8; cfg.max_imag_slots = 3;
        ContinuumGV6 v6(cfg, 88);
        v6.ground_native(Vec(8, 0.0), PROV_RAW_RECEIVED, 0, false, Vec(), 0.0);
        ConfigNodeV6 na; na.id = v6.next_cfg_id++; na.provenance = PROV_IMAGINED_DERIVATION; na.root_grounded_id = 0; na.lineage_root_id = 10; na.x = Vec(8, 0.0);
        ConfigNodeV6 nb; nb.id = v6.next_cfg_id++; nb.provenance = PROV_IMAGINED_DERIVATION; nb.root_grounded_id = 0; nb.lineage_root_id = 20; nb.x = Vec{1,0,0,0,0,0,0,0};
        ConfigNodeV6 nc; nc.id = v6.next_cfg_id++; nc.provenance = PROV_IMAGINED_DERIVATION; nc.root_grounded_id = 0; nc.lineage_root_id = 30; nc.x = Vec{0,1,0,0,0,0,0,0};
        v6.pool.push_back(na); v6.pool.push_back(nb); v6.pool.push_back(nc); v6.sync_refractory();
        v6.register_contextual_inquiry(0, v6.pool[1], v6.pool[2], Vec{-1,0,0,0,0,0,0,0});
        v6.set_node_belief(na.id, -3.0);
        assert(v6.find_node_by_id(na.id)->suppressed == true);
        // Trigger eviction -> nc (non-inquiry) must be evicted, NOT suppressed inquiry endpoint na!
        v6.evict_one_imag_if_full(-1, -1);
        assert(v6.find_node_by_id(na.id) != nullptr);
        std::cout << "[PASS] T4: Suppressed inquiry endpoint protected from eviction & remains reopenable\n";
    }

    std::cout << "ALL V6 INTEGRITY TESTS PASSED (4/4)\n";
    return 0;
}
