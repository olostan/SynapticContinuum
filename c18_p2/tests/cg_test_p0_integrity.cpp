// Campaign 18 Phase II — P0 Integrity Regression Test Suite (PI Review pullrequestreview-6588518960)
// Tests all 3 P0 fixes directly against adversarial traps:
//   T1: PI exact cap=1 parent-eviction trap + last-element eviction case (zero parent corruption!)
//   T2: Epistemic non-propagation (supported root != confirmed descendant; recomputed child stays ST_PROVISIONAL_DERIVED!)
//   T3: Exact IEEE-754 bit-level state_hash() sensitivity (max_depth 3->1 AND 1e-9 sub-quantization change!)
//   T4: Fail-closed deserialize() rejecting 8/8 adversarial corruptions + exact round-trip hash equality!

#include "../core/continuum_g_v3.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <sstream>

using namespace continuum_g;
using namespace continuum_g_v3;

static ChainOperator make_shift_op(int id, int D, double dx0, double dx1) {
    SubspaceOperator s;
    s.dim = D; s.rank = 1; s.valid = true; s.split_r2_y = 0.95;
    s.mu_x.assign(D, 0.0);
    s.mu_d.assign(D, 0.0); s.mu_d[0] = dx0; s.mu_d[1] = dx1;
    s.U.push_back(Vec(D, 0.0)); s.U[0][0] = 1.0;
    s.W.assign(D, 0.0);
    ChainOperator op;
    op.id = id; op.valid = true; op.split_r2_y = 0.95;
    op.layers.push_back(s);
    return op;
}

int main() {
    int passed = 0;

    // --- T1: Exact PI cap=1 Parent-Eviction Trap + Last-Element Case ---
    {
        ConfigV3 cfg; cfg.dim = 4; cfg.max_imag_slots = 1; cfg.max_depth = 3;
        ContinuumGV3 cg(cfg, 42);
        cg.ops.push_back(make_shift_op(0, 4, 2.0, 1.0));
        // Add imagined parent ID 1 (depth 1, tension 1.0) followed by grounded ID 2 (tension 0.0)
        ConfigNodeV3 n1; n1.id = 1; n1.origin = 1; n1.status = ST_PROVISIONAL_DERIVED; n1.depth = 1;
        n1.x = {3.0, 1.0, 0.0, 0.0}; n1.tension = 1.0; n1.retention_priority = 0.1;
        ConfigNodeV3 n2; n2.id = 2; n2.origin = 0; n2.status = ST_OBSERVED_FACT; n2.depth = 0;
        n2.x = {0.0, 0.0, 0.0, 0.0}; n2.tension = 0.0; n2.retention_priority = 1.0;
        cg.pool.push_back(n1); cg.pool.push_back(n2); cg.next_cfg_id = 3;
        cg.sync_refractory();

        cg.step_reaction();
        // Parent ID 1 MUST still exist intact (never evicted while in-flight!), and NO corrupted child with parent_id==2!
        bool found_p1 = false, bad_child = false;
        for (const auto& n : cg.pool) {
            if (n.id == 1 && n.depth == 1) found_p1 = true;
            if (n.id >= 3 && (n.parent_cfg_id != 1 || n.depth != 2)) bad_child = true;
        }
        assert(found_p1 && !bad_child);

        // Now test cap=2 with an extra lower-priority imagined node at last element -> parent ID 1 spawns child cleanly!
        cg.cfg.max_imag_slots = 2;
        ConfigNodeV3 n0; n0.id = 10; n0.origin = 1; n0.status = ST_PROVISIONAL_DERIVED; n0.depth = 1;
        n0.x = {-5.0, -5.0, 0.0, 0.0}; n0.tension = 0.0; n0.retention_priority = 0.01;
        cg.pool.push_back(n0);
        cg.sync_refractory();
        cg.refractory[0][0] = 0.0; cg.pool[0].tension = 1.0;
        cg.step_reaction();
        bool found_good_child = false;
        for (const auto& n : cg.pool) {
            if (n.parent_cfg_id == 1 && n.depth == 2 && std::abs(n.x[0] - 5.0) < 1e-6 && std::abs(n.x[1] - 2.0) < 1e-6)
                found_good_child = true;
        }
        assert(found_good_child);
        std::cout << "[PASS] T1: Parent-eviction lineage safety (cap=1 & cap=2 last-element)\n";
        passed++;
    }

    // --- T2: Epistemic Non-Propagation (Evidence Does NOT Confirm Recomputed Descendants!) ---
    {
        ConfigV3 cfg; cfg.dim = 4; cfg.max_imag_slots = 16; cfg.max_depth = 3;
        ContinuumGV3 cg(cfg, 99);
        cg.ops.push_back(make_shift_op(0, 4, 1.0, 0.0));
        cg.ops.push_back(make_shift_op(1, 4, 0.0, 2.0));
        cg.add_grounded({0, 0, 0, 0}, false, {}, 0.0); // id 0
        // Two competing D1 roots (id 1 = good, id 2 = wrong) + D2 descendant of wrong (id 3)
        ConfigNodeV3 ra; ra.id = 1; ra.origin = 1; ra.status = ST_PROVISIONAL_DERIVED; ra.depth = 1; ra.parent_cfg_id = 0; ra.parent_op_id = 0; ra.x = {1, 0, 0, 0};
        ConfigNodeV3 rb; rb.id = 2; rb.origin = 1; rb.status = ST_PROVISIONAL_DERIVED; rb.depth = 1; rb.parent_cfg_id = 0; rb.parent_op_id = 0; rb.x = {-3, 0, 0, 0};
        ConfigNodeV3 d2; d2.id = 3; d2.origin = 2; d2.status = ST_PROVISIONAL_DERIVED; d2.depth = 2; d2.parent_cfg_id = 2; d2.parent_op_id = 1; d2.x = {-3, 2, 0, 0};
        cg.pool.push_back(ra); cg.pool.push_back(rb); cg.pool.push_back(d2); cg.next_cfg_id = 4;
        cg.sync_refractory();

        int ref_id = -1, sup_id = -1;
        int nrev = cg.assimilate_disambiguating_obs({0, 0, 0, 0}, {1, 0, 0, 0}, 0, 1, 2, ref_id, sup_id);
        assert(nrev == 1 && sup_id == 1 && ref_id == 2);
        // Verify exact 5-state epistemic statuses:
        //   id 1 -> ST_SUPPORTED_ROOT, id 2 -> ST_REFUTED_ROOT, id 3 -> ST_INVALIDATED_LINEAGE,
        //   id 4 (recomputed descendant) -> ST_PROVISIONAL_DERIVED (NOT confirmed/observed!) with ancestor_supported==true
        int st1=-1, st2=-1, st3=-1, st4=-1; bool asup4=false;
        for (const auto& n : cg.pool) {
            if (n.id == 1) st1 = n.status;
            if (n.id == 2) st2 = n.status;
            if (n.id == 3) st3 = n.status;
            if (n.id == 4) { st4 = n.status; asup4 = n.ancestor_supported; }
        }
        assert(st1 == ST_SUPPORTED_ROOT && st2 == ST_REFUTED_ROOT && st3 == ST_INVALIDATED_LINEAGE);
        assert(st4 == ST_PROVISIONAL_DERIVED && asup4);
        std::cout << "[PASS] T2: Epistemic non-propagation (recomputed descendant stays ST_PROVISIONAL_DERIVED)\n";
        passed++;
    }

    // --- T3: Exact IEEE-754 Bit-Level state_hash() Sensitivity ---
    {
        ConfigV3 cfg; cfg.dim = 4; cfg.max_imag_slots = 8; cfg.max_depth = 3;
        ContinuumGV3 cg(cfg, 7);
        cg.add_grounded({1.0, 2.0, 3.0, 4.0}, false, {}, 0.5);
        uint64_t h0 = cg.state_hash();

        // PI challenge 1: max_depth 3 -> 1 MUST change hash!
        ContinuumGV3 cg_md = cg; cg_md.cfg.max_depth = 1;
        assert(cg_md.state_hash() != h0);

        // PI challenge 2: sub-quantization 1e-9 payload perturbation MUST change hash!
        ContinuumGV3 cg_eps = cg; cg_eps.pool[0].x[0] += 1e-9;
        assert(cg_eps.state_hash() != h0);

        std::cout << "[PASS] T3: Exact bit-level state_hash() detects max_depth & 1e-9 perturbations\n";
        passed++;
    }

    // --- T4: Fail-Closed deserialize() Adversarial Corruptions + Exact Round-Trip ---
    {
        ConfigV3 cfg; cfg.dim = 4; cfg.max_imag_slots = 8; cfg.max_depth = 3;
        ContinuumGV3 cg(cfg, 123);
        cg.ops.push_back(make_shift_op(0, 4, 1.0, -0.5));
        cg.add_grounded({0.5, -0.25, 0.125, 0.75}, true, {1.5, -0.75, 0.125, 0.75}, 0.8);
        cg.step_reaction();

        std::stringstream ss;
        cg.serialize(ss);
        ContinuumGV3 rest(cfg, 0);
        assert(ContinuumGV3::deserialize(ss, rest));
        assert(cg.state_hash() == rest.state_hash());

        // 8 adversarial corruptions that MUST fail closed:
        std::vector<std::string> bad_inputs = {
            "BAD_MAGIC 4 8 3 0.05 0.08 0.992 1 1\n",
            "CGV3_V2 0 8 3 0.05 0.08 0.992 1 1\n",         // dim == 0
            "CGV3_V2 4 8 0 0.05 0.08 0.992 1 1\n",         // max_depth == 0
            "CGV3_V2 4 0 3 0.05 0.08 0.992 1 1\n",         // max_imag_slots == 0
            "CGV3_V2 4 8 3 nan 0.08 0.992 1 1\n",          // NaN in cfg
            "CGV3_V2 4 8 3 inf 0.08 0.992 1 1\n",          // Inf in cfg
            "CGV3_V2 4 8 3 0.05 0.08 0.992 1 1\n0\n-1 0 0 0\n", // negative step_clock
            ss.str().substr(0, ss.str().size() / 2)        // truncated stream
        };
        int rejected = 0;
        for (const auto& bad : bad_inputs) {
            std::istringstream bis(bad);
            ContinuumGV3 tmp(cfg, 0);
            if (!ContinuumGV3::deserialize(bis, tmp)) rejected++;
        }
        assert(rejected == (int)bad_inputs.size());
        std::cout << "[PASS] T4: Exact serialize/deserialize round-trip + " << rejected << "/8 adversarial corruptions rejected\n";
        passed++;
    }

    std::cout << "ALL P0 INTEGRITY TESTS PASSED (" << passed << "/4)\n";
    return 0;
}
