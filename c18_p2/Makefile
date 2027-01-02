# Campaign 18 Phase II — The Generative Continuum (`c18_p2/`)
# Strictly isolated from v4/, c13/, c15/, c16/, c17/, c18/, research/pre_c18/.

CXX ?= g++
NVCC ?= /usr/local/cuda/bin/nvcc
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra
BUILD_DIR = /tmp/c18_p2_build

.PHONY: all cpu cuda clean

cpu: $(BUILD_DIR) \
	$(BUILD_DIR)/lab_p2a_operand_lineage \
	$(BUILD_DIR)/lab_p2a2_nonlinear_operand \
	$(BUILD_DIR)/lab_p2a3_subspace_vs_bilinear \
	$(BUILD_DIR)/lab_p2b_propensity_quiet \
	$(BUILD_DIR)/lab_p2b2_native_4phase_trap \
	$(BUILD_DIR)/lab_p2c_provenance_and_prose \
	$(BUILD_DIR)/lab_p2c2_flood_and_aligned_prose \
	$(BUILD_DIR)/lab_p2d_meta_and_depth3 \
	$(BUILD_DIR)/lab_p2e_closed_loop_inquiry \
	$(BUILD_DIR)/lab_p2f_prose_solutions \
	$(BUILD_DIR)/cg_integrated_study \
	$(BUILD_DIR)/cg_v3_unified_life \
	$(BUILD_DIR)/cg_v3_living_individual \
	$(BUILD_DIR)/cg_v3_event_driven_life \
	$(BUILD_DIR)/cg_test_p0_integrity \
	$(BUILD_DIR)/lab_p2g_compact_continuations \
	$(BUILD_DIR)/lab_p2h_rendezvous_modulation \
	$(BUILD_DIR)/lab_p2i_generic_observe \
	$(BUILD_DIR)/cg_v4_integrated_study \
	$(BUILD_DIR)/cg_v4_migration_study \
	$(BUILD_DIR)/cg_v4_scaling_bench \
	$(BUILD_DIR)/cg_v5_zero_seed_loop \
	$(BUILD_DIR)/cg_test_v5_integrity \
	$(BUILD_DIR)/cg_v6_epistemic_structural_study \
	$(BUILD_DIR)/cg_test_v6_integrity \
	$(BUILD_DIR)/cg_v7_unified_psd_study \
	$(BUILD_DIR)/cg_test_v7_integrity

cuda: $(BUILD_DIR) $(BUILD_DIR)/cg_gpu_sm86 $(BUILD_DIR)/cg_gpu_sm120 $(BUILD_DIR)/cg_gpu_e2e

all: cpu cuda

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/lab_p2a_operand_lineage: c18_p2/labs/lab_p2a_operand_lineage.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2a2_nonlinear_operand: c18_p2/labs/lab_p2a2_nonlinear_operand.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2a3_subspace_vs_bilinear: c18_p2/labs/lab_p2a3_subspace_vs_bilinear.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2b_propensity_quiet: c18_p2/labs/lab_p2b_propensity_quiet.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2b2_native_4phase_trap: c18_p2/labs/lab_p2b2_native_4phase_trap.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2c_provenance_and_prose: c18_p2/labs/lab_p2c_provenance_and_prose.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2c2_flood_and_aligned_prose: c18_p2/labs/lab_p2c2_flood_and_aligned_prose.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2d_meta_and_depth3: c18_p2/labs/lab_p2d_meta_and_depth3.cpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2e_closed_loop_inquiry: c18_p2/labs/lab_p2e_closed_loop_inquiry.cpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2f_prose_solutions: c18_p2/labs/lab_p2f_prose_solutions.cpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_integrated_study: c18_p2/apps/cg_integrated_study.cpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v3_unified_life: c18_p2/apps/cg_v3_unified_life.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v3_living_individual: c18_p2/apps/cg_v3_living_individual.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v3_event_driven_life: c18_p2/apps/cg_v3_event_driven_life.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_test_p0_integrity: c18_p2/tests/cg_test_p0_integrity.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2g_compact_continuations: c18_p2/labs/lab_p2g_compact_continuations.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2h_rendezvous_modulation: c18_p2/labs/lab_p2h_rendezvous_modulation.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/lab_p2i_generic_observe: c18_p2/labs/lab_p2i_generic_observe.cpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v4_integrated_study: c18_p2/apps/cg_v4_integrated_study.cpp c18_p2/core/continuum_g_v4.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v4_migration_study: c18_p2/apps/cg_v4_migration_study.cpp c18_p2/core/continuum_g_v4.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v4_scaling_bench: c18_p2/apps/cg_v4_scaling_bench.cpp c18_p2/core/continuum_g_v4.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v5_zero_seed_loop: c18_p2/apps/cg_v5_zero_seed_loop.cpp c18_p2/core/continuum_g_v5.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_test_v5_integrity: c18_p2/tests/cg_test_v5_integrity.cpp c18_p2/core/continuum_g_v5.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v6_epistemic_structural_study: c18_p2/apps/cg_v6_epistemic_structural_study.cpp c18_p2/core/continuum_g_v6.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_test_v6_integrity: c18_p2/tests/cg_test_v6_integrity.cpp c18_p2/core/continuum_g_v6.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_v7_unified_psd_study: c18_p2/apps/cg_v7_unified_psd_study.cpp c18_p2/core/continuum_g_v7.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_test_v7_integrity: c18_p2/tests/cg_test_v7_integrity.cpp c18_p2/core/continuum_g_v7.hpp c18_p2/core/continuum_g_v3.hpp c18_p2/core/continuum_g.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/cg_gpu_sm86: c18_p2/cuda/cg_gpu_continuum.cu
	$(NVCC) -O3 -arch=sm_86 $< -o $@

$(BUILD_DIR)/cg_gpu_sm120: c18_p2/cuda/cg_gpu_continuum.cu
	$(NVCC) -O3 -arch=sm_120 $< -o $@

$(BUILD_DIR)/cg_gpu_e2e: c18_p2/cuda/cg_gpu_e2e_online.cu c18_p2/core/continuum_g.hpp
	$(NVCC) -O3 -arch=sm_120 $< -o $@

clean:
	rm -rf $(BUILD_DIR)
