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
	$(BUILD_DIR)/cg_v3_event_driven_life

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

$(BUILD_DIR)/cg_gpu_sm86: c18_p2/cuda/cg_gpu_continuum.cu
	$(NVCC) -O3 -arch=sm_86 $< -o $@

$(BUILD_DIR)/cg_gpu_sm120: c18_p2/cuda/cg_gpu_continuum.cu
	$(NVCC) -O3 -arch=sm_120 $< -o $@

$(BUILD_DIR)/cg_gpu_e2e: c18_p2/cuda/cg_gpu_e2e_online.cu c18_p2/core/continuum_g.hpp
	$(NVCC) -O3 -arch=sm_120 $< -o $@

clean:
	rm -rf $(BUILD_DIR)
