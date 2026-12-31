# Campaign 16 — Continuum-H Modular Build System
# Supports native D=64 (default multi-domain living individual) and D=256 (real prose)

NVCC ?= nvcc
CXX  ?= g++
BUILD_DIR ?= /tmp/c16_build

ARCH_FLAGS = -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
NVCC_FLAGS = -O3 -std=c++17 $(ARCH_FLAGS) --expt-relaxed-constexpr
CXX_FLAGS  = -O3 -std=c++17 -I/usr/local/cuda/include
LDFLAGS    = -L/usr/local/cuda/lib64 -lcudart

CORE_DEPS = c16/core/ch_types.hpp c16/core/ch_math.cuh c16/core/ch_checkpoint.hpp c16/core/ch_medium.hpp

all: $(BUILD_DIR)/ch_test_integrity $(BUILD_DIR)/ch_living_individual $(BUILD_DIR)/ch_sibling_probes $(BUILD_DIR)/ch_exp3_individuality $(BUILD_DIR)/ch_exp4_matched_inquiry $(BUILD_DIR)/ch_exp5_age_and_self_renewal $(BUILD_DIR)/ch_prose256_showdown

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/ch_gpu_kernels_64.o: c16/core/ch_gpu_kernels.cu $(CORE_DEPS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCH_DIM=64 -c $< -o $@

$(BUILD_DIR)/ch_test_integrity: c16/runtime/ch_test_integrity.cpp $(BUILD_DIR)/ch_gpu_kernels_64.o $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< $(BUILD_DIR)/ch_gpu_kernels_64.o $(LDFLAGS) -o $@

$(BUILD_DIR)/ch_living_individual: c16/runtime/ch_living_individual.cpp c16/world/living_world.hpp $(BUILD_DIR)/ch_gpu_kernels_64.o $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< $(BUILD_DIR)/ch_gpu_kernels_64.o $(LDFLAGS) -o $@

$(BUILD_DIR)/ch_sibling_probes: c16/runtime/ch_sibling_probes.cpp c16/world/living_world.hpp $(BUILD_DIR)/ch_gpu_kernels_64.o $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< $(BUILD_DIR)/ch_gpu_kernels_64.o $(LDFLAGS) -o $@

$(BUILD_DIR)/ch_exp3_individuality: c16/runtime/ch_exp3_individuality.cpp $(BUILD_DIR)/ch_gpu_kernels_64.o $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< $(BUILD_DIR)/ch_gpu_kernels_64.o $(LDFLAGS) -o $@

$(BUILD_DIR)/ch_exp4_matched_inquiry: c16/runtime/ch_exp4_matched_inquiry.cpp $(BUILD_DIR)/ch_gpu_kernels_64.o $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< $(BUILD_DIR)/ch_gpu_kernels_64.o $(LDFLAGS) -o $@

$(BUILD_DIR)/ch_exp5_age_and_self_renewal: c16/runtime/ch_exp5_age_and_self_renewal.cpp c16/world/living_world.hpp $(BUILD_DIR)/ch_gpu_kernels_64.o $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< $(BUILD_DIR)/ch_gpu_kernels_64.o $(LDFLAGS) -o $@

$(BUILD_DIR)/ch_prose256_showdown: c16/runtime/ch_prose256_showdown.cpp $(CORE_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=256 $< -o $@

$(BUILD_DIR)/ch_test_closeout_hardening: c16/runtime/ch_test_closeout_hardening.cpp c16/core/ch_checkpoint.hpp c16/core/ch_types.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -DCH_DIM=64 $< -o $@

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
