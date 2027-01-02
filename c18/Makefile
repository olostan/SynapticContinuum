# Campaign 18 — Continuum-I (The Imagining Individual) Makefile
NVCC ?= /usr/local/cuda-13.5/bin/nvcc
CXX  ?= g++
BUILD_DIR ?= /tmp/c18_build

NVCC_FLAGS := -O2 -std=c++20 --maxrregcount=64 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 -Xcompiler -O3
CXX_FLAGS  := -O3 -std=c++20

GPU_OBJS := $(BUILD_DIR)/ci_kernels.o
CORE_HDRS := c18/core/ci_types.hpp c18/core/ci_math.cuh c18/core/ci_checkpoint.hpp c18/core/ci_runtime.hpp c18/world/imagination_world.hpp

.PHONY: all clean

all: $(BUILD_DIR)/ci_test_integrity $(BUILD_DIR)/ci_exp_gpu_showdown $(BUILD_DIR)/ci_living_individual $(BUILD_DIR)/ci_fork_causal_probe

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/ci_kernels.o: c18/core/ci_kernels.cu c18/core/ci_types.hpp c18/core/ci_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/ci_test_integrity: c18/runtime/ci_test_integrity.cpp $(GPU_OBJS) $(CORE_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/ci_exp_gpu_showdown: c18/runtime/ci_exp_gpu_showdown.cpp $(GPU_OBJS) $(CORE_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/ci_living_individual: c18/runtime/ci_living_individual.cpp $(GPU_OBJS) $(CORE_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/ci_fork_causal_probe: c18/runtime/ci_fork_causal_probe.cpp $(GPU_OBJS) $(CORE_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/ci_test_closeout_hardening: c18/runtime/ci_test_closeout_hardening.cpp c18/core/ci_types.hpp c18/core/ci_checkpoint.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
