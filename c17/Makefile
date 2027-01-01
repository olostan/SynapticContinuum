# Campaign 17 — Continuum-Q (The Questioning Individual) Makefile
NVCC ?= /usr/local/cuda-13.5/bin/nvcc
CXX  ?= g++
BUILD_DIR ?= /tmp/c17_build

NVCC_FLAGS := -O3 -std=c++20 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 -Xcompiler -O3
CXX_FLAGS  := -O3 -std=c++20

GPU_OBJS := $(BUILD_DIR)/cq_index_kernels.o $(BUILD_DIR)/cq_endo_kernels.o
CORE_HDRS := c17/core/cq_types.hpp c17/core/cq_math.cuh c17/core/cq_checkpoint.hpp c17/core/cq_inquiry_tx.hpp c17/core/cq_migration_ch01.hpp c17/core/cq_runtime.hpp

.PHONY: all clean

all: $(BUILD_DIR)/cq_test_integrity $(BUILD_DIR)/cq_exp1_gpu_showdown $(BUILD_DIR)/cq_exp2_internal_and_reopening $(BUILD_DIR)/cq_continuity_ch_life01 $(BUILD_DIR)/cq_audit_ch_life01 $(BUILD_DIR)/cq_live_fork_probe $(BUILD_DIR)/cq_living_individual

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cq_index_kernels.o: c17/core/cq_index_kernels.cu c17/core/cq_types.hpp c17/core/cq_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/cq_endo_kernels.o: c17/core/cq_endo_kernels.cu c17/core/cq_types.hpp c17/core/cq_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/cq_test_integrity: c17/runtime/cq_test_integrity.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_exp1_gpu_showdown: c17/runtime/cq_exp1_gpu_showdown.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_continuity_ch_life01: c17/runtime/cq_continuity_ch_life01.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_exp2_internal_and_reopening: c17/runtime/cq_exp2_internal_and_reopening.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_audit_ch_life01: c17/runtime/cq_audit_ch_life01.cpp $(GPU_OBJS) $(CORE_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_live_fork_probe: c17/runtime/cq_live_fork_probe.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_exp3_compact_index_fork: c17/runtime/cq_exp3_compact_index_fork.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_living_individual: c17/runtime/cq_living_individual.cpp $(GPU_OBJS) $(CORE_HDRS) c17/world/questioning_world.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(GPU_OBJS) -o $@

$(BUILD_DIR)/cq_test_closeout_hardening: c17/runtime/cq_test_closeout_hardening.cpp c17/core/cq_types.hpp c17/core/cq_checkpoint.hpp c17/core/cq_inquiry_tx.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
