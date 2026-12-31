# Campaign 15 — Continuum-F^2 Build System (strictly separate from v4/ and c13/)
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
BUILD_DIR ?= /tmp/c15_build

CUDA_ARCH := -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
NVCC_FLAGS := -O3 -std=c++17 $(CUDA_ARCH) -Ic15/core -Xcudafe --diag_suppress=177
CXX_FLAGS  := -O3 -std=c++17 -Ic15/core -I/usr/local/cuda/include
LDFLAGS    := -L/usr/local/cuda/lib64 -lcudart

CORE_OBJS_64 := $(BUILD_DIR)/cf2_sensory_64.o $(BUILD_DIR)/cf2_endo_64.o $(BUILD_DIR)/cf2_commit_64.o
CORE_OBJS_256 := $(BUILD_DIR)/cf2_sensory_256.o $(BUILD_DIR)/cf2_endo_256.o $(BUILD_DIR)/cf2_commit_256.o

all: $(BUILD_DIR)/cf2_test_integrity

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cf2_sensory_64.o: c15/core/cf2_sensory_kernel.cu c15/core/cf2_types.hpp c15/core/cf2_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCF2_DIM=64 -c $< -o $@

$(BUILD_DIR)/cf2_endo_64.o: c15/core/cf2_endo_kernel.cu c15/core/cf2_types.hpp c15/core/cf2_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCF2_DIM=64 -c $< -o $@

$(BUILD_DIR)/cf2_commit_64.o: c15/core/cf2_commit_kernel.cu c15/core/cf2_types.hpp c15/core/cf2_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCF2_DIM=64 -c $< -o $@

$(BUILD_DIR)/cf2_sensory_256.o: c15/core/cf2_sensory_kernel.cu c15/core/cf2_types.hpp c15/core/cf2_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCF2_DIM=256 -c $< -o $@

$(BUILD_DIR)/cf2_endo_256.o: c15/core/cf2_endo_kernel.cu c15/core/cf2_types.hpp c15/core/cf2_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCF2_DIM=256 -c $< -o $@

$(BUILD_DIR)/cf2_commit_256.o: c15/core/cf2_commit_kernel.cu c15/core/cf2_types.hpp c15/core/cf2_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DCF2_DIM=256 -c $< -o $@

$(BUILD_DIR)/cf2_test_integrity: c15/runtime/cf2_test_integrity.cpp c15/core/cf2_medium.hpp $(CORE_OBJS_64)
	$(CXX) $(CXX_FLAGS) -DCF2_DIM=64 $< $(CORE_OBJS_64) $(LDFLAGS) -o $@

$(BUILD_DIR)/cf2_exp1_generative_causality: c15/runtime/cf2_exp1_generative_causality.cpp c15/core/cf2_medium.hpp $(CORE_OBJS_64)
	$(CXX) $(CXX_FLAGS) -DCF2_DIM=64 $< $(CORE_OBJS_64) $(LDFLAGS) -o $@

$(BUILD_DIR)/cf2_exp2_prose_and_baselines: c15/runtime/cf2_exp2_prose_and_baselines.cpp c15/core/cf2_medium.hpp $(CORE_OBJS_256)
	$(CXX) $(CXX_FLAGS) -DCF2_DIM=256 $< $(CORE_OBJS_256) $(LDFLAGS) -o $@

$(BUILD_DIR)/cf2_exp3_inquiry_curiosity: c15/runtime/cf2_exp3_inquiry_curiosity.cpp c15/core/cf2_medium.hpp $(CORE_OBJS_64)
	$(CXX) $(CXX_FLAGS) -DCF2_DIM=64 $< $(CORE_OBJS_64) $(LDFLAGS) -o $@

$(BUILD_DIR)/cf2_curio01_live: c15/runtime/cf2_curio01_live.cpp c15/core/cf2_medium.hpp $(CORE_OBJS_64)
	$(CXX) $(CXX_FLAGS) -DCF2_DIM=64 $< $(CORE_OBJS_64) $(LDFLAGS) -o $@

$(BUILD_DIR)/cf2_scale_profile: c15/runtime/cf2_scale_profile.cpp c15/core/cf2_medium.hpp $(CORE_OBJS_64)
	$(CXX) $(CXX_FLAGS) -DCF2_DIM=64 $< $(CORE_OBJS_64) $(LDFLAGS) -o $@

# Phase II — Continuum-G (c15/unified/) targets
$(BUILD_DIR)/cg_gpu_ops.o: c15/unified/cg_gpu_ops.cu c15/unified/cg_types.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -Ic15/unified -c $< -o $@

$(BUILD_DIR)/cg_test_integrity: c15/unified/cg_test_integrity.cpp c15/unified/cg_medium.hpp c15/unified/cg_math.hpp c15/unified/cg_types.hpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Ic15/unified $< -o $@

$(BUILD_DIR)/cg_exp_ossification_and_so3: c15/unified/cg_exp_ossification_and_so3.cpp c15/unified/cg_medium.hpp c15/unified/cg_math.hpp c15/unified/cg_types.hpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Ic15/unified $< -o $@

$(BUILD_DIR)/cg_curio_g01_longlife: c15/unified/cg_curio_g01_longlife.cpp c15/unified/cg_medium.hpp c15/unified/cg_math.hpp c15/unified/cg_types.hpp $(BUILD_DIR)/cg_gpu_ops.o
	$(CXX) -O3 -std=c++17 -DCG_USE_CUDA -Ic15/unified -I/usr/local/cuda/include $< $(BUILD_DIR)/cg_gpu_ops.o $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)
