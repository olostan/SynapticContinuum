# Campaign 14 — Continuum-F v3 Modular GPU Build
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++

ARCH ?= all
ifeq ($(ARCH),sm_120)
  GENCODE := -gencode arch=compute_120,code=sm_120
else ifeq ($(ARCH),sm_86)
  GENCODE := -gencode arch=compute_86,code=sm_86
else
  GENCODE := -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
endif

NVCCFLAGS := -std=c++20 -O3 --fmad=false $(GENCODE) \
             -Ic13 -Xcompiler "-Wall -Wextra -pthread"

BUILD_DIR ?= /tmp/c13_build

CORE_HEADERS := c13/core/cf_types.hpp c13/core/cf_math.cuh c13/core/cf_medium.hpp
KERNEL_OBJS  := $(BUILD_DIR)/cf_sensory_kernel.o $(BUILD_DIR)/cf_endo_kernel.o $(BUILD_DIR)/cf_commit_kernel.o

.PHONY: all clean

all: $(BUILD_DIR)/cf_live_run $(BUILD_DIR)/cf_causal_suite $(BUILD_DIR)/cf_adversarial_scale $(BUILD_DIR)/cf_long_life $(BUILD_DIR)/cf_test_integrity $(BUILD_DIR)/cf_childhood_eval $(BUILD_DIR)/cf_first_childhood $(BUILD_DIR)/cf_boundary_and_fork

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cf_sensory_kernel.o: c13/core/cf_sensory_kernel.cu c13/core/cf_types.hpp c13/core/cf_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/cf_endo_kernel.o: c13/core/cf_endo_kernel.cu c13/core/cf_types.hpp c13/core/cf_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/cf_commit_kernel.o: c13/core/cf_commit_kernel.cu c13/core/cf_types.hpp c13/core/cf_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/cf_live_run: c13/runtime/cf_live_run.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                          c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_causal_suite: c13/runtime/cf_causal_suite.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                              c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_adversarial_scale: c13/runtime/cf_adversarial_scale.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                                   c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_long_life: c13/runtime/cf_long_life.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                           c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_test_integrity: c13/runtime/cf_test_integrity.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                                c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_childhood_eval: c13/runtime/cf_childhood_eval.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                                c13/worlds/cf_world_gen.hpp c13/worlds/cf_childhood_world.hpp \
                                c13/worlds/cf_baselines.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_first_childhood: c13/runtime/cf_first_childhood.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                                 c13/worlds/cf_world_gen.hpp c13/worlds/cf_childhood_world.hpp \
                                 c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

$(BUILD_DIR)/cf_boundary_and_fork: c13/runtime/cf_boundary_and_fork.cpp $(KERNEL_OBJS) $(CORE_HEADERS) \
                                   c13/worlds/cf_world_gen.hpp c13/worlds/cf_childhood_world.hpp \
                                   c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(KERNEL_OBJS) -o $@

clean:
	rm -rf $(BUILD_DIR)
