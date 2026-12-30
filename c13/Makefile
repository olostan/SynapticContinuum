# Campaign 13 — Continuum-F Modular GPU Build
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

.PHONY: all clean

all: $(BUILD_DIR)/cf_live_run $(BUILD_DIR)/cf_causal_suite $(BUILD_DIR)/cf_adversarial_scale $(BUILD_DIR)/cf_long_life $(BUILD_DIR)/cf_test_integrity

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cf_kernels.o: c13/core/cf_kernels.cu c13/core/cf_types.hpp c13/core/cf_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/cf_live_run: c13/runtime/cf_live_run.cpp $(BUILD_DIR)/cf_kernels.o \
                          c13/core/cf_medium.hpp c13/core/cf_types.hpp c13/core/cf_math.cuh \
                          c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/cf_kernels.o -o $@

$(BUILD_DIR)/cf_causal_suite: c13/runtime/cf_causal_suite.cpp $(BUILD_DIR)/cf_kernels.o \
                              c13/core/cf_medium.hpp c13/core/cf_types.hpp c13/core/cf_math.cuh \
                              c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/cf_kernels.o -o $@

$(BUILD_DIR)/cf_adversarial_scale: c13/runtime/cf_adversarial_scale.cpp $(BUILD_DIR)/cf_kernels.o \
                                   c13/core/cf_medium.hpp c13/core/cf_types.hpp c13/core/cf_math.cuh \
                                   c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/cf_kernels.o -o $@

$(BUILD_DIR)/cf_long_life: c13/runtime/cf_long_life.cpp $(BUILD_DIR)/cf_kernels.o \
                           c13/core/cf_medium.hpp c13/core/cf_types.hpp c13/core/cf_math.cuh \
                           c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/cf_kernels.o -o $@

$(BUILD_DIR)/cf_test_integrity: c13/runtime/cf_test_integrity.cpp $(BUILD_DIR)/cf_kernels.o \
                                c13/core/cf_medium.hpp c13/core/cf_types.hpp c13/core/cf_math.cuh \
                                c13/worlds/cf_world_gen.hpp c13/observatory/cf_observatory.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/cf_kernels.o -o $@

clean:
	rm -rf $(BUILD_DIR)
