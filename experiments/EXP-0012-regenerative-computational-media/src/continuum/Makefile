# ============================================================================
# SynapticContinuum — ContinuumCore v2 Build Definitions (CPU / CUDA / Metal)
# [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
# ============================================================================
# Preserves all SO-18 binaries and SO-19 v1 targets untouched.
# Targets:
#   make cpu     -> CPU reference binary (clang++ / g++ -std=c++20 -O3)
#   make cuda    -> NVIDIA CUDA binary  (nvcc -std=c++17 -O3 --fmad=false -arch=sm_86)
#   make metal   -> Apple Metal binary  (clang++ -std=c++20 -O3 -framework Metal -framework Foundation)
#   make clean   -> Remove ContinuumCore v2 build outputs
# ============================================================================

UNAME_S := $(shell uname -s)

# Prefer clang++ on macOS or if available, otherwise g++
CXX ?= $(shell command -v clang++ >/dev/null 2>&1 && echo clang++ || echo g++)
NVCC ?= nvcc
CUDA_ARCH ?= sm_86
XCRUN ?= xcrun

SRC_ROOT ?= ..
BUILD_DIR ?= ../../build
INC_FLAGS := -I$(SRC_ROOT) -I.

CUDA_PATH ?= /usr/local/cuda
CUDA_INC_FLAGS := $(if $(wildcard $(CUDA_PATH)/include),-I$(CUDA_PATH)/include,)
CUDA_LIB_FLAGS := $(if $(wildcard $(CUDA_PATH)/lib64),-L$(CUDA_PATH)/lib64,)

COMMON_WARN := -Wall -Wextra -Wno-unused-parameter
CXXFLAGS_CPU := -std=c++20 -O3 -fno-fast-math -ffp-contract=off $(COMMON_WARN) $(INC_FLAGS)
LDFLAGS_CPU := -lz -pthread

NVCC_FLAGS := -std=c++17 -O3 --fmad=false -arch=$(CUDA_ARCH) -DSC_ENABLE_CUDA \
              -Xcompiler "-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter" \
              $(INC_FLAGS)
CXXFLAGS_CUDA := $(CXXFLAGS_CPU) -DSC_ENABLE_CUDA $(CUDA_INC_FLAGS)
LDFLAGS_CUDA := $(CUDA_LIB_FLAGS) -lcudart -lz -pthread

CXXFLAGS_METAL := -std=c++20 -O3 -fno-fast-math -ffp-contract=off $(COMMON_WARN) \
                  -DSC_ENABLE_METAL $(INC_FLAGS)
OBJCXXFLAGS_METAL := $(CXXFLAGS_METAL) -fobjc-arc -ObjC++
LDFLAGS_METAL := -framework Metal -framework Foundation -lz -pthread

ENTRYPOINT := $(SRC_ROOT)/so19_vivarium_continuum_v2.cpp
PROBE_ENTRY := $(SRC_ROOT)/so19_continuum_v2_probe.cpp
STRESS_ENTRY := $(SRC_ROOT)/so19_stress_probe.cpp
CORE_HEADERS := \
	continuum_arena.hpp \
	continuum_math_common.hpp \
	continuum_v2_engine.hpp \
	continuum_v2_serialize.hpp \
	backends/backend_interface.hpp \
	backends/backend_cpu.hpp \
	backends/backend_cuda.hpp \
	backends/backend_metal.hpp \
	$(SRC_ROOT)/so19_vivarium_common.hpp \
	$(SRC_ROOT)/so19_morpho_world.hpp

CUDA_SRCS := backends/backend_cuda.cu
METAL_SHADER := backends/backend_metal.metal
METAL_HOST_MM := backends/backend_metal.mm

TARGET_CPU   := $(BUILD_DIR)/so19_vivarium_continuum_v2_cpu
TARGET_CUDA  := $(BUILD_DIR)/so19_vivarium_continuum_v2_cuda
TARGET_METAL := $(BUILD_DIR)/so19_vivarium_continuum_v2_metal
PROBE_CPU    := $(BUILD_DIR)/so19_continuum_v2_probe_cpu
PROBE_CUDA   := $(BUILD_DIR)/so19_continuum_v2_probe_cuda
PROBE_METAL  := $(BUILD_DIR)/so19_continuum_v2_probe_metal
STRESS_CPU   := $(BUILD_DIR)/so19_stress_probe_cpu
STRESS_CUDA  := $(BUILD_DIR)/so19_stress_probe_cuda
STRESS_METAL := $(BUILD_DIR)/so19_stress_probe_metal
METALLIB_OUT := $(BUILD_DIR)/continuum_v2_metal.metallib

.PHONY: all cpu cuda metal probe_cpu probe_cuda probe_metal stress_cpu stress_cuda stress_metal clean help

ifeq ($(UNAME_S),Darwin)
all: cpu metal
else
all: cpu
endif

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# ----------------------------------------------------------------------------
# CPU Reference Target (M5 Pro / x299 Linux)
# ----------------------------------------------------------------------------
cpu: $(TARGET_CPU)

$(TARGET_CPU): $(ENTRYPOINT) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_CPU) $(ENTRYPOINT) $(LDFLAGS_CPU) -o $@

# ----------------------------------------------------------------------------
# NVIDIA CUDA Target (x299 RTX 3080 Ti / RTX 3060, sm_86)
# ----------------------------------------------------------------------------
cuda: $(TARGET_CUDA)

$(BUILD_DIR)/backend_cuda.o: $(CUDA_SRCS) backends/backend_cuda.hpp backends/backend_interface.hpp continuum_arena.hpp continuum_math_common.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $(CUDA_SRCS) -o $@

$(BUILD_DIR)/so19_vivarium_continuum_v2_cuda.o: $(ENTRYPOINT) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_CUDA) -c $(ENTRYPOINT) -o $@

$(TARGET_CUDA): $(BUILD_DIR)/so19_vivarium_continuum_v2_cuda.o $(BUILD_DIR)/backend_cuda.o | $(BUILD_DIR)
	$(CXX) $(BUILD_DIR)/so19_vivarium_continuum_v2_cuda.o $(BUILD_DIR)/backend_cuda.o $(LDFLAGS_CUDA) -o $@

# ----------------------------------------------------------------------------
# Apple Metal Target (M5 Pro Unified Memory / Metal 3)
# ----------------------------------------------------------------------------
metal: $(TARGET_METAL) $(METALLIB_OUT)

$(BUILD_DIR)/continuum_v2_metal.air: $(METAL_SHADER) continuum_math_common.hpp continuum_arena.hpp | $(BUILD_DIR)
	$(XCRUN) -sdk macosx metal -std=metal3.0 -O2 -fno-fast-math $(INC_FLAGS) -c $< -o $@

$(METALLIB_OUT): $(BUILD_DIR)/continuum_v2_metal.air
	$(XCRUN) -sdk macosx metallib $< -o $@

$(TARGET_METAL): $(ENTRYPOINT) $(CORE_HEADERS) $(METAL_HOST_MM) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_METAL) -c $(ENTRYPOINT) -o $(BUILD_DIR)/so19_vivarium_continuum_v2_metal.o
	$(CXX) $(OBJCXXFLAGS_METAL) -c $(METAL_HOST_MM) -o $(BUILD_DIR)/backend_metal.o
	$(CXX) $(BUILD_DIR)/so19_vivarium_continuum_v2_metal.o $(BUILD_DIR)/backend_metal.o $(LDFLAGS_METAL) -o $@

# ----------------------------------------------------------------------------
# Differential & Scaling Probe Targets (CPU / CUDA / Metal)
# ----------------------------------------------------------------------------
probe_cpu: $(PROBE_CPU)

$(PROBE_CPU): $(PROBE_ENTRY) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_CPU) $(PROBE_ENTRY) $(LDFLAGS_CPU) -o $@

probe_cuda: $(PROBE_CUDA)

$(BUILD_DIR)/so19_continuum_v2_probe_cuda.o: $(PROBE_ENTRY) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_CUDA) -c $(PROBE_ENTRY) -o $@

$(PROBE_CUDA): $(BUILD_DIR)/so19_continuum_v2_probe_cuda.o $(BUILD_DIR)/backend_cuda.o | $(BUILD_DIR)
	$(CXX) $(BUILD_DIR)/so19_continuum_v2_probe_cuda.o $(BUILD_DIR)/backend_cuda.o $(LDFLAGS_CUDA) -o $@

probe_metal: $(PROBE_METAL)

$(BUILD_DIR)/backend_metal.o: $(METAL_HOST_MM) backends/backend_metal.hpp backends/backend_interface.hpp continuum_arena.hpp continuum_math_common.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS_METAL) -c $(METAL_HOST_MM) -o $@

$(PROBE_METAL): $(PROBE_ENTRY) $(CORE_HEADERS) $(BUILD_DIR)/backend_metal.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_METAL) -c $(PROBE_ENTRY) -o $(BUILD_DIR)/so19_continuum_v2_probe_metal.o
	$(CXX) $(BUILD_DIR)/so19_continuum_v2_probe_metal.o $(BUILD_DIR)/backend_metal.o $(LDFLAGS_METAL) -o $@

# ----------------------------------------------------------------------------
# Integrated Developmental Stress Probe Targets (CPU / CUDA / Metal)
# ----------------------------------------------------------------------------
stress_cpu: $(STRESS_CPU)

$(STRESS_CPU): $(STRESS_ENTRY) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_CPU) $(STRESS_ENTRY) $(LDFLAGS_CPU) -o $@

stress_cuda: $(STRESS_CUDA)

$(BUILD_DIR)/so19_stress_probe_cuda.o: $(STRESS_ENTRY) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_CUDA) -c $(STRESS_ENTRY) -o $@

$(STRESS_CUDA): $(BUILD_DIR)/so19_stress_probe_cuda.o $(BUILD_DIR)/backend_cuda.o | $(BUILD_DIR)
	$(CXX) $(BUILD_DIR)/so19_stress_probe_cuda.o $(BUILD_DIR)/backend_cuda.o $(LDFLAGS_CUDA) -o $@

stress_metal: $(STRESS_METAL)

$(STRESS_METAL): $(STRESS_ENTRY) $(CORE_HEADERS) $(BUILD_DIR)/backend_metal.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_METAL) -c $(STRESS_ENTRY) -o $(BUILD_DIR)/so19_stress_probe_metal.o
	$(CXX) $(BUILD_DIR)/so19_stress_probe_metal.o $(BUILD_DIR)/backend_metal.o $(LDFLAGS_METAL) -o $@

clean:
	rm -f $(TARGET_CPU) $(TARGET_CUDA) $(TARGET_METAL) \
	      $(PROBE_CPU) $(PROBE_CUDA) $(PROBE_METAL) \
	      $(STRESS_CPU) $(STRESS_CUDA) $(STRESS_METAL) \
	      $(BUILD_DIR)/so19_vivarium_continuum_v2_cuda.o $(BUILD_DIR)/so19_continuum_v2_probe_cuda.o $(BUILD_DIR)/so19_stress_probe_cuda.o $(BUILD_DIR)/backend_cuda.o \
	      $(BUILD_DIR)/so19_vivarium_continuum_v2_metal.o $(BUILD_DIR)/so19_continuum_v2_probe_metal.o $(BUILD_DIR)/so19_stress_probe_metal.o $(BUILD_DIR)/backend_metal.o \
	      $(BUILD_DIR)/continuum_v2_metal.air $(METALLIB_OUT)

help:
	@echo "ContinuumCore v2 targets:"
	@echo "  cpu   - Build $(TARGET_CPU)"
	@echo "  cuda  - Build $(TARGET_CUDA) (CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  metal - Build $(TARGET_METAL)"
	@echo "  clean - Remove v2 build artifacts"
