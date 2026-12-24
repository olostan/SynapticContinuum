# SynapticContinuum V4 — Portable Makefile (Linux x299/lenobox + macOS m5)
# Zero zlib dependency (-lz is intentionally NOT used).
# Targets: cpu, cuda, metal, s0_probe, suite, run, check-headers, clean

UNAME_S := $(shell uname -s)
CXX      ?= g++
NVCC     ?= nvcc
CUDA_ARCH ?= sm_86
BUILD_DIR ?= $(if $(wildcard /mnt/work),/mnt/work/v4_scratch/builds,$(HOME)/v4_scratch/builds)

ifeq ($(UNAME_S),Darwin)
  CXX       ?= clang++
  METAL_LDFLAGS := -framework Metal -framework Foundation -framework CoreFoundation
  HOST_ARCH_FLAGS ?= -mcpu=native
else
  METAL_LDFLAGS :=
  HOST_ARCH_FLAGS ?= -march=native
endif

CXXFLAGS ?= -std=c++20 -O2 $(HOST_ARCH_FLAGS) -Wall -Wextra -I. -pthread
NVCCFLAGS ?= -std=c++17 -O2 -arch=$(CUDA_ARCH) --fmad=false -I. -Xcompiler "-Wall -Wextra -pthread"
LDFLAGS  ?= -pthread

COMMON_HDRS := $(wildcard common/*.hpp) backends/backend_iface.hpp
CPU_SRCS    := $(wildcard backends/cpu_backend.cpp)
CUDA_SRCS   := $(wildcard backends/cuda_backend.cu)
METAL_SRCS  := $(wildcard backends/metal_backend.mm)
RUNTIME_SRCS := $(wildcard runtime/*.cpp) $(wildcard world_organs/*.cpp) $(wildcard learning/*.cpp)
SUITE_EXTRA_SRCS := $(wildcard apps/v4_suite_s23.cpp apps/v4_suite_s4.cpp apps/v4_verify_*.cpp)

HAVE_CPU_BACKEND   := $(CPU_SRCS)
HAVE_CUDA_BACKEND  := $(CUDA_SRCS)
HAVE_METAL_BACKEND := $(METAL_SRCS)
HAVE_S0_PROBE      := $(wildcard apps/v4_s0_probe.cpp)
HAVE_SUITE         := $(wildcard apps/v4_suite.cpp)
HAVE_RUN           := $(wildcard apps/continuum_v4_run.cpp)

.PHONY: all cpu cuda metal s0_probe suite run check-headers clean dirs

all: check-headers

dirs:
	@mkdir -p $(BUILD_DIR)

# Verify W0 headers compile cleanly under host C++20 (and CUDA when nvcc is present)
check-headers: $(COMMON_HDRS)
	@printf '#include "common/v4_types.hpp"\n#include "common/v4_records.hpp"\n#include "common/v4_geometry.hpp"\n#include "common/v4_batch_abi.hpp"\n#include "common/v4_math_hd.hpp"\n#include "common/v4_law_registry.hpp"\n#include "backends/backend_iface.hpp"\n' | \
		$(CXX) -std=c++20 -Wall -Wextra -Werror -I. -x c++ -fsyntax-only -
	@if command -v $(NVCC) >/dev/null 2>&1; then \
		echo "Checking headers with $(NVCC)..."; \
		printf '#include "common/v4_types.hpp"\n#include "common/v4_records.hpp"\n#include "common/v4_geometry.hpp"\n#include "common/v4_batch_abi.hpp"\n#include "common/v4_math_hd.hpp"\n#include "common/v4_law_registry.hpp"\n#include "backends/backend_iface.hpp"\n__global__ void v4_hdr_stub(float* o){ float z[256]={0}; float d[256]={0}; float out[256]; v4::v4_decode_ambient(z,d,out); if(threadIdx.x==0 && o) o[0]=out[0]; }\n' | \
		$(NVCC) -std=c++17 -arch=$(CUDA_ARCH) -I. -x cu -c - -o /dev/null; \
	else \
		echo "nvcc not in PATH; skipping CUDA header check."; \
	fi
	@echo "Header check OK."

cpu: dirs
	@if [ -n "$(HAVE_CPU_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -c $(CPU_SRCS) -o $(BUILD_DIR)/cpu_backend.o; \
	else \
		echo "cpu_backend.cpp not yet present."; \
	fi

cuda: dirs
	@if [ -n "$(HAVE_CUDA_BACKEND)" ]; then \
		$(NVCC) $(NVCCFLAGS) -c $(CUDA_SRCS) -o $(BUILD_DIR)/cuda_backend.o; \
	else \
		echo "cuda_backend.cu not yet present."; \
	fi

metal: dirs
ifeq ($(UNAME_S),Darwin)
	@if [ -n "$(HAVE_METAL_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -fobjc-arc -ObjC++ -c $(METAL_SRCS) -o $(BUILD_DIR)/metal_backend.o; \
	else \
		echo "metal_backend.mm not yet present."; \
	fi
else
	@echo "Metal target is macOS-only; skipping on $(UNAME_S)."
endif

s0_probe: dirs
	@test -n "$(HAVE_S0_PROBE)" || (echo "apps/v4_s0_probe.cpp not found"; exit 1)
	@OBJS=""; DEFS=""; LIBS="$(LDFLAGS)"; \
	if [ -n "$(HAVE_CPU_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -c $(CPU_SRCS) -o $(BUILD_DIR)/cpu_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/cpu_backend.o"; DEFS="$$DEFS -DV4_WITH_CPU"; \
	fi; \
	if command -v $(NVCC) >/dev/null 2>&1 && [ -n "$(HAVE_CUDA_BACKEND)" ]; then \
		$(NVCC) $(NVCCFLAGS) -c $(CUDA_SRCS) -o $(BUILD_DIR)/cuda_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/cuda_backend.o"; DEFS="$$DEFS -DV4_WITH_CUDA"; \
		LIBS="$$LIBS -lcudart -L/usr/local/cuda/lib64"; \
	fi; \
	if [ "$(UNAME_S)" = "Darwin" ] && [ -n "$(HAVE_METAL_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -fobjc-arc -ObjC++ -c $(METAL_SRCS) -o $(BUILD_DIR)/metal_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/metal_backend.o"; DEFS="$$DEFS -DV4_WITH_METAL"; \
		LIBS="$$LIBS $(METAL_LDFLAGS)"; \
	fi; \
	$(CXX) $(CXXFLAGS) $$DEFS apps/v4_s0_probe.cpp $$OBJS -o $(BUILD_DIR)/v4_s0_probe $$LIBS

suite: dirs
	@test -n "$(HAVE_SUITE)" || (echo "apps/v4_suite.cpp not found"; exit 1)
	@OBJS=""; DEFS=""; LIBS="$(LDFLAGS)"; \
	if [ -n "$(HAVE_CPU_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -c $(CPU_SRCS) -o $(BUILD_DIR)/cpu_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/cpu_backend.o"; DEFS="$$DEFS -DV4_WITH_CPU"; \
	fi; \
	if command -v $(NVCC) >/dev/null 2>&1 && [ -n "$(HAVE_CUDA_BACKEND)" ]; then \
		$(NVCC) $(NVCCFLAGS) -c $(CUDA_SRCS) -o $(BUILD_DIR)/cuda_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/cuda_backend.o"; DEFS="$$DEFS -DV4_WITH_CUDA"; \
		LIBS="$$LIBS -lcudart -L/usr/local/cuda/lib64"; \
	fi; \
	if [ "$(UNAME_S)" = "Darwin" ] && [ -n "$(HAVE_METAL_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -fobjc-arc -ObjC++ -c $(METAL_SRCS) -o $(BUILD_DIR)/metal_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/metal_backend.o"; DEFS="$$DEFS -DV4_WITH_METAL"; \
		LIBS="$$LIBS $(METAL_LDFLAGS)"; \
	fi; \
	$(CXX) $(CXXFLAGS) $$DEFS apps/v4_suite.cpp $(SUITE_EXTRA_SRCS) $(RUNTIME_SRCS) $$OBJS -o $(BUILD_DIR)/v4_suite $$LIBS

run: dirs
	@test -n "$(HAVE_RUN)" || (echo "apps/continuum_v4_run.cpp not found"; exit 1)
	@OBJS=""; DEFS=""; LIBS="$(LDFLAGS)"; \
	if [ -n "$(HAVE_CPU_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -c $(CPU_SRCS) -o $(BUILD_DIR)/cpu_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/cpu_backend.o"; DEFS="$$DEFS -DV4_WITH_CPU"; \
	fi; \
	if command -v $(NVCC) >/dev/null 2>&1 && [ -n "$(HAVE_CUDA_BACKEND)" ]; then \
		$(NVCC) $(NVCCFLAGS) -c $(CUDA_SRCS) -o $(BUILD_DIR)/cuda_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/cuda_backend.o"; DEFS="$$DEFS -DV4_WITH_CUDA"; \
		LIBS="$$LIBS -lcudart -L/usr/local/cuda/lib64"; \
	fi; \
	if [ "$(UNAME_S)" = "Darwin" ] && [ -n "$(HAVE_METAL_BACKEND)" ]; then \
		$(CXX) $(CXXFLAGS) -fobjc-arc -ObjC++ -c $(METAL_SRCS) -o $(BUILD_DIR)/metal_backend.o; \
		OBJS="$$OBJS $(BUILD_DIR)/metal_backend.o"; DEFS="$$DEFS -DV4_WITH_METAL"; \
		LIBS="$$LIBS $(METAL_LDFLAGS)"; \
	fi; \
	$(CXX) $(CXXFLAGS) $$DEFS apps/continuum_v4_run.cpp $(RUNTIME_SRCS) $$OBJS -o $(BUILD_DIR)/continuum_v4_run $$LIBS

clean:
	rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/v4_s0_probe $(BUILD_DIR)/v4_suite $(BUILD_DIR)/continuum_v4_run
