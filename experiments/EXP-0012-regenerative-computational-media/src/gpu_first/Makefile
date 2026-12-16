# ContinuumGPU v3 (Design B+D Hybrid) & GPU-First Feasibility Prototypes Makefile
CXX      ?= clang++
NVCC     ?= nvcc
CXXFLAGS ?= -std=c++20 -O3
NVFLAGS  ?= -std=c++17 -O3 -arch=sm_86
MMFLAGS  ?= -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation
OUT_DIR  ?= ../../bin

.PHONY: all cpu metal cuda v3s_cpu v3s_metal v3s_cuda protos_metal protos_cuda clean

cpu: $(OUT_DIR)/continuum_v3_cpu
metal: $(OUT_DIR)/continuum_v3_metal
cuda: $(OUT_DIR)/continuum_v3_cuda
v3s_cpu: $(OUT_DIR)/so19_v3s_acceptance
v3s_metal: $(OUT_DIR)/continuum_v3s_metal
v3s_cuda: $(OUT_DIR)/continuum_v3s_cuda

protos_metal: $(OUT_DIR)/proto_a_metal $(OUT_DIR)/proto_b_metal $(OUT_DIR)/proto_c_metal
protos_cuda: $(OUT_DIR)/proto_a_cuda $(OUT_DIR)/proto_b_cuda $(OUT_DIR)/proto_c_cuda

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

$(OUT_DIR)/continuum_v3_cpu: continuum_v3_cpu.cpp continuum_v3_contract.hpp | $(OUT_DIR)
	$(CXX) $(CXXFLAGS) -I. continuum_v3_cpu.cpp -o $@

$(OUT_DIR)/continuum_v3_metal: continuum_v3_metal.mm continuum_v3_contract.hpp | $(OUT_DIR)
	$(CXX) $(MMFLAGS) -I. continuum_v3_metal.mm -o $@

$(OUT_DIR)/continuum_v3_cuda: continuum_v3_cuda.cu continuum_v3_contract.hpp | $(OUT_DIR)
	$(NVCC) $(NVFLAGS) -I. continuum_v3_cuda.cu -o $@

$(OUT_DIR)/so19_v3s_acceptance: so19_v3s_acceptance.cpp continuum_v3s_ref.hpp continuum_v3_semantic_contract.hpp | $(OUT_DIR)
	$(CXX) $(CXXFLAGS) -Wall -Wextra -I. so19_v3s_acceptance.cpp -o $@

$(OUT_DIR)/continuum_v3s_metal: continuum_v3s_metal.mm continuum_v3_semantic_contract.hpp | $(OUT_DIR)
	$(CXX) $(MMFLAGS) -Wall -Wextra -I. continuum_v3s_metal.mm -o $@

$(OUT_DIR)/continuum_v3s_cuda: continuum_v3s_cuda.cu continuum_v3_semantic_contract.hpp | $(OUT_DIR)
	$(NVCC) $(NVFLAGS) -I. continuum_v3s_cuda.cu -o $@

$(OUT_DIR)/proto_a_metal: proto_a_metal.mm common_fixture.hpp | $(OUT_DIR)
	$(CXX) $(MMFLAGS) -I. proto_a_metal.mm -o $@

$(OUT_DIR)/proto_b_metal: proto_b_metal.mm common_fixture.hpp | $(OUT_DIR)
	$(CXX) $(MMFLAGS) -I. proto_b_metal.mm -o $@

$(OUT_DIR)/proto_c_metal: proto_c_metal.mm common_fixture.hpp | $(OUT_DIR)
	$(CXX) $(MMFLAGS) -I. proto_c_metal.mm -o $@

$(OUT_DIR)/proto_a_cuda: proto_a_cuda.cu common_fixture.hpp | $(OUT_DIR)
	$(NVCC) $(NVFLAGS) -I. proto_a_cuda.cu -o $@

$(OUT_DIR)/proto_b_cuda: proto_b_cuda.cu common_fixture.hpp | $(OUT_DIR)
	$(NVCC) $(NVFLAGS) -I. proto_b_cuda.cu -o $@

$(OUT_DIR)/proto_c_cuda: proto_c_cuda.cu common_fixture.hpp | $(OUT_DIR)
	$(NVCC) $(NVFLAGS) -I. proto_c_cuda.cu -o $@

clean:
	rm -f $(OUT_DIR)/continuum_v3_* $(OUT_DIR)/proto_*
