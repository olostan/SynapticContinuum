CXX := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -fno-fast-math -Isrc
LDFLAGS := -pthread

BUILD_DIR := build
HEADERS := src/common.hpp src/m1_stream.hpp src/seprs_core.hpp src/hpf_ae_v3.hpp src/c3_local.hpp

TARGETS := $(BUILD_DIR)/exp0008_worker \
           $(BUILD_DIR)/exp0008_supervisor \
           $(BUILD_DIR)/exp0008_interventions \
           $(BUILD_DIR)/exp0008_c3_disasm \
           $(BUILD_DIR)/test_preflight \
           $(BUILD_DIR)/bench_m5pro

all: $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/exp0008_worker: src/exp0008_worker.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/exp0008_supervisor: src/exp0008_supervisor.cpp src/common.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/exp0008_interventions: src/exp0008_interventions.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/exp0008_c3_disasm: src/exp0008_c3_disasm.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_preflight: tests/test_preflight.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_m5pro: tests/bench_m5pro.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_preflight $(BUILD_DIR)/exp0008_worker $(BUILD_DIR)/exp0008_supervisor
	$(BUILD_DIR)/test_preflight --worker-bin $(BUILD_DIR)/exp0008_worker --sup-bin $(BUILD_DIR)/exp0008_supervisor

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all test clean
