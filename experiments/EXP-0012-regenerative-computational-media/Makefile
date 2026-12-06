CXX := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread
OBJCXXFLAGS := -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -fobjc-arc -ObjC++
METAL_FRAMEWORKS := -framework Metal -framework Foundation

BUILD_DIR := build
SRC_DIR := src

.PHONY: all clean test smoke profile

all: $(BUILD_DIR)/exp0012_scout $(BUILD_DIR)/exp0012_wp02 $(BUILD_DIR)/exp0012_wp03 $(BUILD_DIR)/exp0012_so01_g0 $(BUILD_DIR)/exp0012_so01 $(BUILD_DIR)/exp0012_so01_audit $(BUILD_DIR)/exp0012_so01_closeout $(BUILD_DIR)/exp0012_so02_disc $(BUILD_DIR)/exp0012_so02_tests $(BUILD_DIR)/exp0012_so02_runner $(BUILD_DIR)/exp0012_so02_p2_disc $(BUILD_DIR)/exp0012_so02_p2_runner $(BUILD_DIR)/exp0012_so02_p2_tests $(BUILD_DIR)/exp0012_so03_tests $(BUILD_DIR)/exp0012_so03_runner $(BUILD_DIR)/exp0012_so03_fluid_runner $(BUILD_DIR)/exp0012_so03_metal_verify

$(BUILD_DIR)/exp0012_so03_tests: $(SRC_DIR)/so03_tests.cpp $(SRC_DIR)/so03_apparatus.hpp $(SRC_DIR)/so03_pool.hpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so03_tests.cpp -o $@

$(BUILD_DIR)/exp0012_so03_runner: $(SRC_DIR)/so03_runner.cpp $(SRC_DIR)/so03_apparatus.hpp $(SRC_DIR)/so03_pool.hpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so03_runner.cpp -o $@

$(BUILD_DIR)/exp0012_so03_fluid_runner: $(SRC_DIR)/so03_fluid_runner.cpp $(SRC_DIR)/so03_family_c2.hpp $(SRC_DIR)/so03_hybrid_oja_b.hpp $(SRC_DIR)/so03_a4_slowrep.hpp $(SRC_DIR)/so03_pool.hpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/common.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so03_fluid_runner.cpp -o $@

$(BUILD_DIR)/exp0012_so03_metal_verify: $(SRC_DIR)/so03_metal_verify.mm $(SRC_DIR)/so03_apparatus.hpp $(SRC_DIR)/so03_pool.hpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/common.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so03_metal_verify.mm $(METAL_FRAMEWORKS) -o $@

$(BUILD_DIR)/exp0012_so02_p2_tests: $(SRC_DIR)/so02_p2_tests.cpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so02_p2_tests.cpp -o $@

$(BUILD_DIR)/exp0012_so02_p2_runner: $(SRC_DIR)/so02_p2_runner.cpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so02_p2_runner.cpp -o $@

$(BUILD_DIR)/exp0012_so02_p2_disc: $(SRC_DIR)/so02_p2_disc.cpp $(SRC_DIR)/so02_p2_medium.hpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so02_p2_disc.cpp -o $@

$(BUILD_DIR)/exp0012_so02_runner: $(SRC_DIR)/so02_runner.cpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so02_runner.cpp -o $@

$(BUILD_DIR)/exp0012_so02_disc: $(SRC_DIR)/so02_disc.cpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so02_disc.cpp -o $@

$(BUILD_DIR)/exp0012_so02_tests: $(SRC_DIR)/so02_tests.cpp $(SRC_DIR)/so02_medium.hpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so02_tests.cpp -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/exp0012_so01_closeout: $(SRC_DIR)/so01_closeout.cpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so01_closeout.cpp -o $@

$(BUILD_DIR)/exp0012_so01_audit: $(SRC_DIR)/so01_audit_addendum.cpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so01_audit_addendum.cpp -o $@

$(BUILD_DIR)/exp0012_so01: $(SRC_DIR)/so01_main.cpp $(SRC_DIR)/so01_medium.hpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so01_main.cpp -o $@

$(BUILD_DIR)/exp0012_so01_g0: $(SRC_DIR)/so01_g0_main.cpp $(SRC_DIR)/so01_g0.hpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/so01_g0_main.cpp -o $@

$(BUILD_DIR)/exp0012_wp03: $(SRC_DIR)/wp03_main.cpp $(SRC_DIR)/wp03_medium.hpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/wp03_main.cpp -o $@

$(BUILD_DIR)/exp0012_wp02: $(SRC_DIR)/wp02_main.cpp $(SRC_DIR)/wp02_org.hpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/wp02_main.cpp -o $@

$(BUILD_DIR)/metal_bench.o: $(SRC_DIR)/metal_bench.mm $(SRC_DIR)/metal_bench.hpp $(SRC_DIR)/metal_kernels.metal | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/metal_bench.mm -o $@

$(BUILD_DIR)/exp0012_scout.o: $(SRC_DIR)/exp0012_scout.cpp $(SRC_DIR)/common.hpp $(SRC_DIR)/graph.hpp $(SRC_DIR)/anchors.hpp $(SRC_DIR)/laws.hpp $(SRC_DIR)/f6_vm.hpp $(SRC_DIR)/campaign.hpp $(SRC_DIR)/closeout.hpp $(SRC_DIR)/metal_bench.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/exp0012_scout.cpp -o $@

$(BUILD_DIR)/exp0012_scout: $(BUILD_DIR)/exp0012_scout.o $(BUILD_DIR)/metal_bench.o
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/exp0012_scout.o $(BUILD_DIR)/metal_bench.o $(METAL_FRAMEWORKS) -o $@

test: $(BUILD_DIR)/exp0012_scout
	./$(BUILD_DIR)/exp0012_scout --mode tests

smoke: $(BUILD_DIR)/exp0012_scout
	./$(BUILD_DIR)/exp0012_scout --mode smoke

profile: $(BUILD_DIR)/exp0012_scout
	./$(BUILD_DIR)/exp0012_scout --mode profile

clean:
	rm -rf $(BUILD_DIR)
