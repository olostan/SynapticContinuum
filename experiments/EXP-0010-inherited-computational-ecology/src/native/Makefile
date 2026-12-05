CXX := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=native -fno-fast-math -Wall -Wextra -pthread
BUILD_DIR := ../../build

all: $(BUILD_DIR)/libwp04_kc_arf.dylib $(BUILD_DIR)/wp04_kc_cli $(BUILD_DIR)/libwp05_kc_laws.dylib $(BUILD_DIR)/wp05_kc_cli

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libwp04_kc_arf.dylib: wp04_kc_arf_lib.cpp wp04_kc_arf.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC wp04_kc_arf_lib.cpp -o $@

$(BUILD_DIR)/wp04_kc_cli: wp04_kc_cli.cpp wp04_kc_arf.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) wp04_kc_cli.cpp -o $@

$(BUILD_DIR)/libwp05_kc_laws.dylib: wp05_kc_laws_lib.cpp wp05_kc_laws.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC wp05_kc_laws_lib.cpp -o $@

$(BUILD_DIR)/wp05_kc_cli: wp05_kc_cli.cpp wp05_kc_laws.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) wp05_kc_cli.cpp -o $@

clean:
	rm -f $(BUILD_DIR)/libwp04_kc_arf.dylib $(BUILD_DIR)/wp04_kc_cli $(BUILD_DIR)/libwp05_kc_laws.dylib $(BUILD_DIR)/wp05_kc_cli

.PHONY: all clean
