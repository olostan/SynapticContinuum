// Test driver for backends/gpu_lease.hpp (no CUDA, never touches a GPU).
// Driven by tools/test_gpu_lease.py against a private resource-leased daemon.
//
//   index <proc_dir> <bus_id>   print pci_index()
//   hold <idx>[,<idx>...] ...   acquire each group in order (concurrently from two
//                               threads), print rc, then wait for stdin EOF
//                               (exits 76 by itself if a lease is lost)
#include "../backends/gpu_lease.hpp"

#include <iostream>
#include <sstream>
#include <thread>

int main(int argc, char** argv) {
    namespace lease = v4::gpu_lease;
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "index" && argc == 4) {
        std::cout << lease::pci_index(argv[3], argv[2]) << std::endl;
        return 0;
    }
    if (cmd != "hold" || argc < 3) return 2;
    for (int i = 2; i < argc; ++i) {
        std::vector<int> group;
        std::stringstream ss(argv[i]);
        for (std::string part; std::getline(ss, part, ',');) group.push_back(std::stoi(part));
        int other = 0;
        std::thread t([&] { other = lease::acquire(group); });
        const int rc = lease::acquire(group);
        t.join();
        if (rc != 0 || other != 0) return rc != 0 ? rc : other;
    }
    lease::set_loss_hook([] { std::cerr << "loss-hook" << std::endl; });
    std::cout << "held" << std::endl;
    for (std::string line; std::getline(std::cin, line);) {}
    return 0;
}
