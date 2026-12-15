// EXP-0012 SO-19 Goal 5: 3-Host CPU Cache-Locality Comparison & Batched CPU Baseline
// Uses shared so19_htlf_common.hpp (compiled with g++ -O3 / clang++ -O3).

#include "so19_htlf_common.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace so19_htlf;

int main(int argc, char** argv) {
    std::string host_label = "unknown";
    std::string out_json = "/tmp/so19_cpu_locality.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host_label = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    StreamData stream(230999ULL);
    const int loc_scales[] = {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};

    struct Row {
        int n_tiles, n_units;
        size_t per_tile_bytes, total_alloc_bytes, sparse_active_bytes, dense_active_bytes;
        double sparse_us, dense_us, speedup_x;
    };
    std::vector<Row> rows;
    volatile float sink = 0.0f;

    // Brief 60ms DVFS frequency warmup so NT=4 does not measure idle-clock ramp
    {
        BatchedHTLF w;
        w.init(1, 16, 230900ULL, false);
        auto wt0 = std::chrono::steady_clock::now();
        int wi = 0;
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count() < 60.0) {
            w.step_batch(wi++, stream, false, nullptr);
            sink = sink + w.out_meta[3];
        }
    }

    std::cout << "=== CPU Cache-Locality Comparison (" << host_label << ", B=1, K_ACTIVE=4, N=128..65536) ===\n";
    for (int nt : loc_scales) {
        BatchedHTLF sp;
        sp.init(1, nt, 230901ULL + uint64_t(nt), false);
        BatchedDenseScan dn;
        dn.init(1, nt, 230951ULL + uint64_t(nt), false);

        int n_ticks = (nt >= 512) ? 400 : 1500;
        int n_warm = 100;
        for (int i = 0; i < n_warm; ++i) sp.step_batch(i, stream, false, nullptr);
        auto s0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_ticks; ++i) {
            sp.step_batch(n_warm + i, stream, false, nullptr);
            sink = sink + sp.out_meta[3];
        }
        auto s1 = std::chrono::steady_clock::now();
        double sp_us = std::chrono::duration<double, std::micro>(s1 - s0).count() / double(n_ticks);

        int n_dn = (nt >= 1024) ? 60 : ((nt >= 256) ? 200 : 800);
        int n_dn_w = std::min(30, n_dn);
        for (int i = 0; i < n_dn_w; ++i) dn.step_batch(i, stream);
        auto d0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_dn; ++i) {
            dn.step_batch(n_dn_w + i, stream);
            sink = sink + dn.out_y[0];
        }
        auto d1 = std::chrono::steady_clock::now();
        double dn_us = std::chrono::duration<double, std::micro>(d1 - d0).count() / double(n_dn);

        Row r{nt, nt * TILE_W, sp.per_tile_bytes(), sp.total_alloc_bytes(),
              sp.active_bytes_per_tick(), dn.active_bytes_per_tick(),
              sp_us, dn_us, dn_us / std::max(1e-6, sp_us)};
        rows.push_back(r);

        std::cout << "NT=" << std::setw(4) << nt << " N=" << std::setw(5) << r.n_units
                  << " allocKB=" << std::setw(8) << std::fixed << std::setprecision(1) << (r.total_alloc_bytes / 1024.0)
                  << " spActKB=" << std::setw(6) << (r.sparse_active_bytes / 1024.0)
                  << " spUs=" << std::setw(7) << std::setprecision(3) << sp_us
                  << " dnUs=" << std::setw(9) << dn_us
                  << " speedup=" << std::setw(7) << std::setprecision(2) << r.speedup_x << "x\n";
    }
    (void)sink;

    std::ofstream jf(out_json);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n  \"host\": \"" << host_label << "\",\n  \"cpu_locality\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"n_tiles\": " << r.n_tiles << ", \"n_units\": " << r.n_units
           << ", \"per_tile_bytes\": " << r.per_tile_bytes
           << ", \"total_alloc_bytes\": " << r.total_alloc_bytes
           << ", \"sparse_active_bytes\": " << r.sparse_active_bytes
           << ", \"dense_active_bytes\": " << r.dense_active_bytes
           << ", \"sparse_us\": " << r.sparse_us
           << ", \"dense_us\": " << r.dense_us
           << ", \"speedup_x\": " << r.speedup_x << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
