#include "c3_local.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0008;

static const char* OP_NAMES[11] = {
    "NOP", "LOAD_A", "STORE_A", "LOAD_PKT", "STORE_PKT",
    "ADD", "XOR", "CMP_EQ", "JNZ", "EMIT", "COPY_SPLIT"
};

static std::string disasm_tape(const std::array<uint8_t, 64>& k, uint8_t len) {
    std::ostringstream os;
    uint8_t pc = 0;
    int safety = 0;
    while (pc < len && safety++ < 64) {
        uint8_t raw = k[pc];
        uint8_t op = raw % 11;
        uint8_t arg = k[(pc + 1) % len];
        if (pc > 0) os << "; ";
        os << "@" << int(pc) << ":" << OP_NAMES[op];
        if (op == 1 || op == 2 || op == 7) {
            os << "(r" << int(arg & 3u) << ")";
            pc += 2;
        } else if (op == 5 || op == 6) {
            os << "(0x" << std::hex << std::setw(2) << std::setfill('0') << int(arg) << std::dec << ")";
            pc += 2;
        } else if (op == 8) {
            os << "(+" << int(1 + (arg % 8u)) << ")";
            pc += 2;
        } else {
            pc += 1;
        }
    }
    return os.str();
}

static std::string hex_tape(const std::array<uint8_t, 64>& k, uint8_t len) {
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (uint8_t i = 0; i < len; ++i) {
        if (i > 0) os << ' ';
        os << std::setw(2) << int(k[i]);
    }
    return os.str();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: exp0008_c3_disasm <ckpt1.bin> [ckpt2.bin ...]\n";
        return 2;
    }
    std::cout << "[\n";
    for (int ai = 1; ai < argc; ++ai) {
        std::string path = argv[ai];
        auto bytes = read_verified_checkpoint(path);
        C3Engine e;
        e.deserialize_checkpoint(bytes);

        std::map<std::vector<uint8_t>, int> tape_counts;
        std::map<std::vector<uint8_t>, double> tape_energy;
        std::map<std::vector<uint8_t>, uint32_t> tape_tag;
        std::map<uint32_t, int> tag_counts;
        uint64_t op_hist[11]{};
        uint64_t total_bytes = 0, total_p = 0, funded_p = 0;

        for (const auto& st : e.sites) {
            for (const auto& p : st.codelets) {
                total_p++;
                if (p.energy >= e.cfg.c_min) funded_p++;
                std::vector<uint8_t> tv(p.kappa.begin(), p.kappa.begin() + p.len);
                tape_counts[tv]++;
                tape_energy[tv] += p.energy;
                tape_tag[tv] = p.tag;
                tag_counts[p.tag]++;
                for (uint8_t b = 0; b < p.len; ++b) {
                    op_hist[p.kappa[b] % 11]++;
                    total_bytes++;
                }
            }
        }

        std::vector<std::pair<int, std::vector<uint8_t>>> ranked;
        for (const auto& [tv, cnt] : tape_counts) ranked.push_back({cnt, tv});
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        std::cout << "  {\n"
                  << "    \"checkpoint\": \"" << json_escape(path) << "\",\n"
                  << "    \"variant\": \"" << json_escape(e.cfg.variant_name) << "\",\n"
                  << "    \"input_mode\": \"" << input_mode_to_string(e.stream.mode) << "\",\n"
                  << "    \"root_seed\": " << e.root_seed << ",\n"
                  << "    \"t_sim\": " << safe_num(e.t_now) << ",\n"
                  << "    \"n_executed\": " << e.counters.n_executed << ",\n"
                  << "    \"n_vm_opcodes\": " << e.n_vm_opcodes << ",\n"
                  << "    \"pop\": " << total_p << ",\n"
                  << "    \"funded\": " << funded_p << ",\n"
                  << "    \"unique_tags\": " << tag_counts.size() << ",\n"
                  << "    \"unique_exact_tapes\": " << tape_counts.size() << ",\n"
                  << "    \"opcode_pct\": {";
        for (int i = 0; i < 11; ++i) {
            double pct = total_bytes ? (100.0 * double(op_hist[i]) / double(total_bytes)) : 0.0;
            std::cout << "\"" << OP_NAMES[i] << "\":" << std::fixed << std::setprecision(2) << pct
                      << (i + 1 < 11 ? "," : "");
        }
        std::cout << "},\n    \"top_programs\": [\n";
        size_t top_n = std::min<size_t>(5, ranked.size());
        for (size_t i = 0; i < top_n; ++i) {
            const auto& [cnt, tv] = ranked[i];
            std::array<uint8_t, 64> arr{};
            std::copy(tv.begin(), tv.end(), arr.begin());
            double mean_e = tape_energy[tv] / double(cnt);
            std::ostringstream th;
            th << "0x" << std::hex << tape_tag[tv];
            std::cout << "      {\"rank\":" << (i + 1)
                      << ",\"count\":" << cnt
                      << ",\"frac_pct\":" << std::fixed << std::setprecision(2) << (100.0 * double(cnt) / std::max<uint64_t>(1, total_p))
                      << ",\"tag\":\"" << th.str() << "\""
                      << ",\"mean_energy\":" << std::fixed << std::setprecision(3) << safe_num(mean_e)
                      << ",\"hex\":\"" << hex_tape(arr, uint8_t(tv.size())) << "\""
                      << ",\"asm\":\"" << json_escape(disasm_tape(arr, uint8_t(tv.size()))) << "\"}"
                      << (i + 1 < top_n ? "," : "") << "\n";
        }
        std::cout << "    ]\n  }" << (ai + 1 < argc ? "," : "") << "\n";
    }
    std::cout << "]\n";
    return 0;
}
