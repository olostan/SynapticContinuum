#pragma once
// ============================================================================
// SO-19 Vivarium v2 Runtime Contract (Common Infrastructure)
// ============================================================================
// Features:
//   - Scratch-isolated diagnostics (ZERO remove_all on user/registered dirs;
//     fresh mkdtemp under /tmp/so19_scratch_<pid>_<rand>/; refuses nonempty dirs)
//   - Pure C++20 FIPS 180-4 SHA-256
//   - SC19V2 binary checkpoint envelope with dynamic morphology section +
//     atomic write (<path>.tmp.<pid> -> fsync -> rename + dir fsync) +
//     fail-closed .manifest.json verification
//   - RAM-first bounded typed telemetry (RamTelemetryRing, default 4096),
//     Welford running aggregates (count, min, max, mean, m2/var, anomaly_count),
//     explicit dropped_records counter, lossless gzip flush via zlib (-lz) to
//     telemetry_chunks/chunk_<seq>.jsonl.gz, verified observer neutrality
//   - Typed dynamic controls (SC19 capabilities): set_law, blend_law,
//     set_modulation, set_tempo_vs_tau, freeze_plasticity, freeze_morphology,
//     inspect_summary, checkpoint, stop (plus noop/steer_env compatibility)
//     with idempotent acks (acks/<cmd_id>.ack.json) & applied_tick provenance
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <type_traits>
#include <unistd.h>
#include <vector>
#include <zlib.h>

namespace so19viv {

// Global async-signal-safe stop flag
inline volatile std::sig_atomic_t g_sigterm_received = 0;

inline void handle_stop_signal(int /*sig*/) {
    g_sigterm_received = 1;
}

inline void install_signal_handlers() {
    struct sigaction sa{};
    sa.sa_handler = handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
}

// ============================================================================
// Pure C++20 SHA-256 (FIPS 180-4)
// ============================================================================
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        bitlen_ = 0;
        buflen_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buflen_++] = data[i];
            if (buflen_ == 64) {
                transform(buf_.data());
                bitlen_ += 512;
                buflen_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> digest() {
        uint64_t total_bits = bitlen_ + static_cast<uint64_t>(buflen_) * 8ULL;
        buf_[buflen_++] = 0x80u;
        if (buflen_ > 56) {
            while (buflen_ < 64) buf_[buflen_++] = 0x00u;
            transform(buf_.data());
            buflen_ = 0;
        }
        while (buflen_ < 56) buf_[buflen_++] = 0x00u;
        for (int i = 7; i >= 0; --i) {
            buf_[buflen_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
        }
        transform(buf_.data());

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
        return out;
    }

    static std::array<uint8_t, 32> hash_bytes(const uint8_t* data, size_t len) {
        Sha256 ctx;
        if (len > 0 && data != nullptr) ctx.update(data, len);
        return ctx.digest();
    }

    static std::string to_hex(const std::array<uint8_t, 32>& h) {
        static const char* kHex = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[2 * i] = kHex[(h[i] >> 4) & 0xfu];
            s[2 * i + 1] = kHex[h[i] & 0xfu];
        }
        return s;
    }

    static std::string hash_hex(const uint8_t* data, size_t len) {
        return to_hex(hash_bytes(data, len));
    }

    static std::string hash_file_hex(const std::filesystem::path& p) {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open file for SHA-256: " + p.string());
        Sha256 ctx;
        std::array<uint8_t, 65536> buf{};
        while (ifs) {
            ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            std::streamsize n = ifs.gcount();
            if (n > 0) ctx.update(buf.data(), static_cast<size_t>(n));
        }
        return to_hex(ctx.digest());
    }

private:
    std::array<uint32_t, 8> state_{};
    uint64_t bitlen_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buflen_ = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    void transform(const uint8_t* block) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t W[64];
        for (int i = 0; i < 16; ++i) {
            W[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >> 3);
            uint32_t s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >> 10);
            W[i] = W[i - 16] + s0 + W[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + W[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }
};

// ============================================================================
// Atomic File Write (<path>.tmp.<pid> -> fsync -> rename + dir fsync)
// ============================================================================
inline void fsync_parent_dir(const std::filesystem::path& p) {
    std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        while (::fsync(dfd) != 0 && errno == EINTR) {}
        ::close(dfd);
    }
}

inline void atomic_write_bytes(const std::filesystem::path& target, const uint8_t* data, size_t len) {
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path());
    }
    std::filesystem::path tmp = target;
    tmp += ".tmp." + std::to_string(static_cast<long long>(::getpid()));

    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("atomic_write_bytes open failed: " + tmp.string());
    }
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            int err = errno;
            ::close(fd);
            ::unlink(tmp.c_str());
            throw std::runtime_error("atomic_write_bytes write failed errno=" + std::to_string(err));
        }
        if (n == 0) {
            ::close(fd);
            ::unlink(tmp.c_str());
            throw std::runtime_error("atomic_write_bytes zero write");
        }
        off += static_cast<size_t>(n);
    }
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        int err = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("atomic_write_bytes fsync failed errno=" + std::to_string(err));
    }
    if (::close(fd) != 0) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("atomic_write_bytes close failed");
    }
    if (::rename(tmp.c_str(), target.c_str()) != 0) {
        int err = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("atomic_write_bytes rename failed errno=" + std::to_string(err));
    }
    fsync_parent_dir(target);
}

inline void atomic_write_string(const std::filesystem::path& target, const std::string& content) {
    atomic_write_bytes(target, reinterpret_cast<const uint8_t*>(content.data()), content.size());
}

inline std::vector<uint8_t> read_file_bytes(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open file: " + p.string());
    auto sz = ifs.tellg();
    if (sz < 0) throw std::runtime_error("tellg failed: " + p.string());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!buf.empty() && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed reading file: " + p.string());
    }
    return buf;
}

inline std::string read_file_string(const std::filesystem::path& p) {
    auto b = read_file_bytes(p);
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

// ============================================================================
// Scratch Isolation Guard (ZERO destructive directory deletion!)
// ============================================================================
inline std::filesystem::path strip_trailing_slashes(std::filesystem::path p) {
    std::string s = p.lexically_normal().string();
    while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) {
        s.pop_back();
    }
    return std::filesystem::path(s);
}

inline bool is_registered_or_nonempty_dir(const std::filesystem::path& dir) {
    const std::filesystem::path clean_dir = strip_trailing_slashes(dir);
    std::error_code ec;
    if (std::filesystem::exists(clean_dir, ec)) {
        if (!std::filesystem::is_directory(clean_dir, ec)) return true;
        if (!std::filesystem::is_empty(clean_dir, ec)) return true;
        static const char* kMarkers[] = {
            "meta.json", "status.json", "checkpoints", "commands",
            "acks", "telemetry.jsonl", "telemetry_chunks",
            "telemetry_summary.json", "capability_manifest.json"
        };
        for (const char* m : kMarkers) {
            if (std::filesystem::exists(clean_dir / m, ec)) return true;
        }
    }
    if (clean_dir.has_parent_path()) {
        std::filesystem::path parent = clean_dir.parent_path();
        if (!parent.empty() && std::filesystem::exists(parent / "lifetime_registry.json", ec)) {
            return true;
        }
    }
    return false;
}

inline std::filesystem::path create_isolated_scratch_dir(const std::filesystem::path& requested_dir) {
    if (requested_dir.empty()) {
        std::string tmpl = "/tmp/so19_scratch_" + std::to_string(static_cast<long long>(::getpid())) + "_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (!created) {
            throw std::runtime_error("mkdtemp failed for isolated scratch dir errno=" + std::to_string(errno));
        }
        return std::filesystem::path(created);
    }
    if (is_registered_or_nonempty_dir(requested_dir)) {
        throw std::runtime_error(
            "SAFETY REFUSAL: diagnostic mode refuses non-empty or registered directory: " +
            requested_dir.string()
        );
    }
    std::filesystem::create_directories(requested_dir);
    return requested_dir;
}

// ============================================================================
// Binary Serialization Buffer & SC19V2 Dynamic-Morphology Envelope
// ============================================================================
constexpr uint32_t SC19_SCHEMA_VERSION = 2;
constexpr uint32_t SC19_SUBSTRATE_GENERIC = 100;
constexpr uint32_t SC19_SUBSTRATE_TCAM = 101;
constexpr uint32_t SC19_SUBSTRATE_MGPG = 102;
constexpr uint32_t SC19_SUBSTRATE_HTLF = 103;
constexpr uint32_t SC19_SUBSTRATE_HYBRID = 104;
constexpr uint32_t SC19_SUBSTRATE_CONTINUUM = 105;
constexpr char SC19_MAGIC[8] = {'S', 'C', '1', '9', 'V', '2', '\0', '\0'};

constexpr uint32_t SC19_FLAG_HAS_MORPHO = 1u << 0;
constexpr uint32_t SC19_FLAG_PLASTICITY_FROZEN = 1u << 1;
constexpr uint32_t SC19_FLAG_MORPHOLOGY_FROZEN = 1u << 2;

class ByteWriter {
public:
    std::vector<uint8_t> buf;

    template <typename T>
    void write_pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    void write_bytes(const void* p, size_t n) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
        if (n > 0) buf.insert(buf.end(), b, b + n);
    }

    void write_str(const std::string& s) {
        uint32_t n = static_cast<uint32_t>(s.size());
        write_pod(n);
        if (n > 0) write_bytes(s.data(), n);
    }

    template <typename T>
    void write_vec(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        uint32_t n = static_cast<uint32_t>(v.size());
        write_pod(n);
        if (n > 0) write_bytes(v.data(), static_cast<size_t>(n) * sizeof(T));
    }

    void write_str_set(const std::set<std::string>& st) {
        uint32_t n = static_cast<uint32_t>(st.size());
        write_pod(n);
        for (const auto& s : st) write_str(s);
    }
};

class ByteReader {
public:
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    ByteReader(const uint8_t* d, size_t s) : data(d), size(s), pos(0) {}

    size_t remaining() const { return size - pos; }

    template <typename T>
    void read_pod(T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (pos + sizeof(T) > size) {
            throw std::runtime_error("Checkpoint truncated in read_pod");
        }
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
    }

    void read_bytes(void* dst, size_t n) {
        if (pos + n > size) {
            throw std::runtime_error("Checkpoint truncated in read_bytes");
        }
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n;
    }

    std::string read_str() {
        uint32_t n = 0;
        read_pod(n);
        if (n > (1u << 24) || pos + n > size) {
            throw std::runtime_error("Checkpoint invalid/truncated string");
        }
        std::string s(n, '\0');
        if (n > 0) read_bytes(s.data(), n);
        return s;
    }

    template <typename T>
    void read_vec(std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        uint32_t n = 0;
        read_pod(n);
        if (n > (1u << 26) || static_cast<size_t>(n) * sizeof(T) > remaining()) {
            throw std::runtime_error("Checkpoint invalid/truncated vector");
        }
        v.resize(n);
        if (n > 0) read_bytes(v.data(), static_cast<size_t>(n) * sizeof(T));
    }

    void read_str_set(std::set<std::string>& st) {
        st.clear();
        uint32_t n = 0;
        read_pod(n);
        if (n > (1u << 20)) throw std::runtime_error("Checkpoint invalid string set length");
        for (uint32_t i = 0; i < n; ++i) {
            st.insert(read_str());
        }
    }
};

struct Sc19EnvelopeHeader {
    char magic[8];
    uint32_t schema_version;
    uint32_t substrate_id;
    uint64_t core_payload_bytes;
    uint64_t morpho_payload_bytes;
    uint32_t morpho_node_count;
    uint32_t morpho_edge_count;
    uint32_t flags;
    uint32_t reserved;
    uint8_t core_sha256[32];
    uint8_t morpho_sha256[32];
    uint8_t envelope_sha256[32];
};
static_assert(sizeof(Sc19EnvelopeHeader) == 144, "Sc19EnvelopeHeader must be 144 bytes");

struct Sc19MorphologyMeta {
    uint32_t node_count = 0;
    uint32_t edge_count = 0;
    double mean_local_dim = 0.0;
    double effective_rank = 0.0;
    uint64_t num_splits = 0;
    uint64_t num_merges = 0;
    uint64_t num_prunes = 0;
    std::string active_law = "default";
    double law_blend_alpha = 0.0;
    double tempo_vs_tau = 1.0;
    double modulation_gain = 1.0;
    bool plasticity_frozen = false;
    bool morphology_frozen = false;
};

inline std::array<uint8_t, 32> compute_sc19_envelope_digest(
    const Sc19EnvelopeHeader& hdr,
    const uint8_t* core_data,
    size_t core_len,
    const uint8_t* morpho_data,
    size_t morpho_len
) {
    Sha256 ctx;
    // Hash immutable header prefix (up to core_sha256 offset = 48 bytes) + both payloads
    ctx.update(reinterpret_cast<const uint8_t*>(&hdr), offsetof(Sc19EnvelopeHeader, core_sha256));
    if (core_len > 0 && core_data != nullptr) ctx.update(core_data, core_len);
    if (morpho_len > 0 && morpho_data != nullptr) ctx.update(morpho_data, morpho_len);
    return ctx.digest();
}

inline std::vector<uint8_t> wrap_sc19_envelope(
    uint32_t substrate_id,
    const std::vector<uint8_t>& core_payload,
    const std::vector<uint8_t>& morpho_payload,
    const Sc19MorphologyMeta& morpho_meta = {}
) {
    Sc19EnvelopeHeader hdr{};
    std::memcpy(hdr.magic, SC19_MAGIC, 8);
    hdr.schema_version = SC19_SCHEMA_VERSION;
    hdr.substrate_id = substrate_id;
    hdr.core_payload_bytes = static_cast<uint64_t>(core_payload.size());
    hdr.morpho_payload_bytes = static_cast<uint64_t>(morpho_payload.size());
    hdr.morpho_node_count = morpho_meta.node_count;
    hdr.morpho_edge_count = morpho_meta.edge_count;
    hdr.flags = 0;
    if (!morpho_payload.empty() || morpho_meta.node_count > 0 || morpho_meta.edge_count > 0) {
        hdr.flags |= SC19_FLAG_HAS_MORPHO;
    }
    if (morpho_meta.plasticity_frozen) hdr.flags |= SC19_FLAG_PLASTICITY_FROZEN;
    if (morpho_meta.morphology_frozen) hdr.flags |= SC19_FLAG_MORPHOLOGY_FROZEN;
    hdr.reserved = 0;

    auto ch = Sha256::hash_bytes(core_payload.data(), core_payload.size());
    auto mh = Sha256::hash_bytes(morpho_payload.data(), morpho_payload.size());
    std::memcpy(hdr.core_sha256, ch.data(), 32);
    std::memcpy(hdr.morpho_sha256, mh.data(), 32);

    auto eh = compute_sc19_envelope_digest(
        hdr,
        core_payload.data(), core_payload.size(),
        morpho_payload.data(), morpho_payload.size()
    );
    std::memcpy(hdr.envelope_sha256, eh.data(), 32);

    std::vector<uint8_t> out(sizeof(Sc19EnvelopeHeader) + core_payload.size() + morpho_payload.size());
    std::memcpy(out.data(), &hdr, sizeof(Sc19EnvelopeHeader));
    size_t offset = sizeof(Sc19EnvelopeHeader);
    if (!core_payload.empty()) {
        std::memcpy(out.data() + offset, core_payload.data(), core_payload.size());
        offset += core_payload.size();
    }
    if (!morpho_payload.empty()) {
        std::memcpy(out.data() + offset, morpho_payload.data(), morpho_payload.size());
    }
    return out;
}

struct Sc19Unwrapped {
    Sc19EnvelopeHeader header{};
    std::vector<uint8_t> core_payload;
    std::vector<uint8_t> morpho_payload;
    std::string core_sha256_hex;
    std::string morpho_sha256_hex;
};

inline Sc19Unwrapped unwrap_sc19_envelope(const std::vector<uint8_t>& raw, uint32_t expected_substrate_id) {
    if (raw.size() < sizeof(Sc19EnvelopeHeader)) {
        throw std::runtime_error("SC19V2 checkpoint rejected: truncated header");
    }
    Sc19EnvelopeHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(Sc19EnvelopeHeader));
    if (std::memcmp(hdr.magic, SC19_MAGIC, 8) != 0) {
        throw std::runtime_error("SC19V2 checkpoint rejected: invalid magic header");
    }
    if (hdr.schema_version != SC19_SCHEMA_VERSION) {
        throw std::runtime_error("SC19V2 checkpoint rejected: incompatible schema_version=" + std::to_string(hdr.schema_version));
    }
    if (hdr.substrate_id != expected_substrate_id) {
        throw std::runtime_error("SC19V2 checkpoint rejected: incompatible substrate_id=" + std::to_string(hdr.substrate_id));
    }
    const size_t body_avail = raw.size() - sizeof(Sc19EnvelopeHeader);
    if (hdr.core_payload_bytes > body_avail ||
        hdr.morpho_payload_bytes > (body_avail - static_cast<size_t>(hdr.core_payload_bytes)) ||
        static_cast<size_t>(hdr.core_payload_bytes + hdr.morpho_payload_bytes) != body_avail) {
        throw std::runtime_error("SC19V2 checkpoint rejected: size mismatch / truncated or trailing bytes");
    }

    const uint8_t* core_ptr = raw.data() + sizeof(Sc19EnvelopeHeader);
    const size_t core_len = static_cast<size_t>(hdr.core_payload_bytes);
    const uint8_t* morpho_ptr = core_ptr + core_len;
    const size_t morpho_len = static_cast<size_t>(hdr.morpho_payload_bytes);

    auto actual_core_h = Sha256::hash_bytes(core_ptr, core_len);
    if (std::memcmp(actual_core_h.data(), hdr.core_sha256, 32) != 0) {
        throw std::runtime_error("SC19V2 checkpoint rejected: core payload SHA-256 mismatch");
    }
    auto actual_morpho_h = Sha256::hash_bytes(morpho_ptr, morpho_len);
    if (std::memcmp(actual_morpho_h.data(), hdr.morpho_sha256, 32) != 0) {
        throw std::runtime_error("SC19V2 checkpoint rejected: morphology payload SHA-256 mismatch");
    }
    auto actual_env_h = compute_sc19_envelope_digest(hdr, core_ptr, core_len, morpho_ptr, morpho_len);
    if (std::memcmp(actual_env_h.data(), hdr.envelope_sha256, 32) != 0) {
        throw std::runtime_error("SC19V2 checkpoint rejected: envelope SHA-256 mismatch");
    }

    Sc19Unwrapped out;
    out.header = hdr;
    out.core_payload.assign(core_ptr, core_ptr + core_len);
    out.morpho_payload.assign(morpho_ptr, morpho_ptr + morpho_len);
    out.core_sha256_hex = Sha256::to_hex(actual_core_h);
    out.morpho_sha256_hex = Sha256::to_hex(actual_morpho_h);
    return out;
}

// ============================================================================
// Minimal Recursive-Descent JSON Parser & Helpers
// ============================================================================
struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool has(const std::string& k) const {
        return type == Object && obj.find(k) != obj.end();
    }
    const JsonVal* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const JsonVal* v = get(k);
        return (v && v->type == String) ? v->str : def;
    }
    double get_num(const std::string& k, double def = 0.0) const {
        const JsonVal* v = get(k);
        return (v && v->type == Number) ? v->num : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JsonVal* v = get(k);
        return (v && v->type == Bool) ? v->b : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), p_(0) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        if (p_ != s_.size()) throw std::runtime_error("Trailing characters in JSON");
        return v;
    }

private:
    const std::string& s_;
    size_t p_;

    void skip_ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }

    char peek() const {
        if (p_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
        return s_[p_];
    }

    char get() {
        char c = peek();
        ++p_;
        return c;
    }

    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') { JsonVal v; v.type = JsonVal::String; v.str = parse_str(); return v; }
        if (c == 't') { expect("true"); JsonVal v; v.type = JsonVal::Bool; v.b = true; return v; }
        if (c == 'f') { expect("false"); JsonVal v; v.type = JsonVal::Bool; v.b = false; return v; }
        if (c == 'n') { expect("null"); return JsonVal{}; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num();
        throw std::runtime_error("Invalid JSON token");
    }

    void expect(const char* lit) {
        for (const char* q = lit; *q; ++q) {
            if (get() != *q) throw std::runtime_error("Unexpected JSON literal");
        }
    }

    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (p_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) throw std::runtime_error("Invalid \\u escape");
                        unsigned int cp = std::stoul(s_.substr(p_, 4), nullptr, 16);
                        p_ += 4;
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: throw std::runtime_error("Invalid JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonVal parse_num() {
        size_t start = p_;
        if (s_[p_] == '-') ++p_;
        while (p_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[p_])) ||
               s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-')) {
            if ((s_[p_] == '+' || s_[p_] == '-') && s_[p_ - 1] != 'e' && s_[p_ - 1] != 'E') break;
            ++p_;
        }
        double val = std::stod(s_.substr(start, p_ - start));
        JsonVal v;
        v.type = JsonVal::Number;
        v.num = val;
        return v;
    }

    JsonVal parse_arr() {
        get();
        JsonVal v;
        v.type = JsonVal::Array;
        skip_ws();
        if (peek() == ']') { get(); return v; }
        while (true) {
            v.arr.push_back(parse_val());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in array");
        }
        return v;
    }

    JsonVal parse_obj() {
        get();
        JsonVal v;
        v.type = JsonVal::Object;
        skip_ws();
        if (peek() == '}') { get(); return v; }
        while (true) {
            skip_ws();
            std::string k = parse_str();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' in object");
            v.obj[k] = parse_val();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in object");
        }
        return v;
    }
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string format_utc_iso8601() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
    ::gmtime_r(&tt, &tm_utc);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

inline double now_epoch_sec() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

inline bool parse_utc_iso8601_epoch(const std::string& ts, double& out_sec) {
    if (ts.size() < 19) return false;
    std::tm tmv{};
    if (std::sscanf(ts.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d",
                    &tmv.tm_year, &tmv.tm_mon, &tmv.tm_mday,
                    &tmv.tm_hour, &tmv.tm_min, &tmv.tm_sec) != 6) {
        return false;
    }
    tmv.tm_year -= 1900;
    tmv.tm_mon -= 1;
    std::time_t tt = ::timegm(&tmv);
    if (tt < 0) return false;
    out_sec = static_cast<double>(tt);
    return true;
}

inline std::string get_hostname_str() {
    char buf[256] = {};
    if (::gethostname(buf, sizeof(buf) - 1) == 0 && buf[0] != '\0') {
        return std::string(buf);
    }
    return "unknown";
}

// ============================================================================
// CLI Options & Argument Parsing (Vivarium v2 Contract)
// ============================================================================
struct VivariumOptsV2 {
    std::string individual_dir;
    uint64_t seed = 230001;
    std::string mode = "run"; // run | qualify | verify-parity | test-recovery
    int telemetry_interval = 100;
    size_t telemetry_ring_cap = 4096;
    int telemetry_flush_interval = 0; // 0 = flush on full/ckpt/stop
    double ckpt_interval_sec = 60.0;
    int64_t ckpt_interval_ticks = 0;
    int64_t max_ticks = 0;     // 0 = unlimited
    int64_t add_ticks = -1;    // >0 = run N additional ticks
    double max_wall_sec = 0.0; // 0 = unlimited
    std::string resume_ckpt;
    bool no_telemetry = false;
    bool no_ckpt = false;
    std::string variant = "default";
};

inline VivariumOptsV2 parse_vivarium_args_v2(int argc, char** argv) {
    VivariumOptsV2 opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return std::string(argv[++i]);
        };
        if (a == "--individual-dir") opt.individual_dir = need(a);
        else if (a == "--seed") opt.seed = std::stoull(need(a));
        else if (a == "--mode") opt.mode = need(a);
        else if (a == "--telemetry-interval") opt.telemetry_interval = std::max(1, std::stoi(need(a)));
        else if (a == "--telemetry-ring-cap") opt.telemetry_ring_cap = std::max<size_t>(1, std::stoull(need(a)));
        else if (a == "--telemetry-flush-interval") opt.telemetry_flush_interval = std::max(0, std::stoi(need(a)));
        else if (a == "--ckpt-interval-sec") opt.ckpt_interval_sec = std::stod(need(a));
        else if (a == "--ckpt-interval-ticks") opt.ckpt_interval_ticks = std::stoll(need(a));
        else if (a == "--max-ticks") opt.max_ticks = std::stoll(need(a));
        else if (a == "--add-ticks") opt.add_ticks = std::stoll(need(a));
        else if (a == "--max-wall-sec") opt.max_wall_sec = std::stod(need(a));
        else if (a == "--resume-ckpt") opt.resume_ckpt = need(a);
        else if (a == "--no-telemetry") opt.no_telemetry = true;
        else if (a == "--no-ckpt") opt.no_ckpt = true;
        else if (a == "--variant" || a == "--sc12-variant") opt.variant = need(a);
        else throw std::runtime_error("Unknown CLI argument: " + a);
    }
    if (opt.mode != "run" && opt.mode != "qualify" && opt.mode != "verify-parity" && opt.mode != "test-recovery") {
        throw std::runtime_error("Invalid --mode: " + opt.mode);
    }
    return opt;
}

// ============================================================================
// Individual Metadata, Status, and SC19V2 Checkpoints
// ============================================================================
struct IndividualMetaInfo {
    std::string individual_id;
    std::string root_id;
    std::string substrate_version = "so19-v2";
    std::string lease_until_utc;
    uint64_t next_ckpt_seq = 1;
};

inline IndividualMetaInfo load_individual_meta_info(const std::filesystem::path& ind_dir) {
    IndividualMetaInfo info;
    info.individual_id = ind_dir.filename().string();
    if (info.individual_id.empty()) info.individual_id = "individual";
    info.root_id = info.individual_id;

    auto meta_p = ind_dir / "meta.json";
    if (std::filesystem::exists(meta_p)) {
        try {
            JsonVal jm = JsonParser(read_file_string(meta_p)).parse();
            if (!jm.get_str("individual_id").empty()) info.individual_id = jm.get_str("individual_id");
            if (!jm.get_str("root_id").empty()) info.root_id = jm.get_str("root_id");
            if (!jm.get_str("substrate_version").empty()) info.substrate_version = jm.get_str("substrate_version");
        } catch (...) {}
    }

    const char* lease_env = std::getenv("VIVARIUM_LEASE_UNTIL_UTC");
    if (lease_env && lease_env[0] != '\0') {
        info.lease_until_utc = std::string(lease_env);
    } else {
        auto st_p = ind_dir / "status.json";
        if (std::filesystem::exists(st_p)) {
            try {
                JsonVal js = JsonParser(read_file_string(st_p)).parse();
                info.lease_until_utc = js.get_str("lease_until_utc");
            } catch (...) {}
        }
    }

    auto latest_p = ind_dir / "checkpoints" / "latest.json";
    if (std::filesystem::exists(latest_p)) {
        try {
            JsonVal jl = JsonParser(read_file_string(latest_p)).parse();
            uint64_t last_seq = static_cast<uint64_t>(std::max(0.0, jl.get_num("seq", 0.0)));
            if (last_seq > 0) info.next_ckpt_seq = last_seq + 1;
        } catch (...) {}
    }
    return info;
}

inline void write_status_json(
    const std::filesystem::path& ind_dir,
    const IndividualMetaInfo& info,
    const std::string& state,
    int64_t tick,
    bool finite_ok,
    const std::string& last_ckpt_id,
    const std::string& exit_reason
) {
    std::ostringstream os;
    os << "{\n"
       << "  \"schema_version\": \"1.0\",\n"
       << "  \"individual_id\": \"" << json_escape(info.individual_id) << "\",\n"
       << "  \"pid\": " << static_cast<long long>(::getpid()) << ",\n"
       << "  \"host\": \"" << json_escape(get_hostname_str()) << "\",\n"
       << "  \"state\": \"" << json_escape(state) << "\",\n";
    if (info.lease_until_utc.empty()) os << "  \"lease_until_utc\": null,\n";
    else os << "  \"lease_until_utc\": \"" << json_escape(info.lease_until_utc) << "\",\n";
    os << "  \"last_heartbeat_utc\": \"" << format_utc_iso8601() << "\",\n"
       << "  \"tick\": " << tick << ",\n"
       << "  \"finite_ok\": " << (finite_ok ? "true" : "false") << ",\n";
    if (last_ckpt_id.empty()) os << "  \"last_ckpt_id\": null,\n";
    else os << "  \"last_ckpt_id\": \"" << json_escape(last_ckpt_id) << "\",\n";
    if (exit_reason.empty()) os << "  \"exit_reason\": null\n";
    else os << "  \"exit_reason\": \"" << json_escape(exit_reason) << "\"\n";
    os << "}\n";
    atomic_write_string(ind_dir / "status.json", os.str());
}

inline std::string make_ckpt_id(uint64_t seq, int64_t tick) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "ckpt_%06llu_t%lld",
                  static_cast<unsigned long long>(seq),
                  static_cast<long long>(tick));
    return std::string(buf);
}

inline std::filesystem::path find_ckpt_for_tick(const std::filesystem::path& dir, int64_t tick) {
    std::filesystem::path cdir = dir / "checkpoints";
    if (!std::filesystem::exists(cdir)) throw std::runtime_error("checkpoints dir missing: " + cdir.string());
    std::string suffix = "_t" + std::to_string(tick) + ".bin";
    std::vector<std::filesystem::path> matches;
    for (const auto& entry : std::filesystem::directory_iterator(cdir)) {
        if (!entry.is_regular_file()) continue;
        std::string fn = entry.path().filename().string();
        if (fn.size() > suffix.size() && fn.compare(fn.size() - suffix.size(), suffix.size(), suffix) == 0) {
            matches.push_back(entry.path());
        }
    }
    if (matches.empty()) throw std::runtime_error("No checkpoint found for tick=" + std::to_string(tick));
    std::sort(matches.begin(), matches.end());
    return matches.back();
}

inline std::filesystem::path manifest_path_for_bin(const std::filesystem::path& bin_path) {
    std::string s = bin_path.string();
    if (s.size() > 4 && s.compare(s.size() - 4, 4, ".bin") == 0) {
        return std::filesystem::path(s.substr(0, s.size() - 4) + ".manifest.json");
    }
    return std::filesystem::path(s + ".manifest.json");
}

inline Sc19Unwrapped load_and_verify_checkpoint_fail_closed_v2(
    const std::filesystem::path& bin_path,
    uint32_t expected_substrate_id,
    std::string& out_bin_sha256
) {
    std::filesystem::path man_path = manifest_path_for_bin(bin_path);
    if (!std::filesystem::exists(man_path)) {
        throw std::runtime_error("Resume checkpoint missing sibling manifest: " + man_path.string());
    }
    JsonVal jm = JsonParser(read_file_string(man_path)).parse();
    if (jm.type != JsonVal::Object) {
        throw std::runtime_error("Checkpoint manifest is not a JSON object: " + man_path.string());
    }
    std::string expected_sha = jm.get_str("bin_sha256");
    if (expected_sha.size() != 64) {
        throw std::runtime_error("Checkpoint manifest missing valid bin_sha256: " + man_path.string());
    }
    if (jm.has("envelope_format") && jm.get_str("envelope_format") != "SC19V2") {
        throw std::runtime_error("Checkpoint manifest envelope_format mismatch: " + jm.get_str("envelope_format"));
    }
    int64_t expected_bytes = static_cast<int64_t>(jm.get_num("bin_bytes", -1.0));
    if (expected_bytes <= 0) {
        throw std::runtime_error("Checkpoint manifest missing positive bin_bytes: " + man_path.string());
    }

    std::vector<uint8_t> raw = read_file_bytes(bin_path);
    if (static_cast<int64_t>(raw.size()) != expected_bytes) {
        throw std::runtime_error("Checkpoint bin_bytes mismatch against manifest");
    }
    std::string actual_sha = Sha256::hash_hex(raw.data(), raw.size());
    if (actual_sha != expected_sha) {
        throw std::runtime_error("Checkpoint bin_sha256 mismatch against manifest");
    }
    out_bin_sha256 = actual_sha;

    Sc19Unwrapped unwrapped = unwrap_sc19_envelope(raw, expected_substrate_id);
    if (jm.has("core_sha256") && jm.get_str("core_sha256") != unwrapped.core_sha256_hex) {
        throw std::runtime_error("Checkpoint manifest core_sha256 mismatch");
    }
    if (jm.has("morpho_sha256") && jm.get_str("morpho_sha256") != unwrapped.morpho_sha256_hex) {
        throw std::runtime_error("Checkpoint manifest morpho_sha256 mismatch");
    }
    return unwrapped;
}

struct CkptPublishResult {
    std::string ckpt_id;
    uint64_t seq = 0;
    std::string bin_path;
    std::string manifest_path;
    std::string sha256;
    size_t bytes = 0;
};

inline CkptPublishResult publish_atomic_checkpoint_v2(
    const std::filesystem::path& ind_dir,
    const IndividualMetaInfo& info,
    uint64_t seq,
    uint32_t substrate_id,
    const std::string& substrate_name,
    uint64_t seed,
    int64_t tick,
    int64_t exper_events,
    double active_compute_sec,
    double wall_elapsed_sec,
    const std::string& rng_state_sha256,
    bool is_milestone,
    const std::string& reason,
    const std::vector<uint8_t>& core_payload,
    const std::vector<uint8_t>& morpho_payload,
    const Sc19MorphologyMeta& morpho_meta
) {
    std::vector<uint8_t> env = wrap_sc19_envelope(substrate_id, core_payload, morpho_payload, morpho_meta);
    std::string bin_sha = Sha256::hash_hex(env.data(), env.size());
    std::string core_sha = Sha256::hash_hex(core_payload.data(), core_payload.size());
    std::string morpho_sha = Sha256::hash_hex(morpho_payload.data(), morpho_payload.size());

    std::string ckpt_id = make_ckpt_id(seq, tick);
    std::string bin_name = ckpt_id + ".bin";
    std::string man_name = ckpt_id + ".manifest.json";
    auto cdir = ind_dir / "checkpoints";
    auto bin_p = cdir / bin_name;
    auto man_p = cdir / man_name;
    auto latest_p = cdir / "latest.json";

    // 1. Atomic .bin write
    atomic_write_bytes(bin_p, env.data(), env.size());

    std::string now_utc = format_utc_iso8601();

    // 2. Atomic .manifest.json write
    std::ostringstream man;
    man << std::fixed << std::setprecision(6);
    man << "{\n"
        << "  \"schema_version\": \"2.0\",\n"
        << "  \"envelope_format\": \"SC19V2\",\n"
        << "  \"ckpt_id\": \"" << json_escape(ckpt_id) << "\",\n"
        << "  \"seq\": " << seq << ",\n"
        << "  \"tick\": " << tick << ",\n"
        << "  \"individual_id\": \"" << json_escape(info.individual_id) << "\",\n"
        << "  \"root_id\": \"" << json_escape(info.root_id) << "\",\n"
        << "  \"bin_filename\": \"" << json_escape(bin_name) << "\",\n"
        << "  \"bin_sha256\": \"" << bin_sha << "\",\n"
        << "  \"bin_bytes\": " << env.size() << ",\n"
        << "  \"core_bytes\": " << core_payload.size() << ",\n"
        << "  \"core_sha256\": \"" << core_sha << "\",\n"
        << "  \"morpho_bytes\": " << morpho_payload.size() << ",\n"
        << "  \"morpho_sha256\": \"" << morpho_sha << "\",\n"
        << "  \"morpho_nodes\": " << morpho_meta.node_count << ",\n"
        << "  \"morpho_edges\": " << morpho_meta.edge_count << ",\n"
        << "  \"created_utc\": \"" << now_utc << "\",\n"
        << "  \"active_compute_sec\": " << active_compute_sec << ",\n"
        << "  \"wall_elapsed_sec\": " << wall_elapsed_sec << ",\n"
        << "  \"experiential_events\": " << exper_events << ",\n"
        << "  \"substrate_name\": \"" << json_escape(substrate_name) << "\",\n"
        << "  \"substrate_version\": \"" << json_escape(info.substrate_version) << "\",\n"
        << "  \"dtype\": \"f32\",\n"
        << "  \"backend\": \"cpu\",\n"
        << "  \"seed\": " << seed << ",\n"
        << "  \"rng_state_sha256\": \"" << json_escape(rng_state_sha256) << "\",\n"
        << "  \"morphology_stats\": {\n"
        << "    \"node_count\": " << morpho_meta.node_count << ",\n"
        << "    \"edge_count\": " << morpho_meta.edge_count << ",\n"
        << "    \"mean_local_dim\": " << morpho_meta.mean_local_dim << ",\n"
        << "    \"effective_rank\": " << morpho_meta.effective_rank << ",\n"
        << "    \"num_splits\": " << morpho_meta.num_splits << ",\n"
        << "    \"num_merges\": " << morpho_meta.num_merges << ",\n"
        << "    \"num_prunes\": " << morpho_meta.num_prunes << ",\n"
        << "    \"active_law\": \"" << json_escape(morpho_meta.active_law) << "\",\n"
        << "    \"law_blend_alpha\": " << morpho_meta.law_blend_alpha << ",\n"
        << "    \"tempo_vs_tau\": " << morpho_meta.tempo_vs_tau << ",\n"
        << "    \"modulation_gain\": " << morpho_meta.modulation_gain << ",\n"
        << "    \"plasticity_frozen\": " << (morpho_meta.plasticity_frozen ? "true" : "false") << ",\n"
        << "    \"morphology_frozen\": " << (morpho_meta.morphology_frozen ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"is_genesis\": " << (seq == 1 ? "true" : "false") << ",\n"
        << "  \"is_milestone\": " << (is_milestone ? "true" : "false") << ",\n"
        << "  \"reason\": \"" << json_escape(reason) << "\"\n"
        << "}\n";
    atomic_write_string(man_p, man.str());

    // 3. Atomic latest.json write
    std::ostringstream lat;
    lat << "{\n"
        << "  \"schema_version\": \"2.0\",\n"
        << "  \"ckpt_id\": \"" << json_escape(ckpt_id) << "\",\n"
        << "  \"seq\": " << seq << ",\n"
        << "  \"tick\": " << tick << ",\n"
        << "  \"bin_filename\": \"" << json_escape(bin_name) << "\",\n"
        << "  \"manifest_filename\": \"" << json_escape(man_name) << "\",\n"
        << "  \"bin_sha256\": \"" << bin_sha << "\",\n"
        << "  \"updated_utc\": \"" << now_utc << "\"\n"
        << "}\n";
    atomic_write_string(latest_p, lat.str());

    return {ckpt_id, seq, bin_p.string(), man_p.string(), bin_sha, env.size()};
}

// ============================================================================
// Zlib Lossless Gzip Compression / Decompression Helpers
// ============================================================================
inline std::vector<uint8_t> gzip_compress_bytes(const uint8_t* data, size_t len) {
    z_stream zs{};
    if (::deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("deflateInit2 failed");
    }
    struct Guard {
        z_stream* s;
        ~Guard() { ::deflateEnd(s); }
    } guard{&zs};

    zs.next_in = reinterpret_cast<Bytef*>(const_cast<uint8_t*>(data));
    zs.avail_in = static_cast<uInt>(len);

    std::vector<uint8_t> out;
    out.reserve(std::max<size_t>(64, len / 2 + 32));
    std::array<uint8_t, 16384> chunk{};

    int ret = Z_OK;
    do {
        zs.next_out = chunk.data();
        zs.avail_out = static_cast<uInt>(chunk.size());
        ret = ::deflate(&zs, Z_FINISH);
        if (ret == Z_STREAM_ERROR) {
            throw std::runtime_error("deflate stream error");
        }
        size_t have = chunk.size() - zs.avail_out;
        out.insert(out.end(), chunk.data(), chunk.data() + have);
    } while (ret != Z_STREAM_END);

    return out;
}

inline std::string gzip_decompress_to_string(const std::vector<uint8_t>& gz_data) {
    if (gz_data.empty()) return {};
    z_stream zs{};
    if (::inflateInit2(&zs, 15 + 16) != Z_OK) {
        throw std::runtime_error("inflateInit2 failed");
    }
    struct Guard {
        z_stream* s;
        ~Guard() { ::inflateEnd(s); }
    } guard{&zs};

    zs.next_in = reinterpret_cast<Bytef*>(const_cast<uint8_t*>(gz_data.data()));
    zs.avail_in = static_cast<uInt>(gz_data.size());

    std::string out;
    std::array<char, 16384> chunk{};
    int ret = Z_OK;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(chunk.data());
        zs.avail_out = static_cast<uInt>(chunk.size());
        ret = ::inflate(&zs, Z_NO_FLUSH);
        if (ret != Z_OK && ret != Z_STREAM_END) {
            throw std::runtime_error("inflate failed code=" + std::to_string(ret));
        }
        size_t have = chunk.size() - zs.avail_out;
        out.append(chunk.data(), have);
    } while (ret != Z_STREAM_END);
    return out;
}

// ============================================================================
// RAM-First Bounded Typed Telemetry (RamTelemetryRing)
// ============================================================================
struct RunningStats {
    uint64_t count = 0;
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();
    double mean = 0.0;
    double m2 = 0.0;
    uint64_t anomaly_count = 0;

    void update(double x, bool is_anomaly = false) {
        if (!std::isfinite(x)) {
            anomaly_count++;
            return;
        }
        count++;
        if (x < min) min = x;
        if (x > max) max = x;
        double delta = x - mean;
        mean += delta / static_cast<double>(count);
        double delta2 = x - mean;
        m2 += delta * delta2;
        if (is_anomaly) anomaly_count++;
    }

    double variance() const {
        return (count > 1) ? (m2 / static_cast<double>(count - 1)) : 0.0;
    }

    std::string to_json() const {
        std::ostringstream os;
        os << std::setprecision(9);
        double min_v = (count > 0) ? min : 0.0;
        double max_v = (count > 0) ? max : 0.0;
        os << "{\"count\":" << count
           << ",\"min\":" << min_v
           << ",\"max\":" << max_v
           << ",\"mean\":" << mean
           << ",\"m2\":" << m2
           << ",\"var\":" << variance()
           << ",\"anomaly_count\":" << anomaly_count
           << "}";
        return os.str();
    }
};

struct TelemetryRecord {
    std::string wall_utc;
    double active_compute_sec = 0.0;
    double wall_elapsed_sec = 0.0;
    double paused_sec = 0.0;
    int64_t tick = 0;
    int64_t experiential_events = 0;
    double quiet_frac = 0.0;
    double mean_act = 0.0;
    double max_abs_act = 0.0;
    bool finite_ok = true;
    double weight_norm = 0.0;
    double mod_mean = 0.0;
    double mod_max = 0.0;
    int32_t pending_cmds = 0;
    std::string last_ckpt_id;

    // SO-19 Morphology & Control Provenance
    int32_t num_nodes = 0;
    int32_t num_edges = 0;
    double mean_local_dim = 0.0;
    double effective_rank = 0.0;
    int64_t num_splits = 0;
    int64_t num_merges = 0;
    int64_t num_prunes = 0;
    double active_ops_per_tick = 0.0;
    uint64_t state_bytes = 0;
    std::string active_law = "default";
    double law_blend_alpha = 0.0;
    double tempo_vs_tau = 1.0;
    double modulation_gain = 1.0;
    bool plasticity_frozen = false;
    bool morphology_frozen = false;
    double primary_metric = 0.0;
    bool anomaly = false;

    std::string to_json_line() const {
        std::ostringstream os;
        os << std::setprecision(9);
        os << "{"
           << "\"wall_utc\":\"" << json_escape(wall_utc) << "\""
           << ",\"active_compute_sec\":" << active_compute_sec
           << ",\"wall_elapsed_sec\":" << wall_elapsed_sec
           << ",\"paused_sec\":" << paused_sec
           << ",\"tick\":" << tick
           << ",\"experiential_events\":" << experiential_events
           << ",\"quiet_frac\":" << quiet_frac
           << ",\"mean_act\":" << mean_act
           << ",\"max_abs_act\":" << max_abs_act
           << ",\"finite_ok\":" << (finite_ok ? "true" : "false")
           << ",\"weight_norm\":" << weight_norm
           << ",\"mod_summary\":{\"mean\":" << mod_mean << ",\"max\":" << mod_max << "}"
           << ",\"pending_cmds\":" << pending_cmds;
        if (last_ckpt_id.empty()) os << ",\"last_ckpt_id\":null";
        else os << ",\"last_ckpt_id\":\"" << json_escape(last_ckpt_id) << "\"";
        os << ",\"num_nodes\":" << num_nodes
           << ",\"num_edges\":" << num_edges
           << ",\"mean_local_dim\":" << mean_local_dim
           << ",\"effective_rank\":" << effective_rank
           << ",\"num_splits\":" << num_splits
           << ",\"num_merges\":" << num_merges
           << ",\"num_prunes\":" << num_prunes
           << ",\"active_ops_per_tick\":" << active_ops_per_tick
           << ",\"state_bytes\":" << state_bytes
           << ",\"active_law\":\"" << json_escape(active_law) << "\""
           << ",\"law_blend_alpha\":" << law_blend_alpha
           << ",\"tempo_vs_tau\":" << tempo_vs_tau
           << ",\"modulation_gain\":" << modulation_gain
           << ",\"plasticity_frozen\":" << (plasticity_frozen ? "true" : "false")
           << ",\"morphology_frozen\":" << (morphology_frozen ? "true" : "false")
           << ",\"primary_metric\":" << primary_metric
           << ",\"anomaly\":" << (anomaly ? "true" : "false")
           << "}\n";
        return os.str();
    }
};

class RamTelemetryRing {
public:
    explicit RamTelemetryRing(size_t capacity = 4096, bool enabled = true)
        : capacity_(std::max<size_t>(1, capacity)),
          enabled_(enabled),
          ring_(capacity_) {}

    void set_enabled(bool e) { enabled_ = e; }
    bool enabled() const { return enabled_; }
    size_t capacity() const { return capacity_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    bool full() const { return size_ == capacity_; }

    uint64_t total_pushed() const { return total_pushed_; }
    uint64_t total_flushed() const { return total_flushed_; }
    uint64_t dropped_records() const { return dropped_records_; }
    uint64_t chunk_seq() const { return chunk_seq_; }
    uint64_t total_anomalies() const { return total_anomalies_; }

    const RunningStats& stats_mean_act() const { return agg_mean_act_; }
    const RunningStats& stats_max_abs_act() const { return agg_max_abs_act_; }
    const RunningStats& stats_weight_norm() const { return agg_weight_norm_; }
    const RunningStats& stats_num_nodes() const { return agg_num_nodes_; }
    const RunningStats& stats_num_edges() const { return agg_num_edges_; }
    const RunningStats& stats_effective_rank() const { return agg_effective_rank_; }
    const RunningStats& stats_primary_metric() const { return agg_primary_metric_; }

    void push(const TelemetryRecord& rec) {
        if (!enabled_) return; // Observer neutrality: zero work/state side effects
        total_pushed_++;
        bool anom = rec.anomaly || !rec.finite_ok;
        if (anom) total_anomalies_++;

        agg_mean_act_.update(rec.mean_act, anom);
        agg_max_abs_act_.update(rec.max_abs_act, anom);
        agg_weight_norm_.update(rec.weight_norm, anom);
        agg_num_nodes_.update(static_cast<double>(rec.num_nodes), anom);
        agg_num_edges_.update(static_cast<double>(rec.num_edges), anom);
        agg_effective_rank_.update(rec.effective_rank, anom);
        agg_primary_metric_.update(rec.primary_metric, anom);

        if (size_ == capacity_) {
            // Bounded ring overwrite: explicitly record every dropped un-flushed record!
            ring_[head_] = rec;
            head_ = (head_ + 1) % capacity_;
            dropped_records_++;
        } else {
            size_t tail = (head_ + size_) % capacity_;
            ring_[tail] = rec;
            size_++;
        }
        has_last_ = true;
        last_rec_ = rec;
    }

    std::vector<TelemetryRecord> snapshot_ordered() const {
        std::vector<TelemetryRecord> out;
        out.reserve(size_);
        for (size_t i = 0; i < size_; ++i) {
            out.push_back(ring_[(head_ + i) % capacity_]);
        }
        return out;
    }

    std::string summary_json_str() const {
        std::ostringstream os;
        os << std::setprecision(9);
        os << "{\n"
           << "  \"schema_version\": \"2.0\",\n"
           << "  \"updated_utc\": \"" << format_utc_iso8601() << "\",\n"
           << "  \"ring_capacity\": " << capacity_ << ",\n"
           << "  \"buffered_records\": " << size_ << ",\n"
           << "  \"total_pushed\": " << total_pushed_ << ",\n"
           << "  \"total_flushed\": " << total_flushed_ << ",\n"
           << "  \"dropped_records\": " << dropped_records_ << ",\n"
           << "  \"chunk_seq\": " << chunk_seq_ << ",\n"
           << "  \"total_anomalies\": " << total_anomalies_ << ",\n"
           << "  \"aggregates\": {\n"
           << "    \"mean_act\": " << agg_mean_act_.to_json() << ",\n"
           << "    \"max_abs_act\": " << agg_max_abs_act_.to_json() << ",\n"
           << "    \"weight_norm\": " << agg_weight_norm_.to_json() << ",\n"
           << "    \"num_nodes\": " << agg_num_nodes_.to_json() << ",\n"
           << "    \"num_edges\": " << agg_num_edges_.to_json() << ",\n"
           << "    \"effective_rank\": " << agg_effective_rank_.to_json() << ",\n"
           << "    \"primary_metric\": " << agg_primary_metric_.to_json() << "\n"
           << "  }";
        if (has_last_) {
            std::string last_line = last_rec_.to_json_line();
            if (!last_line.empty() && last_line.back() == '\n') last_line.pop_back();
            os << ",\n  \"last_record\": " << last_line;
        }
        os << "\n}\n";
        return os.str();
    }

    void write_summary_json(const std::filesystem::path& ind_dir) const {
        if (!enabled_) return;
        atomic_write_string(ind_dir / "telemetry_summary.json", summary_json_str());
    }

    std::filesystem::path flush_gzip_chunk(const std::filesystem::path& ind_dir) {
        if (!enabled_) return {};
        if (size_ == 0) {
            write_summary_json(ind_dir);
            return {};
        }

        // Continue chunk sequence cleanly after resume if prior chunks exist
        if (chunk_seq_ == 0) {
            std::filesystem::path cdir = ind_dir / "telemetry_chunks";
            std::error_code ec;
            if (std::filesystem::exists(cdir, ec)) {
                uint64_t max_seq = 0;
                for (const auto& entry : std::filesystem::directory_iterator(cdir, ec)) {
                    std::string fn = entry.path().filename().string();
                    if (fn.rfind("chunk_", 0) == 0 && fn.size() > 15 &&
                        fn.compare(fn.size() - 9, 9, ".jsonl.gz") == 0) {
                        try {
                            uint64_t s = std::stoull(fn.substr(6, fn.size() - 15));
                            if (s > max_seq) max_seq = s;
                        } catch (...) {}
                    }
                }
                chunk_seq_ = max_seq;
            }
        }

        std::string ndjson;
        ndjson.reserve(size_ * 256);
        for (size_t i = 0; i < size_; ++i) {
            ndjson += ring_[(head_ + i) % capacity_].to_json_line();
        }
        std::vector<uint8_t> gz = gzip_compress_bytes(
            reinterpret_cast<const uint8_t*>(ndjson.data()),
            ndjson.size()
        );

        chunk_seq_++;
        char fname[64];
        std::snprintf(fname, sizeof(fname), "chunk_%06llu.jsonl.gz", static_cast<unsigned long long>(chunk_seq_));
        std::filesystem::path chunk_path = ind_dir / "telemetry_chunks" / fname;
        atomic_write_bytes(chunk_path, gz.data(), gz.size());

        total_flushed_ += size_;
        head_ = 0;
        size_ = 0;
        write_summary_json(ind_dir);
        return chunk_path;
    }

private:
    size_t capacity_ = 4096;
    bool enabled_ = true;
    std::vector<TelemetryRecord> ring_;
    size_t head_ = 0;
    size_t size_ = 0;

    uint64_t total_pushed_ = 0;
    uint64_t total_flushed_ = 0;
    uint64_t dropped_records_ = 0;
    uint64_t chunk_seq_ = 0;
    uint64_t total_anomalies_ = 0;

    RunningStats agg_mean_act_;
    RunningStats agg_max_abs_act_;
    RunningStats agg_weight_norm_;
    RunningStats agg_num_nodes_;
    RunningStats agg_num_edges_;
    RunningStats agg_effective_rank_;
    RunningStats agg_primary_metric_;

    bool has_last_ = false;
    TelemetryRecord last_rec_;
};

// ============================================================================
// Typed Dynamic Control State & Capability Manifest (SC19 Capabilities)
// ============================================================================
struct Sc19ControlState {
    std::string active_law = "default";
    std::string blend_law_target = "";
    double law_blend_alpha = 0.0;
    double modulation_gain = 1.0;
    double modulation_bias = 0.0;
    double tempo_vs_tau = 1.0;
    bool plasticity_frozen = false;
    bool morphology_frozen = false;
    int64_t last_control_tick = 0;
    std::string last_control_cmd_id;

    void serialize(ByteWriter& w) const {
        w.write_str(active_law);
        w.write_str(blend_law_target);
        w.write_pod(law_blend_alpha);
        w.write_pod(modulation_gain);
        w.write_pod(modulation_bias);
        w.write_pod(tempo_vs_tau);
        uint8_t pf = plasticity_frozen ? 1 : 0;
        uint8_t mf = morphology_frozen ? 1 : 0;
        w.write_pod(pf);
        w.write_pod(mf);
        w.write_pod(last_control_tick);
        w.write_str(last_control_cmd_id);
    }

    void deserialize(ByteReader& r) {
        active_law = r.read_str();
        blend_law_target = r.read_str();
        r.read_pod(law_blend_alpha);
        r.read_pod(modulation_gain);
        r.read_pod(modulation_bias);
        r.read_pod(tempo_vs_tau);
        uint8_t pf = 0, mf = 0;
        r.read_pod(pf);
        r.read_pod(mf);
        plasticity_frozen = (pf != 0);
        morphology_frozen = (mf != 0);
        r.read_pod(last_control_tick);
        last_control_cmd_id = r.read_str();
    }

    std::string to_json() const {
        std::ostringstream os;
        os << std::setprecision(9);
        os << "{"
           << "\"active_law\":\"" << json_escape(active_law) << "\""
           << ",\"blend_law_target\":\"" << json_escape(blend_law_target) << "\""
           << ",\"law_blend_alpha\":" << law_blend_alpha
           << ",\"modulation_gain\":" << modulation_gain
           << ",\"modulation_bias\":" << modulation_bias
           << ",\"tempo_vs_tau\":" << tempo_vs_tau
           << ",\"plasticity_frozen\":" << (plasticity_frozen ? "true" : "false")
           << ",\"morphology_frozen\":" << (morphology_frozen ? "true" : "false")
           << ",\"last_control_tick\":" << last_control_tick
           << ",\"last_control_cmd_id\":\"" << json_escape(last_control_cmd_id) << "\""
           << "}";
        return os.str();
    }
};

inline void write_capability_manifest_json(
    const std::filesystem::path& ind_dir,
    const IndividualMetaInfo& info,
    const std::string& substrate_name,
    const Sc19ControlState& ctrl,
    const Sc19MorphologyMeta& morpho,
    const std::vector<std::string>& extra_caps = {}
) {
    std::ostringstream os;
    os << std::setprecision(9);
    os << "{\n"
       << "  \"schema_version\": \"2.0\",\n"
       << "  \"individual_id\": \"" << json_escape(info.individual_id) << "\",\n"
       << "  \"substrate_name\": \"" << json_escape(substrate_name) << "\",\n"
       << "  \"substrate_version\": \"" << json_escape(info.substrate_version) << "\",\n"
       << "  \"updated_utc\": \"" << format_utc_iso8601() << "\",\n"
       << "  \"capabilities\": [\n"
       << "    \"set_law\",\n"
       << "    \"blend_law\",\n"
       << "    \"set_modulation\",\n"
       << "    \"set_tempo_vs_tau\",\n"
       << "    \"freeze_plasticity\",\n"
       << "    \"freeze_morphology\",\n";
    for (const auto& ec : extra_caps) {
        os << "    \"" << json_escape(ec) << "\",\n";
    }
    os << "    \"inspect_summary\",\n"
       << "    \"checkpoint\",\n"
       << "    \"stop\"\n"
       << "  ],\n"
       << "  \"control_state\": " << ctrl.to_json() << ",\n"
       << "  \"morphology\": {\n"
       << "    \"node_count\": " << morpho.node_count << ",\n"
       << "    \"edge_count\": " << morpho.edge_count << ",\n"
       << "    \"mean_local_dim\": " << morpho.mean_local_dim << ",\n"
       << "    \"effective_rank\": " << morpho.effective_rank << ",\n"
       << "    \"num_splits\": " << morpho.num_splits << ",\n"
       << "    \"num_merges\": " << morpho.num_merges << ",\n"
       << "    \"num_prunes\": " << morpho.num_prunes << "\n"
       << "  }\n"
       << "}\n";
    atomic_write_string(ind_dir / "capability_manifest.json", os.str());
}

// ============================================================================
// Command Polling Loop (commands/<seq_6>_<cmd_id>.cmd.json -> acks/<cmd_id>.ack.json)
// ============================================================================
inline int count_pending_commands(const std::filesystem::path& ind_dir) {
    std::filesystem::path cmd_dir = ind_dir / "commands";
    if (!std::filesystem::exists(cmd_dir)) return 0;
    int cnt = 0;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(cmd_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) continue;
        if (fname.size() > 9 && fname.compare(fname.size() - 9, 9, ".cmd.json") == 0) cnt++;
    }
    return cnt;
}

template <typename ApplyControlFn, typename TriggerCkptFn, typename InspectFn>
inline void poll_commands_dir_v2(
    const std::filesystem::path& ind_dir,
    int64_t current_tick,
    bool no_ckpt,
    std::set<std::string>& processed_cmd_ids,
    Sc19ControlState& ctrl,
    bool& stop_requested,
    bool& stop_wants_ckpt,
    std::string& stop_reason,
    ApplyControlFn&& apply_control,
    TriggerCkptFn&& trigger_ckpt,
    InspectFn&& inspect_summary_fn
) {
    std::filesystem::path cmd_dir = ind_dir / "commands";
    std::filesystem::path ack_dir = ind_dir / "acks";
    if (!std::filesystem::exists(cmd_dir)) return;

    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(cmd_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) continue;
        if (fname.size() > 9 && fname.compare(fname.size() - 9, 9, ".cmd.json") == 0) {
            files.push_back(entry.path());
        }
    }
    if (files.empty()) return;
    std::sort(files.begin(), files.end());
    std::filesystem::create_directories(ack_dir, ec);

    for (const auto& fpath : files) {
        std::string fname = fpath.filename().string();
        std::string stem = fname.substr(0, fname.size() - 9);
        std::string status = "error";
        std::string detail = "";
        std::string cmd_id = "";
        std::string type = "";
        uint64_t seq = 0;

        try {
            std::string raw = read_file_string(fpath);
            JsonVal j = JsonParser(raw).parse();
            if (j.type != JsonVal::Object) {
                throw std::runtime_error("command must be JSON object");
            }
            cmd_id = j.get_str("cmd_id");
            type = j.get_str("type");
            seq = static_cast<uint64_t>(std::max(0.0, j.get_num("seq", 0.0)));
            std::string schema_v = j.get_str("schema_version", "1.0");

            if (cmd_id.empty() || type.empty()) {
                status = "error";
                detail = "missing cmd_id or type";
            } else if (schema_v != "1.0" && schema_v != "2.0") {
                status = "rejected_unsupported";
                detail = "unsupported schema_version: " + schema_v;
            } else if (processed_cmd_ids.count(cmd_id) > 0) {
                status = "rejected_duplicate";
                detail = "cmd_id already processed";
            } else {
                double now_s = now_epoch_sec();
                bool is_stale = false;
                if (j.has("ttl_sec")) {
                    double ttl = j.get_num("ttl_sec", 0.0);
                    if (ttl < 0.0) {
                        is_stale = true;
                        detail = "negative ttl_sec";
                    } else if (ttl > 0.0) {
                        double issued_s = 0.0;
                        bool has_ts = false;
                        if (j.has("issued_utc")) {
                            has_ts = parse_utc_iso8601_epoch(j.get_str("issued_utc"), issued_s);
                        } else if (j.has("created_at_epoch_sec")) {
                            issued_s = j.get_num("created_at_epoch_sec", 0.0);
                            has_ts = true;
                        }
                        if (has_ts && now_s > issued_s + ttl) {
                            is_stale = true;
                            detail = "command exceeded ttl_sec";
                        }
                    }
                }
                if (!is_stale && j.has("expires_at_epoch_sec")) {
                    double exp_s = j.get_num("expires_at_epoch_sec", 0.0);
                    if (now_s > exp_s) {
                        is_stale = true;
                        detail = "command past expires_at_epoch_sec";
                    }
                }

                const JsonVal* payload_ptr = j.get("payload");
                JsonVal empty_obj;
                empty_obj.type = JsonVal::Object;
                const JsonVal& payload = (payload_ptr && payload_ptr->type == JsonVal::Object) ? *payload_ptr : empty_obj;

                if (is_stale) {
                    status = "rejected_stale";
                } else if (type == "noop") {
                    processed_cmd_ids.insert(cmd_id);
                    status = "applied";
                    detail = "ok";
                } else if (type == "stop") {
                    processed_cmd_ids.insert(cmd_id);
                    stop_wants_ckpt = payload.get_bool("checkpoint", true);
                    stop_reason = payload.get_str("reason", "command_stop");
                    if (stop_reason.empty()) stop_reason = "command_stop";
                    stop_requested = true;
                    status = "applied";
                    detail = stop_reason;
                } else if (type == "checkpoint") {
                    if (no_ckpt) {
                        status = "rejected_unsupported";
                        detail = "checkpointing disabled via --no-ckpt";
                    } else {
                        processed_cmd_ids.insert(cmd_id);
                        bool milestone = payload.get_bool("milestone", false);
                        std::string reason = payload.get_str("reason", "command");
                        if (reason.empty()) reason = "command";
                        CkptPublishResult res = trigger_ckpt(milestone, reason);
                        status = "applied";
                        detail = res.ckpt_id;
                    }
                } else if (type == "inspect_summary") {
                    processed_cmd_ids.insert(cmd_id);
                    status = "applied";
                    detail = inspect_summary_fn();
                } else if (type == "set_law") {
                    std::string law = payload.get_str("law");
                    if (law.empty()) {
                        status = "error";
                        detail = "set_law requires non-empty payload.law";
                    } else {
                        Sc19ControlState next = ctrl;
                        next.active_law = law;
                        next.blend_law_target.clear();
                        next.law_blend_alpha = 0.0;
                        next.last_control_tick = current_tick;
                        next.last_control_cmd_id = cmd_id;
                        std::string err_msg;
                        if (apply_control(type, payload, next, err_msg)) {
                            ctrl = next;
                            processed_cmd_ids.insert(cmd_id);
                            status = "applied";
                            detail = "law=" + ctrl.active_law;
                        } else {
                            status = "error";
                            detail = err_msg.empty() ? "substrate rejected set_law" : err_msg;
                        }
                    }
                } else if (type == "blend_law") {
                    std::string target = payload.get_str("target_law");
                    if (target.empty()) target = payload.get_str("law_b");
                    const JsonVal* av = payload.get("alpha");
                    if (target.empty() || !av || av->type != JsonVal::Number ||
                        !std::isfinite(av->num) || av->num < 0.0 || av->num > 1.0) {
                        status = "error";
                        detail = "blend_law requires payload.target_law (or law_b) and alpha in [0, 1]";
                    } else {
                        Sc19ControlState next = ctrl;
                        if (payload.has("base_law") && !payload.get_str("base_law").empty()) {
                            next.active_law = payload.get_str("base_law");
                        }
                        next.blend_law_target = target;
                        next.law_blend_alpha = av->num;
                        next.last_control_tick = current_tick;
                        next.last_control_cmd_id = cmd_id;
                        std::string err_msg;
                        if (apply_control(type, payload, next, err_msg)) {
                            ctrl = next;
                            processed_cmd_ids.insert(cmd_id);
                            status = "applied";
                            detail = "blend=" + ctrl.active_law + "->" + ctrl.blend_law_target +
                                     "@" + std::to_string(ctrl.law_blend_alpha);
                        } else {
                            status = "error";
                            detail = err_msg.empty() ? "substrate rejected blend_law" : err_msg;
                        }
                    }
                } else if (type == "set_modulation") {
                    const JsonVal* gv = payload.get("gain");
                    const JsonVal* bv = payload.get("bias");
                    if (!gv && !bv) {
                        status = "error";
                        detail = "set_modulation requires payload.gain and/or payload.bias";
                    } else {
                        Sc19ControlState next = ctrl;
                        bool ok = true;
                        if (gv) {
                            if (gv->type != JsonVal::Number || !std::isfinite(gv->num) || gv->num < 0.0 || gv->num > 100.0) {
                                ok = false;
                                detail = "modulation gain must be finite in [0, 100]";
                            } else {
                                next.modulation_gain = gv->num;
                            }
                        }
                        if (ok && bv) {
                            if (bv->type != JsonVal::Number || !std::isfinite(bv->num) || bv->num < -100.0 || bv->num > 100.0) {
                                ok = false;
                                detail = "modulation bias must be finite in [-100, 100]";
                            } else {
                                next.modulation_bias = bv->num;
                            }
                        }
                        if (ok) {
                            next.last_control_tick = current_tick;
                            next.last_control_cmd_id = cmd_id;
                            std::string err_msg;
                            if (apply_control(type, payload, next, err_msg)) {
                                ctrl = next;
                                processed_cmd_ids.insert(cmd_id);
                                status = "applied";
                                detail = "mod_gain=" + std::to_string(ctrl.modulation_gain);
                            } else {
                                status = "error";
                                detail = err_msg.empty() ? "substrate rejected set_modulation" : err_msg;
                            }
                        } else {
                            status = "error";
                        }
                    }
                } else if (type == "set_tempo_vs_tau") {
                    const JsonVal* tv = payload.get("tempo_vs_tau");
                    if (!tv || tv->type != JsonVal::Number || !std::isfinite(tv->num) || tv->num <= 0.0 || tv->num > 1000.0) {
                        status = "error";
                        detail = "set_tempo_vs_tau requires finite payload.tempo_vs_tau in (0, 1000]";
                    } else {
                        Sc19ControlState next = ctrl;
                        next.tempo_vs_tau = tv->num;
                        next.last_control_tick = current_tick;
                        next.last_control_cmd_id = cmd_id;
                        std::string err_msg;
                        if (apply_control(type, payload, next, err_msg)) {
                            ctrl = next;
                            processed_cmd_ids.insert(cmd_id);
                            status = "applied";
                            detail = "tempo_vs_tau=" + std::to_string(ctrl.tempo_vs_tau);
                        } else {
                            status = "error";
                            detail = err_msg.empty() ? "substrate rejected set_tempo_vs_tau" : err_msg;
                        }
                    }
                } else if (type == "freeze_plasticity") {
                    const JsonVal* fv = payload.get("frozen");
                    if (!fv || fv->type != JsonVal::Bool) {
                        status = "error";
                        detail = "freeze_plasticity requires boolean payload.frozen";
                    } else {
                        Sc19ControlState next = ctrl;
                        next.plasticity_frozen = fv->b;
                        next.last_control_tick = current_tick;
                        next.last_control_cmd_id = cmd_id;
                        std::string err_msg;
                        if (apply_control(type, payload, next, err_msg)) {
                            ctrl = next;
                            processed_cmd_ids.insert(cmd_id);
                            status = "applied";
                            detail = std::string("plasticity_frozen=") + (ctrl.plasticity_frozen ? "true" : "false");
                        } else {
                            status = "error";
                            detail = err_msg.empty() ? "substrate rejected freeze_plasticity" : err_msg;
                        }
                    }
                } else if (type == "freeze_morphology") {
                    const JsonVal* fv = payload.get("frozen");
                    if (!fv || fv->type != JsonVal::Bool) {
                        status = "error";
                        detail = "freeze_morphology requires boolean payload.frozen";
                    } else {
                        Sc19ControlState next = ctrl;
                        next.morphology_frozen = fv->b;
                        next.last_control_tick = current_tick;
                        next.last_control_cmd_id = cmd_id;
                        std::string err_msg;
                        if (apply_control(type, payload, next, err_msg)) {
                            ctrl = next;
                            processed_cmd_ids.insert(cmd_id);
                            status = "applied";
                            detail = std::string("morphology_frozen=") + (ctrl.morphology_frozen ? "true" : "false");
                        } else {
                            status = "error";
                            detail = err_msg.empty() ? "substrate rejected freeze_morphology" : err_msg;
                        }
                    }
                } else if (type == "attach_organ" || type == "detach_organ") {
                    std::string err_msg;
                    Sc19ControlState next = ctrl;
                    next.last_control_tick = current_tick;
                    next.last_control_cmd_id = cmd_id;
                    if (apply_control(type, payload, next, err_msg)) {
                        ctrl = next;
                        processed_cmd_ids.insert(cmd_id);
                        status = "applied";
                        detail = err_msg.empty() ? (type + "_applied") : err_msg;
                    } else if (err_msg.rfind("unsupported", 0) == 0) {
                        status = "rejected_unsupported";
                        detail = err_msg;
                    } else {
                        status = "error";
                        detail = err_msg.empty() ? ("invalid " + type + " payload") : err_msg;
                    }
                } else if (type == "steer_env") {
                    std::string err_msg;
                    Sc19ControlState next = ctrl;
                    next.last_control_tick = current_tick;
                    next.last_control_cmd_id = cmd_id;
                    if (apply_control(type, payload, next, err_msg)) {
                        ctrl = next;
                        processed_cmd_ids.insert(cmd_id);
                        status = "applied";
                        detail = "steer_env_applied";
                    } else {
                        status = "error";
                        detail = err_msg.empty() ? "invalid steer_env payload" : err_msg;
                    }
                } else {
                    status = "rejected_unsupported";
                    detail = "unsupported command type: " + type;
                }
            }
        } catch (const std::exception& e) {
            status = "error";
            detail = e.what();
        }

        std::string ack_id = cmd_id.empty() ? stem : cmd_id;
        std::filesystem::path ack_p = ack_dir / (ack_id + ".ack.json");

        // Write ack atomically FIRST, then unlink .cmd.json
        if (!(status == "rejected_duplicate" && std::filesystem::exists(ack_p))) {
            std::ostringstream ack;
            ack << "{\n"
                << "  \"schema_version\": \"1.0\",\n"
                << "  \"cmd_id\": \"" << json_escape(ack_id) << "\",\n"
                << "  \"seq\": " << seq << ",\n"
                << "  \"type\": \"" << json_escape(type) << "\",\n"
                << "  \"applied_tick\": " << current_tick << ",\n"
                << "  \"applied_utc\": \"" << format_utc_iso8601() << "\",\n"
                << "  \"status\": \"" << status << "\",\n"
                << "  \"detail\": \"" << json_escape(detail) << "\"\n"
                << "}\n";
            atomic_write_string(ack_p, ack.str());
        }
        std::filesystem::remove(fpath, ec);
    }
}

// ============================================================================
// Subprocess Runner Helper & Telemetry Chunk Parity Helpers
// ============================================================================
struct SubprocResult {
    int exit_code = -1;
    std::string stdout_text;
};

inline std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

inline SubprocResult run_self_subprocess(const std::string& exe_path, const std::vector<std::string>& args) {
    std::ostringstream cmd;
    cmd << shell_quote(exe_path);
    for (const auto& a : args) cmd << " " << shell_quote(a);
    cmd << " 2>&1";

    FILE* pipe = ::popen(cmd.str().c_str(), "r");
    if (!pipe) throw std::runtime_error("popen failed");
    std::string output;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        output += buf;
    }
    int status = ::pclose(pipe);
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return {code, output};
}

inline std::vector<std::string> strip_nondet_telemetry_chunks(const std::filesystem::path& ind_dir) {
    std::filesystem::path cdir = ind_dir / "telemetry_chunks";
    if (!std::filesystem::exists(cdir)) {
        throw std::runtime_error("Missing telemetry_chunks dir: " + cdir.string());
    }
    std::vector<std::filesystem::path> chunks;
    for (const auto& entry : std::filesystem::directory_iterator(cdir)) {
        if (!entry.is_regular_file()) continue;
        std::string fn = entry.path().filename().string();
        if (fn.size() > 9 && fn.compare(fn.size() - 9, 9, ".jsonl.gz") == 0) {
            chunks.push_back(entry.path());
        }
    }
    std::sort(chunks.begin(), chunks.end());

    std::vector<std::string> out;
    for (const auto& cp : chunks) {
        std::string text = gzip_decompress_to_string(read_file_bytes(cp));
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            JsonVal j = JsonParser(line).parse();
            std::ostringstream norm;
            norm << std::setprecision(9);
            for (const auto& kv : j.obj) {
                if (kv.first == "wall_utc" || kv.first == "active_compute_sec" ||
                    kv.first == "wall_elapsed_sec" || kv.first == "paused_sec" ||
                    kv.first == "last_ckpt_id" || kv.first == "pending_cmds") {
                    continue;
                }
                norm << kv.first << "=";
                if (kv.second.type == JsonVal::Number) norm << kv.second.num;
                else if (kv.second.type == JsonVal::Bool) norm << (kv.second.b ? "true" : "false");
                else if (kv.second.type == JsonVal::String) norm << kv.second.str;
                else if (kv.second.type == JsonVal::Object) {
                    for (const auto& mkv : kv.second.obj) {
                        norm << mkv.first << ":" << mkv.second.num << ",";
                    }
                }
                norm << ";";
            }
            out.push_back(norm.str());
        }
    }
    return out;
}

// ============================================================================
// Scratch-Isolated Shared Parity & Recovery Verification Harnesses (SC19V2)
// ============================================================================
inline int run_verify_parity_v2(
    const std::string& exe_path,
    const VivariumOptsV2& opt,
    const std::string& substrate_name
) {
    // Strictly refuses non-empty or registered dirs; uses fresh mkdtemp under /tmp/so19_scratch_<pid>_<rand>/
    std::filesystem::path base_dir = create_isolated_scratch_dir(opt.individual_dir);

    auto run_dir_a = base_dir / "uninterrupted";
    auto run_dir_b = base_dir / "split_2hop";
    auto run_dir_c = base_dir / "notel";
    auto run_dir_d = base_dir / "nockpt";
    auto run_dir_e = base_dir / "hop3";

    std::string seed_s = std::to_string(opt.seed);
    auto append_variant = [&](std::vector<std::string>& args) {
        if (opt.variant != "default") {
            args.push_back("--variant");
            args.push_back(opt.variant);
        }
    };

    // 1. Uninterrupted t=0..2000
    std::vector<std::string> args_a = {
        "--individual-dir", run_dir_a.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000"
    };
    append_variant(args_a);
    auto res_a = run_self_subprocess(exe_path, args_a);
    if (res_a.exit_code != 0) throw std::runtime_error("Uninterrupted run failed: " + res_a.stdout_text);

    // 2. Split OS processes: B1 (0..1000) -> SC19V2 ckpt -> B2 (1000..2000)
    std::vector<std::string> args_b1 = {
        "--individual-dir", run_dir_b.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "1000"
    };
    append_variant(args_b1);
    auto res_b1 = run_self_subprocess(exe_path, args_b1);
    if (res_b1.exit_code != 0) throw std::runtime_error("Split B1 failed: " + res_b1.stdout_text);
    auto ckpt_1000 = find_ckpt_for_tick(run_dir_b, 1000);

    std::vector<std::string> args_b2 = {
        "--individual-dir", run_dir_b.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000",
        "--resume-ckpt", ckpt_1000.string()
    };
    append_variant(args_b2);
    auto res_b2 = run_self_subprocess(exe_path, args_b2);
    if (res_b2.exit_code != 0) throw std::runtime_error("Split B2 failed: " + res_b2.stdout_text);

    std::string sha_bin_a = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_a, 2000));
    std::string sha_bin_b = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_b, 2000));
    auto tel_a = strip_nondet_telemetry_chunks(run_dir_a);
    auto tel_b = strip_nondet_telemetry_chunks(run_dir_b);
    bool parity_2hop = (sha_bin_a == sha_bin_b) && (tel_a == tel_b) && !tel_a.empty();

    // 3. Observer neutrality: --no-telemetry (0.0 byte diff on final state!)
    std::vector<std::string> args_c = {
        "--individual-dir", run_dir_c.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000", "--no-telemetry"
    };
    append_variant(args_c);
    auto res_c = run_self_subprocess(exe_path, args_c);
    if (res_c.exit_code != 0) throw std::runtime_error("--no-telemetry failed: " + res_c.stdout_text);
    std::string sha_bin_c = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_c, 2000));
    bool neutral_tel = (sha_bin_a == sha_bin_c) &&
                       !std::filesystem::exists(run_dir_c / "telemetry.jsonl") &&
                       !std::filesystem::exists(run_dir_c / "telemetry_chunks") &&
                       !std::filesystem::exists(run_dir_c / "telemetry_summary.json");

    // 4. Observer neutrality: --no-ckpt
    std::vector<std::string> args_d = {
        "--individual-dir", run_dir_d.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000", "--no-ckpt"
    };
    append_variant(args_d);
    auto res_d = run_self_subprocess(exe_path, args_d);
    if (res_d.exit_code != 0) throw std::runtime_error("--no-ckpt failed: " + res_d.stdout_text);
    JsonVal jd = JsonParser(res_d.stdout_text).parse();
    std::string sha_bin_d = jd.get_str("final_state_sha256");
    auto tel_d = strip_nondet_telemetry_chunks(run_dir_d);
    bool neutral_ckpt = (sha_bin_a == sha_bin_d) && (tel_a == tel_d) &&
                        !std::filesystem::exists(run_dir_d / "checkpoints");

    // 5. 3-hop save/restore (0..500 -> 500..1000 -> 1000..1500 -> 1500..2000)
    for (int hop = 0; hop < 4; ++hop) {
        int target = (hop + 1) * 500;
        std::vector<std::string> args = {
            "--individual-dir", run_dir_e.string(), "--seed", seed_s, "--mode", "run",
            "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", std::to_string(target)
        };
        append_variant(args);
        if (hop > 0) {
            args.push_back("--resume-ckpt");
            args.push_back(find_ckpt_for_tick(run_dir_e, hop * 500).string());
        }
        auto rh = run_self_subprocess(exe_path, args);
        if (rh.exit_code != 0) throw std::runtime_error("3-hop failed at hop " + std::to_string(hop) + ": " + rh.stdout_text);
    }
    std::string sha_bin_e = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_e, 2000));
    auto tel_e = strip_nondet_telemetry_chunks(run_dir_e);
    bool parity_3hop = (sha_bin_a == sha_bin_e) && (tel_a == tel_e);

    bool all_pass = parity_2hop && neutral_tel && neutral_ckpt && parity_3hop;
    std::cout << "{"
              << "\"scratch_dir\":\"" << json_escape(base_dir.string()) << "\","
              << "\"substrate\":\"" << json_escape(substrate_name) << "\","
              << "\"parity_2hop_pass\":" << (parity_2hop ? "true" : "false") << ","
              << "\"telemetry_rows_checked\":" << tel_a.size() << ","
              << "\"neutral_no_telemetry_pass\":" << (neutral_tel ? "true" : "false") << ","
              << "\"neutral_no_ckpt_pass\":" << (neutral_ckpt ? "true" : "false") << ","
              << "\"parity_3hop_pass\":" << (parity_3hop ? "true" : "false") << ","
              << "\"ckpt_sha256_uninterrupted\":\"" << sha_bin_a << "\","
              << "\"ckpt_sha256_2hop\":\"" << sha_bin_b << "\","
              << "\"ckpt_sha256_notel\":\"" << sha_bin_c << "\","
              << "\"ckpt_sha256_3hop\":\"" << sha_bin_e << "\","
              << "\"all_pass\":" << (all_pass ? "true" : "false")
              << "}\n";
    return all_pass ? 0 : 1;
}

inline int run_test_recovery_v2(
    const std::string& exe_path,
    const VivariumOptsV2& opt,
    const std::string& substrate_name,
    uint32_t incompatible_substrate_id
) {
    std::filesystem::path base_dir = create_isolated_scratch_dir(opt.individual_dir);

    auto seed_dir = base_dir / "valid_seed";
    std::string seed_s = std::to_string(opt.seed);
    auto r0 = run_self_subprocess(exe_path, {
        "--individual-dir", seed_dir.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "200"
    });
    if (r0.exit_code != 0) throw std::runtime_error("Initial valid ckpt failed: " + r0.stdout_text);
    std::string unsteered_sha = JsonParser(r0.stdout_text).parse().get_str("final_state_sha256");
    auto valid_bin = find_ckpt_for_tick(seed_dir, 200);
    auto valid_man = manifest_path_for_bin(valid_bin);
    auto raw_valid = read_file_bytes(valid_bin);
    auto raw_man = read_file_string(valid_man);

    auto check_rejected = [&](const std::string& name, const std::vector<uint8_t>& bytes, bool update_man_sha) {
        auto rec_dir = base_dir / ("rec_" + name);
        std::filesystem::create_directories(rec_dir);
        auto p = rec_dir / "test_ckpt.bin";
        atomic_write_bytes(p, bytes.data(), bytes.size());
        if (update_man_sha) {
            std::string new_sha = Sha256::hash_hex(bytes.data(), bytes.size());
            std::ostringstream ms;
            ms << "{\"schema_version\":\"2.0\",\"envelope_format\":\"SC19V2\",\"ckpt_id\":\"test_ckpt\",\"seq\":1,\"tick\":200,"
               << "\"bin_filename\":\"test_ckpt.bin\",\"bin_sha256\":\"" << new_sha << "\","
               << "\"bin_bytes\":" << bytes.size() << "}\n";
            atomic_write_string(manifest_path_for_bin(p), ms.str());
        } else {
            atomic_write_string(manifest_path_for_bin(p), raw_man);
        }
        auto res = run_self_subprocess(exe_path, {
            "--individual-dir", rec_dir.string(), "--mode", "run",
            "--resume-ckpt", p.string(), "--add-ticks", "10"
        });
        JsonVal stj = JsonParser(read_file_string(rec_dir / "status.json")).parse();
        return (res.exit_code != 0) && (stj.get_str("state") == "faulted");
    };

    // 1. Corrupt core payload byte (manifest mismatch AND SC19V2 internal SHA mismatch)
    auto b_corrupt = raw_valid;
    if (b_corrupt.size() > sizeof(Sc19EnvelopeHeader) + 2) {
        b_corrupt[sizeof(Sc19EnvelopeHeader) + 1] ^= 0xFFu;
    }
    bool reject_corrupt_man = check_rejected("corrupt_man", b_corrupt, false);
    bool reject_corrupt_env = check_rejected("corrupt_env", b_corrupt, true);

    // 2. Corrupt morphology payload byte (when morpho_payload_bytes > 0, flip last byte)
    auto b_morpho = raw_valid;
    b_morpho[b_morpho.size() - 1] ^= 0x5Au;
    bool reject_corrupt_morpho = check_rejected("corrupt_morpho", b_morpho, true);

    // 3. Corrupt magic header
    auto b_magic = raw_valid;
    b_magic[0] = 'X';
    bool reject_magic = check_rejected("bad_magic", b_magic, true);

    // 4. Truncated .bin
    auto b_trunc = raw_valid;
    b_trunc.resize(b_trunc.size() - 13);
    bool reject_trunc = check_rejected("truncated", b_trunc, true);

    // 5. Incompatible schema_version
    auto b_ver = raw_valid;
    uint32_t bad_v = 999;
    std::memcpy(b_ver.data() + 8, &bad_v, sizeof(bad_v));
    bool reject_schema = check_rejected("bad_schema", b_ver, true);

    // 6. Incompatible substrate_id
    auto b_sub = raw_valid;
    std::memcpy(b_sub.data() + 12, &incompatible_substrate_id, sizeof(incompatible_substrate_id));
    bool reject_substrate = check_rejected("bad_sub", b_sub, true);

    // 7. Safety refusal: diagnostic mode must refuse non-empty directory
    auto r_refuse = run_self_subprocess(exe_path, {
        "--individual-dir", seed_dir.string(), "--mode", "verify-parity"
    });
    bool ok_refuse_nonempty = (r_refuse.exit_code != 0) &&
                              (r_refuse.stdout_text.find("SAFETY REFUSAL") != std::string::npos);

    // 8. SC19 Typed Dynamic Control Commands
    auto cmd_dir_test = base_dir / "cmd_test";
    std::filesystem::create_directories(cmd_dir_test / "commands");
    std::string now_iso = format_utc_iso8601();
    double now_s = now_epoch_sec();

    auto write_cmd = [&](const std::string& fname, const std::string& json_body) {
        atomic_write_string(cmd_dir_test / "commands" / fname, json_body);
    };

    write_cmd("000001_cmd-law-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-law-1\",\"seq\":1,\"type\":\"set_law\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,"
              "\"payload\":{\"law\":\"oja_bcm\"}}");
    write_cmd("000002_cmd-blend-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-blend-1\",\"seq\":2,\"type\":\"blend_law\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,"
              "\"payload\":{\"target_law\":\"predictive_hebb\",\"alpha\":0.35}}");
    write_cmd("000003_cmd-mod-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-mod-1\",\"seq\":3,\"type\":\"set_modulation\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,"
              "\"payload\":{\"gain\":1.75,\"bias\":0.1}}");
    write_cmd("000004_cmd-tempo-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-tempo-1\",\"seq\":4,\"type\":\"set_tempo_vs_tau\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,"
              "\"payload\":{\"tempo_vs_tau\":2.25}}");
    write_cmd("000005_cmd-fplast-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-fplast-1\",\"seq\":5,\"type\":\"freeze_plasticity\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,"
              "\"payload\":{\"frozen\":true}}");
    write_cmd("000006_cmd-fmorph-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-fmorph-1\",\"seq\":6,\"type\":\"freeze_morphology\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,"
              "\"payload\":{\"frozen\":true}}");
    write_cmd("000007_cmd-insp-1.cmd.json",
              "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-insp-1\",\"seq\":7,\"type\":\"inspect_summary\","
              "\"issued_utc\":\"" + now_iso + "\",\"ttl_sec\":120.0,\"payload\":{}}");
    {
        std::ostringstream s;
        s << "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-stale-1\",\"seq\":8,\"type\":\"noop\","
          << "\"created_at_epoch_sec\":" << std::fixed << (now_s - 200.0) << ",\"ttl_sec\":10.0}";
        write_cmd("000008_cmd-stale-1.cmd.json", s.str());
    }
    write_cmd("000009_cmd-unsup-1.cmd.json", "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-unsup-1\",\"seq\":9,\"type\":\"magic_reset\"}");
    write_cmd("000010_cmd-ckpt-1.cmd.json", "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-ckpt-1\",\"seq\":10,\"type\":\"checkpoint\"}");

    auto r_cmd = run_self_subprocess(exe_path, {
        "--individual-dir", cmd_dir_test.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "200"
    });
    if (r_cmd.exit_code != 0) throw std::runtime_error("Command test run failed: " + r_cmd.stdout_text);
    std::string steered_sha = JsonParser(r_cmd.stdout_text).parse().get_str("final_state_sha256");
    bool ctrl_changed_state = (!steered_sha.empty() && steered_sha != unsteered_sha);

    auto ack_status = [&](const std::filesystem::path& d, const std::string& cmd_id) {
        JsonVal j = JsonParser(read_file_string(d / "acks" / (cmd_id + ".ack.json"))).parse();
        return j.get_str("status");
    };
    bool ok_cmds =
        (ack_status(cmd_dir_test, "cmd-law-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-blend-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-mod-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-tempo-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-fplast-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-fmorph-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-insp-1") == "applied") &&
        (ack_status(cmd_dir_test, "cmd-stale-1") == "rejected_stale") &&
        (ack_status(cmd_dir_test, "cmd-unsup-1") == "rejected_unsupported") &&
        (ack_status(cmd_dir_test, "cmd-ckpt-1") == "applied");

    // 9. Cross-process duplicate idempotency + stop after resume
    auto cmd_dir_resume = base_dir / "cmd_resume_dup";
    std::filesystem::create_directories(cmd_dir_resume / "commands");
    atomic_write_string(
        cmd_dir_resume / "commands" / "000011_cmd-law-1.cmd.json",
        "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-law-1\",\"seq\":11,\"type\":\"set_law\",\"payload\":{\"law\":\"other\"}}"
    );
    atomic_write_string(
        cmd_dir_resume / "commands" / "000012_cmd-stop-1.cmd.json",
        "{\"schema_version\":\"2.0\",\"cmd_id\":\"cmd-stop-1\",\"seq\":12,\"type\":\"stop\"}"
    );
    auto r_cmd2 = run_self_subprocess(exe_path, {
        "--individual-dir", cmd_dir_resume.string(), "--mode", "run",
        "--resume-ckpt", find_ckpt_for_tick(cmd_dir_test, 200).string(),
        "--ckpt-interval-sec", "0", "--max-ticks", "1000"
    });
    if (r_cmd2.exit_code != 0) throw std::runtime_error("Resumed command test failed: " + r_cmd2.stdout_text);
    bool ok_dup_resume = (ack_status(cmd_dir_resume, "cmd-law-1") == "rejected_duplicate");
    bool ok_stop = (ack_status(cmd_dir_resume, "cmd-stop-1") == "applied");
    JsonVal j_stop = JsonParser(r_cmd2.stdout_text).parse();
    bool ok_stopped_early = (static_cast<int64_t>(j_stop.get_num("end_tick", 9999)) < 1000);
    JsonVal j_st_stop = JsonParser(read_file_string(cmd_dir_resume / "status.json")).parse();
    bool ok_status_stopped = (j_st_stop.get_str("state") == "stopped");

    bool all_pass = reject_corrupt_man && reject_corrupt_env && reject_corrupt_morpho &&
                    reject_magic && reject_trunc && reject_schema && reject_substrate &&
                    ok_refuse_nonempty && ok_cmds && ctrl_changed_state &&
                    ok_dup_resume && ok_stop && ok_stopped_early && ok_status_stopped;

    std::cout << "{"
              << "\"scratch_dir\":\"" << json_escape(base_dir.string()) << "\","
              << "\"substrate\":\"" << json_escape(substrate_name) << "\","
              << "\"reject_corrupt_manifest_pass\":" << (reject_corrupt_man ? "true" : "false") << ","
              << "\"reject_corrupt_envelope_pass\":" << (reject_corrupt_env ? "true" : "false") << ","
              << "\"reject_corrupt_morpho_pass\":" << (reject_corrupt_morpho ? "true" : "false") << ","
              << "\"reject_magic_pass\":" << (reject_magic ? "true" : "false") << ","
              << "\"reject_truncated_pass\":" << (reject_trunc ? "true" : "false") << ","
              << "\"reject_schema_version_pass\":" << (reject_schema ? "true" : "false") << ","
              << "\"reject_substrate_id_pass\":" << (reject_substrate ? "true" : "false") << ","
              << "\"refuse_nonempty_dir_pass\":" << (ok_refuse_nonempty ? "true" : "false") << ","
              << "\"sc19_commands_pass\":" << (ok_cmds ? "true" : "false") << ","
              << "\"ctrl_diverged_fork_pass\":" << (ctrl_changed_state ? "true" : "false") << ","
              << "\"cmd_duplicate_across_resume_pass\":" << (ok_dup_resume ? "true" : "false") << ","
              << "\"cmd_stop_pass\":" << (ok_stop && ok_stopped_early && ok_status_stopped ? "true" : "false") << ","
              << "\"all_pass\":" << (all_pass ? "true" : "false")
              << "}\n";
    return all_pass ? 0 : 1;
}

} // namespace so19viv
