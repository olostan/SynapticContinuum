#pragma once
// ============================================================================
// SO-18 Minimal Vivarium Runtime Contract v1.0 (Common Infrastructure)
// ============================================================================
// Matches VIVARIUM_CONTRACT.md (v1.0) & vivarium/contract.go:
//   - Pure C++20 FIPS 180-4 SHA-256
//   - Canonical binary serializer/deserializer with SC18V1 header + payload hash
//   - Atomic POSIX write -> fsync -> rename (+ directory fsync)
//   - checkpoints/ckpt_<seq_6>_t<tick>.bin + .manifest.json + latest.json
//   - Fail-closed --resume-ckpt verification against sibling .manifest.json
//   - status.json + meta.json + VIVARIUM_LEASE_UNTIL_UTC + SIGTERM/SIGINT handling
//   - commands/<seq_6>_<cmd_id>.cmd.json -> acks/<cmd_id>.ack.json (atomic) -> unlink
//   - Full verify-parity & test-recovery harnesses via separate OS subprocesses
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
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
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace so18viv {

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
        ctx.update(data, len);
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
// Atomic File Write (write -> fsync -> rename + dir fsync)
// ============================================================================
inline void fsync_parent_dir(const std::filesystem::path& p) {
    std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        ::fsync(dfd);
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
        if (n <= 0) {
            int err = errno;
            ::close(fd);
            ::unlink(tmp.c_str());
            throw std::runtime_error("atomic_write_bytes write failed errno=" + std::to_string(err));
        }
        off += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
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
// Binary Serialization Buffer & SC18V1 Envelope
// ============================================================================
constexpr uint32_t SC18_SCHEMA_VERSION = 1;
constexpr uint32_t SC18_SUBSTRATE_SC12 = 1;
constexpr uint32_t SC18_SUBSTRATE_RCOMM = 2;
constexpr char SC18_MAGIC[8] = {'S', 'C', '1', '8', 'V', '1', '\0', '\0'};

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
        buf.insert(buf.end(), b, b + n);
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

struct EnvelopeHeader {
    char magic[8];
    uint32_t schema_version;
    uint32_t substrate_id;
    uint64_t payload_bytes;
    uint8_t payload_sha256[32];
};
static_assert(sizeof(EnvelopeHeader) == 56, "EnvelopeHeader must be 56 bytes");

inline std::vector<uint8_t> wrap_checkpoint_envelope(uint32_t substrate_id, const std::vector<uint8_t>& payload) {
    EnvelopeHeader hdr{};
    std::memcpy(hdr.magic, SC18_MAGIC, 8);
    hdr.schema_version = SC18_SCHEMA_VERSION;
    hdr.substrate_id = substrate_id;
    hdr.payload_bytes = static_cast<uint64_t>(payload.size());
    auto h = Sha256::hash_bytes(payload.data(), payload.size());
    std::memcpy(hdr.payload_sha256, h.data(), 32);

    std::vector<uint8_t> out(sizeof(EnvelopeHeader) + payload.size());
    std::memcpy(out.data(), &hdr, sizeof(EnvelopeHeader));
    if (!payload.empty()) {
        std::memcpy(out.data() + sizeof(EnvelopeHeader), payload.data(), payload.size());
    }
    return out;
}

inline std::vector<uint8_t> unwrap_checkpoint_envelope(const std::vector<uint8_t>& raw, uint32_t expected_substrate_id) {
    if (raw.size() < sizeof(EnvelopeHeader)) {
        throw std::runtime_error("Checkpoint rejected: truncated header");
    }
    EnvelopeHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(EnvelopeHeader));
    if (std::memcmp(hdr.magic, SC18_MAGIC, 8) != 0) {
        throw std::runtime_error("Checkpoint rejected: invalid magic header");
    }
    if (hdr.schema_version != SC18_SCHEMA_VERSION) {
        throw std::runtime_error("Checkpoint rejected: incompatible schema_version=" + std::to_string(hdr.schema_version));
    }
    if (hdr.substrate_id != expected_substrate_id) {
        throw std::runtime_error("Checkpoint rejected: incompatible substrate_id=" + std::to_string(hdr.substrate_id));
    }
    if (raw.size() != sizeof(EnvelopeHeader) + hdr.payload_bytes) {
        throw std::runtime_error("Checkpoint rejected: size mismatch / truncated or trailing bytes");
    }
    const uint8_t* pdata = raw.data() + sizeof(EnvelopeHeader);
    auto actual_h = Sha256::hash_bytes(pdata, static_cast<size_t>(hdr.payload_bytes));
    if (std::memcmp(actual_h.data(), hdr.payload_sha256, 32) != 0) {
        throw std::runtime_error("Checkpoint rejected: payload SHA-256 checksum mismatch");
    }
    return std::vector<uint8_t>(pdata, pdata + hdr.payload_bytes);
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
        get(); // '['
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
        get(); // '{'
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
// CLI Options & Argument Parsing (Matches VIVARIUM_CONTRACT.md v1.0)
// ============================================================================
struct VivariumOpts {
    std::string individual_dir;
    uint64_t seed = 228001;
    std::string mode = "run"; // run | qualify | verify-parity | test-recovery
    int telemetry_interval = 100;
    double ckpt_interval_sec = 60.0;
    int64_t ckpt_interval_ticks = 0;
    int64_t max_ticks = 0;     // 0 = unlimited per VIVARIUM_CONTRACT.md
    int64_t add_ticks = -1;    // >0 = run N additional ticks
    double max_wall_sec = 0.0; // 0 = unlimited per VIVARIUM_CONTRACT.md
    std::string resume_ckpt;
    bool no_telemetry = false;
    bool no_ckpt = false;
    std::string sc12_variant = "default";
};

inline VivariumOpts parse_vivarium_args(int argc, char** argv) {
    VivariumOpts opt;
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
        else if (a == "--ckpt-interval-sec") opt.ckpt_interval_sec = std::stod(need(a));
        else if (a == "--ckpt-interval-ticks") opt.ckpt_interval_ticks = std::stoll(need(a));
        else if (a == "--max-ticks") opt.max_ticks = std::stoll(need(a));
        else if (a == "--add-ticks") opt.add_ticks = std::stoll(need(a));
        else if (a == "--max-wall-sec") opt.max_wall_sec = std::stod(need(a));
        else if (a == "--resume-ckpt") opt.resume_ckpt = need(a);
        else if (a == "--no-telemetry") opt.no_telemetry = true;
        else if (a == "--no-ckpt") opt.no_ckpt = true;
        else if (a == "--sc12-variant") opt.sc12_variant = need(a);
        else throw std::runtime_error("Unknown CLI argument: " + a);
    }
    if (opt.mode != "run" && opt.mode != "qualify" && opt.mode != "verify-parity" && opt.mode != "test-recovery") {
        throw std::runtime_error("Invalid --mode: " + opt.mode);
    }
    return opt;
}

// ============================================================================
// Individual Metadata, Status, and Checkpoint Naming (VIVARIUM_CONTRACT.md v1.0)
// ============================================================================
struct IndividualMetaInfo {
    std::string individual_id;
    std::string root_id;
    std::string substrate_version = "so18-ref-v1";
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

inline std::filesystem::path ckpt_bin_path(const std::filesystem::path& dir, uint64_t seq, int64_t tick) {
    return dir / "checkpoints" / (make_ckpt_id(seq, tick) + ".bin");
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

inline std::vector<uint8_t> load_and_verify_checkpoint_fail_closed(
    const std::filesystem::path& bin_path,
    uint32_t expected_substrate_id,
    std::string& out_bin_sha256
) {
    std::filesystem::path man_path = manifest_path_for_bin(bin_path);
    if (!std::filesystem::exists(man_path)) {
        throw std::runtime_error("Resume checkpoint missing sibling manifest: " + man_path.string());
    }
    JsonVal jm = JsonParser(read_file_string(man_path)).parse();
    std::string expected_sha = jm.get_str("bin_sha256");
    if (expected_sha.empty()) {
        throw std::runtime_error("Checkpoint manifest missing bin_sha256: " + man_path.string());
    }
    int64_t expected_bytes = static_cast<int64_t>(jm.get_num("bin_bytes", -1.0));

    std::vector<uint8_t> raw = read_file_bytes(bin_path);
    if (expected_bytes > 0 && static_cast<int64_t>(raw.size()) != expected_bytes) {
        throw std::runtime_error("Checkpoint bin_bytes mismatch against manifest");
    }
    std::string actual_sha = Sha256::hash_hex(raw.data(), raw.size());
    if (actual_sha != expected_sha) {
        throw std::runtime_error("Checkpoint bin_sha256 mismatch against manifest");
    }
    out_bin_sha256 = actual_sha;
    return unwrap_checkpoint_envelope(raw, expected_substrate_id);
}

struct CkptPublishResult {
    std::string ckpt_id;
    uint64_t seq = 0;
    std::string bin_path;
    std::string manifest_path;
    std::string sha256;
    size_t bytes = 0;
};

inline CkptPublishResult publish_atomic_checkpoint(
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
    const std::vector<uint8_t>& payload
) {
    std::vector<uint8_t> env = wrap_checkpoint_envelope(substrate_id, payload);
    std::string bin_sha = Sha256::hash_hex(env.data(), env.size());

    std::string ckpt_id = make_ckpt_id(seq, tick);
    std::string bin_name = ckpt_id + ".bin";
    std::string man_name = ckpt_id + ".manifest.json";
    auto cdir = ind_dir / "checkpoints";
    auto bin_p = cdir / bin_name;
    auto man_p = cdir / man_name;
    auto latest_p = cdir / "latest.json";

    // Strict write order per VIVARIUM_CONTRACT.md §4.4:
    // 1. Write .bin atomically
    atomic_write_bytes(bin_p, env.data(), env.size());

    std::string now_utc = format_utc_iso8601();

    // 2. Write .manifest.json atomically
    std::ostringstream man;
    man << std::fixed << std::setprecision(6);
    man << "{\n"
        << "  \"schema_version\": \"1.0\",\n"
        << "  \"ckpt_id\": \"" << json_escape(ckpt_id) << "\",\n"
        << "  \"seq\": " << seq << ",\n"
        << "  \"tick\": " << tick << ",\n"
        << "  \"individual_id\": \"" << json_escape(info.individual_id) << "\",\n"
        << "  \"root_id\": \"" << json_escape(info.root_id) << "\",\n"
        << "  \"bin_filename\": \"" << json_escape(bin_name) << "\",\n"
        << "  \"bin_sha256\": \"" << bin_sha << "\",\n"
        << "  \"bin_bytes\": " << env.size() << ",\n"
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
        << "  \"is_genesis\": " << (seq == 1 ? "true" : "false") << ",\n"
        << "  \"is_milestone\": " << (is_milestone ? "true" : "false") << ",\n"
        << "  \"reason\": \"" << json_escape(reason) << "\"\n"
        << "}\n";
    atomic_write_string(man_p, man.str());

    // 3. Write latest.json atomically
    std::ostringstream lat;
    lat << "{\n"
        << "  \"schema_version\": \"1.0\",\n"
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
// Subprocess Runner Helper (for verify-parity & test-recovery)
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

template <typename ApplySteerFn, typename TriggerCkptFn>
inline void poll_commands_dir(
    const std::filesystem::path& ind_dir,
    int64_t current_tick,
    bool no_ckpt,
    std::set<std::string>& processed_cmd_ids,
    bool& stop_requested,
    bool& stop_wants_ckpt,
    std::string& stop_reason,
    ApplySteerFn&& apply_steer,
    TriggerCkptFn&& trigger_ckpt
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
            } else if (schema_v != "1.0") {
                status = "rejected_unsupported";
                detail = "unsupported schema_version: " + schema_v;
            } else if (processed_cmd_ids.count(cmd_id) > 0) {
                status = "rejected_duplicate";
                detail = "cmd_id already processed";
            } else {
                // Check staleness (supports issued_utc ISO-8601 and created_at_epoch_sec)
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

                if (is_stale) {
                    status = "rejected_stale";
                } else if (type == "noop") {
                    processed_cmd_ids.insert(cmd_id);
                    status = "applied";
                    detail = "ok";
                } else if (type == "stop") {
                    processed_cmd_ids.insert(cmd_id);
                    const JsonVal* payload = j.get("payload");
                    stop_wants_ckpt = payload ? payload->get_bool("checkpoint", true) : true;
                    stop_reason = payload ? payload->get_str("reason", "command_stop") : "command_stop";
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
                        const JsonVal* payload = j.get("payload");
                        bool milestone = payload ? payload->get_bool("milestone", false) : false;
                        std::string reason = payload ? payload->get_str("reason", "command") : "command";
                        if (reason.empty()) reason = "command";
                        CkptPublishResult res = trigger_ckpt(milestone, reason);
                        status = "applied";
                        detail = res.ckpt_id;
                    }
                } else if (type == "steer_env") {
                    const JsonVal* payload = j.get("payload");
                    std::string err_msg;
                    if (apply_steer(payload ? *payload : j, err_msg)) {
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

        // Write ack atomically FIRST, then unlink .cmd.json per VIVARIUM_CONTRACT.md §4.2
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
// Telemetry Determinism Verification Helper (ignoring non-deterministic wall/seq fields)
// ============================================================================
inline std::vector<std::string> strip_nondet_telemetry_fields(const std::filesystem::path& tel_path) {
    std::ifstream ifs(tel_path);
    if (!ifs) throw std::runtime_error("Cannot open telemetry for comparison: " + tel_path.string());
    std::vector<std::string> out;
    std::string line;
    while (std::getline(ifs, line)) {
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
    return out;
}

// ============================================================================
// Shared Parity & Recovery Verification Harnesses (Separate OS Subprocesses)
// ============================================================================
inline int run_verify_parity_common(
    const std::string& exe_path,
    const VivariumOpts& opt,
    const std::string& substrate_name,
    bool has_events_jsonl
) {
    std::filesystem::path base_dir = opt.individual_dir.empty()
        ? (std::filesystem::temp_directory_path() / ("so18_parity_" + std::to_string(::getpid())))
        : std::filesystem::path(opt.individual_dir);
    std::filesystem::remove_all(base_dir);
    std::filesystem::create_directories(base_dir);

    auto run_dir_a = base_dir / "uninterrupted";
    auto run_dir_b = base_dir / "split_2hop";
    auto run_dir_c = base_dir / "notel";
    auto run_dir_d = base_dir / "nockpt";
    auto run_dir_e = base_dir / "hop3";

    std::string seed_s = std::to_string(opt.seed);
    auto append_variant = [&](std::vector<std::string>& args) {
        if (opt.sc12_variant != "default") {
            args.push_back("--sc12-variant");
            args.push_back(opt.sc12_variant);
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

    // 2. Split OS processes: B1 (0..1000) -> atomic ckpt -> B2 (1000..2000)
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
    auto tel_a = strip_nondet_telemetry_fields(run_dir_a / "telemetry.jsonl");
    auto tel_b = strip_nondet_telemetry_fields(run_dir_b / "telemetry.jsonl");
    std::string sha_evt_a = has_events_jsonl ? Sha256::hash_file_hex(run_dir_a / "events.jsonl") : "";
    std::string sha_evt_b = has_events_jsonl ? Sha256::hash_file_hex(run_dir_b / "events.jsonl") : "";
    bool parity_2hop = (sha_bin_a == sha_bin_b) && (tel_a == tel_b) &&
                       (!has_events_jsonl || sha_evt_a == sha_evt_b);

    // 3. Observer neutrality: --no-telemetry
    std::vector<std::string> args_c = {
        "--individual-dir", run_dir_c.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000", "--no-telemetry"
    };
    append_variant(args_c);
    auto res_c = run_self_subprocess(exe_path, args_c);
    if (res_c.exit_code != 0) throw std::runtime_error("--no-telemetry failed");
    std::string sha_bin_c = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_c, 2000));
    bool neutral_tel = (sha_bin_a == sha_bin_c) &&
                       !std::filesystem::exists(run_dir_c / "telemetry.jsonl") &&
                       (!has_events_jsonl || !std::filesystem::exists(run_dir_c / "events.jsonl"));

    // 4. Observer neutrality: --no-ckpt
    std::vector<std::string> args_d = {
        "--individual-dir", run_dir_d.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "2000", "--no-ckpt"
    };
    append_variant(args_d);
    auto res_d = run_self_subprocess(exe_path, args_d);
    if (res_d.exit_code != 0) throw std::runtime_error("--no-ckpt failed");
    JsonVal jd = JsonParser(res_d.stdout_text).parse();
    std::string sha_bin_d = jd.get_str("final_state_sha256");
    auto tel_d = strip_nondet_telemetry_fields(run_dir_d / "telemetry.jsonl");
    std::string sha_evt_d = has_events_jsonl ? Sha256::hash_file_hex(run_dir_d / "events.jsonl") : "";
    bool neutral_ckpt = (sha_bin_a == sha_bin_d) && (tel_a == tel_d) &&
                        (!has_events_jsonl || sha_evt_a == sha_evt_d) &&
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
        if (rh.exit_code != 0) throw std::runtime_error("3-hop failed at hop " + std::to_string(hop));
    }
    std::string sha_bin_e = Sha256::hash_file_hex(find_ckpt_for_tick(run_dir_e, 2000));
    auto tel_e = strip_nondet_telemetry_fields(run_dir_e / "telemetry.jsonl");
    std::string sha_evt_e = has_events_jsonl ? Sha256::hash_file_hex(run_dir_e / "events.jsonl") : "";
    bool parity_3hop = (sha_bin_a == sha_bin_e) && (tel_a == tel_e) &&
                       (!has_events_jsonl || sha_evt_a == sha_evt_e);

    bool all_pass = parity_2hop && neutral_tel && neutral_ckpt && parity_3hop;
    std::cout << "{"
              << "\"substrate\":\"" << json_escape(substrate_name) << "\","
              << "\"parity_2hop_pass\":" << (parity_2hop ? "true" : "false") << ","
              << "\"telemetry_rows_checked\":" << tel_a.size() << ","
              << "\"neutral_no_telemetry_pass\":" << (neutral_tel ? "true" : "false") << ","
              << "\"neutral_no_ckpt_pass\":" << (neutral_ckpt ? "true" : "false") << ","
              << "\"parity_3hop_pass\":" << (parity_3hop ? "true" : "false") << ","
              << "\"ckpt_sha256_uninterrupted\":\"" << sha_bin_a << "\","
              << "\"ckpt_sha256_2hop\":\"" << sha_bin_b << "\","
              << "\"ckpt_sha256_3hop\":\"" << sha_bin_e << "\","
              << "\"events_sha256_uninterrupted\":\"" << sha_evt_a << "\","
              << "\"events_sha256_2hop\":\"" << sha_evt_b << "\","
              << "\"all_pass\":" << (all_pass ? "true" : "false")
              << "}\n";
    return all_pass ? 0 : 1;
}

inline int run_test_recovery_common(
    const std::string& exe_path,
    const VivariumOpts& opt,
    const std::string& substrate_name,
    uint32_t incompatible_substrate_id
) {
    std::filesystem::path base_dir = opt.individual_dir.empty()
        ? (std::filesystem::temp_directory_path() / ("so18_recovery_" + std::to_string(::getpid())))
        : std::filesystem::path(opt.individual_dir);
    std::filesystem::remove_all(base_dir);
    std::filesystem::create_directories(base_dir);

    auto seed_dir = base_dir / "valid_seed";
    std::string seed_s = std::to_string(opt.seed);
    auto r0 = run_self_subprocess(exe_path, {
        "--individual-dir", seed_dir.string(), "--seed", seed_s, "--mode", "run",
        "--telemetry-interval", "50", "--ckpt-interval-sec", "0", "--max-ticks", "200"
    });
    if (r0.exit_code != 0) throw std::runtime_error("Initial valid ckpt failed");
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
            ms << "{\"schema_version\":\"1.0\",\"ckpt_id\":\"test_ckpt\",\"seq\":1,\"tick\":200,"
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

    // 1. Corrupt payload byte (manifest mismatch AND internal SHA mismatch)
    auto b_corrupt = raw_valid;
    b_corrupt[b_corrupt.size() - 10] ^= 0xFFu;
    bool reject_corrupt_man = check_rejected("corrupt_man", b_corrupt, false);
    bool reject_corrupt_env = check_rejected("corrupt_env", b_corrupt, true);

    // 2. Corrupt magic header
    auto b_magic = raw_valid;
    b_magic[0] = 'X';
    bool reject_magic = check_rejected("bad_magic", b_magic, true);

    // 3. Truncated .bin
    auto b_trunc = raw_valid;
    b_trunc.resize(b_trunc.size() - 17);
    bool reject_trunc = check_rejected("truncated", b_trunc, true);

    // 4. Incompatible schema_version
    auto b_ver = raw_valid;
    uint32_t bad_v = 999;
    std::memcpy(b_ver.data() + 8, &bad_v, sizeof(bad_v));
    bool reject_schema = check_rejected("bad_schema", b_ver, true);

    // 5. Incompatible substrate_id
    auto b_sub = raw_valid;
    std::memcpy(b_sub.data() + 12, &incompatible_substrate_id, sizeof(incompatible_substrate_id));
    bool reject_substrate = check_rejected("bad_sub", b_sub, true);

    // 6. Command polling tests
    auto cmd_dir_test = base_dir / "cmd_test";
    std::filesystem::create_directories(cmd_dir_test / "commands");
    std::string now_iso = format_utc_iso8601();
    double now_s = now_epoch_sec();

    auto write_cmd = [&](const std::string& fname, const std::string& json_body) {
        atomic_write_string(cmd_dir_test / "commands" / fname, json_body);
    };

    {
        std::ostringstream s;
        s << "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-steer-1\",\"seq\":1,\"type\":\"steer_env\","
          << "\"issued_utc\":\"" << now_iso << "\",\"ttl_sec\":120.0,"
          << "\"payload\":{\"noise_sd\":0.05,\"flip_reversal\":true,\"regime_override\":\"quiet\"}}";
        write_cmd("000001_cmd-steer-1.cmd.json", s.str());
    }
    {
        std::ostringstream s;
        s << "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-stale-1\",\"seq\":2,\"type\":\"noop\","
          << "\"created_at_epoch_sec\":" << std::fixed << (now_s - 200.0) << ",\"ttl_sec\":10.0}";
        write_cmd("000002_cmd-stale-1.cmd.json", s.str());
    }
    write_cmd("000003_cmd-unsup-1.cmd.json", "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-unsup-1\",\"seq\":3,\"type\":\"magic_reset\"}");
    write_cmd("000004_cmd-ckpt-1.cmd.json", "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-ckpt-1\",\"seq\":4,\"type\":\"checkpoint\"}");

    auto r_cmd = run_self_subprocess(exe_path, {
        "--individual-dir", cmd_dir_test.string(), "--seed", seed_s, "--mode", "run",
        "--ckpt-interval-sec", "0", "--max-ticks", "200"
    });
    if (r_cmd.exit_code != 0) throw std::runtime_error("Command test run failed");
    std::string steered_sha = JsonParser(r_cmd.stdout_text).parse().get_str("final_state_sha256");
    bool steer_changed_state = (!steered_sha.empty() && steered_sha != unsteered_sha);

    auto ack_status = [&](const std::filesystem::path& d, const std::string& cmd_id) {
        JsonVal j = JsonParser(read_file_string(d / "acks" / (cmd_id + ".ack.json"))).parse();
        return j.get_str("status");
    };
    bool ok_steer = (ack_status(cmd_dir_test, "cmd-steer-1") == "applied");
    bool ok_stale = (ack_status(cmd_dir_test, "cmd-stale-1") == "rejected_stale");
    bool ok_unsup = (ack_status(cmd_dir_test, "cmd-unsup-1") == "rejected_unsupported");
    bool ok_ckpt = (ack_status(cmd_dir_test, "cmd-ckpt-1") == "applied");

    // Cross-process duplicate idempotency after resume (fresh dir with cleared acks/ to verify checkpointed cmd_id set!)
    auto cmd_dir_resume = base_dir / "cmd_resume_dup";
    std::filesystem::create_directories(cmd_dir_resume / "commands");
    atomic_write_string(
        cmd_dir_resume / "commands" / "000005_cmd-steer-1.cmd.json",
        "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-steer-1\",\"seq\":5,\"type\":\"steer_env\",\"payload\":{\"noise_sd\":0.4}}"
    );
    atomic_write_string(
        cmd_dir_resume / "commands" / "000006_cmd-stop-1.cmd.json",
        "{\"schema_version\":\"1.0\",\"cmd_id\":\"cmd-stop-1\",\"seq\":6,\"type\":\"stop\"}"
    );
    auto r_cmd2 = run_self_subprocess(exe_path, {
        "--individual-dir", cmd_dir_resume.string(), "--mode", "run",
        "--resume-ckpt", find_ckpt_for_tick(cmd_dir_test, 200).string(),
        "--ckpt-interval-sec", "0", "--max-ticks", "1000"
    });
    if (r_cmd2.exit_code != 0) throw std::runtime_error("Resumed command test failed");
    bool ok_dup_resume = (ack_status(cmd_dir_resume, "cmd-steer-1") == "rejected_duplicate");
    bool ok_stop = (ack_status(cmd_dir_resume, "cmd-stop-1") == "applied");
    JsonVal j_stop = JsonParser(r_cmd2.stdout_text).parse();
    bool ok_stopped_early = (static_cast<int64_t>(j_stop.get_num("end_tick", 9999)) < 1000);
    JsonVal j_st_stop = JsonParser(read_file_string(cmd_dir_resume / "status.json")).parse();
    bool ok_status_stopped = (j_st_stop.get_str("state") == "stopped");

    bool all_pass = reject_corrupt_man && reject_corrupt_env && reject_magic && reject_trunc &&
                    reject_schema && reject_substrate &&
                    ok_steer && steer_changed_state && ok_stale && ok_unsup && ok_ckpt &&
                    ok_dup_resume && ok_stop && ok_stopped_early && ok_status_stopped;

    std::cout << "{"
              << "\"substrate\":\"" << json_escape(substrate_name) << "\","
              << "\"reject_corrupt_manifest_pass\":" << (reject_corrupt_man ? "true" : "false") << ","
              << "\"reject_corrupt_envelope_pass\":" << (reject_corrupt_env ? "true" : "false") << ","
              << "\"reject_magic_pass\":" << (reject_magic ? "true" : "false") << ","
              << "\"reject_truncated_pass\":" << (reject_trunc ? "true" : "false") << ","
              << "\"reject_schema_version_pass\":" << (reject_schema ? "true" : "false") << ","
              << "\"reject_substrate_id_pass\":" << (reject_substrate ? "true" : "false") << ","
              << "\"cmd_steer_pass\":" << (ok_steer ? "true" : "false") << ","
              << "\"cmd_steer_diverged_fork_pass\":" << (steer_changed_state ? "true" : "false") << ","
              << "\"cmd_duplicate_across_resume_pass\":" << (ok_dup_resume ? "true" : "false") << ","
              << "\"cmd_stale_ttl_pass\":" << (ok_stale ? "true" : "false") << ","
              << "\"cmd_unsupported_pass\":" << (ok_unsup ? "true" : "false") << ","
              << "\"cmd_checkpoint_pass\":" << (ok_ckpt ? "true" : "false") << ","
              << "\"cmd_stop_pass\":" << (ok_stop && ok_stopped_early && ok_status_stopped ? "true" : "false") << ","
              << "\"all_pass\":" << (all_pass ? "true" : "false")
              << "}\n";
    return all_pass ? 0 : 1;
}

} // namespace so18viv
