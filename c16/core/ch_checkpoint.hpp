#pragma once
// Campaign 16 — Continuum-H Hardened Fail-Closed Atomic Checkpoint ("CH01")
// Validates magic, version, dimensions, capacities, queue bounds, EOF, and FNV-1a64 checksum.
// Atomic publication via temp file + fflush/fsync + rename.
// Never inherits CG01's permissive prototype loader!

#include "ch_types.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

namespace ch {

struct CheckpointHeader {
    uint32_t magic = CH_MAGIC;
    uint32_t version = CH_VERSION;
    int32_t dim = D;
    int32_t K = 0;
    int32_t n_anc = N_ANC;
    int32_t max_gens = MAX_GENS;
    int32_t max_inq = MAX_INQ;
    int32_t p_max = P_MAX;
    uint64_t payload_bytes = 0;
    uint64_t payload_fnv64 = 0;
};

inline uint64_t fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

class ByteWriter {
public:
    std::vector<uint8_t> buf;
    template <typename T>
    void put(const T& v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    template <typename T>
    void put_vec(const std::vector<T>& v) {
        if (v.empty()) return;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
        buf.insert(buf.end(), p, p + v.size() * sizeof(T));
    }
};

class ByteReader {
public:
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;
    ByteReader(const uint8_t* d, size_t l) : data(d), len(l), pos(0) {}
    template <typename T>
    bool get(T& v) {
        if (pos + sizeof(T) > len) return false;
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    template <typename T>
    bool get_vec(std::vector<T>& v, size_t count) {
        size_t bytes = count * sizeof(T);
        if (pos + bytes > len) return false;
        v.resize(count);
        if (bytes > 0) std::memcpy(v.data(), data + pos, bytes);
        pos += bytes;
        return true;
    }
    bool at_eof() const { return pos == len; }
};

inline bool write_atomic_checkpoint(const std::string& path, int K, const std::vector<uint8_t>& payload) {
    CheckpointHeader hdr;
    hdr.K = K;
    hdr.payload_bytes = (uint64_t)payload.size();
    hdr.payload_fnv64 = fnv1a64(payload.data(), payload.size());

    std::string tmp_path = path + ".tmp." + std::to_string((long)getpid());
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    if (ok && !payload.empty()) ok = (std::fwrite(payload.data(), 1, payload.size(), f) == payload.size());
    if (ok) ok = (std::fflush(f) == 0);
    if (ok) ok = (fsync(fileno(f)) == 0);
    std::fclose(f);
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

inline bool read_validated_checkpoint(const std::string& path, int expected_K, std::vector<uint8_t>& out_payload) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    CheckpointHeader hdr;
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1) { std::fclose(f); return false; }
    if (hdr.magic != CH_MAGIC || hdr.version != CH_VERSION ||
        hdr.dim != D || hdr.K != expected_K || hdr.n_anc != N_ANC ||
        hdr.max_gens != MAX_GENS || hdr.max_inq != MAX_INQ || hdr.p_max != P_MAX) {
        std::fclose(f);
        return false;
    }
    if (hdr.payload_bytes == 0 || hdr.payload_bytes > (2ULL << 30)) { std::fclose(f); return false; }
    out_payload.resize((size_t)hdr.payload_bytes);
    if (std::fread(out_payload.data(), 1, (size_t)hdr.payload_bytes, f) != (size_t)hdr.payload_bytes) {
        std::fclose(f);
        return false;
    }
    // Fail-closed: reject trailing garbage bytes
    uint8_t extra = 0;
    if (std::fread(&extra, 1, 1, f) != 0) { std::fclose(f); return false; }
    std::fclose(f);
    if (fnv1a64(out_payload.data(), out_payload.size()) != hdr.payload_fnv64) return false;
    return true;
}

} // namespace ch
