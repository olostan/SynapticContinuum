#pragma once
// SynapticContinuum V4 — cooperative GPU lease through a local `resource-leased` daemon.
//
// Header-only, POSIX + standard library only, C++17 (included from nvcc sources).
// No CUDA calls here: callers pass PHYSICAL GPU indices (PCI-bus order), which the
// daemon calls "gpu<N>". See docs/GPU_LEASE.md for behavior and environment variables.
//
// No daemon socket => nothing happens. Daemon present => a lease is required.
// Leases are bound to the connection (hold_connection) and kept until the process
// exits, because the CUDA context (and its VRAM) lives that long too.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

namespace v4 {
namespace gpu_lease {

constexpr int kExitBusy  = 75;  // busy, or the wait timed out
constexpr int kExitError = 1;   // daemon unusable or bad configuration

inline std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : fallback;
}

inline bool path_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0;
}

// $RLEASE_SOCKET, else $XDG_RUNTIME_DIR/resource-leased.sock, else
// /tmp/resource-leased-$UID.sock. Without XDG_RUNTIME_DIR (cron, some service
// managers) the systemd user runtime directory is checked first, so that such
// jobs do not silently miss a running daemon.
inline std::string socket_path() {
    const std::string explicit_path = env_or("RLEASE_SOCKET", "");
    if (!explicit_path.empty()) return explicit_path;
    const std::string xdg = env_or("XDG_RUNTIME_DIR", "");
    if (!xdg.empty()) return xdg + "/resource-leased.sock";
    const std::string uid = std::to_string(static_cast<unsigned long>(::getuid()));
    const std::string run_user = "/run/user/" + uid + "/resource-leased.sock";
    if (path_exists(run_user)) return run_user;
    return "/tmp/resource-leased-" + uid + ".sock";
}

// 1: a lease is required. 0: proceed without one. -1: bad configuration (*err set).
inline int lease_required(std::string* err) {
    const std::string mode = env_or("V4_GPU_LEASE", "auto");
    if (mode == "off") return 0;
    if (mode != "auto" && mode != "required") {
        *err = "V4_GPU_LEASE must be auto, off or required, got '" + mode + "'";
        return -1;
    }
    const std::string sock = socket_path();
    if (path_exists(sock)) return 1;
    if (mode == "required") {
        *err = "V4_GPU_LEASE=required but there is no resource-leased socket at " + sock;
        return -1;
    }
    return 0;
}

// Position of a PCI bus id among all NVIDIA GPUs in PCI-bus order (nvidia-smi
// numbering, independent of CUDA_DEVICE_ORDER and CUDA_VISIBLE_DEVICES), or -1.
inline int pci_index(std::string bus_id, const std::string& proc_dir = "/proc/driver/nvidia/gpus") {
    auto lower = [](std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    std::vector<std::string> ids;
    if (DIR* d = ::opendir(proc_dir.c_str())) {
        while (dirent* e = ::readdir(d)) {
            if (e->d_name[0] != '.') ids.push_back(lower(e->d_name));
        }
        ::closedir(d);
    }
    std::sort(ids.begin(), ids.end());
    const auto it = std::find(ids.begin(), ids.end(), lower(bus_id));
    return (it == ids.end()) ? -1 : static_cast<int>(it - ids.begin());
}

// "90", "90s", "10m", "1h30m" -> seconds; -1 if malformed.
inline long parse_duration_s(const std::string& s) {
    double total = 0.0;
    size_t i = 0;
    if (s.empty()) return -1;
    while (i < s.size()) {
        char* end = nullptr;
        const double v = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i || !(v >= 0.0) || v > 1e7) return -1;
        i = static_cast<size_t>(end - s.c_str());
        double unit = 1.0;
        if (i < s.size()) {
            if (s[i] == 'h') unit = 3600.0;
            else if (s[i] == 'm') unit = 60.0;
            else if (s[i] != 's') return -1;
            ++i;
        }
        total += v * unit;
    }
    return static_cast<long>(std::ceil(total));
}

namespace detail {

inline std::string json_escape(const std::string& s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += (static_cast<unsigned char>(c) < 0x20) ? ' ' : c;
    }
    return out;
}

// Value of a top-level-unique scalar field in one line of the daemon's JSON.
inline std::string field(const std::string& line, const char* key) {
    const std::string needle = std::string("\"") + key + "\":";
    size_t p = line.find(needle);
    if (p == std::string::npos) return "";
    p += needle.size();
    std::string out;
    if (p < line.size() && line[p] == '"') {
        for (++p; p < line.size() && line[p] != '"'; ++p) {
            if (line[p] == '\\' && p + 1 < line.size()) ++p;
            out += line[p];
        }
    } else {
        while (p < line.size() && line[p] != ',' && line[p] != '}') out += line[p++];
    }
    return out;
}

inline std::string owner_label() {
#if defined(__GLIBC__)
    return std::string("synaptic-v4:") + program_invocation_short_name;
#else
    return "synaptic-v4:native";
#endif
}

struct Registry {
    std::mutex mu;
    std::map<int, int> fds;  // physical index -> connection holding its lease
};

// Deliberately leaked: the kernel closes the connections at process exit.
inline Registry& registry() {
    static Registry* r = new Registry();
    return *r;
}

inline int unusable(const std::string& sock, const std::string& what) {
    std::fprintf(stderr,
                 "[gpu-lease] ERROR: resource-leased at %s is unusable (%s). Refusing to use the GPU "
                 "without a lease. Fix the daemon, or set V4_GPU_LEASE=off to bypass leasing.\n",
                 sock.c_str(), what.c_str());
    return kExitError;
}

// Acquires one stream-bound lease. Returns 0 and stores the connection fd, or an exit code.
inline int acquire_one(int index, long wait_s, int* out_fd) {
    const std::string sock = socket_path();
    const std::string name = "gpu" + std::to_string(index);

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock.size() >= sizeof(addr.sun_path)) return unusable(sock, "socket path too long");
    std::memcpy(addr.sun_path, sock.c_str(), sock.size() + 1);

    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return unusable(sock, std::strerror(errno));
    // Children (popen, system) must not inherit the connection and keep the lease alive.
    ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    auto fail = [&](int code) { ::close(fd); return code; };
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        return fail(unusable(sock, std::string("connect: ") + std::strerror(errno)));
    }

    std::string body = "{\"resource\":\"" + name + "\",\"hold_connection\":true,\"progress\":true,\"owner\":\"" +
                       json_escape(owner_label()) + "\",\"ttl\":\"" +
                       json_escape(env_or("V4_GPU_LEASE_TTL", "30m")) + "\",\"priority\":\"" +
                       json_escape(env_or("V4_GPU_LEASE_PRIORITY", "normal")) + "\"";
    if (wait_s > 0) body += ",\"wait\":\"" + std::to_string(wait_s) + "s\"";
    body += "}";
    // HTTP/1.0: the streamed reply is plain lines, with no chunked framing.
    const std::string req = "POST /v1/acquire HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
#if defined(MSG_NOSIGNAL)
    const int send_flags = MSG_NOSIGNAL;
#else
    const int send_flags = 0;
#endif
    for (size_t off = 0; off < req.size();) {
        const ssize_t n = ::send(fd, req.data() + off, req.size() - off, send_flags);
        if (n <= 0) return fail(unusable(sock, "send failed"));
        off += static_cast<size_t>(n);
    }

    // The daemon may spend up to 60s unloading a model server before it grants.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(wait_s + 75);
    std::string buf;
    bool in_body = false;
    for (;;) {
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            const std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            if (!in_body) {
                if (line.empty() || line == "\r") in_body = true;
                continue;
            }
            if (field(line, "acquired") == "true") {
                std::fprintf(stderr, "[gpu-lease] holding %s until process exit\n", name.c_str());
                *out_fd = fd;
                return 0;
            }
            if (field(line, "queued") == "true") {
                std::fprintf(stderr, "[gpu-lease] waiting for %s (up to %lds): queue position %s, held by \"%s\"\n",
                             name.c_str(), wait_s, field(line, "position").c_str(), field(line, "owner").c_str());
                continue;
            }
            const std::string error = field(line, "error");
            if (error == "busy") {
                std::fprintf(stderr,
                             "[gpu-lease] ERROR: %s: %s; gave up after waiting %lds. See `rlease status`. "
                             "V4_GPU_LEASE_WAIT sets the wait; V4_GPU_LEASE=off bypasses leasing (for example "
                             "when an outer `rlease acquire` already holds this GPU for you).\n",
                             name.c_str(), field(line, "message").c_str(), wait_s);
                return fail(kExitBusy);
            }
            return fail(unusable(sock, error + ": " + field(line, "message")));
        }

        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) return fail(unusable(sock, "no reply in time"));
        pollfd p{fd, POLLIN, 0};
        const int rc = ::poll(&p, 1, static_cast<int>(std::min<long long>(left, 1000000)));
        if (rc < 0) {
            // A handled SIGINT/SIGTERM must still end the wait.
            if (errno == EINTR) {
                std::fprintf(stderr, "[gpu-lease] wait for %s interrupted by a signal\n", name.c_str());
                return fail(kExitError);
            }
            return fail(unusable(sock, std::strerror(errno)));
        }
        if (rc == 0) continue;
        char chunk[2048];
        const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) return fail(unusable(sock, "connection closed before a decision"));
        buf.append(chunk, static_cast<size_t>(n));
    }
}

}  // namespace detail

// Holds a lease on every listed physical GPU for the rest of the process.
// Idempotent and thread-safe; returns 0, kExitBusy or kExitError (already reported).
//
// No deadlock: GPUs are taken in ascending order, and a GPU below one already
// held is only tried without waiting, so no process ever waits "downwards".
// A process that needs several GPUs should list them all in its first call.
inline int acquire(std::vector<int> indices) {
    std::string err;
    const int need = lease_required(&err);
    if (need < 0) {
        std::fprintf(stderr, "[gpu-lease] ERROR: %s\n", err.c_str());
        return kExitError;
    }
    if (need == 0) return 0;
    const long wait_s = parse_duration_s(env_or("V4_GPU_LEASE_WAIT", "5m"));
    if (wait_s < 0) {
        std::fprintf(stderr, "[gpu-lease] ERROR: V4_GPU_LEASE_WAIT is not a duration (e.g. 0, 90s, 10m, 1h)\n");
        return kExitError;
    }
    std::sort(indices.begin(), indices.end());
    detail::Registry& reg = detail::registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const int index : indices) {
        if (reg.fds.count(index) != 0) continue;
        const bool holds_higher = !reg.fds.empty() && reg.fds.rbegin()->first > index;
        int fd = -1;
        if (const int rc = detail::acquire_one(index, holds_higher ? 0 : wait_s, &fd)) return rc;
        reg.fds[index] = fd;
    }
    return 0;
}

}  // namespace gpu_lease
}  // namespace v4
