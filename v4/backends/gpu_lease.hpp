#pragma once
// SynapticContinuum V4 — cooperative GPU lease through a local `resource-leased` daemon.
//
// Header-only, POSIX + standard library only, C++17 (included from nvcc sources).
// No CUDA calls here: callers pass PHYSICAL GPU indices (PCI-bus order), which the
// daemon calls "gpu<N>". See docs/GPU_LEASE.md for behavior and environment variables.
//
// No daemon socket => nothing happens. Daemon present => a lease is required.
// Leases are bound to the connection (hold_connection) and kept until the process
// exits, because the CUDA context (and its VRAM) lives that long too. Each granted
// connection is watched: if the daemon ends it, the process exits with kExitLost.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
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
constexpr int kExitLost  = 76;  // a granted lease ended under us; discard the run's output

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

// Discovery. 1: lease through *sock. 0: proceed without a lease. -1: bad
// configuration (*err set). Once a daemon has been seen, this process stays
// managed on that socket: its disappearance is an error, never a downgrade.
inline int discover(std::string* sock, std::string* err) {
    static std::mutex mu;
    static std::string pinned;
    std::lock_guard<std::mutex> lock(mu);
    if (!pinned.empty()) { *sock = pinned; return 1; }
    const std::string mode = env_or("V4_GPU_LEASE", "auto");
    if (mode == "off") return 0;
    if (mode != "auto" && mode != "required") {
        *err = "V4_GPU_LEASE must be auto, off or required, got '" + mode + "'";
        return -1;
    }
    const std::string path = socket_path();
    if (path_exists(path)) { pinned = *sock = path; return 1; }
    if (mode == "required") {
        *err = "V4_GPU_LEASE=required but there is no resource-leased socket at " + path;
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
    std::function<void()> on_loss;
};

// Deliberately leaked: the kernel closes the connections at process exit.
inline Registry& registry() {
    static Registry* r = new Registry();
    return *r;
}

inline std::atomic<bool>& lost_flag() {
    static std::atomic<bool> lost{false};
    return lost;
}

[[noreturn]] inline void park() {
    for (;;) ::pause();
}

// The daemon ended a granted lease (released through its API, or it stopped):
// someone else may be given the GPU now, so this process must go.
[[noreturn]] inline void lose(int index) {
    if (lost_flag().exchange(true)) park();  // another thread is already exiting
    std::fprintf(stderr,
                 "[gpu-lease] FATAL: lost the lease on gpu%d (released, or resource-leased stopped). "
                 "Exiting with status %d; do not use this run's results.\n",
                 index, kExitLost);
    std::function<void()> hook;
    {
        std::lock_guard<std::mutex> lock(registry().mu);
        hook = registry().on_loss;
    }
    if (hook) {  // best effort, and never allowed to delay the exit for long
        static std::atomic<bool> done{false};
        std::thread([hook] { hook(); done = true; }).detach();
        for (int i = 0; i < 100 && !done.load(); ++i) ::usleep(10000);
    }
    ::_exit(kExitLost);  // no destructors or atexit: nothing more gets written
}

// After a grant the daemon sends nothing until the lease is over.
inline bool stream_ended(int fd, int timeout_ms) {
    for (;;) {
        pollfd p{fd, POLLIN, 0};
        const int rc = ::poll(&p, 1, timeout_ms);
        if (rc < 0 && errno == EINTR) continue;
        return rc != 0;
    }
}

inline void watch(int index, int fd) {
    std::thread([index, fd] {
        stream_ended(fd, -1);
        lose(index);
    }).detach();
}

inline int unusable(const std::string& sock, const std::string& what) {
    std::fprintf(stderr,
                 "[gpu-lease] ERROR: resource-leased at %s is unusable (%s). Refusing to use the GPU "
                 "without a lease; check `systemctl --user status resource-leased`.\n",
                 sock.c_str(), what.c_str());
    return kExitError;
}

// One stream-bound acquire. Returns 0 and the connection fd, kExitBusy (quietly,
// *busy_why says why) or kExitError (reported).
inline int acquire_one(const std::string& sock, int index, long wait_ms, int* out_fd, std::string* busy_why) {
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
    if (wait_ms > 0) body += ",\"wait\":\"" + std::to_string(wait_ms) + "ms\"";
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
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms + 75000);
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
                // The daemon's own idea of this GPU must agree with ours.
                const std::string visible = field(line, "CUDA_VISIBLE_DEVICES");
                if (!visible.empty() && visible != std::to_string(index)) {
                    std::fprintf(stderr,
                                 "[gpu-lease] ERROR: resource %s is configured for CUDA_VISIBLE_DEVICES=%s, "
                                 "not PCI-bus index %d. Refusing to guess which GPU it covers.\n",
                                 name.c_str(), visible.c_str(), index);
                    return fail(kExitError);
                }
                if (!buf.empty()) return fail(unusable(sock, "lease on " + name + " ended as it was granted"));
                *out_fd = fd;
                return 0;
            }
            if (field(line, "queued") == "true") {
                std::fprintf(stderr, "[gpu-lease] waiting for %s (up to %.1fs): queue position %s, held by \"%s\"\n",
                             name.c_str(), wait_ms / 1000.0, field(line, "position").c_str(),
                             field(line, "owner").c_str());
                continue;
            }
            const std::string error = field(line, "error");
            if (error == "busy") {
                *busy_why = field(line, "message");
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

// Called (briefly, from a watcher thread) before the process exits on a lost lease.
inline void set_loss_hook(std::function<void()> hook) {
    std::lock_guard<std::mutex> lock(detail::registry().mu);
    detail::registry().on_loss = std::move(hook);
}

// Never returns once a lease is lost; cheap enough for every submission.
inline void park_if_lost() {
    if (detail::lost_flag().load(std::memory_order_relaxed)) detail::park();
}

// Synchronous check for use before publishing results: does not return if any
// held lease has ended.
inline void check() {
    park_if_lost();
    int ended = -1;
    {
        std::lock_guard<std::mutex> lock(detail::registry().mu);
        for (const auto& [index, fd] : detail::registry().fds) {
            if (detail::stream_ended(fd, 0)) ended = index;
        }
    }
    if (ended >= 0) detail::lose(ended);
}

// Leases every listed physical GPU through `sock`, all or none; returns 0,
// kExitBusy or kExitError (already reported). Idempotent and thread-safe.
//
// It never waits while holding anything it could give back: it queues for one
// GPU, takes the others only if free right now, and otherwise releases them all
// and queues for the one that was busy, within one V4_GPU_LEASE_WAIT deadline.
// A process that already holds a GPU only tries further ones without waiting.
inline int acquire_on(const std::string& sock, std::vector<int> indices) {
    const long wait_s = parse_duration_s(env_or("V4_GPU_LEASE_WAIT", "5m"));
    if (wait_s < 0) {
        std::fprintf(stderr, "[gpu-lease] ERROR: V4_GPU_LEASE_WAIT is not a duration (e.g. 0, 90s, 10m, 1h)\n");
        return kExitError;
    }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    check();  // a cached lease counts only while its connection is alive

    static std::mutex acquiring;
    std::lock_guard<std::mutex> one_at_a_time(acquiring);
    detail::Registry& reg = detail::registry();
    bool holding;
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        holding = !reg.fds.empty();
        indices.erase(std::remove_if(indices.begin(), indices.end(),
                                     [&](int i) { return reg.fds.count(i) != 0; }),
                      indices.end());
    }
    if (indices.empty()) return 0;

    using clock = std::chrono::steady_clock;
    const auto deadline = clock::now() + std::chrono::seconds(wait_s);
    auto left_ms = [&] {
        return static_cast<long>(std::max<long long>(
            0, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count()));
    };
    long backoff_ms = 100;
    size_t first = 0;
    for (;;) {
        std::map<int, int> got;
        std::string why;
        size_t failed = 0;
        int rc = 0;
        for (size_t k = 0; k < indices.size(); ++k) {
            failed = (first + k) % indices.size();
            const long wait_ms = (k == 0 && !holding) ? left_ms() : 0;
            int fd = -1;
            rc = detail::acquire_one(sock, indices[failed], wait_ms, &fd, &why);
            if (rc != 0) break;
            got[indices[failed]] = fd;
        }
        if (rc == 0) {
            std::lock_guard<std::mutex> lock(reg.mu);
            for (const auto& [index, fd] : got) {
                reg.fds[index] = fd;
                detail::watch(index, fd);
                std::fprintf(stderr, "[gpu-lease] holding gpu%d until process exit\n", index);
            }
            return 0;
        }
        for (const auto& held : got) ::close(held.second);  // roll back: no partial holds
        if (rc != kExitBusy) return rc;
        if (holding || left_ms() == 0) {
            std::fprintf(stderr,
                         "[gpu-lease] ERROR: gpu%d: %s; gave up (V4_GPU_LEASE_WAIT=%lds). See `rlease status`. "
                         "If your own outer `rlease acquire` covers exactly the GPUs this process uses, run it "
                         "with V4_GPU_LEASE=off.\n",
                         indices[failed], why.c_str(), wait_s);
            return kExitBusy;
        }
        first = failed;  // next round, queue for the busy one while holding nothing
        const long jitter = static_cast<long>(::getpid() % 50);
        ::usleep(static_cast<useconds_t>(std::min(backoff_ms + jitter, left_ms())) * 1000u);
        backoff_ms = std::min(backoff_ms * 2, 2000L);
    }
}

// Discovery followed by acquire_on().
inline int acquire(std::vector<int> indices) {
    std::string sock, err;
    const int need = discover(&sock, &err);
    if (need < 0) {
        std::fprintf(stderr, "[gpu-lease] ERROR: %s\n", err.c_str());
        return kExitError;
    }
    return need == 0 ? 0 : acquire_on(sock, std::move(indices));
}

}  // namespace gpu_lease
}  // namespace v4
