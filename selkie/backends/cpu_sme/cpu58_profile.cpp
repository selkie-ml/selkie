#define CPU58_PROFILE_API CPU58_API
#include "cpu58_internal.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include "cpu58_win.h"
#include <cwchar>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <crt_externs.h>
#include <sys/sysctl.h>
#elif !defined(_WIN32)
extern char** environ;
#endif
#ifdef __linux__
#include <sched.h>
#ifdef __aarch64__
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif
#endif

uint64_t c58_now_ns() noexcept {
#ifdef _WIN32
    return win_time_ns();
#else
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
#endif
}

namespace {
bool valid(const ProbeRecord& r, LeafSpec58 leaf) noexcept {
    const bool arm_tile = (leaf.id >= SME_BASE && leaf.id <= LUTI4) || leaf.id == TIMING_SME;
    const bool amx = (leaf.id >= AMX_TILE && leaf.id <= AMX_BF16) || leaf.id == TIMING_AMX;
    if (r.magic != kMagic58 || r.version != kVersion58 || r.leaf_id != leaf.id ||
        r.passed > 1 || r.permission_errno < 0 || r.amx_tile_cfg_supported > 1 ||
        (!amx && (r.permission_errno || r.amx_tile_cfg_supported)) ||
        (!arm_tile && r.svl_bytes) || r.svl_bytes > 256 || r.svl_bytes % 16) return false;
    if (!r.passed)
        return (r.status == C58_EISA || r.status == C58_EVERIFY) &&
               r.failed_mask == leaf.bit() && !r.tested_mask;
    if (r.status || r.failed_mask || r.permission_errno || r.tested_mask != leaf.bit()) return false;
    if (arm_tile && !r.svl_bytes) return false;
    if (leaf.id >= B16F32 && leaf.id <= LUTI4 && r.svl_bytes != 64) return false;
    if (amx && !r.amx_tile_cfg_supported) return false;
    if (!leaf.bit())
        return std::isfinite(r.pair_ns) && r.pair_ns >= 0 && std::isfinite(r.zero_ns) &&
               r.zero_ns >= 0 && std::isfinite(r.penalty) && r.penalty > 0;
    return r.pair_ns == -1 && r.zero_ns == -1 && r.penalty == -1;
}

// Read through EOF, including one extra byte to detect trailing garbage.
// The same deadline also covers helpers that close stdout and then hang.
#ifdef _WIN32
bool collect(HANDLE process, HANDLE pipe, ProbeRecord* records, size_t count,
             bool single, uint64_t deadline) noexcept {
    DWORD left = DWORD(count * sizeof(*records));
    auto* dst = reinterpret_cast<char*>(records);
    bool eof = false, exited = false;
    while (c58_now_ns() < deadline) {
        if (!eof) {
            DWORD available = 0;
            if (!PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr)) {
                if (GetLastError() != ERROR_BROKEN_PIPE) return false;
                eof = true;
            } else if (available) {
                DWORD got = 0;
                if (available > left || !ReadFile(pipe, dst, available, &got, nullptr) || !got)
                    return false;
                dst += got;
                left -= got;
                continue;
            }
        }
        if (exited && eof) {
            DWORD code;
            return !left && GetExitCodeProcess(process, &code) &&
                   (code == 0 || (single && code == 2 && !records->passed &&
                                  records->status == C58_EISA));
        }
        if (exited) Sleep(1);
        else {
            const auto status = WaitForSingleObject(process, 1);
            if (status == WAIT_FAILED) return false;
            exited = status == WAIT_OBJECT_0;
        }
    }
    return false;
}

struct Handle {
    HANDLE value = nullptr;
    void close() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
        value = nullptr;
    }
    ~Handle() { close(); }
};

bool spawn_windows(const char* path, const LeafSpec58* leaf, ProbeRecord* records,
                   size_t count, uint32_t timeout_ms) noexcept {
    // CPython passes UTF-8. The nested helper's CRT argv[0] may use an ANSI
    // code page, so get its executable path from the loader instead.
    wchar_t exe[32768], cmd[32768], name[64]{};
    if (leaf) {
        const DWORD n = GetModuleFileNameW(nullptr, exe, 32768);
        if (!n || n >= 32768 || !MultiByteToWideChar(CP_UTF8, 0, leaf->name, -1, name, 64))
            return false;
    } else if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, exe, 32768))
        return false;
    if (std::wcschr(exe, L'"') ||
        std::swprintf(cmd, 32768, L"\"%ls\" %ls%ls", exe, leaf ? L"--leaf " : L"--all", name) < 0)
        return false;

    Handle read, write, job;
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    if (!CreatePipe(&read.value, &write.value, &sa, 0) ||
        !SetHandleInformation(read.value, HANDLE_FLAG_INHERIT, 0)) return false;
    // Only stdout is inherited, even if the embedding process has other
    // inheritable handles. In particular a leaf must not retain the outer pipe.
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdOutput = write.value;
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    auto attrs = static_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(std::malloc(bytes));
    if (!attrs || !InitializeProcThreadAttributeList(attrs, 1, 0, &bytes)) {
        std::free(attrs);
        return false;
    }
    startup.lpAttributeList = attrs;
    PROCESS_INFORMATION pi{};
    const bool created = UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            &write.value, sizeof(HANDLE), nullptr, nullptr) &&
        CreateProcessW(exe, cmd, nullptr, nullptr, TRUE,
                       EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | CREATE_SUSPENDED,
                       nullptr, nullptr, &startup.StartupInfo, &pi);
    DeleteProcThreadAttributeList(attrs);
    std::free(attrs);
    if (!created) return false;
    write.close();
    Handle process{pi.hProcess}, thread{pi.hThread};
    // Assign before resuming so a timeout cannot orphan an active leaf.
    bool ready = true;
    if (!leaf) {
        job.value = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        ready = job.value && SetInformationJobObject(job.value, JobObjectExtendedLimitInformation,
                     &limits, sizeof(limits)) && AssignProcessToJobObject(job.value, pi.hProcess);
    }
    if (ready && ResumeThread(pi.hThread) != DWORD(-1) &&
        collect(pi.hProcess, read.value, records, count, leaf != nullptr,
                c58_now_ns() + uint64_t(timeout_ms) * 1000000)) return true;
    const bool terminated_job = job.value && ready && TerminateJobObject(job.value, 120);
    if (!terminated_job && !TerminateProcess(pi.hProcess, 120)) return false;
    constexpr DWORD cleanup_ms = 2000;
    const auto start = GetTickCount64();
    if (WaitForSingleObject(pi.hProcess, cleanup_ms) != WAIT_OBJECT_0) return false;
    if (terminated_job) {
        // The last leaf can briefly keep a temporary .exe mapped after
        // its parent exits. Drain the job before returning to Python.
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting{};
        while (GetTickCount64() - start < cleanup_ms &&
               QueryInformationJobObject(job.value, JobObjectBasicAccountingInformation,
                                         &accounting, sizeof(accounting), nullptr) &&
               accounting.ActiveProcesses) Sleep(1);
    }
    return false;
}
#else
bool collect(pid_t pid, int fd, ProbeRecord* records, size_t count,
             bool single, uint64_t deadline) noexcept {
    size_t left = count * sizeof(*records);
    auto* dst = reinterpret_cast<char*>(records);
    bool eof = false;
    while (true) {
        const auto now = c58_now_ns();
        if (now >= deadline) break;
        if (eof) {
            int status;
            const pid_t result = waitpid(pid, &status, WNOHANG);
            if (result == pid)
                return !left && WIFEXITED(status) && (WEXITSTATUS(status) == 0 ||
                       (single && WEXITSTATUS(status) == 2 && !records->passed &&
                        records->status == C58_EISA));
            if (result < 0 && errno != EINTR) return false;
            poll(nullptr, 0, 1);
            continue;
        }
        pollfd pfd{fd, POLLIN, 0};
        int ms = int(std::min<uint64_t>(10000, (deadline - now + 999999) / 1000000));
        const int ready = poll(&pfd, 1, ms);
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0) break;
        char extra;
        const ssize_t n = read(fd, left ? dst : &extra, left ? left : 1);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 || size_t(n) > left) break;
        eof = !n;
        dst += n;
        left -= n;
    }
    // The outer helper owns a private process group including its active leaf.
    kill(single ? pid : -pid, SIGKILL);
    while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    return false;
}
#endif

#ifdef __linux__
bool cpu_file(int id, const char* key, char* value, size_t bytes) noexcept {
    char path[192];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", id, key);
    FILE* file = fopen(path, "re");
    if (!file) return false;
    const bool ok = fgets(value, int(bytes), file) != nullptr;
    fclose(file);
    return ok;
}

int number(int id, const char* key, int fallback) noexcept {
    char buf[64];
    return cpu_file(id, key, buf, sizeof(buf)) ? atoi(buf) : fallback;
}

uint32_t list_size(const char* s) noexcept {
    uint32_t n = 0;
    while (*s >= '0' && *s <= '9') {
        char* end;
        const auto lo = strtoul(s, &end, 10);
        const auto hi = *end == '-' ? strtoul(end + 1, &end, 10) : lo;
        if (hi < lo || hi - lo >= CPU58_MAX_IDS) return 0;
        n += hi - lo + 1;
        if (*end != ',') break;
        s = end + 1;
    }
    return n;
}

void caches(CpuTier& t, int id) noexcept {
    for (int i = 0; i < 16; ++i) {
        char key[96], value[4096];
        auto read_key = [&](const char* name) {
            snprintf(key, sizeof(key), "cache/index%d/%s", i, name);
            return cpu_file(id, key, value, sizeof(value));
        };
        if (!read_key("level")) continue;
        const int level = atoi(value);
        if ((level != 1 && level != 2) || !read_key("type") ||
            !strncmp(value, "Instruction", 11) || !read_key("size")) continue;
        char* end;
        uint32_t kib = strtoul(value, &end, 10);
        if (*end == 'M') kib *= 1024;
        if (level == 1) t.l1d_kib = kib;
        else {
            t.l2_kib = kib;
            if (read_key("shared_cpu_list")) {
                const auto threads = list_size(value);
                const auto smt = read_key("topology/thread_siblings_list") ? list_size(value) : 1;
                t.per_cluster = std::min(t.cores, threads / std::max(1u, smt));
            }
        }
    }
}

void linux_topology(CpuIsaProfile& p) noexcept {
    cpu_set_t set[16]{};
    if (sched_getaffinity(0, sizeof(set), set)) return;
    auto& tier = p.tier[0];
    tier.flags = C58_PINNABLE;
    tier.tag = C58_FAST;
    int package[CPU58_MAX_IDS], core[CPU58_MAX_IDS], siblings[CPU58_MAX_IDS];
    uint32_t extra = 0;
    for (int id = 0; id < int(sizeof(set)*8) && tier.cores < CPU58_MAX_IDS; ++id) {
        if (!CPU_ISSET_S(id, sizeof(set), set)) continue;
        char list[4096];
        const bool have_list = cpu_file(id, "topology/thread_siblings_list", list, sizeof(list));
        if (have_list && list_size(list) > 1) tier.flags |= C58_SMT;
        const int pkg = number(id, "topology/physical_package_id", -1);
        int cid = number(id, "topology/core_id", -1);
        if (cid < 0 || pkg < 0) cid = have_list ? atoi(list) : id;
        uint32_t j = 0;
        while (j < tier.cores && (package[j] != pkg || core[j] != cid)) ++j;
        if (j < tier.cores) {
            tier.flags |= C58_SMT;
            if (extra < CPU58_MAX_IDS) siblings[extra++] = id;
        } else {
            package[j] = pkg;
            core[j] = cid;
            p.cpu_ids[tier.cores++] = id;
        }
    }
    if (!tier.cores) return;
    p.ntier = p.hard_affinity = 1;
    extra = std::min(extra, CPU58_MAX_IDS - tier.cores);
    std::copy_n(siblings, extra, p.cpu_ids + tier.cores);
    p.allowed = tier.nids = tier.cores + extra;
    caches(tier, p.cpu_ids[0]);
}
#endif

#ifdef __APPLE__
uint32_t sys_value(const char* name, uint32_t fallback = 0) noexcept {
    uint64_t n = 0;
    size_t length = sizeof(n);
    return sysctlbyname(name, &n, &length, nullptr, 0) ? fallback : uint32_t(n);
}

void darwin_topology(CpuIsaProfile& p) noexcept {
    p.ncpu = std::max(1u, sys_value("hw.logicalcpu", p.ncpu));
    p.allowed = std::min(p.ncpu, CPU58_MAX_IDS);
    const auto levels = std::clamp(sys_value("hw.nperflevels"), 1u, CPU58_MAX_TIERS);
    uint32_t offset = 0;
    for (uint32_t i = 0; i < levels && offset < p.allowed; ++i) {
        auto field = [i](const char* key, uint32_t fallback = 0) {
            char path[96];
            snprintf(path, sizeof(path), "hw.perflevel%u.%s", i, key);
            return sys_value(path, fallback);
        };
        const auto cores = field("physicalcpu", levels == 1 ? sys_value("hw.physicalcpu") : 0);
        const auto ids = i+1 == levels ? p.allowed-offset :
                         std::min(field("logicalcpu", cores), p.allowed-offset);
        if (!ids) continue;
        auto& t = p.tier[p.ntier++];
        t = {i ? C58_OTHER : C58_FAST, cores ? std::min(cores, ids) : ids,
             field("cpusperl2"), field("l1dcachesize") / 1024, field("l2cachesize") / 1024,
             offset, ids, C58_INFERRED};
        if (ids > t.cores) t.flags |= C58_SMT;
        offset += ids;
    }
    for (uint32_t i = 0; i < p.allowed; ++i) p.cpu_ids[i] = i;
}
#endif

#ifdef _WIN32
void windows_topology(CpuIsaProfile& p) noexcept {
    p.ncpu = std::max(1u, uint32_t(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)));
    WORD groups[64], count = 64;
    const auto process = GetCurrentProcess();
    DWORD_PTR mask = 0, system = 0;
    if (!GetProcessGroupAffinity(process, &count, groups) || !count) return;
    if (count == 1 && (!GetProcessAffinityMask(process, &mask, &system) || !mask)) return;
    for (WORD i = 0; i < count; ++i) {
        const auto active = GetActiveProcessorCount(groups[i]);
        for (DWORD j = 0; j < active && p.allowed < CPU58_MAX_IDS; ++j) {
            if (count == 1 && !(mask & (DWORD_PTR(1) << j))) continue;
            p.cpu_ids[p.allowed++] = 64 * groups[i] + int(j);
        }
    }
    if (!p.allowed) return;
    p.ntier = p.hard_affinity = 1;
    p.tier[0] = {C58_FAST, p.allowed, 0, 0, 0, 0, p.allowed, C58_INFERRED | C58_PINNABLE};
}
#endif

void topology(CpuIsaProfile& p) noexcept {
#ifdef _WIN32
    windows_topology(p);
    const auto online = p.ncpu;
#else
    p.ncpu = std::max(1L, sysconf(_SC_NPROCESSORS_CONF));
#ifdef __linux__
    linux_topology(p);
#elif defined(__APPLE__)
    darwin_topology(p);
#endif
    const auto online = p.allowed ? p.allowed : uint32_t(std::max(1L, sysconf(_SC_NPROCESSORS_ONLN)));
#endif
    if (!p.allowed) {
        p.allowed = std::min(CPU58_MAX_IDS, online);
        for (uint32_t i = 0; i < p.allowed; ++i) p.cpu_ids[i] = i;
        p.ntier = 1;
        p.tier[0] = {C58_UNKNOWN, p.allowed, 0, 0, 0, 0, p.allowed, C58_INFERRED};
    }
    p.wide_cap = std::min({CPU58_MAX_TEAM, p.allowed, p.ncpu > 4 ? p.ncpu - 4 : 1u});
    p.fast_cap = std::min(p.wide_cap, p.tier[0].cores ? p.tier[0].cores : p.wide_cap);
}
}

bool c58_spawn(const char* path, const LeafSpec58* leaf, ProbeRecord* records,
               size_t count, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
    if (!spawn_windows(path, leaf, records, count, timeout_ms)) return false;
#else
    int fds[2];
#ifdef __linux__
    if (pipe2(fds, O_CLOEXEC)) return false;
#else
    if (pipe(fds)) return false;
    for (int fd : fds) fcntl(fd, F_SETFD, FD_CLOEXEC);
#endif
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attr;
    pid_t pid;
    int rc = posix_spawn_file_actions_init(&actions);
    if (!rc) {
        rc = posix_spawn_file_actions_addclose(&actions, fds[0]);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
        if (!rc && fds[1] != STDOUT_FILENO)
            rc = posix_spawn_file_actions_addclose(&actions, fds[1]);
        if (!rc && !(rc = posix_spawnattr_init(&attr))) {
            if (!leaf) {
                rc = posix_spawnattr_setpgroup(&attr, 0);
                if (!rc) rc = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
            }
            char* args[] = {const_cast<char*>(path), const_cast<char*>(leaf ? "--leaf" : "--all"),
                            leaf ? const_cast<char*>(leaf->name) : nullptr, nullptr};
#ifdef __APPLE__
            char** env = *_NSGetEnviron();
#else
            char** env = environ;
#endif
            if (!rc) rc = posix_spawn(&pid, path, &actions, &attr, args, env);
            posix_spawnattr_destroy(&attr);
        }
        posix_spawn_file_actions_destroy(&actions);
    }
    close(fds[1]);
    const bool ok = !rc && collect(pid, fds[0], records, count, leaf != nullptr,
                                   c58_now_ns() + uint64_t(timeout_ms) * 1000000);
    close(fds[0]);
    if (!ok) return false;
#endif
    for (size_t i = 0; i < count; ++i)
        if (!valid(records[i], leaf ? *leaf : kLeaves58[i])) return false;
    return true;
}

#if !defined(__x86_64__)
uint64_t c58_reported() noexcept {
    uint64_t mask = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const struct { const char* key; uint64_t bit; } features[] = {
        {"hw.optional.neon", C58_NEON}, {"hw.optional.arm.FEAT_DotProd", C58_DOT},
        {"hw.optional.arm.FEAT_I8MM", C58_I8MM}, {"hw.optional.arm.FEAT_BF16", C58_ARM_BF16},
        {"hw.optional.arm.FEAT_FP16", C58_ARM_FP16}, {"hw.optional.arm.FEAT_SME", C58_SME_BASE},
        {"hw.optional.arm.FEAT_SME2", C58_SME2}, {"hw.optional.arm.FEAT_LUT", C58_FEAT_LUT},
        {"hw.optional.arm.FEAT_SME_LUTv2", C58_LUTV2},
        {"hw.optional.arm.FEAT_SME_B16F32", C58_B16F32},
        {"hw.optional.arm.FEAT_SME_F16F32", C58_F16F32},
        {"hw.optional.arm.FEAT_SME_I8I32", C58_I8I32},
        {"hw.optional.arm.FEAT_SME_B16B16", C58_B16B16},
        {"hw.optional.arm.FEAT_SME_F16F16", C58_F16F16}
    };
    for (auto feature : features) if (sys_value(feature.key)) mask |= feature.bit;
#elif defined(__linux__) && defined(__aarch64__)
    const auto a = getauxval(AT_HWCAP), b = getauxval(AT_HWCAP2);
    if (a & HWCAP_ASIMD) mask |= C58_NEON;
    if (a & HWCAP_ASIMDDP) mask |= C58_DOT;
    if (a & HWCAP_ASIMDHP) mask |= C58_ARM_FP16;
    // Linux UAPI bit positions also work with headers predating SME2.
    const struct { unsigned shift; uint64_t bit; } features[] = {
        {13, C58_I8MM}, {14, C58_ARM_BF16}, {23, C58_SME_BASE}, {26, C58_I8I32},
        {27, C58_F16F32}, {28, C58_B16F32}, {37, C58_SME2}, {41, C58_B16B16},
        {42, C58_F16F16}, {49, C58_FEAT_LUT}, {57, C58_LUTV2}
    };
    for (auto feature : features) if (b & (1UL << feature.shift)) mask |= feature.bit;
#endif
    return mask;
}
#endif

void c58_resolve(CpuIsaProfile& p, bool parent_permission) noexcept {
    auto& mask = p.usable;
    mask = p.built & p.tested;
    p.tile = C58_NO_TILE;
    if (!(mask & C58_NEON)) mask &= ~(C58_DOT | C58_I8MM | C58_ARM_BF16 | C58_ARM_FP16);
    if (!(mask & C58_SME_BASE)) mask &= ~C58_SME2;
    if (!(mask & C58_SME2)) mask &= ~(C58_LUTI2 | C58_LUTI4 | C58_B16B16 | C58_F16F16);
    if ((mask & C58_SME_BASE) && p.svl_bytes == 64) p.tile = C58_SME;
    else mask &= ~(C58_B16F32 | C58_F16F32 | C58_I8I32 | C58_B16B16 | C58_F16F16 |
                   C58_LUTI2 | C58_LUTI4);
    if (!(mask & C58_AVX512F))
        mask &= ~(C58_AVX512BW | C58_AVX512VL | C58_AVX512DQ | C58_AVX512FP16 |
                  C58_VNNI | C58_X86_BF16 | C58_VBMI);
    if (parent_permission && (mask & C58_AMX_TILE) && p.amx_tile_cfg_supported)
        p.tile = C58_AMX;
    else {
        p.amx_tile_cfg_supported = 0;
        mask &= ~(C58_AMX_TILE | C58_AMX_BF16 | C58_AMX_INT8);
    }
}

extern "C" CPU58_API int32_t cpu58_profile_timeout(CpuIsaProfile* dst, uint32_t bytes, const char* path,
                                         Cpu58ProbeInfo* info, uint32_t timeout_ms) noexcept {
    if (!dst || !timeout_ms) return C58_EINVAL;
    if (bytes < sizeof(*dst)) return C58_ESPACE;
    Cpu58ProbeInfo local{};
    if (!info) info = &local;
    *info = {};
    auto& p = *dst;
    p = {};
    p.abi = CPU58_ABI;
    p.size = sizeof(p);
    p.penalty = p.pair_ns = p.zero_ns = p.cross_ns = -1;
    for (auto& ns : p.sync_ns) ns = -1;
    p.sync_ns[1] = 0;
#ifdef __aarch64__
    p.arch = C58_ARM64;
#elif defined(__x86_64__)
    p.arch = C58_X64;
#endif
    topology(p);
    for (size_t i = 0; i != kCount58; ++i) p.built |= kLeaves58[i].bit();
    p.reported = c58_reported();
#ifdef CPU58_HAS_SME2_ASM
    info->inspection_passed = 1;
#endif
    if (!path || !*path) return C58_OK;
    ProbeRecord records[kCount58 + 1]{};
    if (!c58_spawn(path, nullptr, records, kCount58, timeout_ms))
        return info->status = C58_EFORK;
    for (size_t i = 0; i != kCount58; ++i) {
        const auto& r = records[i];
        info->failed_mask |= r.failed_mask;
        if (r.permission_errno) info->permission_errno = r.permission_errno;
        if (r.status == C58_EVERIFY || (r.status != C58_OK && r.status != C58_EISA)) {
            info->status = C58_EVERIFY;
            continue;
        }
        if (!r.passed) continue;
        p.tested |= r.tested_mask;
        if (r.leaf_id == SME_BASE) p.svl_bytes = r.svl_bytes;
        if (r.leaf_id == AMX_TILE) p.amx_tile_cfg_supported = r.amx_tile_cfg_supported;
        if (r.leaf_id == TIMING_SME || r.leaf_id == TIMING_AMX) {
            p.pair_ns = r.pair_ns;
            p.zero_ns = r.zero_ns;
            p.penalty = r.penalty;
        }
    }
#if defined(__linux__) && defined(__aarch64__)
    if (p.tested & C58_SME_BASE) {
        // Linux tracks SME SVL per thread and resets it on execve; validate parent SVL.
        constexpr int pr_sme_get_vl = 64;
        const int vl = prctl(pr_sme_get_vl, 0L, 0L, 0L, 0L);
        p.svl_bytes = vl >= 0 ? static_cast<uint32_t>(vl) & 0xffffu : 0u;
    }
#endif
    bool permission = false;
#if (defined(__linux__) || defined(_WIN32)) && defined(__x86_64__)
    if ((p.reported | p.tested) & C58_AMX_TILE) {
        int error = 0;
        permission = c58_x86_request_amx_perm(&error);
        if (!permission) info->permission_errno = error;
    }
#endif
    c58_resolve(p, permission);
    return C58_OK;
}

extern "C" CPU58_API int32_t cpu58_profile_detailed(CpuIsaProfile* dst, uint32_t bytes, const char* path,
                                          Cpu58ProbeInfo* info) noexcept {
    return cpu58_profile_timeout(dst, bytes, path, info, 10000);
}

extern "C" CPU58_API int32_t cpu58_profile(CpuIsaProfile* dst, uint32_t bytes, const char* path) noexcept {
    return cpu58_profile_detailed(dst, bytes, path, nullptr);
}
