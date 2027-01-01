#include "arena.hpp"
#include <atomic>
#include <csignal>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <cstdlib>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {
const pid_t g_owner_pid = getpid();
std::atomic<bool> g_forked_stale{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void atfork_child() {
    g_forked_stale.store(true, std::memory_order_release);
}
const int registered = pthread_atfork(nullptr, nullptr, atfork_child);

bool channel(int *fds) noexcept {
#ifdef __linux__
    return pipe2(fds, O_CLOEXEC) == 0;
#else
    if (pipe(fds)) return false;
    if (!fcntl(fds[0], F_SETFD, FD_CLOEXEC) && !fcntl(fds[1], F_SETFD, FD_CLOEXEC))
        return true;
    int error = errno;
    close(fds[0]);
    close(fds[1]);
    errno = error;
    return false;
#endif
}

void trial(SjProbe &p, int policy) noexcept {
#if defined(__aarch64__)
    constexpr uint32_t code[] = {0xd503245f, 0x52800540, 0xd65f03c0};
#elif defined(__x86_64__)
    constexpr uint8_t code[] = {0xf3, 0x0f, 0x1e, 0xfa, 0xb8, 42, 0, 0, 0, 0xc3};
#else
    constexpr uint8_t code[] = {0};
#endif
    sj::Arena arena;
    if (!arena.create_with_policy(p, policy)) return;
    p.stage = SJ_STAGE_WRITE;
    if (!arena.write(0, code, sizeof code)) {
        p.error_no = EBUSY;
        return;
    }
    p.stage = SJ_STAGE_ICACHE;
    arena.synchronize(0, sizeof code);
#if defined(__aarch64__)
    asm volatile("isb" ::: "memory");
#endif
    p.stage = SJ_STAGE_EXECUTE;
    if (reinterpret_cast<SjKernel>(arena.rx)(nullptr) != 42) {
        p.error_no = EIO;
        return;
    }
    p.stage = SJ_STAGE_NONE;
    p.supported = 1;
}

[[noreturn]] void write_and_exit(int fd, const SjProbe &p, int fault) noexcept {
    auto *data = reinterpret_cast<const char *>(&p);
    size_t left = sizeof p;
#ifdef SJ_ENABLE_TEST_HOOKS
    if (fault == 5) --left;
    if (fault == 6) ++const_cast<SjProbe &>(p).abi;
#else
    (void)fault;
#endif
    while (left) {
        ssize_t n = write(fd, data, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) _exit(1);
        data += n;
        left -= n;
    }
    _exit(0);
}

[[noreturn]] void child(int fd, SjProbe p, int policy, int fault) noexcept {
    const rlimit zero{0, 0};
    if (setrlimit(RLIMIT_CORE, &zero)) {
        p.stage = SJ_STAGE_CREATE;
        p.error_no = errno;
    } else {
#ifdef SJ_ENABLE_TEST_HOOKS
        if (fault == 1) kill(getpid(), SIGKILL);
        if (fault == 2) for (;;) pause();
        if (fault == 3) _exit(0);
        if (fault == 4) policy = 2;
#endif
        trial(p, policy);
    }
    write_and_exit(fd, p, fault);
}

bool self_exe_path(char *buf, size_t cap) noexcept {
#if defined(__linux__)
    ssize_t n = readlink("/proc/self/exe", buf, cap - 1);
    if (n <= 0 || size_t(n) >= cap) return false;
    buf[n] = '\0';
    return true;
#elif defined(__APPLE__)
    uint32_t sz = uint32_t(cap);
    return _NSGetExecutablePath(buf, &sz) == 0;
#else
    (void)buf; (void)cap;
    return false;
#endif
}

#if defined(__APPLE__)
#include <crt_externs.h>
#endif

int64_t millis() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

int supervise(pid_t pid, int fd, SjProbe &out) noexcept {
    const auto deadline = millis() + 5000;
    SjProbe frame{};
    size_t received = 0;
    bool eof = false;
    int status = 0, error = 0;
    for (;;) {
        const auto remaining = deadline - millis();
        if (remaining <= 0) {
            error = ETIMEDOUT;
            break;
        }
        if (eof) {
            pid_t done = waitpid(pid, &status, WNOHANG);
            if (done == pid) break;
            if (done < 0 && errno != EINTR) {
                out.error_no = errno;
                return SJ_UNAVAILABLE;
            }
            poll(nullptr, 0, 1);
            continue;
        }
        pollfd event{fd, POLLIN, 0};
        int ready = poll(&event, 1, int(remaining));
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0) { error = errno; break; }
        char extra;
        bool full = received == sizeof frame;
        auto *dst = full ? &extra : reinterpret_cast<char *>(&frame) + received;
        ssize_t n = read(fd, dst, full ? 1 : sizeof frame - received);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 || (full && n)) { error = n < 0 ? errno : EPROTO; break; }
        if (!n) eof = true;
        received += n;
    }
    if (error) {
        kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        out.error_no = error;
        if (error == ETIMEDOUT) out.stage = SJ_STAGE_TIMEOUT;
        return SJ_UNAVAILABLE;
    }
    if (WIFSIGNALED(status)) {
        out.signal_no = WTERMSIG(status);
        out.stage = SJ_STAGE_EXECUTE;
        return SJ_UNAVAILABLE;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) || received != sizeof frame ||
        frame.abi != SJ_ABI_VERSION || frame.size != sizeof frame ||
        frame.method != out.method || frame.supported > 1 ||
        (frame.supported && frame.stage != SJ_STAGE_NONE)) {
        out.error_no = EPROTO;
        return SJ_UNAVAILABLE;
    }
    out = frame;
    return frame.supported == 1 ? SJ_OK : SJ_UNAVAILABLE;
}
} // namespace

int sj_check_process_valid() noexcept {
    return g_forked_stale.load(std::memory_order_acquire) || getpid() != g_owner_pid
        ? SJ_STALE : SJ_OK;
}

[[noreturn]] void sj_run_probe_trial_fd(int fd) noexcept {
    SjProbe p = sj::environment();
    p.stage = SJ_STAGE_PROTOCOL;
    int policy = sj::memory_policy();
    int fault = 0;
#ifdef SJ_ENABLE_TEST_HOOKS
    if (auto value = std::getenv("SJ_TEST_TRIAL")) fault = std::atoi(value);
#endif
    child(fd, p, policy, fault);
}

int32_t sj_probe_all(SjProbe *out) try {
    if (sj_check_process_valid() != SJ_OK) return SJ_STALE;
    if (!out) return SJ_INVALID;
    *out = sj::environment();
    out->stage = SJ_STAGE_PROTOCOL;
    if (registered) {
        out->error_no = registered;
        return SJ_UNAVAILABLE;
    }
    int policy = sj::memory_policy();
    int fault = 0;
#ifdef SJ_ENABLE_TEST_HOOKS
    if (auto value = std::getenv("SJ_TEST_TRIAL")) fault = std::atoi(value);
#endif
    bool use_exec = false;
    char exe[4096];
    if (auto flag = std::getenv("SJ_PROBE_SELF_EXEC")) {
        if (flag[0] == '1' && flag[1] == '\0' && self_exe_path(exe, sizeof exe))
            use_exec = true;
    }
    int fds[2];
    if (!channel(fds)) {
        out->error_no = errno;
        return SJ_UNAVAILABLE;
    }
    char *const argv[] = {exe, const_cast<char *>("--sj-probe-trial"),
                          const_cast<char *>("3"), nullptr};
    char *const *envp =
#if defined(__APPLE__)
        *_NSGetEnviron();
#else
        ::environ;
#endif
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        if (use_exec) {
            if (fds[1] != 3 && dup2(fds[1], 3) != 3) _exit(127);
            if (fds[1] == 3) {
                int fl = fcntl(3, F_GETFD);
                if (fl < 0 || fcntl(3, F_SETFD, fl & ~FD_CLOEXEC) < 0) _exit(127);
            }
            if (fds[1] != 3) close(fds[1]);
            execve(exe, argv, envp);
            const char msg[] = "execve failed\n";
            ssize_t ignored = write(2, msg, sizeof(msg) - 1);
            (void)ignored;
            _exit(127);
        }
        child(fds[1], *out, policy, fault);
    }
    int error = errno;
    close(fds[1]);
    int rc = SJ_UNAVAILABLE;
    if (pid < 0) out->error_no = error;
    else rc = supervise(pid, fds[0], *out);
    close(fds[0]);
    return rc;
} catch (...) {
    return SJ_INTERNAL;
}
