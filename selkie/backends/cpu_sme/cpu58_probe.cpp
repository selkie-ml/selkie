// Only the single-threaded --leaf subprocess installs signal handlers.
#include "cpu58_internal.h"
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <setjmp.h>
#include <signal.h>
#include <strings.h>
#include <unistd.h>

namespace {
alignas(64) unsigned char alternate[128 * 1024];
volatile sig_atomic_t g_armed = 0;
sigjmp_buf g_jmp;
ProbeRecord fault_record;

void fault(int sig, siginfo_t*, void*) noexcept {
    if (!g_armed) _exit(120);
    g_armed = 0;
    siglongjmp(g_jmp, sig);
}

bool guard() noexcept {
    sigset_t mask;
    sigfillset(&mask);
    if (sigprocmask(SIG_SETMASK, &mask, nullptr)) return false;
    stack_t stack{};
    stack.ss_sp = alternate;
    stack.ss_size = sizeof(alternate);
    if (sigaltstack(&stack, nullptr)) return false;
    struct sigaction action{};
    action.sa_sigaction = fault;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    action.sa_mask = mask;
    const int signals[] = {SIGILL, SIGSEGV, SIGBUS, SIGFPE};
    for (int sig : signals) {
        if (sigaction(sig, &action, nullptr)) return false;
        sigdelset(&mask, sig);
    }
    return sigprocmask(SIG_SETMASK, &mask, nullptr) == 0;
}

int run_one(LeafSpec58 leaf, int fd) noexcept {
    if (!guard()) return 120;
    fault_record = failed58(leaf);
    ProbeRecord record = fault_record;
    if (sigsetjmp(g_jmp, 1) == 0) {
        g_armed = 1;
        const bool ok = c58_run_leaf(record);
        g_armed = 0;
        if (ok) {
            record.status = C58_OK;
            record.passed = 1;
            record.tested_mask = leaf.bit();
            record.failed_mask = 0;
        }
    } else {
        const auto written = write(fd, &fault_record, sizeof(fault_record));
        _exit(written == sizeof(fault_record) ? 2 : 120);
    }
    return write(fd, &record, sizeof(record)) == sizeof(record) ? 0 : 120;
}
}

double c58_median_ns(void (*fn)(uint32_t), uint32_t reps) noexcept {
    double samples[9];
    fn(reps);
    for (int i = 0; i < 9; ++i) {
        const auto start = c58_now_ns();
        fn(reps);
        const double elapsed = double(c58_now_ns() - start) / reps;
        int j = i;
        while (j && samples[j-1] > elapsed) {
            samples[j] = samples[j-1];
            --j;
        }
        samples[j] = elapsed;
    }
    return samples[4];
}

#if !defined(__aarch64__) && !defined(__x86_64__)
bool c58_run_leaf(ProbeRecord&) noexcept { return false; }
#endif

int main(int argc, char** argv) {
    int fd = STDOUT_FILENO;
    const char* name = nullptr;
    bool all = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--fd") && i+1 < argc) {
            char* end;
            const long value = strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end || value < 0 || value > INT_MAX) return 1;
            fd = int(value);
        } else if (!strcmp(argv[i], "--all") && !name) all = true;
        else if (!strcmp(argv[i], "--leaf") && !all && !name && i+1 < argc) name = argv[++i];
        else return 1;
    }
    for (size_t i = 0; i != kCount58; ++i) {
        const auto& leaf = kLeaves58[i];
        if (name) {
            if (!strcasecmp(leaf.name, name)) return run_one(leaf, fd);
            continue;
        }
        ProbeRecord record;
        if (!c58_spawn(argv[0], &leaf, &record, 1, 500)) {
            record = failed58(leaf);
            record.status = C58_EVERIFY;
        }
        if (write(fd, &record, sizeof(record)) != sizeof(record)) return 120;
    }
    return name ? 1 : 0;
}
