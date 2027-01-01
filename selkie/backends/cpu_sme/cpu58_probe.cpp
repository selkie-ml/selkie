// Only the single-threaded --leaf subprocess installs fault handlers.
#include "cpu58_internal.h"
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <setjmp.h>
#ifdef _WIN32
#include "cpu58_win.h"
#include <fcntl.h>
#include <io.h>
#include <process.h>
#else
#include <signal.h>
#include <strings.h>
#include <unistd.h>
#endif

namespace {
ProbeRecord fault_record;
#ifdef _WIN32
volatile LONG g_armed = 0;
jmp_buf g_jmp;

LONG CALLBACK fault(EXCEPTION_POINTERS* exception) {
    if (!g_armed) return EXCEPTION_CONTINUE_SEARCH;
    switch (exception->ExceptionRecord->ExceptionCode) {
    case EXCEPTION_ILLEGAL_INSTRUCTION:
    case EXCEPTION_PRIV_INSTRUCTION:
    case EXCEPTION_ACCESS_VIOLATION:
    case EXCEPTION_IN_PAGE_ERROR:
    case EXCEPTION_FLT_DENORMAL_OPERAND:
    case EXCEPTION_FLT_DIVIDE_BY_ZERO:
    case EXCEPTION_FLT_INEXACT_RESULT:
    case EXCEPTION_FLT_INVALID_OPERATION:
    case EXCEPTION_FLT_OVERFLOW:
    case EXCEPTION_FLT_STACK_CHECK:
    case EXCEPTION_FLT_UNDERFLOW:
    case EXCEPTION_INT_DIVIDE_BY_ZERO:
    case EXCEPTION_INT_OVERFLOW:
        g_armed = 0;
        longjmp(g_jmp, 1);
    default:
        return EXCEPTION_CONTINUE_SEARCH;
    }
}
#else
alignas(64) unsigned char alternate[128 * 1024];
volatile sig_atomic_t g_armed = 0;
sigjmp_buf g_jmp;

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
#endif

bool emit(int fd, const ProbeRecord& record) noexcept {
#ifdef _WIN32
    return _write(fd, &record, sizeof(record)) == int(sizeof(record));
#else
    return write(fd, &record, sizeof(record)) == sizeof(record);
#endif
}

int run_one(LeafSpec58 leaf, int fd) noexcept {
#ifdef _WIN32
    auto handler = AddVectoredExceptionHandler(1, fault);
    if (!handler) return 120;
#else
    if (!guard()) return 120;
#endif
    fault_record = failed58(leaf);
    ProbeRecord record = fault_record;
#ifdef _WIN32
    if (setjmp(g_jmp) == 0) {
#else
    if (sigsetjmp(g_jmp, 1) == 0) {
#endif
        g_armed = 1;
        const bool ok = c58_run_leaf(record);
        g_armed = 0;
#ifdef _WIN32
        RemoveVectoredExceptionHandler(handler);
#endif
        if (ok) {
            record.status = C58_OK;
            record.passed = 1;
            record.tested_mask = leaf.bit();
            record.failed_mask = 0;
        }
    } else {
#ifdef _WIN32
        RemoveVectoredExceptionHandler(handler);
#endif
        _exit(emit(fd, fault_record) ? 2 : 120);
    }
    return emit(fd, record) ? 0 : 120;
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
#ifdef _WIN32
    int fd = 1;
    const auto compare = &_stricmp;
#else
    int fd = STDOUT_FILENO;
    const auto compare = &strcasecmp;
#endif
    const char* name = nullptr;
    bool all = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--fd") && i+1 < argc) {
            char* end;
            errno = 0;
            const auto value = strtoll(argv[++i], &end, 10);
            if (errno || end == argv[i] || *end || value < 0 || value > INT_MAX) return 1;
            fd = int(value);
        } else if (!strcmp(argv[i], "--all") && !name) all = true;
        else if (!strcmp(argv[i], "--leaf") && !all && !name && i+1 < argc) name = argv[++i];
        else return 1;
    }
#ifdef _WIN32
    // CRT text mode corrupts binary records containing 0x0a.
    if (_setmode(fd, _O_BINARY) == -1) return 120;
#endif
    for (size_t i = 0; i != kCount58; ++i) {
        const auto& leaf = kLeaves58[i];
        if (name) {
            if (!compare(leaf.name, name)) return run_one(leaf, fd);
            continue;
        }
        ProbeRecord record;
        if (!c58_spawn(argv[0], &leaf, &record, 1, 500)) {
            record = failed58(leaf);
            record.status = C58_EVERIFY;
        }
        if (!emit(fd, record)) return 120;
    }
    return name ? 1 : 0;
}
