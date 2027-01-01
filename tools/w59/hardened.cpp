#include "../../selkie/jit/abi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

[[noreturn]] void sj_run_probe_trial_fd(int fd) noexcept;

int main(int argc, char **argv) {
    if (argc == 3 && !std::strcmp(argv[1], "--sj-probe-trial")) {
        int fd = std::atoi(argv[2]);
        if (fd < 0) return 2;
        sj_run_probe_trial_fd(fd);
    }
    if (argc != 2) return 2;
    unsigned expected;
    if (!std::strcmp(argv[1], "--expect-memfd")) expected = SJ_METHOD_MEMFD;
    else if (!std::strcmp(argv[1], "--expect-map-jit")) expected = SJ_METHOD_MAP_JIT;
    else if (!std::strcmp(argv[1], "--expect-fallback")) expected = SJ_METHOD_NONE;
    else return 2;
    // Exercise the same-executable fork+execve boundary for standalone binaries.
    setenv("SJ_PROBE_SELF_EXEC", "1", 0);
    SjProbe p{};
    int rc = sj_probe_all(&p);
    // A successful native frame requires execution and validation of return-42.
    bool valid = p.abi == SJ_ABI_VERSION && p.size == sizeof p;
    bool match = expected ? rc == SJ_OK && p.supported == 1 && p.method == expected &&
                             p.stage == SJ_STAGE_NONE && p.page_size
                          : rc == SJ_UNAVAILABLE && !p.supported && p.stage != SJ_STAGE_NONE;
    std::printf("{\"status\":%d,\"method\":%u,\"supported\":%u,\"stage\":%d,"
                "\"errno\":%d,\"kern_return\":%d,\"signal\":%d,\"page_size\":%llu,"
                "\"features\":%llu}\n", rc, p.method, p.supported, p.stage, p.error_no,
                p.kern_return, p.signal_no, (unsigned long long)p.page_size,
                (unsigned long long)p.features);
    return valid && match ? 0 : 1;
}
