#include "cpu58_core.h"
#include <numeric>
#include <vector>

namespace {
template<class T> struct Scratch : std::vector<T> {
    using std::vector<T>::vector;
    ~Scratch() { erase58(this->data(), this->size()*sizeof(T)); }
};

int scalar_a8(const int8_t *a, const uint8_t *q, int &sum) noexcept {
    int dot = 0;
    sum = 0;
    for (int i = 0; i < 64; ++i) {
        dot += a[i]*int((q[i/2] >> ((i%2)*4)) & 15);
        sum += a[i];
    }
    return dot;
}

struct Chunk {
    size_t first, last, begin, end;
    double cost;
    int owner;
};
struct Schedule {
    Moe &m;
    Project58 project;
    DotA8 dot;
    const size_t *routes = nullptr;
    const Chunk *jobs = nullptr;
    size_t count = 0;
    Task cleanup = nullptr;

    void range(size_t route, size_t begin, size_t end) const noexcept {
        if (m.kind != 3) return project(m,route,begin,end);
        const size_t row = route/m.top, expert = m.expert(route);
        const auto *x = static_cast<const int8_t *>(m.x)+row*m.k;
        const auto *q = static_cast<const uint8_t *>(m.codes);
        for (size_t n = begin; n < end; ++n) {
            float total = 0;
            const size_t base = (expert*m.n+n)*(m.k/64);
            for (size_t i = 0; i < m.k/64; ++i) {
                // Each group restarts both integer reductions, even for large K.
                static_assert(64*128*15 <= INT32_MAX);
                int a;
                const int d = dot(x+i*64,q+(base+i)*32,a);
                const float s = parameter58(m.scales,base+i,m.scale_format);
                const float b = m.extra ? parameter58(m.extra,base+i,m.bias_format) : 0;
                total += m.sx[row]*(s*float(d)+b*float(a));
            }
            m.out[route*m.n+n] = total;
        }
    }
    static void execute(void *ctx, int tid, int w) noexcept {
        auto &s = *static_cast<Schedule *>(ctx);
        if (!s.m.has_routes()) return;
        if (!s.jobs) {
            const auto blocks = (s.m.n+3)/4;
            for (size_t i = tid; i < s.m.m*s.m.top*blocks; i += w) {
                auto col = i%blocks*4;
                s.range(i/blocks,col,std::min(col+4,s.m.n));
            }
            return;
        }
        for (size_t j = 0; j < s.count; ++j) {
            const auto &job = s.jobs[j];
            if (job.owner != tid) continue;
#ifdef SELKIE_AMX
            if (s.cleanup) {
                c58_amx_moe_chunk(s.m,s.routes,job.first,job.last,job.begin,job.end);
                continue;
            }
#endif
            for (size_t i = job.first; i < job.last; ++i)
                s.range(s.routes[i],job.begin,job.end);
        }
    }
};
} // namespace

void ragged58(Pools &p, Moe &m, int w, bool full, int mode) {
    if (!m.has_routes()) return;
    const auto start = timestamp_ns();
    Schedule s{m,portable_range58,scalar_a8};
#if defined(SELKIE_NEON) && defined(CPU58_HAS_DOT)
    if (p.profile.usable & C58_DOT) {
        s.project = neon_range58;
        s.dot = arm_a8;
    }
#elif defined(SELKIE_X86) && defined(CPU58_HAS_VNNI)
    if (has58(p.profile.usable,C58_AVX512F|C58_AVX512BW|C58_VNNI)) s.dot = x86_a8;
#endif
    const size_t nr = m.m*m.top;
#ifdef SELKIE_AMX
    if (m.kind == 2 && amx_ready58(p,m.kind)) {
        s.cleanup = c58_amx_release;
        mode = 2;
    }
#endif
    Scratch<size_t> order(mode ? nr : 0);
    Scratch<Chunk> jobs;
    if (mode) {
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](size_t a, size_t b) {
            return m.ids[a] != m.ids[b] ? m.ids[a] < m.ids[b] : a < b;
        });
        const size_t step = s.cleanup ? 16 : mode == 1 ? m.n : 64;
        const size_t chunks = (m.n+step-1)/step;
        const size_t groups = std::min(nr,m.experts);
        jobs.reserve((s.cleanup ? std::min(nr,groups+nr/16) : groups)*chunks);
        for (size_t first = 0, last; first < nr; first = last) {
            const auto id = m.expert(order[first]);
            last = first+1;
            while (last < nr && m.expert(order[last]) == id) ++last;
            for (size_t r = first; r < last;) {
                const size_t next = s.cleanup ? std::min(last,r+16) : last;
                for (size_t col = 0; col < m.n; col += step) {
                    const auto end = std::min(col+step,m.n);
                    jobs.push_back({r,next,col,end,double(next-r)*m.k*(end-col),0});
                }
                r = next;
            }
        }
        std::sort(jobs.begin(),jobs.end(),[](const Chunk &a, const Chunk &b) {
            if (a.cost != b.cost) return a.cost > b.cost;
            return a.first != b.first ? a.first < b.first : a.begin < b.begin;
        });
        double load[CPU58_MAX_TEAM]{};
        for (auto &job : jobs) {
            job.owner = std::min_element(load,load+w)-load;
            load[job.owner] += job.cost;
        }
        erase58(load,sizeof load);
        s.routes = order.data();
        s.jobs = jobs.data();
        s.count = jobs.size();
    }
    p.select(w,full).dispatch(Schedule::execute,&s,w,s.cleanup);
    const int kernel = s.cleanup ? C58_TILE_BLOCKED :
                       m.kind == 3 ? (s.dot == scalar_a8 ? C58_SCALAR : C58_DOT_GROUPED) :
                       (s.project == portable_range58 ? C58_SCALAR : C58_VECTOR);
    record58(p,C58_MOE,kernel,m.kind == 3 ? C58_A8 : m.kind == 2 ? C58_INT_EXACT : C58_ORDERED,
             w,start,nr*m.n*(m.kind == 2 ? m.k : m.k/2)+nr*m.n*4);
}
