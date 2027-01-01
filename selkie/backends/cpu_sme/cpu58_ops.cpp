#include "cpu58_core.h"
#include <limits>
#include <numbers>
#ifdef SELKIE_NEON
#include <arm_neon.h>
#endif

namespace decode58 {
double Input::at(size_t i) const noexcept {
    switch (format) {
    case 'f': return static_cast<const float *>(data)[i];
    case 'd': return static_cast<const double *>(data)[i];
    case 'i': return static_cast<const int32_t *>(data)[i];
    default: return double(static_cast<const int64_t *>(data)[i]);
    }
}

template<class T, class U>
static double dot(const T *x, const U *y, size_t width) noexcept {
    size_t i = 0;
    double sum = 0;
#ifdef SELKIE_NEON
    auto load = [](auto p) {
        if constexpr (sizeof(*p) == 4) return vcvt_f64_f32(vld1_f32(p));
        else return vld1q_f64(p);
    };
    float64x2_t a = vdupq_n_f64(0), b = a;
    for (; i+4 <= width; i += 4) {
        a = vaddq_f64(a,vmulq_f64(load(x+i),load(y+i)));
        b = vaddq_f64(b,vmulq_f64(load(x+i+2),load(y+i+2)));
    }
    sum = vaddvq_f64(vaddq_f64(a,b));
#endif
    for (; i < width; ++i) sum += double(x[i])*y[i];
    return sum;
}

template<class T>
static void run(const Norm &j, int tid, int w) noexcept {
    const auto d = j.a.width;
    for (size_t row = tid; row < j.a.rows; row += w) {
        auto x = static_cast<const T *>(j.a.x)+row*d;
        auto y = static_cast<T *>(j.a.out)+row*d;
        double mean = 0, sq = 0;
        if (j.center) {
            for (size_t i = 0; i < d; ++i) mean += x[i];
            mean /= d;
            for (size_t i = 0; i < d; ++i) sq += (x[i]-mean)*(x[i]-mean);
        } else sq = dot(x,x,d);
        const double inv = 1/std::sqrt(sq/d+j.eps);
        for (size_t i = 0; i < d; ++i)
            y[i] = T((x[i]-mean)*inv*(j.weight.data ? j.weight.at(i)+j.offset : 1.));
    }
}

template<class T>
static void run(const Rope &j, int tid, int w) noexcept {
    const size_t n = j.dim/2, d = j.a.width;
    for (size_t row = tid; row < j.a.rows; row += w) {
        auto x = static_cast<const T *>(j.a.x)+row*d;
        auto y = static_cast<T *>(j.a.out)+row*d;
        const double pos = j.pos.at(row/j.heads%j.time);
        for (size_t i = 0; i < n; ++i) {
            const double angle = pos*j.freq.at(i);
            const double c = j.amp*std::cos(angle), s = j.amp*std::sin(angle);
            const double a = x[j.paired ? 2*i : i], b = x[j.paired ? 2*i+1 : i+n];
            y[j.interleaved ? 2*i : i] = T(a*c-b*s);
            y[j.interleaved ? 2*i+1 : n+i] = T(a*s+b*c);
        }
        std::copy(x+j.dim,x+d,y+j.dim);
    }
}

// Each worker owns the same lanes of a batch element for the entire operation.
// Snapshot before overwriting those lanes, even for chunks longer than the ring.
void commit(void *ctx, int tid, int w) noexcept {
    const auto &j = *static_cast<const Commit *>(ctx);
    const size_t blocks = (j.bytes+255)/256;
    for (size_t i = tid; i < j.batch*blocks; i += w) {
        const auto b = i/blocks, offset = i%blocks*256;
        const size_t bytes = std::min<size_t>(256,j.bytes-offset);
        auto slot = [&](size_t t) {
            return j.ring+(((j.pos+t)%j.cap)*j.batch+b)*j.bytes+offset;
        };
        if (j.out) {
            auto dst = j.out+b*(j.cap+j.time)*j.bytes+offset;
            for (size_t t = 0; t < j.cap; ++t) std::memcpy(dst+t*j.bytes,slot(t),bytes);
        }
        for (size_t t = 0; t < j.time; ++t) {
            auto src = j.added+(b*j.time+t)*j.bytes+offset;
            if (j.out) std::memcpy(j.out+(b*(j.cap+j.time)+j.cap+t)*j.bytes+offset,src,bytes);
            std::memcpy(slot(t),src,bytes);
        }
    }
}

template<class T>
static void run(const Pointwise &j, int tid, int w) noexcept {
    const auto x = static_cast<const T *>(j.a.x), b = static_cast<const T *>(j.b);
    auto out = static_cast<T *>(j.a.out);
    const size_t count = j.a.rows*j.a.width;
    const size_t block = (count+w-1)/w;
    const size_t end = std::min(count,block*(tid+1));
    for (size_t i = block*tid; i < end; ++i) {
        const double a = x[i];
        double y;
        switch (j.kind) {
        case 0: case 1:
            y = a/(1+std::exp(-a));
            if (b) y *= b[i];
            break;
        case 2: {
            const double gate = std::min(a,j.p);
            y = gate/(1+std::exp(-j.q*gate))*(std::clamp(double(b[i]),-j.p,j.p)+1);
            break;
        }
        case 3: case 4: {
            constexpr double scale = 0.79788456080286535588;
            y = a*(.5*std::tanh(a*(a*a*(.044715*scale)+scale))+.5);
            if (b) y *= b[i];
            break;
        }
        case 5:
            y = .5*a*(1+std::erf(a/std::numbers::sqrt2))*b[i];
            break;
        default:
            y = a+j.p*b[j.stride ? i%j.stride : i];
        }
        out[i] = T(y);
    }
}

template<class T>
static void run(const Softmax &j, int tid, int w) noexcept {
    const auto d = j.a.width;
    double *buf = j.scratch + tid * j.stride;
    for (size_t row = tid; row < j.a.rows; row += w) {
        auto x = static_cast<const T *>(j.a.x)+row*d;
        auto y = static_cast<T *>(j.a.out)+row*d;
        double peak = -std::numeric_limits<double>::infinity();
        bool has_nan = false;
        for (size_t i = 0; i < d; ++i) {
            const double v = x[i];
            if (std::isnan(v)) {
                has_nan = true;
                break;
            }
            if (v > peak) peak = v;
        }
        if (has_nan) {
            std::fill_n(y, d, T(std::numeric_limits<double>::quiet_NaN()));
            continue;
        }
        if (j.safe && !std::isfinite(peak)) peak = 0;
        double mass = 0;
        for (size_t i = 0; i < d; ++i) {
            const double value = std::exp(double(x[i])-peak);
            mass += value;
            buf[i] = value;
        }
        if (!mass) mass = 1;
        for (size_t i = 0; i < d; ++i) y[i] = T(buf[i]/mass);
    }
}

template<class T>
static void run(const Selection &j, int tid, int w) noexcept {
    for (size_t row = tid; row < j.a.rows; row += w) {
        auto x = static_cast<const T *>(j.a.x)+row*j.a.width;
        auto y = static_cast<T *>(j.a.out)+row*j.k;
        auto ids = j.ids+row*j.k;
        auto better = [&](int64_t a, int64_t b) {
            if (std::isnan(x[a]) != std::isnan(x[b])) return !std::isnan(x[a]);
            if (x[a] == x[b] || std::isnan(x[a])) return a < b;
            return j.largest ? x[a] > x[b] : x[a] < x[b];
        };
        for (size_t i = 0; i < j.k; ++i) ids[i] = int64_t(i);
        std::make_heap(ids,ids+j.k,better);
        for (size_t i = j.k; i < j.a.width; ++i) {
            if (!better(int64_t(i),ids[0])) continue;
            std::pop_heap(ids,ids+j.k,better);
            ids[j.k-1] = int64_t(i);
            std::push_heap(ids,ids+j.k,better);
        }
        std::sort_heap(ids,ids+j.k,better);
        for (size_t i = 0; i < j.k; ++i) y[i] = x[ids[i]];
    }
}

template<class T>
static void run(const Attention &j, int tid, int w) noexcept {
    auto scores = j.scratch+tid*j.stride;
    auto context = scores+j.stride-j.context;
    const size_t group = j.heads/j.kv_heads;
    for (size_t row = tid; row < j.batch*j.time*j.heads; row += w) {
        const size_t b = row/j.heads/j.time, t = row/j.heads%j.time, h = row%j.heads;
        const size_t query = j.pos+t;
        // Dense snapshots start at logical_pos-cap. In ring mode indices
        // are absolute positions until the final slot lookup.
        const size_t index = j.cap && !j.ring ? j.cap+t : query;
        size_t first = j.window && index >= j.window ? index+1-j.window : 0;
        if (!j.ring && j.cap > j.pos) first = std::max(first,j.cap-j.pos);
        const size_t end = j.ring ? index+1 :
            (j.causal || j.cap) ? std::min(j.length,index+1) : j.length;
        auto offset = [&](size_t i) {
            return (j.ring ? i%j.cap*j.batch+b : b*j.length+i)*j.kv_heads+h/group;
        };
        auto key = [&](size_t i) {
            return static_cast<const T *>(j.k)+offset(i)*(j.dim+(j.ring && !j.mla ? j.dv : 0));
        };
        const auto q = static_cast<const T *>(j.q)+row*j.dim;
        const double sink = j.sinks.data ? j.sinks.at(h) : -std::numeric_limits<double>::infinity();
        double peak = sink;
        for (size_t i = first; i < end; ++i) {
            double score = j.scale*dot(q,key(i),j.dim);
            if (j.softcap) score = j.softcap*std::tanh(score/j.softcap);
            scores[i-first] = score;
            if (std::isnan(score) || score > peak) peak = score;
        }
        if (!std::isfinite(peak)) peak = 0;
        double mass = 0;
        for (size_t i = first; i < end; ++i) {
            auto &score = scores[i-first];
            score = std::exp(score-peak);
            mass += score;
        }
        if (j.sinks.data) mass += std::exp(sink-peak);
        if (!mass) mass = 1;
        std::fill_n(context,j.context,0.);
        for (size_t i = first; i < end; ++i) {
            const auto v = j.mla ? key(i) : j.ring ? key(i)+j.dim :
                static_cast<const T *>(j.v)+offset(i)*j.dv;
            const double prob = scores[i-first]/mass;
            for (size_t r = 0; r < j.context; ++r) context[r] += prob*v[r];
        }
        auto out = static_cast<T *>(j.out)+row*j.dv;
        if (j.uv) {
            auto uv = static_cast<const T *>(j.uv)+h*j.dv*j.context;
            for (size_t v = 0; v < j.dv; ++v) out[v] = T(dot(context,uv+v*j.context,j.context));
        } else std::copy_n(context,j.dv,out);
    }
}

template<class T, class Job>
void execute(void *ctx, int tid, int w) noexcept {
    run<T>(*static_cast<const Job *>(ctx),tid,w);
}

#define DECODE58(Job) \
    template void execute<float,Job>(void *, int, int) noexcept; \
    template void execute<double,Job>(void *, int, int) noexcept
DECODE58(Norm);
DECODE58(Rope);
DECODE58(Pointwise);
DECODE58(Softmax);
DECODE58(Selection);
DECODE58(Attention);
#undef DECODE58
} // namespace decode58
