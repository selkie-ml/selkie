// HIP runtime bridge and calibration kernels. All memory belongs to the caller.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define HIP_CHECK(call) do {                                              \
    const hipError_t status_ = (call);                                    \
    if (status_ != hipSuccess) {                                           \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status_)); \
        return static_cast<int>(status_);                                 \
    }                                                                     \
} while (0)

extern "C" int device_info(char* name, char* arch, uint64_t* values) {
    hipDeviceProp_t p{};
    int device;
    HIP_CHECK(hipGetDevice(&device));
    HIP_CHECK(hipGetDeviceProperties(&p, device));
    std::snprintf(name, 256, "%s", p.name);
    std::snprintf(arch, 256, "%s", p.gcnArchName);
    values[0] = p.multiProcessorCount;
    values[1] = p.totalGlobalMem;
    values[2] = p.l2CacheSize;
    values[3] = p.warpSize;
    values[4] = p.clockRate;
    values[5] = p.memoryClockRate;
    values[6] = p.memoryBusWidth;
    values[7] = p.regsPerBlock;
    values[8] = p.sharedMemPerBlock;
    return 0;
}

extern "C" int begin_capture(hipStream_t stream) {
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    return 0;
}

extern "C" int end_capture(hipStream_t stream, hipGraphExec_t* exec) {
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    hipError_t status = hipSuccess;
    if (exec) status = hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
    const hipError_t cleanup = hipGraphDestroy(graph);
    HIP_CHECK(status);
    HIP_CHECK(cleanup);
    return 0;
}

extern "C" int replay(hipGraphExec_t exec, hipStream_t stream, int count) {
    for (int i = 0; i < count; ++i) HIP_CHECK(hipGraphLaunch(exec, stream));
    return 0;
}

extern "C" int event_pair(hipStream_t stream, hipEvent_t start, hipEvent_t stop) {
    HIP_CHECK(hipEventRecord(start, stream));
    HIP_CHECK(hipEventRecord(stop, stream));
    return 0;
}

__global__ void tick(uint32_t* value) { *value += 1; }

extern "C" int tiny(hipStream_t stream, uint32_t* value, int count) {
    for (int i = 0; i < count; ++i) {
        hipLaunchKernelGGL(tick, 1, 1, 0, stream, value);
        HIP_CHECK(hipGetLastError());
    }
    return 0;
}

namespace {
__device__ uint4 pattern(unsigned i, unsigned seed) {
    unsigned x = (i ^ seed) * 0x9e3779b9u;
    x ^= x >> 16;
    return make_uint4(x, x + 17u, x * 3u, x ^ 0xd8a23f9bu);
}

__device__ uint4 combine(uint4 a, uint4 b) {
    return make_uint4(a.x + b.x * 3u, a.y + b.y * 3u,
                      a.z + b.z * 3u, a.w + b.w * 3u);
}

__device__ uint4 xor4(uint4 a, uint4 b) {
    return make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}

enum Access { Init, Read, Write, Copy, Triad };

// Each wave publishes a checksum, keeping all four components live. Verification
// regenerates expected inputs independently and never times the comparison.
template<Access mode, bool verify>
__global__ void stream_bw(uint4* __restrict__ a, uint4* __restrict__ b,
                          uint4* __restrict__ out, unsigned n, unsigned* errors) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 acc{};
    for (unsigned i = id; i < n; i += gridDim.x * blockDim.x) {
        if constexpr (mode == Init) {
            a[i] = pattern(i, 13);
            b[i] = pattern(i, 41);
        } else if constexpr (mode == Read) {
            acc = xor4(acc, verify ? pattern(i, 13) : a[i]);
        } else {
            uint4 val;
            if constexpr (mode == Write) val = pattern(i, 87);
            if constexpr (mode == Copy) val = verify ? pattern(i, 13) : a[i];
            if constexpr (mode == Triad) {
                val = verify ? combine(pattern(i, 13), pattern(i, 41)) : combine(a[i], b[i]);
            }
            if constexpr (verify) {
                uint4 diff = xor4(val, out[i]);
                if (diff.x | diff.y | diff.z | diff.w) atomicOr(errors, 1u);
            } else out[i] = val;
        }
    }
    if constexpr (mode == Read) {
        for (int offset = 32; offset; offset >>= 1) {
            acc.x ^= __shfl_xor(acc.x, offset, 64);
            acc.y ^= __shfl_xor(acc.y, offset, 64);
            acc.z ^= __shfl_xor(acc.z, offset, 64);
            acc.w ^= __shfl_xor(acc.w, offset, 64);
        }
        if ((id & 63) == 0) {
            if constexpr (verify) {
                uint4 diff = xor4(acc, out[id / 64]);
                if (diff.x | diff.y | diff.z | diff.w) atomicOr(errors, 1u);
            } else out[id / 64] = acc;
        }
    }
}

template<Access mode>
int run_bw(hipStream_t stream, uint4* a, uint4* b, uint4* out, unsigned n,
           unsigned grid, unsigned* errors, int count) {
    if (count == 0) {
        hipLaunchKernelGGL((stream_bw<mode, true>), grid, 256, 0, stream, a, b, out, n, errors);
        HIP_CHECK(hipGetLastError());
    }
    for (int i = 0; i < count; ++i) {
        hipLaunchKernelGGL((stream_bw<mode, false>), grid, 256, 0, stream, a, b, out, n, errors);
        HIP_CHECK(hipGetLastError());
    }
    return 0;
}
}  // namespace

extern "C" int bandwidth(int mode, hipStream_t stream, uint4* a, uint4* b, uint4* out,
                         unsigned n, unsigned grid, unsigned* errors, int count) {
    using Runner = decltype(&run_bw<Init>);
    const Runner runners[] = {run_bw<Init>, run_bw<Read>, run_bw<Write>,
                              run_bw<Copy>, run_bw<Triad>};
    if (mode < Init || mode > Triad || count < 0 || !grid || !n) return hipErrorInvalidValue;
    return runners[mode](stream, a, b, out, n, grid, errors, count);
}

// Supporting operations for a fixed, chronological verification window.
// Pointer and dimension arrays are copied by value into graph kernel arguments.
namespace {
struct Args {
    float* p[12];
    int d[8];
    float f[4];
};

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float wave_sum(float x) {
    for (int i = 32; i; i >>= 1) x += __shfl_xor(x, i, 64);
    return x;
}

__global__ void row_dot(Args a, bool matrix) {
    int row = blockIdx.x, lane = threadIdx.x;
    int n = a.d[1], k = a.d[2];
    int x = (matrix ? row / n : row) * k;
    int w = (matrix ? row % n : row) * k;
    float dot = 0.f;
    for (int j = lane; j < k; j += 64)
        dot = fmaf(a.p[0][x + j], a.p[1][w + j], dot);
    dot = wave_sum(dot);
    if (!lane) a.p[2][row] = dot * a.f[0];
}

// Stable lower-index tie break for both greedy vocabulary selection and top-k.
__global__ void select_rows(Args a) {
    __shared__ float values[256];
    __shared__ int indices[256];
    int t = threadIdx.x, n = a.d[1], k = a.d[2];
    const float* x = a.p[0] + blockIdx.x * n;
    auto* ids = reinterpret_cast<int*>(a.p[1]) + blockIdx.x * k;
    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int id = n;
        for (int i = t; i < n; i += 256) {
            bool used = false;
            for (int j = 0; j < rank; ++j) used |= ids[j] == i;
            float value = isnan(x[i]) ? -INFINITY : x[i];
            if (!used && (id == n || value > best)) {
                best = value;
                id = i;
            }
        }
        values[t] = best;
        indices[t] = id;
        __syncthreads();
        for (int step = 128; step; step >>= 1) {
            if (t < step && (values[t + step] > values[t] ||
                (values[t + step] == values[t] && indices[t + step] < indices[t]))) {
                values[t] = values[t + step];
                indices[t] = indices[t + step];
            }
            __syncthreads();
        }
        if (!t) ids[rank] = indices[0];
        __syncthreads();
    }
    if (a.p[2] && t < k) {
        float sum = 0;
        for (int j = 0; j < k; ++j) sum += expf(x[ids[j]] - x[ids[0]]);
        a.p[2][blockIdx.x * k + t] = expf(x[ids[t]] - x[ids[0]]) / sum;
    }
}

enum Point {
    Embed, Split, Sigmoid, Mul, Root, GateUp, Tile, Inject, Mix, Low,
    Alpha, Conv, Unpair, ApplyGate, Decay, Scale, Pool, Lookup, Rotary, CopyRow
};

// Follow the proposal chain on device. All trailing predictions are inactive.
__global__ void accept_prefix(Args a) {
    auto* prediction = reinterpret_cast<const int*>(a.p[0]);
    auto* tokens = reinterpret_cast<const int*>(a.p[1]);
    auto* output = reinterpret_cast<int*>(a.p[2]);
    int length = 1;
    while (length < a.d[0] && tokens[length] == prediction[length - 1]) ++length;
    for (int i = 0; i < a.d[0]; ++i) output[i] = i < length ? prediction[i] : -1;
    *reinterpret_cast<int*>(a.p[3]) = length;
}

// The episode starts with empty histories except for the immutable KV prefix.
// These are append spans or replacement snapshots, never full KV copies.
__global__ void commit_rows(Args a, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int width = a.d[0], rows = a.d[1], mode = a.d[2];
    int accepted = *reinterpret_cast<const int*>(a.p[1]);
    int row = i / width;
    int src = row;
    if (mode == 1) src += accepted - rows;             // convolution or token history
    if (mode == 2) src = accepted - 1;                 // final hidden state
    if (mode == 3) src = 4 * row + 3;                  // completed index blocks
    if (mode == 4) src += accepted - accepted % 4;     // raw index tail
    if (mode == 5) {
        *reinterpret_cast<int64_t*>(a.p[2]) = a.d[3] + accepted;
    } else if (mode == 6) {
        reinterpret_cast<int64_t*>(a.p[2])[i] = src < 0 ? a.d[3] :
            reinterpret_cast<const int*>(a.p[0])[src];
    } else {
        a.p[2][i] = src < 0 || src >= accepted ? 0.f : a.p[0][src * width + i % width];
    }
}

__global__ void pointwise(Args args, int mode, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float* x = args.p[0];
    float* b = args.p[1];
    float* y = args.p[2];
    int width = args.d[0], row = i / width, j = i % width, n = args.d[1];
    switch (mode) {
    case Embed: {
        const auto* w = reinterpret_cast<const uint32_t*>(x);
        const auto* s = reinterpret_cast<const __half*>(b);
        const auto* z = reinterpret_cast<const __half*>(args.p[3]);
        int token = reinterpret_cast<const int*>(args.p[4])[row];
        int pos = token * width + j;
        y[i] = float((w[pos / 8] >> (4 * (pos % 8))) & 15) * float(s[pos / 64]) + float(z[pos / 64]);
        break;
    }
    case Split: y[i] = x[row * n + args.d[2] + j]; break;
    case Sigmoid: y[i] = sigmoid(x[i]); break;
    case Mul: y[i] = x[row * n + j / args.d[2]] * b[row * args.d[2] + j % args.d[2]]; break;
    case Root: y[i] = x[i] == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(x[i]), 1e-6f)), x[i]); break;
    case GateUp: y[i] = x[i] * sigmoid(x[i]) * b[i]; break;
    case Tile: y[i] = x[row * n + j % n]; break;
    case Inject: y[i] = x[i] + b[row * n + j % n] * args.p[3][i / n]; break;
    case Mix: {
        float sum = 0;
        for (int c = 0; c < n; ++c) {
            int t = (row * n + c) * width + j;
            sum += x[t] * sigmoid(b[t]);
        }
        y[i] = sum / n;
        break;
    }
    case Low: y[i] = (x[i] / n) * sigmoid(x[i] / n); break;
    case Alpha: y[i] = 2 * sigmoid(x[i] / n); break;
    case Conv: {
        float sum = 0;
        for (int tap = 0; tap < 4; ++tap) {
            int r = row - (3 - tap) * n;
            if (r >= 0) sum += x[r * width + j] * b[4 * j + tap];
        }
        y[i] = sum * sigmoid(sum);
        break;
    }
    case Unpair: y[i] = x[2 * row * width + j]; break;
    case ApplyGate: y[i] = x[i] * sigmoid(b[n * row * width + (n - 1) * width + j]); break;
    case Decay: {
        float dt = x[i] + args.p[3][j];
        y[i] = expf(-expf(b[j]) * (fmaxf(0.f, dt) + log1pf(expf(-fabsf(dt)))));
        break;
    }
    case Scale: y[i] = x[i] * args.f[0]; break;
    case Pool: {
        float sum = 0;
        if (row % n == n - 1)
            for (int r = 0; r < n; ++r) sum += x[i - r * width];
        y[i] = sum / n;
        break;
    }
    case Lookup: {
        auto* table = reinterpret_cast<const uint16_t*>(x);
        size_t pos = size_t(reinterpret_cast<int*>(b)[row]) * width + j;
        y[i] = __uint_as_float(uint32_t(table[pos]) << 16);
        break;
    }
    case Rotary: {
        int half_d = width / 2, col = j % half_d;
        float freq = powf(args.f[0], -float(col) / half_d);
        float smooth = fminf(1.f, fmaxf(0.f, (args.d[3] * freq / 6.283185307f - args.f[2])
                                    / (args.f[3] - args.f[2])));
        float angle = (row / n + args.d[2]) * freq * (smooth + (1 - smooth) / args.f[1]);
        float other = j < half_d ? -x[i + half_d] : x[i - half_d];
        y[i] = x[i] * cosf(angle) + other * sinf(angle);
        break;
    }
    case CopyRow: y[i] = x[i]; break;
    }
}

__global__ void init_table(uint16_t* table, unsigned seed, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned u = (i ^ seed) * 0x9e3779b9u;
        float x = float(u >> 8) * 0x1p-23f - 1.f;
        table[i] = uint16_t(__float_as_uint(x) >> 16);
    }
}
}  // namespace

extern "C" int serve_op(const char* op, hipStream_t stream, void** ptrs, const int* dims,
                        const float* params, int count) {
    Args a{};
    std::memcpy(a.p, ptrs, sizeof(a.p));
    std::memcpy(a.d, dims, sizeof(a.d));
    std::memcpy(a.f, params, sizeof(a.f));
    if (count <= 0 || dims[0] < 1) return hipErrorInvalidValue;
    if (!std::strcmp(op, "dense") || !std::strcmp(op, "dot")) {
        hipLaunchKernelGGL(row_dot, count, 64, 0, stream, a, !std::strcmp(op, "dense"));
    } else if (!std::strcmp(op, "select")) {
        hipLaunchKernelGGL(select_rows, count, 256, 0, stream, a);
    } else if (!std::strcmp(op, "accept")) {
        hipLaunchKernelGGL(accept_prefix, 1, 1, 0, stream, a);
    } else if (!std::strcmp(op, "commit")) {
        hipLaunchKernelGGL(commit_rows, (count + 255) / 256, 256, 0, stream, a, count);
    } else if (!std::strcmp(op, "table")) {
        hipLaunchKernelGGL(init_table, (count + 255) / 256, 256, 0, stream,
                           static_cast<uint16_t*>(ptrs[0]), dims[0], count);
    } else {
        constexpr const char* names[] = {
            "embed", "split", "sigmoid", "mul", "signed_sqrt", "swiglu", "tile", "inject",
            "mix", "low", "alpha", "conv", "unpair", "gate", "decay", "scale", "pool",
            "lookup", "rotary", "copy"
        };
        int mode = 0;
        for (auto name : names) {
            if (std::strcmp(name, op) == 0) break;
            ++mode;
        }
        if (mode > CopyRow) return hipErrorInvalidValue;
        hipLaunchKernelGGL(pointwise, (count + 255) / 256, 256, 0, stream, a, mode, count);
    }
    HIP_CHECK(hipGetLastError());
    return 0;
}
