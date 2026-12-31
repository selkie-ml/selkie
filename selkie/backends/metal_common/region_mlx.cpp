// Compiled as Objective-C++. All GPU work uses the active MLX encoder.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <mlx/primitives.h>
#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
namespace m = mlx::core;
using m::array;
using Arrays = std::vector<array>;
using PSO = id<MTLComputePipelineState>;
using Buffer = id<MTLBuffer>;
using Owned = std::unique_ptr<PyObject, decltype(&Py_DecRef)>;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> PyObject* guarded(F fn) {
    @autoreleasepool {
        @try {
            try { return fn(); }
            catch (const std::exception& ex) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, ex.what());
            }
        } @catch (NSException* ex) {
            PyErr_SetString(PyExc_RuntimeError, ex.description.UTF8String);
        }
        return nullptr;
    }
}

static_assert(sizeof(PyObject) == 16 && sizeof(array) == 16);
PyTypeObject* mlx_array_type = nullptr;
bool verified = false;

array& unwrap(PyObject* obj) {
    check(obj && Py_TYPE(obj) == mlx_array_type && Py_TYPE(obj)->tp_basicsize >= 40,
          "expected exact mlx.core.array with inline payload");
    auto* raw = reinterpret_cast<char*>(obj);
    int32_t offset;
    std::memcpy(&offset, raw + 16, sizeof(offset));
    check(offset == 24, "MLX inline array layout changed");
    return *reinterpret_cast<array*>(raw + offset);
}

PyObject* wrap(PyObject* module, array value) {
    Owned shell(PyObject_CallMethod(module, "_shell", nullptr), Py_DecRef);
    auto& a = unwrap(shell.get());
    check(a.ndim() == 0 && a.size() == 1 && a.dtype() == m::uint8, "invalid MLX shell");
    a = std::move(value);
    return shell.release();
}

PyObject* verify_abi(PyObject* module, PyObject* probe) {
    return guarded([&] {
        verified = false;
        const auto& a = unwrap(probe);
        check(a.ndim() == 2 && a.shape(0) == 3 && a.shape(1) == 5 &&
              a.size() == 15 && a.dtype() == m::float32, "MLX probe mismatch");
        auto* result = wrap(module, array(7.25f));
        verified = true;
        return result;
    });
}

// Count only between reset_counts() and counts(). Production runs retain no
// command buffers and accumulate no per-dispatch state.
std::atomic<bool> counting{false};
std::mutex count_mutex;
std::unordered_set<uintptr_t> command_buffers;
void observe(MTL::CommandBuffer* cb) {
    check(cb != nullptr, "no MLX command buffer");
    std::lock_guard lock(count_mutex);
    if (counting) command_buffers.insert(reinterpret_cast<uintptr_t>(cb));
}
PyObject* reset_counts(PyObject*, PyObject*) {
    std::lock_guard lock(count_mutex);
    command_buffers.clear();
    counting = true;
    Py_RETURN_NONE;
}
PyObject* counts(PyObject*, PyObject*) {
    std::lock_guard lock(count_mutex);
    counting = false;
    return PyLong_FromSize_t(command_buffers.size());
}

// Parsing and pipeline creation run with the GIL during graph construction.
// Only immutable pipelines survive the graph. No array goes into this cache.
id<MTLLibrary> compile_msl_library(id<MTLDevice> device, const std::string& name,
                                   const std::string& source) {
    static std::mutex lang_mu;
    static std::unordered_map<uint64_t, uint32_t> lang_cache;
    NSString* ns_source = [NSString stringWithUTF8String:source.c_str()];
    check(ns_source != nil, name + " compilation: MSL source is not valid UTF-8");
    const char* raw = std::getenv("SELKIE_METAL_LANG_VERSION");
    int env_mode = -1;
    if (raw && raw[0] && std::strcmp(raw, "auto") != 0) {
        if (std::strcmp(raw, "4.0") == 0) env_mode = 0;
        else if (std::strcmp(raw, "4.1") == 0) env_mode = 1;
        else throw std::invalid_argument("SELKIE_METAL_LANG_VERSION must be 'auto', '4.0', or '4.1'");
    }
    auto attempt = [&](uint32_t minor, std::string& err_out) -> id<MTLLibrary> {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) + minor);
        o.mathMode = MTLMathModeSafe;
        NSError* error = nil;
        @try {
            auto lib = [device newLibraryWithSource:ns_source options:o error:&error];
            if (!lib) {
                const char* msg = error && error.description ? error.description.UTF8String : nullptr;
                err_out = msg && msg[0] ? msg : "unknown error";
            }
            return lib;
        } @catch (NSException* exc) {
            const char* msg = exc.description ? exc.description.UTF8String : nullptr;
            err_out = msg && msg[0] ? msg : "Objective-C exception";
            return nil;
        }
    };
    auto label = [](uint32_t minor) { return minor == 0u ? "MSL 4.0" : "MSL 4.1"; };
    if (env_mode == 0 || env_mode == 1) {
        const uint32_t minor = static_cast<uint32_t>(env_mode);
        std::string err;
        if (auto lib = attempt(minor, err)) return lib;
        throw std::runtime_error(name + " " + label(minor) + " compilation: " + err);
    }
    uint32_t primary;
    {
        std::lock_guard<std::mutex> lock(lang_mu);
        auto it = lang_cache.find(device.registryID);
        primary = it != lang_cache.end() ? it->second : ([device supportsFamily:(MTLGPUFamily)1010] ? 1u : 0u);
    }
    const uint32_t fallback = primary == 1u ? 0u : 1u;
    std::string primary_err;
    if (auto lib = attempt(primary, primary_err)) {
        std::lock_guard<std::mutex> lock(lang_mu);
        lang_cache[device.registryID] = primary;
        return lib;
    }
    std::string fallback_err;
    if (auto lib = attempt(fallback, fallback_err)) {
        std::lock_guard<std::mutex> lock(lang_mu);
        lang_cache[device.registryID] = fallback;
        return lib;
    }
    throw std::runtime_error(name + " " + label(primary) + " compilation: " + primary_err +
                             " (fallback " + label(fallback) + " failed: " + fallback_err + ")");
}

PSO pipeline(m::Stream stream, const std::string& name, const std::string& source) {
    auto& dev = m::metal::device(stream.device);
    auto device = (__bridge id<MTLDevice>)dev.mtl_device();
    static std::map<std::tuple<uint64_t, std::string, std::string>, PSO> cache;
    auto key = std::make_tuple(device.registryID, name, source);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    NSError* error = nil;
    auto lib = compile_msl_library(device, name, source);
    auto fun = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    check(fun != nil, "missing MSL function " + name);
    PSO pso = [device newComputePipelineStateWithFunction:fun error:&error];
    if (!pso) throw std::runtime_error(name + " pipeline: " + error.description.UTF8String);
    cache.emplace(std::move(key), pso);
    return pso;
}

struct Seq {
    PyObject* obj;
    size_t size;
    explicit Seq(PyObject* o) : obj(o) {
        check(PyList_Check(o) || PyTuple_Check(o), "expected a tuple or list");
        size = PySequence_Fast_GET_SIZE(o);
        check(size <= INT32_MAX, "oversized sequence");
    }
    PyObject* operator[](size_t i) const {
        check(i < size, "invalid sequence index");
        return PySequence_Fast_GET_ITEM(obj, i);
    }
};
std::string text(PyObject* obj) {
    Py_ssize_t size;
    auto* s = PyUnicode_AsUTF8AndSize(obj, &size);
    check(s && size && !std::memchr(s, 0, size), "expected a non-empty string without NULs");
    return s;
}
int number(PyObject* obj) {
    check(PyLong_Check(obj), "expected integer");
    auto n = PyLong_AsLong(obj);
    check(n >= 0 && n <= INT32_MAX, "invalid dimension or index");
    return int(n);
}
MTLSize dimensions(PyObject* obj) {
    Seq dims(obj);
    check(dims.size == 3, "expected three grid dimensions");
    auto s = MTLSizeMake(number(dims[0]), number(dims[1]), number(dims[2]));
    check(s.width && s.height && s.depth, "empty dispatch");
    return s;
}

struct Spec {
    std::string name;
    m::Shape shape;
    m::Dtype dtype;
    bool operator==(const Spec& b) const {
        return name == b.name && shape == b.shape && dtype == b.dtype;
    }
};

struct Launch {
    PSO pso;
    MTLSize groups, threads;
    std::vector<int> bindings;
    size_t inputs;
    bool operator==(const Launch& b) const {
        auto same = [](MTLSize a, MTLSize c) {
            return a.width == c.width && a.height == c.height && a.depth == c.depth;
        };
        return pso == b.pso && same(groups, b.groups) && same(threads, b.threads) &&
               bindings == b.bindings && inputs == b.inputs;
    }
};

struct Plan {
    std::string mode;
    std::vector<Spec> specs;
    std::vector<Launch> launches;
    std::vector<std::pair<bool, std::vector<int>>> epochs;
    std::vector<size_t> kept;
    std::vector<m::Shape> shapes;
    std::vector<m::Dtype> dtypes;

    Plan(m::Stream stream, std::string arm, size_t first_output, Seq tensors, Seq kernels, Seq order)
        : mode(arm) {
        check(mode == "serial" || mode == "concurrent", "invalid mode");
        check(first_output > 0 && first_output < tensors.size, "invalid region I/O");
        const std::map<std::string, m::Dtype> types = {
            {"bool_",m::bool_}, {"int8",m::int8}, {"uint8",m::uint8}, {"uint32",m::uint32},
            {"int32",m::int32}, {"float32",m::float32}, {"bfloat16",m::bfloat16}};
        std::unordered_set<std::string> names;
        for (size_t i = 0; i < tensors.size; ++i) {
            Seq s(tensors[i]), dims(s[1]);
            Spec spec{text(s[0]), {}, types.at(text(s[2]))};
            check(s.size == 4 && names.insert(spec.name).second, "invalid or duplicate tensor");
            size_t bytes = spec.dtype.size();
            for (size_t j = 0; j < dims.size; ++j) {
                int n = number(dims[j]);
                check(n && bytes <= size_t(INT64_MAX) / n, "empty or oversized tensor");
                bytes *= n;
                spec.shape.push_back(n);
            }
            if (number(s[3])) {
                check(i >= first_output, "retaining an input");
                kept.push_back(i);
                shapes.push_back(spec.shape);
                dtypes.push_back(spec.dtype);
            }
            specs.push_back(std::move(spec));
        }
        for (size_t i = 0; i < kernels.size; ++i) {
            Seq k(kernels[i]), args(k[4]);
            MTLSize g = dimensions(k[2]), t = dimensions(k[3]);
            check(!(g.width % t.width || g.height % t.height || g.depth % t.depth),
                  "expected complete threadgroups");
            Launch op{pipeline(stream, text(k[0]), text(k[1])),
                      MTLSizeMake(g.width/t.width, g.height/t.height, g.depth/t.depth),
                      t, {}, size_t(number(k[5]))};
            check(k.size == 6 && op.inputs < args.size && args.size <= 30 &&
                  t.width <= 1024 && t.height <= 1024 && t.depth <= 1024 &&
                  t.width*t.height*t.depth <= op.pso.maxTotalThreadsPerThreadgroup, "invalid launch");
            for (size_t j = 0; j < args.size; ++j) {
                int b = number(args[j]);
                check(size_t(b) < specs.size() && (j < op.inputs || size_t(b) >= first_output),
                      "invalid region access");
                op.bindings.push_back(b);
            }
            launches.push_back(std::move(op));
        }
        std::unordered_set<int> seen;
        std::vector<bool> ready(tensors.size);
        for (size_t i = 0; i < first_output; ++i) ready[i] = true;
        size_t written = first_output;
        for (size_t i = 0; i < order.size; ++i) {
            Seq item(order[i]), group(item[1]);
            bool concurrent = number(item[0]) != 0;
            check(item.size == 2 && group.size && (concurrent || group.size == 1), "invalid epoch");
            std::vector<int> ids;
            std::unordered_set<int> pending;
            for (size_t j = 0; j < group.size; ++j) {
                int id = number(group[j]);
                check(size_t(id) < launches.size() && seen.insert(id).second, "invalid launch index");
                const auto& op = launches[id];
                for (size_t k = 0; k < op.bindings.size(); ++k) {
                    int b = op.bindings[k];
                    if (k < op.inputs) check(ready[b], "uninitialized or unordered region read");
                    else check(!ready[b] && pending.insert(b).second, "multiple region writers");
                }
                ids.push_back(id);
            }
            for (int b : pending) ready[b] = true;
            written += pending.size();
            epochs.emplace_back(concurrent, std::move(ids));
        }
        check(!kept.empty() && kept.size() <= UINT16_MAX && seen.size() == launches.size() &&
              written == specs.size(), "incomplete or oversized region");
    }
};

Buffer buffer(const array& a) {
    return (__bridge id<MTLBuffer>)const_cast<void*>(a.buffer().ptr());
}

class ForgeRegionPrimitive final : public m::Primitive {
public:
    const Plan plan;
    ForgeRegionPrimitive(m::Stream s, Plan p) : Primitive(s), plan(std::move(p)) {}
    const char* name() const override { return "ForgeRegionPrimitive"; }
    std::vector<m::Shape> output_shapes(const Arrays&) override { return plan.shapes; }
    bool is_equivalent(const m::Primitive& other) const override {
        auto* b = dynamic_cast<const ForgeRegionPrimitive*>(&other);
        return b && plan.mode == b->plan.mode && plan.epochs == b->plan.epochs &&
               plan.kept == b->plan.kept && plan.specs == b->plan.specs &&
               plan.launches == b->plan.launches;
    }
    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("region requires MLX Metal");
    }
    void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
        Arrays row(inputs), scratch;
        row.reserve(plan.specs.size());
        size_t next = 0;
        for (size_t i = inputs.size(); i < plan.specs.size(); ++i) {
            const auto& s = plan.specs[i];
            if (next < plan.kept.size() && plan.kept[next] == i) {
                row.push_back(outputs.at(next++));
            } else {
                scratch.emplace_back(s.shape, s.dtype, nullptr, Arrays{});
                row.push_back(scratch.back());
            }
            row.back().set_data(m::allocator::malloc(row.back().nbytes()));
        }
        std::unordered_set<const void*> used;
        auto validate = [&](const array& a, bool exclusive) {
            check(a.data_shared_ptr() && a.flags().row_contiguous && a.buffer().ptr() &&
                  a.offset() >= 0 && a.nbytes(), "invalid or noncontiguous MLX buffer");
            size_t offset = a.offset(), length = buffer(a).length;
            check(offset % a.dtype().size() == 0 && offset <= length && a.nbytes() <= length - offset,
                  "MLX view misaligned or out of bounds");
            check(used.insert(a.buffer().ptr()).second || !exclusive, "writable MLX alias");
        };
        for (size_t i = 0; i < row.size(); ++i) {
            const auto& s = plan.specs[i];
            check(row[i].shape() == s.shape && row[i].dtype() == s.dtype,
                  "shape or dtype mismatch for " + s.name);
            validate(row[i], i >= inputs.size());
        }
        auto& enc = m::metal::get_command_encoder(stream());
        auto dispatch = [&](int step) {
            if (counting) observe(enc.get_command_buffer());
            const auto& op = plan.launches[step];
            enc.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)op.pso);
            for (size_t j = 0; j < op.bindings.size(); ++j) {
                auto& a = row[op.bindings[j]];
                if (j < op.inputs) enc.set_input_array(a, j);
                else enc.set_output_array(a, j);
            }
            auto size = [](MTLSize s) { return MTL::Size(s.width, s.height, s.depth); };
            enc.dispatch_threadgroups(size(op.groups), size(op.threads));
        };
        for (const auto& [scoped, ids] : plan.epochs) {
            if (scoped && plan.mode == "concurrent") {
                auto concurrent = enc.start_concurrent();
                for (int i : ids) dispatch(i);
            } else {
                for (int i : ids) dispatch(i);
            }
        }
        enc.add_temporaries(std::move(scratch));
    }
};

PyObject* region(PyObject* module, PyObject* args) {
    return guarded([&] {
        check(verified, "MLX array ABI not verified");
        Seq call(args);
        check(call.size == 5, "invalid region call");
        Seq values(call[1]);
        auto stream = m::default_stream(m::Device::gpu);
        Plan p(stream, text(call[0]), values.size, Seq(call[2]), Seq(call[3]), Seq(call[4]));
        Arrays inputs;
        for (size_t i = 0; i < values.size; ++i) {
            const auto& a = unwrap(values[i]);
            check(a.shape() == p.specs[i].shape && a.dtype() == p.specs[i].dtype,
                  "region input mismatch for " + p.specs[i].name);
            inputs.push_back(a);
        }
        auto op = std::make_shared<ForgeRegionPrimitive>(stream, std::move(p));
        auto outputs = array::make_arrays(op->plan.shapes, op->plan.dtypes, op, inputs);
        Owned result(PyList_New(outputs.size()), Py_DecRef);
        check(result != nullptr, "cannot allocate result list");
        for (size_t i = 0; i < outputs.size(); ++i)
            PyList_SET_ITEM(result.get(), i, wrap(module, std::move(outputs[i])));
        return result.release();
    });
}

PyMethodDef methods[] = {
    {"verify_abi", verify_abi, METH_O, nullptr},
    {"run_region", region, METH_VARARGS, nullptr},
    {"reset_counts", reset_counts, METH_NOARGS, nullptr},
    {"counts", counts, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef definition = {PyModuleDef_HEAD_INIT, "_selkie_region", nullptr, -1, methods,
                          nullptr, nullptr, nullptr, nullptr};
} // namespace

PyMODINIT_FUNC PyInit__selkie_region() {
    Owned core(PyImport_ImportModule("mlx.core"), Py_DecRef);
    if (!core) return nullptr;
    Owned type(PyObject_GetAttrString(core.get(), "array"), Py_DecRef);
    if (!type || !PyType_Check(type.get())) {
        PyErr_SetString(PyExc_ImportError, "MLX array type unavailable");
        return nullptr;
    }
    Owned module(PyModule_Create(&definition), Py_DecRef);
    if (!module || PyModule_AddObjectRef(module.get(), "_array_type", type.get()) < 0) return nullptr;
    mlx_array_type = reinterpret_cast<PyTypeObject*>(type.get());
    return module.release();
}
