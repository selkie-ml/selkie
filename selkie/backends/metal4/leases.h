// Included by runner.mm. The episode keeps leases alive through its last GPU fence.
#include <Python.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static std::atomic<bool> g_quarantined{false};
static std::mutex g_msl_lang_mu;
static std::unordered_map<uint64_t, uint32_t> g_msl_lang_cache;

static MTLLanguageVersion selkie_msl_version(uint32_t minor) {
    return static_cast<MTLLanguageVersion>((4u << 16) + minor);
}

static const char *selkie_msl_label(uint32_t minor) {
    return minor == 0u ? "MSL 4.0" : "MSL 4.1";
}

static int selkie_msl_env_mode() {
    const char *raw = std::getenv("SELKIE_METAL_LANG_VERSION");
    if (!raw || !raw[0] || std::strcmp(raw, "auto") == 0) return -1;
    if (std::strcmp(raw, "4.0") == 0) return 0;
    if (std::strcmp(raw, "4.1") == 0) return 1;
    throw std::invalid_argument("SELKIE_METAL_LANG_VERSION must be 'auto', '4.0', or '4.1'");
}

static uint32_t selkie_preferred_msl_minor(id<MTLDevice> device) {
    std::lock_guard<std::mutex> lock(g_msl_lang_mu);
    auto it = g_msl_lang_cache.find(device.registryID);
    if (it != g_msl_lang_cache.end()) return it->second;
    // Prefer MSL 4.1 on Apple10 (M5+) and MSL 4.0 on Apple9 (M4) and earlier.
    return [device supportsFamily:(MTLGPUFamily)1010] ? 1u : 0u;
}

static void selkie_record_msl_minor(id<MTLDevice> device, uint32_t minor) {
    std::lock_guard<std::mutex> lock(g_msl_lang_mu);
    g_msl_lang_cache[device.registryID] = minor;
}

static std::string selkie_nserror_text(NSError *error) {
    const char *text = error && error.description ? error.description.UTF8String : nullptr;
    return text && text[0] ? std::string(text) : std::string("unknown error");
}

static id<MTLLibrary> selkie_compile_msl4_library(id<MTLDevice> device,
                                                  id<MTL4Compiler> compiler,
                                                  const char *source) {
    if (!device || !compiler || !source)
        throw std::invalid_argument("missing Metal device, compiler, or MSL source");
    NSString *ns_source = [NSString stringWithUTF8String:source];
    if (!ns_source)
        throw std::invalid_argument("MSL source is not valid UTF-8");
    const int env_mode = selkie_msl_env_mode();
    auto attempt = [&](uint32_t minor, std::string &err_out) -> id<MTLLibrary> {
        auto options = [MTLCompileOptions new];
        options.languageVersion = selkie_msl_version(minor);
        options.mathMode = MTLMathModeSafe;
        auto desc = [MTL4LibraryDescriptor new];
        desc.source = ns_source;
        desc.options = options;
        NSError *error = nil;
        @try {
            id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:desc error:&error];
            if (!lib) err_out = selkie_nserror_text(error);
            return lib;
        } @catch (NSException *exc) {
            const char *reason = exc.description ? exc.description.UTF8String : nullptr;
            err_out = reason && reason[0] ? std::string(reason) : std::string("Objective-C exception");
            return nil;
        }
    };
    if (env_mode == 0 || env_mode == 1) {
        const uint32_t minor = static_cast<uint32_t>(env_mode);
        std::string err;
        if (id<MTLLibrary> lib = attempt(minor, err)) return lib;
        throw std::runtime_error(std::string(selkie_msl_label(minor)) + " compilation failed: " + err);
    }
    const uint32_t primary = selkie_preferred_msl_minor(device);
    const uint32_t fallback = primary == 1u ? 0u : 1u;
    std::string primary_err;
    if (id<MTLLibrary> lib = attempt(primary, primary_err)) {
        selkie_record_msl_minor(device, primary);
        return lib;
    }
    std::string fallback_err;
    if (id<MTLLibrary> lib = attempt(fallback, fallback_err)) {
        selkie_record_msl_minor(device, fallback);
        return lib;
    }
    throw std::runtime_error(
        std::string(selkie_msl_label(primary)) + " compilation failed: " + primary_err +
        " (fallback " + selkie_msl_label(fallback) + " failed: " + fallback_err + ")");
}

// Legacy DLPack C ABI. A versioned capsule has a different name and layout.
enum DLDeviceType : int32_t { kDLMetal = 8 };
struct DLDevice {
    DLDeviceType device_type;
    int32_t device_id;
};
struct DLDataType {
    uint8_t code, bits;
    uint16_t lanes;
};
struct DLTensor {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape, *strides;
    uint64_t byte_offset;
};
struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(DLManagedTensor *);
};
static_assert(sizeof(DLTensor) == 48 && sizeof(DLManagedTensor) == 64);

struct SlotLease {
    int slot_id = -1, storage_class = -1;
    bool owned = false;
    id<MTLBuffer> buffer = nil;
    id<MTLAllocation> residency_alloc = nil;
    uint64_t gpu_address = 0;
    NSUInteger offset = 0, nbytes = 0, align = 0;
    PyObject *py_owner = nullptr;
    DLManagedTensor *dl_managed = nullptr;

    SlotLease() = default;
    SlotLease(const SlotLease &) = delete;
    SlotLease &operator=(const SlotLease &) = delete;
    SlotLease(SlotLease &&other) noexcept { *this = std::move(other); }
    SlotLease &operator=(SlotLease &&other) noexcept {
        if (this == &other) return *this;
        release_borrow();
        slot_id = other.slot_id;
        storage_class = other.storage_class;
        owned = other.owned;
        buffer = other.buffer;
        residency_alloc = other.residency_alloc;
        other.buffer = nil;
        other.residency_alloc = nil;
        gpu_address = other.gpu_address;
        offset = other.offset;
        nbytes = other.nbytes;
        align = other.align;
        py_owner = std::exchange(other.py_owner, nullptr);
        dl_managed = std::exchange(other.dl_managed, nullptr);
        return *this;
    }
    ~SlotLease() { release_borrow(); }

private:
    void release_borrow() noexcept {
        if (!dl_managed) return;
        auto gil = PyGILState_Ensure();
        auto *managed = std::exchange(dl_managed, nullptr);
        if (managed->deleter) managed->deleter(managed);
        Py_CLEAR(py_owner);
        PyGILState_Release(gil);
    }
};

static void check_slot_spec(int slot_id, int storage_class, NSUInteger nbytes, NSUInteger align) {
    if (slot_id < 0 || storage_class < 0 || storage_class > 4 ||
        !nbytes || !align || (align & (align - 1)))
        throw std::invalid_argument("invalid slot id, storage class, size or alignment");
}

static uint64_t checked_slot_address(id<MTLBuffer> buffer, NSUInteger offset,
                                     NSUInteger nbytes, NSUInteger align) {
    if (!buffer || !nbytes || offset > buffer.length || nbytes > buffer.length - offset)
        throw std::invalid_argument("slot exceeds Metal buffer bounds");
    const uint64_t base = buffer.gpuAddress;
    if (!base || base > UINT64_MAX - offset || base + offset > UINT64_MAX - nbytes ||
        !align || offset % align || (base + offset) % align)
        throw std::invalid_argument("invalid or misaligned Metal slot address");
    return base + offset;
}

static SlotLease make_slot_lease(id<MTLBuffer> buffer, int slot_id, int storage_class,
                                NSUInteger offset, NSUInteger nbytes, NSUInteger align, bool owned) {
    SlotLease lease;
    lease.gpu_address = checked_slot_address(buffer, offset, nbytes, align);
    lease.slot_id = slot_id;
    lease.storage_class = storage_class;
    lease.owned = owned;
    lease.buffer = buffer;
    lease.residency_alloc = buffer.heap;
    if (!lease.residency_alloc) lease.residency_alloc = buffer;
    lease.offset = offset;
    lease.nbytes = nbytes;
    lease.align = align;
    return lease;
}

static void check_dlpack_view(const DLTensor &t, NSUInteger expected_nbytes) {
    if (t.device.device_type != kDLMetal || t.device.device_id != 0 || !t.data)
        throw std::invalid_argument("expected a DLPack Metal buffer on device 0");
    if (t.ndim < 0 || (t.ndim && !t.shape) || t.dtype.lanes != 1 ||
        !t.dtype.bits || t.dtype.bits % 8)
        throw std::invalid_argument("invalid DLPack shape or non-byte-addressable scalar");
    const NSUInteger itemsize = t.dtype.bits / 8;
    if (t.byte_offset % itemsize || expected_nbytes % itemsize)
        throw std::invalid_argument("DLPack range splits an element");
    const NSUInteger count = expected_nbytes / itemsize;
    NSUInteger elements = 1;
    for (int i = t.ndim - 1; i >= 0; --i) {
        const int64_t dim = t.shape[i];
        if (dim <= 0 || static_cast<uint64_t>(dim) > count / elements)
            throw std::invalid_argument("invalid or oversized DLPack extent");
        if (t.strides && (t.strides[i] < 0 ||
            (dim > 1 && static_cast<uint64_t>(t.strides[i]) != elements)))
            throw std::invalid_argument("DLPack slot must be row-major contiguous");
        elements *= dim;
    }
    if (elements != count)
        throw std::invalid_argument("DLPack slot size does not match the plan");
}

// Called with the GIL held. As with any DLPack consumer, the producer must
// supply live pointers, including an Objective-C object for kDLMetal data.
static SlotLease import_dlpack_slot(PyObject *dlpack_capsule, PyObject *py_owner,
                                    int slot_id, int storage_class, NSUInteger align,
                                    NSUInteger expected_nbytes) {
    check_slot_spec(slot_id, storage_class, expected_nbytes, align);
    if (!py_owner || py_owner == Py_None || !PyCapsule_IsValid(dlpack_capsule, "dltensor"))
        throw std::invalid_argument("expected a live owner and unused dltensor capsule");
    auto *managed = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(dlpack_capsule, "dltensor"));
    if (!managed) throw std::invalid_argument("empty dltensor capsule");
    const DLTensor &t = managed->dl_tensor;
    check_dlpack_view(t, expected_nbytes);
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)t.data;
    if (![buffer conformsToProtocol:@protocol(MTLBuffer)])
        throw std::invalid_argument("DLPack data is not a Metal buffer");
    auto lease = make_slot_lease(buffer, slot_id, storage_class, t.byte_offset,
                                 expected_nbytes, align, false);

    // The name change transfers ownership. Even if clearing the destructor
    // fails, stack unwinding will release the consumed tensor exactly once.
    if (PyCapsule_SetName(dlpack_capsule, "used_dltensor") < 0)
        throw std::invalid_argument("cannot consume dltensor capsule");
    lease.dl_managed = managed;
    Py_INCREF(py_owner);
    lease.py_owner = py_owner;
    if (PyCapsule_SetDestructor(dlpack_capsule, nullptr) < 0)
        throw std::invalid_argument("cannot clear dltensor destructor");
    return lease;
}

static SlotLease alloc_owned_slot(id<MTLDevice> device, int slot_id, int storage_class,
                                  NSUInteger nbytes, NSUInteger align, bool shared) {
    check_slot_spec(slot_id, storage_class, nbytes, align);
    if (!device || nbytes > std::numeric_limits<NSUInteger>::max() - 3)
        throw std::invalid_argument("invalid Metal device or slot size");
    const NSUInteger padded = (nbytes + 3) & ~NSUInteger(3);
    if (padded > device.maxBufferLength)
        throw std::invalid_argument("slot exceeds the Metal device buffer limit");
    auto options = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> buffer = [device newBufferWithLength:padded options:options];
    if (!buffer) throw std::runtime_error("Metal slot allocation failed");
    return make_slot_lease(buffer, slot_id, storage_class, 0, nbytes, align, true);
}

struct ActiveInterval {
    uintptr_t identity;
    NSUInteger begin, end;
    int slot_id;
    bool writable;
    const void *owner;
};

static std::mutex g_active_intervals_mu;
static std::vector<ActiveInterval> g_active_intervals;

static void unregister_slot_intervals(const void *owner) noexcept {
    if (!owner) return;
    std::lock_guard<std::mutex> lock(g_active_intervals_mu);
    g_active_intervals.erase(
        std::remove_if(g_active_intervals.begin(), g_active_intervals.end(),
                       [owner](const ActiveInterval &iv) { return iv.owner == owner; }),
        g_active_intervals.end());
}

static void validate_slot_intervals(const std::vector<SlotLease> &leases, id<MTLDevice> device,
                                    const void *owner = nullptr) {
    if (!device) throw std::invalid_argument("missing Metal device");
    std::vector<ActiveInterval> spans;
    spans.reserve(leases.size());
    for (const auto &lease : leases) {
        check_slot_spec(lease.slot_id, lease.storage_class, lease.nbytes, lease.align);
        if (!lease.buffer || lease.buffer.device != device)
            throw std::invalid_argument("slot belongs to another Metal device");
        if (checked_slot_address(lease.buffer, lease.offset, lease.nbytes, lease.align)
            != lease.gpu_address)
            throw std::invalid_argument("Metal slot address changed");
        const auto identity = reinterpret_cast<uintptr_t>((__bridge void *)lease.buffer);
        spans.push_back({identity, lease.offset, lease.offset + lease.nbytes, lease.slot_id,
                         lease.storage_class != 0, owner});
    }
    std::sort(spans.begin(), spans.end(), [](const ActiveInterval &a, const ActiveInterval &b) {
        return a.identity != b.identity ? a.identity < b.identity : a.begin < b.begin;
    });
    // Nested read-only views can hide a longer interval from an adjacent-pair check.
    const ActiveInterval *furthest = nullptr, *writable = nullptr;
    for (const auto &span : spans) {
        if (furthest && furthest->identity != span.identity)
            furthest = writable = nullptr;
        const ActiveInterval *prior = span.writable ? furthest : writable;
        if (prior && span.begin < prior->end)
            throw std::invalid_argument("writable overlap between Metal slots " +
                                        std::to_string(prior->slot_id) + " and " +
                                        std::to_string(span.slot_id));
        if (!furthest || span.end > furthest->end) furthest = &span;
        if (span.writable) writable = &span;
    }
    if (!owner) return;
    std::lock_guard<std::mutex> lock(g_active_intervals_mu);
    // Reject any cross-episode overlap where either side is writable; allow shared read-only weights.
    for (const auto &span : spans) {
        for (const auto &live : g_active_intervals) {
            if (live.owner == owner || live.identity != span.identity) continue;
            if ((span.writable || live.writable) && span.begin < live.end && live.begin < span.end)
                throw std::invalid_argument("writable overlap with another live Metal episode on slot " +
                                            std::to_string(span.slot_id));
        }
    }
    g_active_intervals.insert(g_active_intervals.end(), spans.begin(), spans.end());
}
