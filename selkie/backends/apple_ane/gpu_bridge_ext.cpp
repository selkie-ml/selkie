// Standalone bridge. Keep model staging and IOSurface ownership aligned with
// ane_runtime.cpp. No Python objects are touched from Metal or ANE callbacks.
#define PY_SSIZE_T_CLEAN
#define __STDC_WANT_LIB_EXT1__ 1
#include <Python.h>
#include "../selkie_rt/rt_engine_vtable.h"
#include "mil_wipe.h"
#include "program_info.h"
#include "perf_stats.h"
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <dispatch/dispatch.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

@interface NSObject (SelkieANEBridge)
+ (BOOL)hasANE;
+ (unsigned)numANEs;
+ (unsigned)numANECores;
+ (NSString *)aneArchitectureType;
+ (id)sharedPrivateConnection;
+ (id)modelWithMILText:(NSData *)text weights:(NSDictionary *)weights optionsPlist:(id)plist;
+ (id)inMemoryModelWithDescriptor:(id)descriptor;
- (NSString *)hexStringIdentifier;
- (BOOL)compileWithQoS:(unsigned)q options:(NSDictionary *)opts error:(NSError **)error;
- (BOOL)loadWithQoS:(unsigned)q options:(NSDictionary *)opts error:(NSError **)error;
- (BOOL)unloadWithQoS:(unsigned)q error:(NSError **)error;
- (void)purgeCompiledModel;
- (id)model;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)ii
                outputs:(NSArray *)outputs outputIndices:(NSArray *)oi
          weightsBuffer:(id)w perfStats:(id)stats procedureIndex:(NSNumber *)idx sharedEvents:(id)events;
- (BOOL)evaluateWithQoS:(unsigned)q options:(NSDictionary *)opts request:(id)req error:(NSError **)error;
- (mach_port_t)eventPort;
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)port;
- (void)setSignaledValue:(uint64_t)value;
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)ms;
- (void)setCompletionHandler:(void (^)(BOOL, NSError *))handler;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)i eventType:(int64_t)t sharedEvent:(id)e;
- (BOOL)doEvaluateDirectWithModel:(id)m options:(NSDictionary *)opts request:(id)req
                             qos:(unsigned)q error:(NSError **)error;
@end

// Keep Metal 4 optional, including when compiling with the macOS 15 SDK.
@protocol SelkieM4Queue
- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value;
@end
@protocol SelkieM4Device
- (id<SelkieM4Queue>)newMTL4CommandQueue;
@end

namespace {
using namespace std::chrono;
using Clock = steady_clock;
using std::runtime_error;
using std::string;
using std::vector;
constexpr unsigned qos = 21;
constexpr auto timeout = milliseconds(5000);
constexpr char progName[] = "selkie.AneBridgeProgram";
constexpr char bridgeName[] = "selkie.AneGpuBridge";
// A fork may inherit locked mutexes and Objective-C objects owned by threads
// that no longer exist. Never enter the driver or run cleanup in that child.
static const pid_t modulePid = getpid();
// Lock order is bridge -> program -> state. Never hold the registry lock
// across a device fence, callback, model unload, or filesystem wipe.
static std::mutex g_state_mu;
static bool quarantined = false;
static size_t liveSurfaces = 0;
static uint64_t sequence = 0;
static size_t liveEvents = 0;
static size_t totalTempFilesWiped = 0;
static int lastTempWipeStatus = 0;
// Reservations span waits and the gap between arm and trigger in the caller.
static int unsatisfied_gpu_waits = 0;
static int activeBursts = 0;

void quarantine() {
    std::lock_guard state(g_state_mu);
    quarantined = true;
}

uint64_t nextSequence() {
    std::lock_guard state(g_state_mu);
    return ++sequence;
}

using selkie_ane::wipeDirectoryContentsAndRemove;
using selkie_ane::PerfConfig;
using selkie_ane::PerfRequest;
using selkie_ane::wipeRegularFileAndUnlink;

struct API {
    void *lib;
    Class descriptor, model, client, request, wrapper, events, wait, signal, event, device;
    id connection;
    NSDictionary *options;
    API() {
        lib = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
                     "AppleNeuralEngine", RTLD_NOW);
        if (!lib) throw runtime_error("AppleNeuralEngine unavailable");
        descriptor = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        model = NSClassFromString(@"_ANEInMemoryModel");
        client = NSClassFromString(@"_ANEClient");
        request = NSClassFromString(@"_ANERequest");
        wrapper = NSClassFromString(@"_ANEIOSurfaceObject");
        events = NSClassFromString(@"_ANESharedEvents");
        wait = NSClassFromString(@"_ANESharedWaitEvent");
        signal = NSClassFromString(@"_ANESharedSignalEvent");
        event = NSClassFromString(@"IOSurfaceSharedEvent");
        device = NSClassFromString(@"_ANEDeviceInfo");
        auto key = (NSString * __unsafe_unretained *)dlsym(lib, "kANEFDisableIOFencesUseSharedEventsKey");
        if (!descriptor || !model || !client || !request || !wrapper || !events || !wait ||
            !signal || !event || !device || !key || !*key)
            throw runtime_error("Incomplete ANE private API");
        auto fw = (NSString * __unsafe_unretained *)dlsym(lib, "kANEFEnableFWToFWSignal");
        NSString *fwKey = fw && *fw ? *fw : @"kANEFEnableFWToFWSignal";
        options = @{*key: @YES, fwKey: @YES};
        connection = [client sharedPrivateConnection];
        if (!connection) throw runtime_error("ANE private connection unavailable");
    }
};

API &api() {
    // Like the native registries, do not run a process-exit destructor for
    // this shared connection in a child that inherited the extension.
    static API &instance = *new API;
    return instance;
}

void requireHealthy() {
    std::lock_guard state(g_state_mu);
    if (quarantined) throw runtime_error("ANE runtime quarantined");
}

string errorText(const char *op, NSError *err) {
    return string(op) + ": " + (err ? err.description.UTF8String : "failed without NSError");
}

struct Decref {
    void operator()(PyObject *o) const { Py_XDECREF(o); }
};
using Ref = std::unique_ptr<PyObject, Decref>;

struct GilRelease {
    PyThreadState *state;
    GilRelease() : state(PyEval_SaveThread()) {}
    ~GilRelease() { PyEval_RestoreThread(state); }
    GilRelease(const GilRelease &) = delete;
};

struct Shape {
    int channels, spatial;
    size_t bytes() const { return size_t(channels) * spatial * 2; }
    static Shape parse(PyObject *obj) {
        int n, c, h, w;
        if (!PyArg_ParseTuple(obj, "iiii", &n, &c, &h, &w) || n != 1 || h != 1 ||
            c <= 0 || w <= 0 || int64_t(c) * w > (1 << 28))
            throw runtime_error("expected (1, channels, 1, spatial)");
        return {c, w};
    }
};

struct AneProgram;
struct Bridge;
// Keep uncertain flights pinned even at exit.
auto &programs = *new std::unordered_set<AneProgram *>;
auto &bridges = *new std::unordered_set<std::shared_ptr<Bridge>>;

template<typename Fn>
void attemptCleanup(Fn cleanup) noexcept {
    try {
        @try { cleanup(); }
        @catch (...) { quarantine(); }
    } catch (...) { quarantine(); }
}

struct AneProgram : std::enable_shared_from_this<AneProgram> {
    const pid_t ownerPid = getpid();
    std::mutex unload_mu;
    Shape input, output;
    id model, rawModel;
    NSDictionary *loadOptions;
    NSString *dir;
    std::string identifier, digest;
    uint64_t salt = 0, compileNs = 0;
    struct stat staged{};
    bool loaded = false;
    int users = 0;
    size_t tempFilesWiped = 0;
    size_t tempBytesWiped = 0;
    int tempWipeStatus = 0;

    PerfConfig perf;

    void compile(NSString *mil, NSData *blob, unsigned perf_stats_mask = 0,
                 const char *perf_stats_mode = "readback") {
        auto &a = api();
        // Whitespace makes identical twin descriptors process/instance local.
        // Each program must own its staging directory exclusively.
        NSMutableString *source = [mil mutableCopy];
        salt = (uint64_t(getpid()) << 32) | nextSequence();
        // Separate this extension's salt space from ane_runtime in the same PID.
        [source appendString:@"\n\t"];
        for (int i = 0; i < 64; ++i) [source appendString:(salt >> i & 1) ? @" " : @"\t"];
        NSData *text = [source dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": blob}};
        id desc = [a.descriptor modelWithMILText:text weights:weights optionsPlist:nil];
        model = [a.model inMemoryModelWithDescriptor:desc];
        NSString *hex = [model hexStringIdentifier];
        if (!model || !hex.length || !selkie_ane::validIdentifier(hex.UTF8String)
            || ![hex isEqualToString:hex.lastPathComponent])
            throw runtime_error("invalid ANE descriptor");
        // Apple's ANE daemon rejects verifyBundleAtPath outside NSTemporaryDirectory()
        // (DARWIN_USER_TEMP_DIR), so do not follow an overridden TMPDIR here.
        NSString *root = NSTemporaryDirectory();
        if (!root.length || !root.isAbsolutePath) throw runtime_error("invalid ANE temporary directory");
        NSString *path = [root stringByAppendingPathComponent:hex];
        {
            std::lock_guard state(g_state_mu);
            for (auto *p : programs)
                if ([p->dir isEqualToString:path]) throw runtime_error("ANE model already staged");
        }
        auto fm = NSFileManager.defaultManager;
        NSError *err = nil;
        if ([fm fileExistsAtPath:path]) throw runtime_error("ANE staging directory already exists");
        NSDictionary *mode = @{NSFilePosixPermissions: @0700};
        if (![fm createDirectoryAtPath:path withIntermediateDirectories:NO attributes:mode error:&err])
            throw runtime_error(errorText("create model directory", err));
        identifier = hex.UTF8String;
        if (lstat(path.fileSystemRepresentation, &staged) || !S_ISDIR(staged.st_mode)
            || staged.st_uid != getuid()) throw runtime_error("invalid staging identity");
        dir = path;
        NSString *wdir = [dir stringByAppendingPathComponent:@"weights"];
        if (![fm createDirectoryAtPath:wdir withIntermediateDirectories:NO attributes:mode error:&err] ||
            ![text writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] options:0 error:&err] ||
            ![blob writeToFile:[wdir stringByAppendingPathComponent:@"weight.bin"] options:0 error:&err])
            throw runtime_error(errorText("stage model", err));
        perf.configure(model, perf_stats_mask, perf_stats_mode);
        NSDictionary *compileOptions = perf.optionsWithPerfMask(@{}, a.lib);
        loadOptions = perf.optionsWithPerfMask(a.options, a.lib);
        errno = 0;
        if (![model compileWithQoS:qos options:compileOptions error:&err]) {
            if (!err && errno) throw runtime_error(string("ANE compile: ") + strerror(errno));
            throw runtime_error(errorText("compile", err));
        }
        if (![model loadWithQoS:qos options:loadOptions error:&err])
            throw runtime_error(errorText("load", err));
        loaded = true;
        rawModel = [model model];
        if (!rawModel) throw runtime_error("missing raw model");
        perf.configureRawModel(rawModel);
        std::lock_guard state(g_state_mu);
        programs.insert(this);
    }

    void unload() {
        if (ownerPid != getpid()) throw runtime_error("ANE program inherited across fork");
        if (tempWipeStatus) throw runtime_error("earlier ANE model directory wipe failed");
        {
            std::lock_guard state(g_state_mu);
            if (users) throw runtime_error("program has open bridges");
        }
        // Zero-overwrite, fsync, verify, and unlink staged MIL/weight files BEFORE
        // unloadWithQoS:/purgeCompiledModel remove the staging directory unzeroed.
        int wipeStatus = 0;
        if (dir) {
            size_t files = 0;
            const char *path = dir.UTF8String;
            wipeStatus = path ? wipeDirectoryContentsAndRemove(
                path, &files, &tempBytesWiped, &staged, AT_FDCWD, true) : EINVAL;
            tempFilesWiped += files;
            std::lock_guard state(g_state_mu);
            totalTempFilesWiped += files;
            if (wipeStatus) {
                if (!tempWipeStatus) tempWipeStatus = wipeStatus;
                lastTempWipeStatus = wipeStatus;
                quarantined = true;
                throw runtime_error("ANE staging wipe failed, retaining model and directory");
            }
        }
        NSError *err = nil;
        if (loaded && ![model unloadWithQoS:qos error:&err]) {
            quarantine();
            throw runtime_error(errorText("unload", err));
        }
        loaded = false;
        rawModel = nil;
        if (dir) {
            [model purgeCompiledModel];
            size_t extraFiles = 0;
            const char *path = dir.UTF8String;
            int tailStatus = path ? wipeDirectoryContentsAndRemove(
                path, &extraFiles, &tempBytesWiped, &staged, AT_FDCWD, true) : EINVAL;
            if (tailStatus == ENOENT) tailStatus = 0;
            tempFilesWiped += extraFiles;
            std::lock_guard state(g_state_mu);
            totalTempFilesWiped += extraFiles;
            if (!wipeStatus && tailStatus) {
                wipeStatus = tailStatus;
                if (!tempWipeStatus) tempWipeStatus = wipeStatus;
                lastTempWipeStatus = wipeStatus;
                quarantined = true;
            }
            if (wipeStatus)
                throw runtime_error(string("ANE model directory wipe failed: ") + strerror(wipeStatus));
            dir = nil;
        }
        model = nil;
        std::lock_guard state(g_state_mu);
        programs.erase(this);
    }
    void unload_nogil() {
        if (ownerPid != getpid()) throw runtime_error("ANE program inherited across fork");
        std::lock_guard lock(unload_mu);
        if (loaded || dir || model || tempWipeStatus) unload();
    }
    static void dispose(AneProgram *p) noexcept {
        if (p->ownerPid != getpid()) return;
        // A failed wipe must also pin ARC-owned members when this was the
        // last shared_ptr, including compile and capsule construction unwind.
        attemptCleanup([&] {
            p->unload_nogil();
            delete p;
        });
    }
};
using Program = std::shared_ptr<AneProgram>;

Program program(PyObject *obj) {
    auto ptr = static_cast<Program *>(PyCapsule_GetPointer(obj, progName));
    if (!ptr || !*ptr) throw runtime_error("expected an AneProgram");
    if ((*ptr)->ownerPid != getpid()) throw runtime_error("ANE program inherited across fork");
    return *ptr;
}

struct Surface {
    IOSurfaceRef ref = nullptr;
    id wrapper;
    size_t count = 0;
    bool failedScrub = false;

    void allocate(size_t bytes) {
        count = bytes;
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @(bytes), (id)kIOSurfaceHeight: @1,
            (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @(bytes),
            (id)kIOSurfaceAllocSize: @(bytes), (id)kIOSurfacePixelFormat: @0});
        if (!ref) throw runtime_error("IOSurfaceCreate failed");
        { std::lock_guard state(g_state_mu); ++liveSurfaces; }
        wrapper = [api().wrapper objectWithIOSurface:ref];
        if (!wrapper || IOSurfaceGetAllocSize(ref) < bytes)
            throw runtime_error("could not initialize ANE surface");
        if (!scrub()) {
            failedScrub = true;
            std::lock_guard state(g_state_mu);
            quarantined = true;
            throw runtime_error("initial ANE surface wipe failed");
        }
    }

    void copy(void *data, bool write) {
        IOSurfaceLockOptions flags = write ? 0 : kIOSurfaceLockReadOnly;
        if (IOSurfaceLock(ref, flags, nullptr)) throw runtime_error("IOSurface lock failed");
        void *base = IOSurfaceGetBaseAddress(ref);
        if (base) {
            if (write) memcpy(base, data, count);
            else memcpy(data, base, count);
        }
        if (IOSurfaceUnlock(ref, flags, nullptr) || !base) throw runtime_error("IOSurface copy failed");
    }

    bool scrub() {
        if (!ref || IOSurfaceLock(ref, 0, nullptr)) return false;
        size_t sz = IOSurfaceGetAllocSize(ref);
        auto *base = (uint8_t *)IOSurfaceGetBaseAddress(ref);
        bool ok = sz && base && !memset_s(base, sz, 0, sz);
        if (ok) {
            uint64_t diff = 0;
            size_t i = 0;
            if ((reinterpret_cast<uintptr_t>(base) & 7u) == 0u) {
                volatile uint64_t *words = reinterpret_cast<volatile uint64_t *>(base);
                size_t nw = sz >> 3;
                for (; i < nw; ++i) diff |= words[i];
                i = nw << 3;
            }
            volatile uint8_t *bytes = base;
            uint8_t tail = 0;
            for (; i < sz; ++i) tail |= bytes[i];
            ok = !diff && !tail;
            if (!ok && memset_s(base, sz, 0, sz) != 0) quarantine();
        }
        return !IOSurfaceUnlock(ref, 0, nullptr) && ok;
    }

    void release() {
        if (!ref) return;
        wrapper = nil;
        CFRelease(ref);
        ref = nullptr;
        std::lock_guard state(g_state_mu);
        --liveSurfaces;
    }
    ~Surface() {
        if (ref && !failedScrub && !scrub()) failedScrub = true;
        if (failedScrub) {
            // Pin the create reference and its live count on constructor unwind.
            quarantine();
            return;
        }
        release();
    }
};

struct Event {
    id io;
    id<MTLSharedEvent> gpu;

    void create(id<MTLDevice> dev, bool bridge) {
        io = [api().event new];
        if (!io) throw runtime_error("IOSurfaceSharedEvent unavailable");
        { std::lock_guard state(g_state_mu); ++liveEvents; }
        if (!bridge) return;
        mach_port_t port = [io eventPort];
        if (!MACH_PORT_VALID(port)) throw runtime_error("invalid IOSurface event port");
        @try {
            gpu = [(id)dev newSharedEventWithMachPort:port];
        } @finally {
            if (mach_port_deallocate(mach_task_self(), port) != KERN_SUCCESS)
                quarantine();
        }
        std::lock_guard state(g_state_mu);
        if (gpu) ++liveEvents;
        if (!gpu || quarantined) throw runtime_error("Metal shared event import failed");
    }

    void release() {
        if (gpu) {
            gpu = nil;
            std::lock_guard state(g_state_mu);
            --liveEvents;
        }
        if (io) {
            io = nil;
            std::lock_guard state(g_state_mu);
            --liveEvents;
        }
    }
    ~Event() { release(); }
};

// The ANE handler can run before evaluate returns. Neither callback owns a slot
// or a Python object. A timeout cannot turn a late callback into a use-after-free.
struct Flight {
    std::mutex mutex;
    std::condition_variable changed;
    bool started = false, returned = false, rejected = false, completed = false;
    bool gpuCommitted = false, gpuDone = true, failed = false;
    Clock::time_point gpuEnd;

    void record(bool submission, BOOL ok, NSError *err) {
        std::lock_guard lock(mutex);
        failed |= !ok || err != nil;
        if (submission) {
            returned = true;
            rejected = !ok;
        } else {
            completed = true;
        }
        changed.notify_all();
    }

    void prearm_nogil() {
        std::unique_lock lock(mutex);
        if (!changed.wait_for(lock, timeout, [&] { return started; })) {
            lock.unlock();
            throw runtime_error("ANE worker start timed out");
        }
        // Some versions keep evaluate blocked on the event. Give that call
        // the probe's 600 us head start without waiting on a circular fence.
        changed.wait_for(lock, microseconds(600), [&] { return returned || failed; });
        if (failed) throw runtime_error("ANE pre-arm failed");
    }

    void prearm() {
        GilRelease release;
        prearm_nogil();
    }
};

// Lanes may read the same writable buffer or overlapping views. Pin each
// exporter until the final input copy and scrub submitted inputs on unwind.
struct InputView {
    Py_buffer view{};
    bool scrub = false;
    InputView() = default;
    InputView(const InputView &) = delete;
    InputView &operator=(const InputView &) = delete;

    bool wipe() noexcept {
        if (!scrub) return true;
        if (memset_s(view.buf, view.len, 0, view.len) != 0) return false;
        scrub = false;
        return true;
    }
    ~InputView() {
        if (!wipe()) quarantine();
        if (view.obj) PyBuffer_Release(&view);
    }
};

struct Slot {
    Surface input, output, perfSurface;
    std::unique_ptr<PerfRequest> perf;
    Event event;
    id request;
    const std::shared_ptr<Flight> flight = std::make_shared<Flight>();
    bool active = false, used = false;
    uint64_t generation = 0;
    uint64_t target() const { return 2 * generation; }

    Slot(AneProgram &program, id<MTLDevice> dev, bool singleShot, id __strong &lastPerf) {
        input.allocate(program.input.bytes());
        output.allocate(program.output.bytes());
        if (program.perf.mask) {
            perf = std::make_unique<PerfRequest>(program.perf, lastPerf);
            if (program.perf.attach) perfSurface.allocate(PerfRequest::surfaceBytes);
        }
        event.create(dev, singleShot);
    }

    void submit(AneProgram &program, dispatch_queue_t queue, PyObject *x, bool direct, bool scrub,
                InputView &source) {
        if (PyBytes_Check(x)) {
            submit_raw(program, queue, PyBytes_AS_STRING(x), PyBytes_GET_SIZE(x), direct);
            return;
        }
        auto &view = source.view;
        if (PyObject_GetBuffer(x, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT))
            throw runtime_error("expected writable contiguous FP16 storage");
        bool raw = view.itemsize == 1 && view.ndim == 1 && !strcmp(view.format, "B");
        bool fp16 = view.itemsize == 2 && (!strcmp(view.format, "e") || !strcmp(view.format, "=e"))
            && view.ndim == 4 && view.shape[0] == 1 && view.shape[1] == program.input.channels
            && view.shape[2] == 1 && view.shape[3] == program.input.spatial;
        if ((!raw && !fp16) || !view.buf || uintptr_t(view.buf) % 2 || size_t(view.len) != input.count)
            throw runtime_error("invalid packed FP16 buffer");
        source.scrub = scrub;
        submit_raw(program, queue, view.buf, view.len, direct);
    }

    void submit_raw(AneProgram &program, dispatch_queue_t queue, const void *bytes,
                    size_t nbytes, bool direct) {
        if (active) throw runtime_error("ANE slot still in flight");
        if (!bytes || nbytes != input.count)
            throw runtime_error("expected FP16 bytes matching the compiled input shape");
        auto &a = api();
        input.copy(const_cast<void *>(bytes), true);
        uint64_t done = 2 * ++generation;
        id wait = [a.wait waitEventWithValue:done - 1 sharedEvent:event.io];
        id signal = [a.signal signalEventWithValue:done symbolIndex:0 eventType:0 sharedEvent:event.io];
        if (!wait || !signal) throw runtime_error("ANE event construction failed");
        id events = [a.events sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]];
        if (!events) throw runtime_error("ANE shared events unavailable");
        id req = [a.request requestWithInputs:@[input.wrapper] inputIndices:@[@0]
                                     outputs:@[output.wrapper] outputIndices:@[@0]
                               weightsBuffer:nil perfStats:nil procedureIndex:@0 sharedEvents:events];
        if (!req) throw runtime_error("ANE request construction failed");
        auto *stats = perf.get();
        if (stats) stats->prepare(req, perfSurface.ref);
        auto status = flight;
        // FrameDone calls the handler unconditionally for _ANESharedEvents.
        [req setCompletionHandler:^(BOOL ok, NSError *err) {
            if (modulePid != getpid()) return;
            status->record(false, ok, err);
        }];
        if (direct) [event.io setSignaledValue:done - 1];
        id model = program.model, raw = program.rawModel, client = a.connection;
        NSDictionary *options = program.loadOptions;
        {
            std::lock_guard lock(status->mutex);
            if (used && (!status->returned || !status->completed || !status->gpuDone ||
                         status->failed || status->rejected))
                throw runtime_error("ANE flight cannot be reused");
            status->started = status->returned = status->completed = false;
            status->gpuCommitted = false;
            status->gpuEnd = {};
        }
        request = req;
        used = active = true;
        dispatch_async(queue, ^{
            if (modulePid != getpid()) return;
            @autoreleasepool {
                @try {
                    NSError *err = nil;
                    if (!direct) {
                        std::lock_guard lock(status->mutex);
                        status->started = true;
                        status->changed.notify_all();
                    }
                    if (stats) stats->started = Clock::now();
                    BOOL ok = direct
                        ? [client doEvaluateDirectWithModel:raw options:options request:req qos:qos error:&err]
                        : [model evaluateWithQoS:qos options:options request:req error:&err];
                    if (stats) stats->returned = Clock::now();
                    status->record(true, ok, err);
                } @catch (...) {
                    // Unknown device ownership. Never fake a successful return.
                    std::lock_guard lock(status->mutex);
                    status->failed = true;
                    status->changed.notify_all();
                }
            }
        });
    }

    // A CPU rescue releases blocked firmware. It never authorizes output
    // consumption or substitutes for a missing completion callback.
    void advance(uint64_t value) {
        id<MTLSharedEvent> gpuEv = event.gpu;
        if (gpuEv && gpuEv.signaledValue < value) gpuEv.signaledValue = value;
    }

    bool drain(Clock::time_point limit) {
        auto f = flight;
        if (!active) return true;
        {
            std::unique_lock lock(f->mutex);
            if (!f->changed.wait_until(lock, limit, [&] {
                    return f->returned && (f->rejected || f->completed);
                })) return false;
            bool rejected = f->rejected;
            lock.unlock();
            // A rejected submission has no ANE work to signal the GPU.
            if (rejected) advance(target());
            else {
                auto ms = std::max<int64_t>(1, ceil<milliseconds>(limit - Clock::now()).count());
                if (![event.io waitUntilSignaledValue:target() timeoutMS:ms]) return false;
            }
            lock.lock();
            if (!f->changed.wait_until(lock, limit, [&] { return f->gpuDone; })) return false;
        }
        // Both dispatch return and the device fences precede readback. Keep
        // the request and the per-slot buffer pinned on every timeout above.
        if (perf) {
            perf->capturePerfStats(request);
            if (perfSurface.ref && !perfSurface.scrub()) {
                perfSurface.failedScrub = true;
                quarantine();
            }
        }
        request = nil;
        active = false;
        return true;
    }

    bool drain_nogil(Clock::time_point limit) {
        return drain(limit);
    }

    void consume(PyObject *out, bool scrub) {
        auto *bytes = reinterpret_cast<uint8_t *>(PyByteArray_AS_STRING(out));
        size_t nbytes = PyByteArray_GET_SIZE(out);
        GilRelease release;
        consume_raw(bytes, nbytes, scrub, Clock::now() + timeout);
    }

    void consume_raw(uint8_t *out, size_t nbytes, bool scrub, Clock::time_point limit) {
        if (!active || !out || nbytes != output.count) throw runtime_error("invalid ANE output");
        if (!drain_nogil(limit)) {
            quarantine();
            throw runtime_error("ANE or GPU completion timed out");
        }
        {
            std::lock_guard lock(flight->mutex);
            if (flight->failed || perfSurface.failedScrub) {
                quarantine();
                throw runtime_error("ANE or GPU evaluation failed");
            }
        }
        output.copy(out, false);
        if (scrub && !(int(input.scrub()) & int(output.scrub()))) {
            quarantine();
            throw runtime_error("ANE slot wipe failed");
        }
    }
};

using Bytes = vector<uint8_t>;

inline uint64_t fastChecksum64(const void *ptr, size_t n) noexcept {
    constexpr uint64_t kOff = 14695981039346656037ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    const auto *p = static_cast<const uint8_t *>(ptr);
    uint64_t h0 = kOff, h1 = kOff ^ 0x9e3779b97f4a7c15ULL;
    uint64_t h2 = kOff ^ 0xbf58476d1ce4e5b9ULL, h3 = kOff ^ 0x94d049bb133111ebULL;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ w0) * kPrime;
        h1 = (h1 ^ w1) * kPrime;
        h2 = (h2 ^ w2) * kPrime;
        h3 = (h3 ^ w3) * kPrime;
    }
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h0 = (h0 ^ w) * kPrime;
    }
    uint64_t tail = 0;
    for (size_t j = i; j < n; ++j) tail = (tail << 8) | p[j];
    if (i < n) h1 = (h1 ^ tail) * kPrime;
    return (((h0 ^ h1) * kPrime ^ h2) * kPrime ^ h3) * kPrime ^ uint64_t(n);
}

bool eraseBytes(Bytes &buf, SelkieRtWipeReceipt *receipt = nullptr) noexcept {
    if (buf.empty()) return true;
    bool ok = memset_s(buf.data(), buf.size(), 0, buf.size()) == 0;
    const volatile uint8_t *p = buf.data();
    size_t n = buf.size();
    uint64_t bits = 0;
    while (n && (reinterpret_cast<uintptr_t>(p) & 7u)) {
        bits |= *p++;
        --n;
    }
    const volatile uint64_t *w = reinterpret_cast<const volatile uint64_t *>(p);
    while (n >= 8) {
        bits |= *w++;
        n -= 8;
    }
    p = reinterpret_cast<const volatile uint8_t *>(w);
    while (n--) bits |= *p++;
    if (receipt) {
        receipt->verify_zero_u64 |= bits;
        if (ok && !bits) {
            receipt->wiped_bytes += buf.size();
            ++receipt->wiped_allocation_count;
        } else ++receipt->allocation_count;
    }
    return ok && !bits;
}

struct BurstData {
    vector<Bytes> inputs, refs;
    Bytes scratch;
    bool erased = false;

    bool wipe(SelkieRtWipeReceipt *receipt = nullptr) noexcept {
        bool ok = eraseBytes(scratch, receipt);
        for (auto &x : inputs) ok &= eraseBytes(x, receipt);
        for (auto &x : refs) ok &= eraseBytes(x, receipt);
        erased = ok;
        return ok;
    }
    static void dispose(BurstData *p) noexcept {
        if (modulePid != getpid()) return;
        // Export can unwind after only some inputs have been copied. Retain
        // the entire allocation if any part cannot be verified.
        if (!p->erased && !p->wipe()) {
            quarantine();
            return;
        }
        delete p;
    }
};
using BurstStorage = std::unique_ptr<BurstData, decltype(&BurstData::dispose)>;

struct Bridge : std::enable_shared_from_this<Bridge> {
    const pid_t ownerPid = getpid();
    std::mutex mu;
    bool vtable_exported = false;
    uint64_t reservedTicket = 0;
    BurstStorage data{nullptr, BurstData::dispose};
    SelkieRtWipeReceipt hostWipe{};
    SelkieRtWipeReceipt engineReceipt{};
    size_t slotCount = 0, surfaceCount = 0;
    int liveEventCount = 0;
    size_t engineTempFiles = 0;
    int engineTempStatus = 0;
    bool engineWiped = false;
    id lastPerf = nil;
    vector<Program> lanes;
    vector<std::unique_ptr<Slot>> slots;
    dispatch_queue_t queues[2];
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<SelkieM4Queue> m4;
    id<MTLSharedEvent> terminal, m4Done;
    uint64_t burstValue = 0, m4Value = 0, ticket = 0;
    Slot *armed = nullptr;
    int depth;
    bool scrub, busy = false, closed = false;
    size_t wiped = 0;

    Bridge(PyObject *models, int d, bool s) : depth(d), scrub(s) {
        if (d < 1 || d > 4 || !PyTuple_Check(models) || PyTuple_GET_SIZE(models) < 1 ||
            PyTuple_GET_SIZE(models) > 2) throw runtime_error("expected 1-2 lanes and depth 1-4");
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (!queue || ![dev respondsToSelector:@selector(newSharedEventWithMachPort:)])
            throw runtime_error("Metal event bridging unavailable");
        for (int i = 0; i < PyTuple_GET_SIZE(models); ++i) {
            auto p = program(PyTuple_GET_ITEM(models, i));
            std::lock_guard modelLock(p->unload_mu);
            if (!p->loaded) throw runtime_error("expected a loaded AneProgram");
            lanes.push_back(p);
            auto attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                                QOS_CLASS_USER_INTERACTIVE, 0);
            queues[i] = dispatch_queue_create("selkie.ane.gpu.lane", attr);
            if (!queues[i]) throw runtime_error("ANE dispatch queue unavailable");
            for (int j = 0; j < depth; ++j) {
                slots.push_back(std::make_unique<Slot>(*p, dev, j == 0, lastPerf));
                surfaceCount += slots.back()->perfSurface.ref ? 3 : 2;
            }
        }
        terminal = [dev newSharedEvent];
        if (!terminal) throw runtime_error("Metal burst event unavailable");
        slotCount = slots.size();
        // One IOSurface event per slot, one imported Metal event per lane,
        // and the terminal event shared by the lanes.
        liveEventCount = int(slotCount + lanes.size() + 1);
        std::lock_guard state(g_state_mu);
        ++liveEvents;
    }

    void releaseEvents() {
        if (terminal) {
            terminal = nil;
            std::lock_guard state(g_state_mu);
            --liveEvents;
        }
        if (m4Done) {
            m4Done = nil;
            std::lock_guard state(g_state_mu);
            --liveEvents;
        }
        liveEventCount = 0;
    }
    ~Bridge() { if (ownerPid == getpid()) releaseEvents(); }

    void commit(bool useM4) {
        auto f = armed->flight;
        id<MTLSharedEvent> gpuEv = armed->event.gpu;
        uint64_t done = armed->target();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) throw runtime_error("Metal command buffer unavailable");
        if (useM4) {
            if (![dev respondsToSelector:@selector(newMTL4CommandQueue)])
                throw runtime_error("Metal 4 queue unavailable");
            if (!m4) m4 = [(id<SelkieM4Device>)dev newMTL4CommandQueue];
            if (!m4Done) {
                m4Done = [dev newSharedEvent];
                if (m4Done) {
                    ++liveEventCount;
                    std::lock_guard state(g_state_mu);
                    ++liveEvents;
                }
            }
            if (!m4 || !m4Done) throw runtime_error("Metal 4 event setup failed");
            // A conventional command buffer observes the Metal 4 queue tail
            // so both paths have an explicit, bounded GPU completion callback.
            [cb encodeWaitForEvent:m4Done value:++m4Value];
        } else {
            [cb encodeSignalEvent:gpuEv value:done - 1];
            [cb encodeWaitForEvent:gpuEv value:done];
        }
        [cb addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
            if (modulePid != getpid()) return;
            auto end = Clock::now();
            std::lock_guard lock(f->mutex);
            f->gpuEnd = end;
            f->failed |= buffer.status != MTLCommandBufferStatusCompleted;
            f->gpuDone = true;
            f->changed.notify_all();
        }];
        if (useM4) {
            [m4 signalEvent:gpuEv value:done - 1];
            [m4 waitForEvent:gpuEv value:done];
            [m4 signalEvent:m4Done value:m4Value];
        }
        {
            std::lock_guard lock(f->mutex);
            f->gpuCommitted = true;
            f->gpuDone = false;
        }
        [cb commit];
    }

    void disarm() {
        if (!armed) return;
        armed = nullptr;
        ticket = 0;
        std::lock_guard state(g_state_mu);
        --unsatisfied_gpu_waits;
    }

    void releaseBurst() {
        if (!reservedTicket) return;
        std::lock_guard state(g_state_mu);
        --activeBursts;
        reservedTicket = 0;
    }

    void drainAll(Clock::time_point limit = Clock::now() + timeout) {
        // Only an abandoned prearm needs a producer. Device completion must
        // still come from the ANE and, for a committed shot, the GPU.
        if (armed) {
            bool gpuCommitted = false;
            if (armed->active) {
                std::lock_guard lock(armed->flight->mutex);
                gpuCommitted = armed->flight->gpuCommitted;
            }
            if (!gpuCommitted) armed->advance(armed->target() - 1);
        }
        bool drained = true;
        for (auto &slot : slots) drained &= slot->drain_nogil(limit);
        if (!drained) {
            quarantine();
            throw runtime_error("ANE bridge drain timed out, retaining in-flight resources");
        }
        disarm();
    }

    void close() {
        if (closed) return;
        if (busy) throw runtime_error("bridge has an active operation");
        busy = true;
        @try {
            drainAll();
            bool verified = true;
            for (auto &slot : slots) {
                for (Surface *surface : {&slot->input, &slot->output, &slot->perfSurface}) {
                    if (!surface->ref) continue;
                    wiped += IOSurfaceGetAllocSize(surface->ref);
                    if (!surface->scrub()) surface->failedScrub = true;
                    verified &= !surface->failedScrub;
                }
            }
            if (!verified) {
                quarantine();
                throw runtime_error("ANE bridge zero verification failed, retaining unverified surfaces");
            }
            for (auto &slot : slots) {
                for (Surface *surface : {&slot->input, &slot->output, &slot->perfSurface}) surface->release();
            }
            slots.clear();
            releaseEvents();
            queue = nil;
            m4 = nil;
            dev = nil;
            for (size_t i = 0; i < lanes.size(); ++i) queues[i] = nullptr;
            {
                std::lock_guard state(g_state_mu);
                for (auto &lane : lanes) --lane->users;
                bridges.erase(shared_from_this());
            }
            lanes.clear();
            closed = true;
        } @finally {
            busy = false;
        }
    }

    // Caller owns mu. External close must wipe the frozen buffers too, even
    // if a device fence subsequently times out and the bridge remains pinned.
    void close_nogil() {
        if (ownerPid != getpid()) throw runtime_error("ANE bridge inherited across fork");
        releaseBurst();
        if (data && !hostWipe.allocation_count) {
            if (data->wipe(&hostWipe)) data.reset();
            else {
                quarantine();
                (void)data.release();
            }
        }
        close();
        if (hostWipe.allocation_count) throw runtime_error("ANE host wipe failed");
    }
};

Bridge &bridge(PyObject *obj) {
    auto ptr = static_cast<std::shared_ptr<Bridge> *>(PyCapsule_GetPointer(obj, bridgeName));
    if (!ptr || !*ptr) throw runtime_error("expected an ANE GPU bridge");
    if ((*ptr)->ownerPid != getpid()) throw runtime_error("ANE bridge inherited across fork");
    return **ptr;
}

// During each released-GIL wait reject reentrant operations. Any exception,
// including an Objective-C exception, drains all work before allowing reuse.
struct Operation {
    Bridge &b;
    std::unique_lock<std::mutex> lock;
    bool burst, committed = true;
    Operation(Bridge &b, bool burst = false) : b(b), lock(b.mu, std::try_to_lock), burst(burst) {
        if (!lock || b.busy) throw runtime_error("ANE bridge busy");
        if (b.closed || b.vtable_exported) throw runtime_error("ANE bridge closed or exported");
        requireHealthy();
        if (burst) {
            std::lock_guard state(g_state_mu);
            if (unsatisfied_gpu_waits) throw runtime_error("single shot still armed");
            ++activeBursts;
        }
        b.busy = true;
    }
    ~Operation() {
        if (!committed) attemptCleanup([&] {
            GilRelease release;
            b.drainAll();
            for (auto &slot : b.slots)
                if (!(int(slot->input.scrub()) & int(slot->output.scrub()))) quarantine();
        });
        if (burst) {
            std::lock_guard state(g_state_mu);
            --activeBursts;
        }
        b.busy = false;
    }
};

// Until publication even a partially filled Python output is ours to wipe.
struct Outputs {
    vector<Ref> items;
    PyObject *allocate(size_t bytes) {
        Ref out(PyByteArray_FromStringAndSize(nullptr, bytes));
        if (!out) throw runtime_error("output allocation failed");
        items.push_back(std::move(out));
        return items.back().get();
    }
    PyObject *publish(PyObject *result) {
        if (result) items.clear();
        return result;
    }
    ~Outputs() {
        for (auto &item : items) {
            auto size = PyByteArray_GET_SIZE(item.get());
            if (memset_s(PyByteArray_AS_STRING(item.get()), size, 0, size) != 0) quarantine();
        }
    }
};

struct StateSnapshot {
    size_t models, surfaces, events, tempFiles;
    int waits, tempStatus;
    bool failed;
};

StateSnapshot snapshot() {
    std::lock_guard state(g_state_mu);
    return {programs.size(), liveSurfaces, liveEvents, totalTempFilesWiped,
            unsatisfied_gpu_waits, lastTempWipeStatus, quarantined};
}

PyObject *deviceInfo(PyObject *) {
    auto device = api().device;
    auto s = snapshot();
    return Py_BuildValue("{s:O,s:I,s:I,s:s,s:n,s:n,s:n,s:O,s:i,s:n,s:i}",
        "has_ane", [device hasANE] ? Py_True : Py_False,
        "num_anes", [device numANEs], "num_ane_cores", [device numANECores],
        "arch_type", [[device aneArchitectureType] description].UTF8String,
        "live_models", s.models, "live_iosurfaces", s.surfaces,
        "live_events", s.events, "quarantined", s.failed ? Py_True : Py_False,
        "unsatisfied_gpu_waits", s.waits,
        "temp_files_wiped", s.tempFiles, "temp_wipe_status", s.tempStatus);
}

PyObject *probePerfStatsSupport(PyObject *) {
    auto &a = api();
    return selkie_ane::probePerfStatsSupport(a.model, a.request);
}

PyObject *compileProgram(PyObject *args, PyObject *kwargs) {
    requireHealthy();
    const char *mil, *blob;
    Py_ssize_t size;
    PyObject *input, *output;
    PyObject *mask = nullptr;
    const char *mode = "readback";
    static const char *keys[] = {"mil", "blob", "input_shape", "output_shape",
                                 "perf_stats_mask", "perf_stats_mode", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sy#OO|Os", const_cast<char **>(keys),
                                    &mil, &blob, &size, &input, &output, &mask, &mode)) return nullptr;
    Program p(new AneProgram, AneProgram::dispose);
    p->input = Shape::parse(input);
    p->output = Shape::parse(output);
    p->digest = selkie_ane::logicalDigest(mil, blob, size);
    auto start = Clock::now();
    p->compile([NSString stringWithUTF8String:mil], [NSData dataWithBytes:blob length:size],
               PerfConfig::parseMask(mask), mode);
    p->compileNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    auto holder = std::make_unique<Program>(p);
    auto capsule = PyCapsule_New(holder.get(), progName, [](PyObject *obj) {
        if (modulePid != getpid()) return;
        auto ptr = static_cast<Program *>(PyCapsule_GetPointer(obj, progName));
        if (!ptr || (*ptr)->ownerPid != getpid()) return;
        @autoreleasepool { delete ptr; }
    });
    if (capsule) holder.release();
    return capsule;
}

PyObject *programInfo(PyObject *obj) {
    auto p = program(obj);
    return selkie_ane::programInfo(*p);
}

PyObject *unloadProgram(PyObject *obj) {
    auto p = program(obj);
    { GilRelease release; p->unload_nogil(); }
    auto failed = snapshot().failed;
    return Py_BuildValue("{s:s,s:n,s:[],s:i,s:n,s:n,s:i,s:O}",
        "hexStringIdentifier", p->identifier.c_str(), "wiped_bytes", p->tempBytesWiped,
        "cleanup_errors", "ane_temp_dirs_remaining", int(p->dir != nil),
        "temp_files_wiped", p->tempFilesWiped, "temp_bytes_wiped", p->tempBytesWiped,
        "temp_wipe_status", p->tempWipeStatus, "quarantined", failed ? Py_True : Py_False);
}

PyObject *openBridge(PyObject *args, PyObject *kwargs) {
    int depth = 4, scrub = 1;
    PyObject *models;
    static const char *keys[] = {"programs", "depth", "scrub", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|ip", const_cast<char **>(keys),
                                    &models, &depth, &scrub)) return nullptr;
    requireHealthy();
    auto b = std::make_shared<Bridge>(models, depth, scrub);
    auto holder = std::make_unique<std::shared_ptr<Bridge>>(b);
    {
        // Another bridge may have unloaded these models during construction.
        std::unique_lock first(b->lanes.front()->unload_mu, std::defer_lock);
        std::unique_lock last(b->lanes.back()->unload_mu, std::defer_lock);
        if (b->lanes.front() == b->lanes.back()) first.lock();
        else std::lock(first, last);
        std::lock_guard state(g_state_mu);
        for (auto &p : b->lanes)
            if (!p->loaded) throw runtime_error("ANE program unloaded while opening bridge");
        bridges.insert(b);
        for (auto &p : b->lanes) ++p->users;
    }
    auto capsule = PyCapsule_New(holder.get(), bridgeName, [](PyObject *obj) {
        if (modulePid != getpid()) return;
        auto raw = static_cast<std::shared_ptr<Bridge> *>(PyCapsule_GetPointer(obj, bridgeName));
        if (!raw || (*raw)->ownerPid != getpid()) return;
        @autoreleasepool {
            std::unique_ptr<std::shared_ptr<Bridge>> ptr(raw);
            attemptCleanup([&] {
                GilRelease release;
                std::lock_guard lock((*ptr)->mu);
                if (!(*ptr)->vtable_exported) (*ptr)->close_nogil();
            });
        }
    });
    if (capsule) holder.release();
    else attemptCleanup([&] { b->close_nogil(); });
    return capsule;
}

PyObject *lastPerfStats(PyObject *obj) {
    auto &b = bridge(obj);
    std::unique_lock lock(b.mu, std::try_to_lock);
    if (!lock || b.busy || b.closed) throw runtime_error("ANE bridge busy or closed");
    id record = b.lastPerf;
    lock.unlock();
    return selkie_ane::perfDict(record);
}

PyObject *closeBridge(PyObject *obj) {
    auto &b = bridge(obj);
    StateSnapshot s{};
    SelkieRtWipeReceipt r{};
    {
        GilRelease release;
        std::lock_guard lock(b.mu);
        if (!b.engineWiped) b.close_nogil();
        s = snapshot();
        if (b.engineWiped) {
            r = b.engineReceipt;
            s.tempFiles = b.engineTempFiles;
            s.tempStatus = b.engineTempStatus;
        } else {
            // Legacy close counts the allocations it wiped. The runtime
            // receipt uses allocation_count for the ones still outstanding.
            r.wiped_bytes = b.wiped;
            r.wiped_allocation_count = r.allocation_count = b.surfaceCount;
            r.verified_zero = r.residency_detached = 1;
            r.quarantined = s.failed;
        }
    }
    size_t count = b.slotCount;
    Ref ids(PyTuple_New(count));
    if (!ids) return nullptr;
    for (size_t i = 0; i < count; ++i) {
        auto slotId = PyLong_FromSize_t(i);
        if (!slotId) return nullptr;
        PyTuple_SET_ITEM(ids.get(), i, slotId);
    }
    return Py_BuildValue("{s:O,s:i,s:K,s:O,s:O,s:O,s:O,s:n,s:n,s:n,s:I,s:I,s:n,s:i}",
        "verified_zero", r.verified_zero ? Py_True : Py_False, "verify_zero_status", r.status,
        "wiped_bytes", (unsigned long long)r.wiped_bytes, "wiped_slots", ids.get(),
        "residency_detached", r.residency_detached ? Py_True : Py_False,
        "quarantine_triggered", r.quarantined ? Py_True : Py_False,
        "quarantined", r.quarantined ? Py_True : Py_False, "live_iosurfaces", s.surfaces,
        "live_events", s.events, "live_models", s.models, "allocation_count", r.allocation_count,
        "wiped_allocation_count", r.wiped_allocation_count,
        "temp_files_wiped", s.tempFiles, "temp_wipe_status", s.tempStatus);
}

PyObject *armSingleShot(PyObject *args) {
    PyObject *obj, *x;
    int lane;
    if (!PyArg_ParseTuple(args, "OiO", &obj, &lane, &x)) return nullptr;
    auto &b = bridge(obj);
    Operation op(b);
    if (lane < 0 || lane >= int(b.lanes.size())) throw runtime_error("invalid ANE lane");
    {
        std::lock_guard state(g_state_mu);
        if (unsatisfied_gpu_waits >= 1 || activeBursts)
            throw runtime_error("only one unsatisfied GPU wait allowed process-wide, outside bursts");
        ++unsatisfied_gpu_waits;
    }
    op.committed = false;
    Slot *target = b.slots[lane * b.depth].get();
    b.armed = target;
    try {
        InputView source;
        target->submit(*b.lanes[lane], b.queues[lane], x, false, b.scrub, source);
        if (!source.wipe()) throw runtime_error("failed input scrub");
        target->flight->prearm();
    } catch (...) {
        if (!target->active) b.disarm();
        else quarantine();
        throw;
    }
    b.ticket = nextSequence();
    auto result = PyLong_FromUnsignedLongLong(b.ticket);
    op.committed = result != nullptr;
    return result;
}

PyObject *triggerGpuRoundtrip(PyObject *args, PyObject *kwargs) {
    PyObject *obj, *ticket;
    int useM4 = 0;
    static const char *keys[] = {"br", "ticket", "use_m4_queue", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|p", const_cast<char **>(keys),
                                    &obj, &ticket, &useM4)) return nullptr;
    auto number = PyLong_AsUnsignedLongLong(ticket);
    if (PyErr_Occurred()) return nullptr;
    auto &b = bridge(obj);
    Operation op(b);
    if (!b.armed || !number || number != b.ticket) throw runtime_error("stale or foreign ANE ticket");
    op.committed = false;
    Outputs pending;
    PyObject *output = pending.allocate(b.armed->output.count);
    auto f = b.armed->flight;
    auto start = Clock::now();
    b.commit(useM4);
    b.armed->consume(output, b.scrub);
    auto end = Clock::now();
    b.disarm();
    op.committed = true;
    // Host timestamps: trigger through GPU completion handler, and through
    // all fences plus output copy and optional scrub, respectively.
    return pending.publish(Py_BuildValue("{s:d,s:d,s:O}",
        "gpu_rt_us", duration<double, std::micro>(f->gpuEnd - start).count(),
        "wall_us", duration<double, std::micro>(end - start).count(),
        "output_bytes", output));
}

PyObject *runAutonomousBurst(PyObject *args, PyObject *kwargs) {
    PyObject *obj, *inputs;
    int depth = 4;
    static const char *keys[] = {"br", "inputs_list", "depth", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|i", const_cast<char **>(keys),
                                    &obj, &inputs, &depth)) return nullptr;
    Ref xs(PySequence_Tuple(inputs));
    if (!xs) return nullptr;
    Py_ssize_t count = PyTuple_GET_SIZE(xs.get());
    auto &b = bridge(obj);
    if (!count || depth < 1 || depth > b.depth) throw runtime_error("empty burst or invalid depth");
    Operation op(b, true);
    op.committed = false;
    int lanes = int(b.lanes.size());
    Ref ys(PyList_New(count));
    if (!ys) return nullptr;
    Outputs pending;
    pending.items.reserve(count);
    vector<InputView> sources(count);
    // Reap in input order with up to depth independent flights on each lane.
    auto slot = [&](Py_ssize_t i) -> Slot & {
        return *b.slots[(i % lanes) * b.depth + (i / lanes) % depth];
    };
    auto consume = [&](Py_ssize_t i) {
        auto &s = slot(i);
        PyObject *out = pending.allocate(s.output.count);
        s.consume(out, b.scrub);
        PyList_SET_ITEM(ys.get(), i, Py_NewRef(out));
    };
    auto start = Clock::now();
    Py_ssize_t head = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        @autoreleasepool {
            if (i - head == depth * lanes) consume(head++);
            int lane = i % lanes;
            slot(i).submit(*b.lanes[lane], b.queues[lane], PyTuple_GET_ITEM(xs.get(), i), true, b.scrub,
                           sources[i]);
        }
    }
    for (auto &source : sources)
        if (!source.wipe()) throw runtime_error("failed input scrub");
    while (head < count) consume(head++);
    // Exactly one GPU-visible publication, after both lanes have joined.
    b.terminal.signaledValue = ++b.burstValue;
    auto value = b.terminal.signaledValue;
    if (value != b.burstValue) throw runtime_error("GPU burst signal failed");
    double us = duration<double, std::micro>(Clock::now() - start).count();
    op.committed = true;
    return pending.publish(Py_BuildValue("{s:O,s:d,s:d,s:i,s:i,s:K}",
        "outputs", ys.get(), "wall_us", us, "us_per_item", us / count,
        "lanes", lanes, "depth", depth, "gpu_signaled_value", (unsigned long long)value));
}

PyObject *shutdown(PyObject *) {
    vector<std::shared_ptr<Bridge>> open;
    vector<Program> loaded;
    {
        GilRelease release;
        {
            std::lock_guard state(g_state_mu);
            open.assign(bridges.begin(), bridges.end());
            loaded.reserve(programs.size());
            for (auto *p : programs)
                if (auto model = p->weak_from_this().lock()) loaded.push_back(std::move(model));
        }
        for (auto &b : open) attemptCleanup([&] {
            std::lock_guard lock(b->mu);
            b->close_nogil();
        });
        for (auto &p : loaded) attemptCleanup([&] { p->unload_nogil(); });
        std::lock_guard state(g_state_mu);
        if (!bridges.empty() || !programs.empty() || liveSurfaces || liveEvents ||
            unsatisfied_gpu_waits || activeBursts) {
            quarantined = true;
            throw runtime_error("ANE bridge shutdown left live models, surfaces or events");
        }
    }
    Py_RETURN_NONE;
}

template<class Fn>
int32_t nativeCall(Fn fn) noexcept {
    try {
        @try {
            @autoreleasepool { return fn(); }
        } @catch (...) { return -1; }
    } catch (...) { return -1; }
}

struct AneEngine {
    const pid_t ownerPid = getpid();
    SelkieRtEngineVTable table{SELKIE_RT_ABI_VERSION, sizeof(SelkieRtEngineVTable), 0, this,
                              submit, wait, wipe_and_verify, device_info, destroy_ctx};
    std::shared_ptr<Bridge> owner;
    vector<Program> saved;
    char name[64]{};
    int depth = 0, lanes = 0;
    bool unloadPrograms = true, wiped = false, failed = false;
    int remainingModels = 0;
    uint64_t ticks = 0, checksum = 0, gpuValue = 0;
    int itemCount = 0;
    double wallUs = 0;
    bool parity = false;
    static bool owned(void *ctx) noexcept {
        return ctx && static_cast<AneEngine *>(ctx)->ownerPid == getpid();
    }

    int liveModels() const {
        if (!unloadPrograms) return 0;
        if (wiped) return remainingModels;
        int count = 0;
        for (const auto &program : saved) {
            std::lock_guard lock(program->unload_mu);
            if (program->loaded || program->dir != nil) ++count;
        }
        return count;
    }

    static int32_t submit(void *ctx, const SelkieRtSubmitArgs *args, uint64_t *ticket) noexcept {
        if (!owned(ctx) || !args || !ticket || args->payload || args->payload_bytes) return -1;
        return nativeCall([&] {
            auto &x = *static_cast<AneEngine *>(ctx);
            auto &b = *x.owner;
            std::lock_guard lock(b.mu);
            if (x.wiped || x.failed || b.closed || !b.data || !b.vtable_exported ||
                b.busy || b.armed || b.reservedTicket) return -1;
            std::lock_guard state(g_state_mu);
            if (quarantined || unsatisfied_gpu_waits || sequence == UINT64_MAX) return -1;
            ++activeBursts;
            *ticket = b.reservedTicket = ++sequence;
            return 0;
        });
    }

    void burst(Clock::time_point limit) {
        auto &b = *owner;
        auto &data = *b.data;
        auto slot = [&](int i) -> Slot & {
            return *b.slots[(i % lanes) * b.depth + (i / lanes) % depth];
        };
        auto consume = [&](int i) {
            auto &s = slot(i);
            auto n = s.output.count;
            s.consume_raw(data.scratch.data(), n, b.scrub, limit);
            if (!data.refs.empty()) {
                const auto &ref = data.refs[data.refs.size() == 1 ? 0 : i];
                parity &= std::memcmp(data.scratch.data(), ref.data(), n) == 0;
            }
            checksum = (checksum ^ fastChecksum64(data.scratch.data(), n)) * 1099511628211ULL;
            if (!eraseBytes(data.scratch)) {
                quarantine();
                throw runtime_error("ANE output scratch wipe failed");
            }
        };
        checksum = 14695981039346656037ULL;
        parity = true;
        int head = 0;
        for (int i = 0; i < itemCount; ++i) {
            @autoreleasepool {
                if (i - head == depth * lanes) consume(head++);
                if (Clock::now() >= limit) throw runtime_error("ANE burst timed out");
                int lane = i % lanes;
                const auto &in = data.inputs[i];
                slot(i).submit_raw(*b.lanes[lane], b.queues[lane], in.data(), in.size(), true);
            }
        }
        while (head < itemCount) consume(head++);
        if (Clock::now() >= limit) throw runtime_error("ANE burst timed out");
        b.terminal.signaledValue = ++b.burstValue;
        gpuValue = b.terminal.signaledValue;
        if (gpuValue != b.burstValue) throw runtime_error("GPU burst signal failed");
    }

    static int32_t wait(void *ctx, uint64_t ticket, double ms, SelkieRtWaitResult *out) noexcept {
        if (!owned(ctx)) return -1;
        return nativeCall([&] {
            auto &x = *static_cast<AneEngine *>(ctx);
            auto &b = *x.owner;
            std::lock_guard lock(b.mu);
            if (!ticket || ticket != b.reservedTicket || x.wiped || b.closed || !b.data) return -1;
            struct Reservation {
                Bridge &bridge;
                ~Reservation() { bridge.releaseBurst(); }
            } reservation{b};
            if (!out || !(ms > 0) || !std::isfinite(ms) || ms > 1e12 || snapshot().failed) return -1;
            *out = {};
            auto start = Clock::now();
            auto limit = start + duration_cast<Clock::duration>(duration<double, std::milli>(ms));
            int status = nativeCall([&] {
                x.burst(limit);
                return 0;
            });
            if (status) {
                x.parity = false;
                if (!eraseBytes(b.data->scratch)) quarantine();
                attemptCleanup([&] { b.drainAll(std::max(limit, Clock::now() + timeout)); });
            }
            auto end = Clock::now();
            x.wallUs = duration<double, std::micro>(end - start).count();
            ++x.ticks;
            x.failed = status || !x.parity || end > limit;
            out->status = x.failed ? -1 : 0;
            out->start_ns = out->hw_start_ns = duration_cast<nanoseconds>(start.time_since_epoch()).count();
            out->end_ns = out->hw_end_ns = duration_cast<nanoseconds>(end.time_since_epoch()).count();
            out->hw_ms = x.wallUs / 1000;
            out->checksum = x.checksum;
            out->output_tokens_count = 2;
            out->output_tokens[0] = x.itemCount;
            out->output_tokens[1] = x.parity;
            return out->status;
        });
    }

    static int32_t wipe_and_verify(void *ctx, SelkieRtWipeReceipt *out) noexcept {
        if (!owned(ctx) || !out) return -1;
        return nativeCall([&] {
            auto &x = *static_cast<AneEngine *>(ctx);
            auto &b = *x.owner;
            std::lock_guard lock(b.mu);
            auto &r = b.engineReceipt;
            if (!x.wiped) {
                // Even an unauthorized external close leaves the engine
                // responsible for its saved program references.
                int status = b.closed ? -1 : nativeCall([&] {
                    b.close_nogil();
                    return 0;
                });
                r = b.hostWipe;
                if (b.closed) {
                    r.wiped_bytes += b.wiped;
                    r.wiped_allocation_count += b.surfaceCount;
                    r.residency_detached = 1;
                } else {
                    r.allocation_count += b.surfaceCount;
                }
                for (auto &program : x.saved) {
                    if (b.closed && x.unloadPrograms)
                        status |= nativeCall([&] { program->unload_nogil(); return 0; });
                    std::lock_guard modelLock(program->unload_mu);
                    b.engineTempFiles += program->tempFilesWiped;
                    r.wiped_bytes += program->tempBytesWiped;
                    if (!b.engineTempStatus) b.engineTempStatus = program->tempWipeStatus;
                }
                x.remainingModels = x.liveModels();
                x.saved.clear();
                r.live_resources = x.remainingModels + b.hostWipe.allocation_count;
                if (!b.closed) r.live_resources += b.surfaceCount + b.liveEventCount;
                r.verified_zero = !r.verify_zero_u64 && !r.allocation_count && !status && !b.engineTempStatus;
                r.quarantined = snapshot().failed || !r.verified_zero || r.live_resources || !b.closed;
                r.status = r.quarantined ? -1 : 0;
                b.engineWiped = x.wiped = true;
            }
            *out = r;
            return r.status;
        });
    }

    static int32_t device_info(void *ctx, SelkieRtDeviceInfo *out) noexcept {
        if (!owned(ctx) || !out) return -1;
        return nativeCall([&] {
            auto &x = *static_cast<AneEngine *>(ctx);
            auto &b = *x.owner;
            std::lock_guard lock(b.mu);
            auto s = snapshot();
            *out = {};
            out->abi_version = SELKIE_RT_ABI_VERSION;
            out->unit_cap = x.lanes;
            std::memcpy(out->engine_id, x.name, sizeof(x.name));
            out->live_episodes = !b.closed || bool(b.data) || b.engineReceipt.quarantined;
            out->live_models = x.liveModels();
            out->live_iosurfaces = b.closed ? 0 : b.surfaceCount;
            out->live_events = b.closed ? 0 : b.liveEventCount;
            out->quarantined = s.failed || b.engineReceipt.quarantined || (b.closed && !x.wiped);
            out->healthy = !out->quarantined;
            return out->healthy ? 0 : -1;
        });
    }

    static void destroy_ctx(void *ctx) noexcept {
        if (!owned(ctx)) return;
        SelkieRtWipeReceipt r{};
        wipe_and_verify(ctx, &r);
        nativeCall([&] {
            delete static_cast<AneEngine *>(ctx);
            return 0;
        });
    }
};

void destroyAneEngine(PyObject *cap) {
    if (modulePid != getpid()) return;
    auto *table = static_cast<SelkieRtEngineVTable *>(
        PyCapsule_GetPointer(cap, SELKIE_RT_VTABLE_CAPSULE_NAME));
    if (table && AneEngine::owned(table->ctx)) {
        GilRelease release;
        table->destroy_ctx(table->ctx);
    }
}

PyObject *exportEngineVtable(PyObject *args, PyObject *kwargs) {
    static const char *keys[] = {"br_cap", "inputs_list", "depth", "engine_id",
                                 "ref_output", "unload_programs", nullptr};
    PyObject *obj, *inputs, *ref = Py_None;
    int depth = 4, unload = 1;
    const char *name = "accel";
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|isOp", const_cast<char **>(keys),
                                     &obj, &inputs, &depth, &name, &ref, &unload)) return nullptr;
    Ref items(PySequence_Tuple(inputs));
    if (!items) return nullptr;
    Ref refs;
    if (ref != Py_None && !PyBytes_Check(ref) && !PyByteArray_Check(ref)) {
        refs.reset(PySequence_Tuple(ref));
        if (!refs) return nullptr;
    }
    auto n = PyTuple_GET_SIZE(items.get());
    auto x = std::make_unique<AneEngine>();
    if (!*name || std::strlen(name) >= sizeof(x->name) || n <= 0 || n > INT_MAX ||
        (refs && PyTuple_GET_SIZE(refs.get()) != n))
        throw runtime_error("invalid ANE engine name, input or reference count");
    auto &b = bridge(obj);
    std::unique_lock lock(b.mu, std::try_to_lock);
    if (!lock || b.closed || b.vtable_exported || b.armed || b.busy)
        throw runtime_error("ANE bridge closed, busy or already exported");
    requireHealthy();
    if (depth < 1 || depth > b.depth) throw runtime_error("invalid ANE burst depth");
    x->owner = b.shared_from_this();
    x->depth = depth;
    x->lanes = int(b.lanes.size());
    x->itemCount = int(n);
    x->unloadPrograms = unload;
    std::strcpy(x->name, name);
    for (auto &p : b.lanes)
        if (x->saved.empty() || x->saved.front() != p) x->saved.push_back(p);
    BurstStorage data(new BurstData, BurstData::dispose);
    auto copy = [](vector<Bytes> &dst, PyObject *src, size_t len) {
        const char *p = nullptr;
        if (PyBytes_Check(src) && size_t(PyBytes_GET_SIZE(src)) == len)
            p = PyBytes_AS_STRING(src);
        if (PyByteArray_Check(src) && size_t(PyByteArray_GET_SIZE(src)) == len)
            p = PyByteArray_AS_STRING(src);
        if (!p) throw runtime_error("expected packed FP16 bytes matching the compiled shape");
        dst.emplace_back(p, p + len);
    };
    size_t maxOutput = 0;
    for (int i = 0; i < n; ++i) {
        auto &lane = *b.lanes[i % x->lanes];
        copy(data->inputs, PyTuple_GET_ITEM(items.get(), i), lane.input.bytes());
        auto size = lane.output.bytes();
        maxOutput = std::max(maxOutput, size);
        if (refs) copy(data->refs, PyTuple_GET_ITEM(refs.get(), i), size);
        else if (ref != Py_None) {
            if (!i) copy(data->refs, ref, size);
            else if (size != data->refs.front().size()) throw runtime_error("reference size mismatch");
        }
    }
    data->scratch.resize(maxOutput);
    auto cap = PyCapsule_New(&x->table, SELKIE_RT_VTABLE_CAPSULE_NAME, destroyAneEngine);
    if (cap) {
        b.data = std::move(data);
        b.vtable_exported = true;
        x.release();
    }
    return cap;
}

PyObject *vtableLastStats(PyObject *cap) {
    if (PyCapsule_GetDestructor(cap) != destroyAneEngine)
        throw runtime_error("expected an ANE engine capsule");
    auto *table = static_cast<SelkieRtEngineVTable *>(
        PyCapsule_GetPointer(cap, SELKIE_RT_VTABLE_CAPSULE_NAME));
    if (!table) return nullptr;
    if (!AneEngine::owned(table->ctx)) throw runtime_error("ANE engine inherited across fork");
    auto &x = *static_cast<AneEngine *>(table->ctx);
    std::unique_lock lock(x.owner->mu);
    const auto ticks = x.ticks, checksum = x.checksum, gpuValue = x.gpuValue;
    const auto wallUs = x.wallUs;
    const auto tempFiles = x.owner->engineTempFiles;
    const int tempStatus = x.owner->engineTempStatus;
    const bool parity = x.parity, closed = x.owner->closed;
    const bool failed = snapshot().failed || x.owner->engineReceipt.quarantined || (closed && !x.wiped);
    lock.unlock();
    return Py_BuildValue("{s:K,s:d,s:i,s:O,s:K,s:K,s:n,s:i,s:O,s:O}",
        "ticks", (unsigned long long)ticks, "burst_wall_us", wallUs,
        "item_count", x.itemCount, "parity_ok", parity ? Py_True : Py_False,
        "checksum", (unsigned long long)checksum, "gpu_signaled_value", (unsigned long long)gpuValue,
        "temp_files_wiped", tempFiles, "temp_wipe_status", tempStatus,
        "closed", closed ? Py_True : Py_False,
        "quarantined", failed ? Py_True : Py_False);
}

template<auto Fn>
PyObject *guard(PyObject *, PyObject *args, PyObject *kw = nullptr) {
    if (modulePid != getpid()) {
        if constexpr (std::is_same_v<decltype(Fn), decltype(&shutdown)>) {
            if constexpr (Fn == shutdown) Py_RETURN_NONE;
        }
        PyErr_SetString(PyExc_RuntimeError, "ANE extension inherited across fork");
        return nullptr;
    }
    @autoreleasepool {
        @try {
            try {
                if constexpr (std::is_invocable_v<decltype(Fn), PyObject *, PyObject *>)
                    return Fn(args, kw);
                else return Fn(args);
            } catch (const std::exception &e) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, e.what());
            }
        } @catch (NSException *e) {
            PyErr_SetString(PyExc_RuntimeError, e.description.UTF8String);
        }
        return nullptr;
    }
}
template<auto Fn>
PyObject *call(PyObject *self, PyObject *args) { return guard<Fn>(self, args); }

PyMethodDef engineMethods[] = {
    {"program_info", call<programInfo>, METH_O, nullptr},
    {"probe_perf_stats_support", call<probePerfStatsSupport>, METH_NOARGS, nullptr},
    {"last_perf_stats", call<lastPerfStats>, METH_O, nullptr},
    {"export_engine_vtable", (PyCFunction)(void(*)(void))guard<exportEngineVtable>,
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {"vtable_last_stats", call<vtableLastStats>, METH_O, nullptr},
    {}
};
PyMethodDef methods[] = {
    {"device_info", call<deviceInfo>, METH_NOARGS, nullptr},
    {"compile_program", (PyCFunction)(void(*)(void))guard<compileProgram>, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"unload_program", call<unloadProgram>, METH_O, nullptr},
    {"open_bridge", (PyCFunction)(void(*)(void))guard<openBridge>, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"close_bridge", call<closeBridge>, METH_O, nullptr},
    {"arm_single_shot", call<armSingleShot>, METH_VARARGS, nullptr},
    {"trigger_gpu_roundtrip", (PyCFunction)(void(*)(void))guard<triggerGpuRoundtrip>,
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {"run_autonomous_burst", (PyCFunction)(void(*)(void))guard<runAutonomousBurst>,
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {"_shutdown", call<shutdown>, METH_NOARGS, nullptr},
    {}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_selkie_ane_gpu_bridge", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
} // namespace

PyMODINIT_FUNC PyInit__selkie_ane_gpu_bridge() {
    Ref result(PyModule_Create(&module));
    if (!result || PyModule_AddFunctions(result.get(), engineMethods) < 0) return nullptr;
    return result.release();
}
