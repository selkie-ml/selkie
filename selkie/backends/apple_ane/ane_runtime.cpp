#define PY_SSIZE_T_CLEAN
#define __STDC_WANT_LIB_EXT1__ 1
#include <Python.h>
#include "mil_wipe.h"
#include "program_info.h"
#include "perf_stats.h"
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// The selectors are dynamic. In particular, procedureIndex is an NSNumber.
@interface NSObject (SelkieANE)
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
                outputs:(NSArray *)outputs outputIndices:(NSArray *)oi procedureIndex:(NSNumber *)idx;
- (void)setSharedEvents:(id)events;
- (void)setSignaledValue:(uint64_t)value;
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)ms;
- (void)setCompletionHandler:(void (^)(BOOL, NSError *))handler;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)i eventType:(int64_t)t sharedEvent:(id)e;
- (BOOL)doEvaluateDirectWithModel:(id)m options:(NSDictionary *)opts request:(id)req
                             qos:(unsigned)q error:(NSError **)error;
@end

namespace {
using namespace std::chrono;
using Clock = steady_clock;
using std::runtime_error;
using std::string;
using std::vector;
constexpr unsigned qos = 21;
constexpr auto timeout = milliseconds(5000);
constexpr char progName[] = "selkie.AneProgram";
constexpr char epName[] = "selkie.AneEpisode";
static bool quarantined = false;
static size_t liveSurfaces = 0;
static uint64_t sequence = 0;
static size_t totalTempFilesWiped = 0;
static int lastTempWipeStatus = 0;
using selkie_ane::wipeDirectoryContentsAndRemove;
using selkie_ane::PerfConfig;
using selkie_ane::PerfRequest;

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
        options = @{*key: @YES};
        connection = [client sharedPrivateConnection];
        if (!connection) throw runtime_error("ANE private connection unavailable");
    }
};

API &api() {
    static API instance;
    return instance;
}

void requireHealthy() {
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
        if (!PyTuple_CheckExact(obj) || PyTuple_GET_SIZE(obj) != 4)
            throw runtime_error("expected an NCHW shape tuple");
        for (int i = 0; i < 4; ++i)
            if (!PyLong_CheckExact(PyTuple_GET_ITEM(obj, i)))
                throw runtime_error("expected integer shape dimensions");
        if (!PyArg_ParseTuple(obj, "iiii", &n, &c, &h, &w) || n != 1 || h != 1 ||
            c <= 0 || w <= 0 || w % 32 || int64_t(c) * w > (1 << 28))
            throw runtime_error("expected (1, channels, 1, spatial) with 64-byte aligned FP16 rows");
        return {c, w};
    }
    Ref array() const {
        Ref np(PyImport_ImportModule("numpy"));
        Ref result(np ? PyObject_CallMethod(np.get(), "empty", "(iiii)s", 1, channels, 1,
                                              spatial, "float16") : nullptr);
        if (!result) throw runtime_error("cannot allocate FP16 output");
        return result;
    }
};

struct Buffer {
    Py_buffer b{};
    Buffer(PyObject *a, Shape shape, bool writing = false) {
        if (PyObject_GetBuffer(a, &b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT |
                                      (writing ? PyBUF_WRITABLE : 0)) < 0)
            throw runtime_error("expected contiguous array");
        if (b.ndim != 4 || b.shape[0] != 1 || b.shape[1] != shape.channels ||
            b.shape[2] != 1 || b.shape[3] != shape.spatial || b.itemsize != 2 ||
            !b.format || (strcmp(b.format, "e") && strcmp(b.format, "=e")) ||
            size_t(b.len) != shape.bytes()) {
            PyBuffer_Release(&b);
            throw runtime_error("expected NCHW FP16 matching the compiled shape");
        }
    }
    ~Buffer() { PyBuffer_Release(&b); }
};

// If a later lane, allocation or callback fails, partial host copies never
// reach the Python session's output registry. Wipe them here before decref.
struct PendingOutputs {
    vector<std::unique_ptr<Buffer>> copies;
    void *track(PyObject *array, Shape shape) {
        copies.push_back(std::make_unique<Buffer>(array, shape, true));
        return copies.back()->b.buf;
    }
    PyObject *publish(PyObject *result) {
        if (result) copies.clear();
        return result;
    }
    ~PendingOutputs() {
        for (auto &copy : copies) {
            size_t bytes = copy->b.len;
            if (memset_s(copy->b.buf, bytes, 0, bytes) != 0) quarantined = true;
        }
    }
};

struct AneProgram;
struct AneEpisode;
// The GIL guards both registries. Keep uncertain flights pinned even at exit.
auto &programs = *new std::unordered_set<AneProgram *>;
auto &episodes = *new std::unordered_set<std::shared_ptr<AneEpisode>>;

template<typename Fn>
void attemptCleanup(Fn cleanup) noexcept {
    try {
        @try { cleanup(); }
        @catch (NSException *exception) { quarantined = true; }
    } catch (...) { quarantined = true; }
}

struct AneProgram : std::enable_shared_from_this<AneProgram> {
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
        salt = (uint64_t(getpid()) << 32) | ++sequence;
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
        for (auto *p : programs)
            if ([p->dir isEqualToString:path]) throw runtime_error("ANE model already staged");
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
        programs.insert(this);
    }

    void unload() {
        if (tempWipeStatus) throw runtime_error("earlier ANE model directory wipe failed");
        if (users) throw runtime_error("program has open episodes");
        // Zero-overwrite, fsync, verify, and unlink staged MIL/weight files BEFORE
        // unloadWithQoS:/purgeCompiledModel remove the staging directory unzeroed.
        if (dir) {
            size_t files = 0;
            const char *path = dir.UTF8String;
            int wipeStatus = path ? wipeDirectoryContentsAndRemove(
                path, &files, &tempBytesWiped, &staged, AT_FDCWD, true) : EINVAL;
            tempFilesWiped += files;
            totalTempFilesWiped += files;
            if (wipeStatus) {
                tempWipeStatus = wipeStatus;
                lastTempWipeStatus = wipeStatus;
                quarantined = true;
                throw runtime_error("ANE staging wipe failed, retaining model and directory");
            }
        }
        NSError *err = nil;
        if (loaded && ![model unloadWithQoS:qos error:&err]) {
            quarantined = true;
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
            totalTempFilesWiped += extraFiles;
            if (tailStatus) {
                tempWipeStatus = tailStatus;
                lastTempWipeStatus = tailStatus;
                quarantined = true;
                throw runtime_error(string("ANE model directory wipe failed: ") + strerror(tailStatus));
            }
            dir = nil;
        }
        model = nil;
        programs.erase(this);
    }
    ~AneProgram() {
        attemptCleanup([&] { unload(); });
        programs.erase(this);
    }
};
using Program = std::shared_ptr<AneProgram>;

Program program(PyObject *obj) {
    auto ptr = static_cast<Program *>(PyCapsule_GetPointer(obj, progName));
    if (!ptr || !(*ptr)->loaded) throw runtime_error("expected a loaded AneProgram");
    return *ptr;
}

struct Surface {
    IOSurfaceRef ref = nullptr;
    id wrapper;
    size_t count = 0;

    void allocate(size_t bytes) {
        count = bytes;
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @(bytes), (id)kIOSurfaceHeight: @1,
            (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @(bytes),
            (id)kIOSurfaceAllocSize: @(bytes), (id)kIOSurfacePixelFormat: @0});
        if (!ref) throw runtime_error("IOSurfaceCreate failed");
        ++liveSurfaces;
        wrapper = [api().wrapper objectWithIOSurface:ref];
        if (!wrapper || IOSurfaceGetAllocSize(ref) < bytes || !scrub())
            throw runtime_error("could not initialize ANE surface");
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

    bool scrub(bool inject = false, bool observe = false) {
        if (!ref || IOSurfaceLock(ref, 0, nullptr)) {
            quarantined = true;
            return false;
        }
        size_t sz = IOSurfaceGetAllocSize(ref);
        auto *base = (uint8_t *)IOSurfaceGetBaseAddress(ref);
        bool ok = sz && base && (observe || !memset_s(base, sz, 0, sz));
        if (ok) {
            if (inject) base[sz - 1] = 1;
            // Full byte-coverage zero check using aligned 4x uint64_t loads with a
            // compiler barrier so -O3 cannot elide verification (17x faster than
            // byte-by-byte volatile reads on 3 MiB IOSurfaces).
            uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            size_t i = 0;
            size_t head = (8u - (reinterpret_cast<uintptr_t>(base) & 7u)) & 7u;
            if (head > sz) head = sz;
            volatile uint8_t *bytes = base;
            for (; i < head; ++i) d0 |= bytes[i];
            size_t words_end = i + ((sz - i) & ~size_t(31));
            for (; i < words_end; i += 32) {
                uint64_t w0, w1, w2, w3;
                memcpy(&w0, base + i, 8);
                memcpy(&w1, base + i + 8, 8);
                memcpy(&w2, base + i + 16, 8);
                memcpy(&w3, base + i + 24, 8);
                d0 |= w0; d1 |= w1; d2 |= w2; d3 |= w3;
            }
            for (; i < sz; ++i) d0 |= bytes[i];
            asm volatile("" : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : : "memory");
            uint64_t diff = d0 | d1 | d2 | d3;
            ok = !diff;
            if (diff && !observe && memset_s(base, sz, 0, sz) != 0) quarantined = true;
        }
        return !IOSurfaceUnlock(ref, 0, nullptr) && ok;
    }

    void release() {
        if (!ref) return;
        wrapper = nil;
        CFRelease(ref);
        ref = nullptr;
        --liveSurfaces;
    }
    ~Surface() {
        if (!ref) return;
        // The episode retained this reference after a failed wipe. If retry
        // also fails, keep the allocation pinned until process teardown.
        if (scrub()) release();
        else quarantined = true;
    }
};

// The handler may run before the dispatch call returns. Fence both, and
// never let a late callback refer to a recycled slot or Python object.
struct Flight {
    std::mutex mutex;
    std::condition_variable changed;
    bool returned = false, completed = false;
    string error;

    void record(bool submission, BOOL ok, NSError *err) {
        std::lock_guard lock(mutex);
        if (!ok || err) {
            error = errorText(submission ? "submit" : "completion", err);
            if (submission && !ok) completed = true; // rejected, no device ownership
        }
        if (submission) returned = true;
        else completed = true;
        changed.notify_all();
    }
};

struct Slot {
    enum State { FREE, WRITING, SUBMITTED, WAITING, DEVICE_DONE, CONSUMING, SCRUBBING };
    State state = FREE;
    Surface inSurf, outSurf;
    id event;
    id request;
    uint64_t generation = 0, ticket = 0;
    Clock::time_point start;
    std::shared_ptr<Flight> flight;
    AneProgram *p;
    std::unique_ptr<Surface> perfSurface;
    size_t perfBytesWiped = 0, perfCount = 0;

    Slot(AneProgram *program, id __strong &lastPerf) : p(program) {
        if (p->perf.mask) perf = std::make_unique<PerfRequest>(p->perf, lastPerf);
        inSurf.allocate(p->input.bytes());
        outSurf.allocate(p->output.bytes());
        event = [api().event new];
        if (!event) throw runtime_error("shared event unavailable");
    }

    std::unique_ptr<PerfRequest> perf;

    id makeRequest() {
        id req = [api().request requestWithInputs:@[inSurf.wrapper] inputIndices:@[@0]
                                        outputs:@[outSurf.wrapper] outputIndices:@[@0] procedureIndex:@0];
        if (perf && req) {
            if (p->perf.attach) {
                perfSurface = std::make_unique<Surface>();
                perfSurface->allocate(PerfRequest::surfaceBytes);
            }
            perf->prepare(req, perfSurface ? perfSurface->ref : nullptr);
        }
        return req;
    }

    bool evaluate(id req, NSError **err) {
        if (perf) perf->started = Clock::now();
        bool ok = req && [api().connection doEvaluateDirectWithModel:p->rawModel options:p->loadOptions
                                                             request:req qos:qos error:err];
        if (perf) perf->returned = Clock::now();
        return ok;
    }

    void finishPerf(id req) {
        perf->capturePerfStats(req);
        if (!perfSurface) return;
        if (!perfSurface->scrub()) {
            quarantined = true;
            throw runtime_error("ANE stats surface wipe failed");
        }
        perfBytesWiped += IOSurfaceGetAllocSize(perfSurface->ref);
        ++perfCount;
        perfSurface->release();
        perfSurface.reset();
    }

    void submit(dispatch_queue_t queue, void *input) {
        auto &a = api();
        inSurf.copy(input, true);
        uint64_t ready = generation * 2 - 1;
        id wait = [a.wait waitEventWithValue:ready sharedEvent:event];
        id signal = [a.signal signalEventWithValue:ready + 1 symbolIndex:0 eventType:0 sharedEvent:event];
        if (!wait || !signal) throw runtime_error("ANE event construction failed");
        id events = [a.events sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]];
        request = makeRequest();
        if (!events || !request) throw runtime_error("ANE request construction failed");
        auto status = flight = std::make_shared<Flight>();
        [request setSharedEvents:events];
        // FrameDone calls this unconditionally when shared events are attached.
        [request setCompletionHandler:^(BOOL ok, NSError *err) {
            status->record(false, ok, err);
        }];
        [event setSignaledValue:ready];
        state = SUBMITTED;
        Slot *slot = this;
        dispatch_async(queue, ^{
            @autoreleasepool {
                @try {
                    NSError *err = nil;
                    BOOL ok = slot->evaluate(slot->request, &err);
                    status->record(true, ok, err);
                } @catch (NSException *exception) {
                    // Unknown device ownership. Leave the flight pinned until
                    // the bounded drain quarantines this runtime.
                    std::lock_guard lock(status->mutex);
                    status->error = exception.description.UTF8String;
                }
            }
        });
    }

    void fence(Clock::time_point limit) {
        if (state != SUBMITTED || !flight) throw runtime_error("invalid ANE ticket state");
        state = WAITING;
        auto f = flight;
        id ev = event;
        uint64_t target = generation * 2;
        NSException *failure = nil;
        bool timed_out = false;
        bool event_timed_out = false;
        try {
            GilRelease release;
            std::unique_lock lock(f->mutex);
            timed_out = !f->changed.wait_until(lock, limit, [&] {
                return f->returned && f->completed;
            });
            if (!timed_out && f->error.empty()) {
                lock.unlock();
                auto ms = std::max<int64_t>(0, duration_cast<milliseconds>(limit - Clock::now()).count());
                @try {
                    event_timed_out = ![ev waitUntilSignaledValue:target timeoutMS:ms];
                } @catch (NSException *e) {
                    failure = e;
                }
            }
        } catch (...) {
            quarantined = true;
            throw;
        }
        // An uncertain completion stays WAITING. Close must never free its surfaces.
        if (failure) {
            quarantined = true;
            @throw failure;
        }
        if (timed_out) {
            quarantined = true;
            throw runtime_error("ANE callback drain timed out, retaining in-flight surfaces");
        }
        if (event_timed_out) {
            quarantined = true;
            throw runtime_error("ANE event timed out, retaining in-flight surfaces");
        }
        if (state != WAITING || generation * 2 != target || flight != f) {
            quarantined = true;
            throw runtime_error("ANE slot changed during wait");
        }
        state = DEVICE_DONE;
        if (perf) finishPerf(request);
    }

    double consume(void *output, bool scrub) {
        fence(Clock::now() + timeout);
        if (state != DEVICE_DONE) throw runtime_error("invalid ANE ticket state");
        state = CONSUMING;
        string error;
        {
            std::lock_guard lock(flight->mutex);
            error = flight->error;
        }
        if (error.empty()) outSurf.copy(output, false);
        recycle(scrub || !error.empty());
        if (!error.empty()) throw runtime_error(error);
        return duration<double, std::micro>(Clock::now() - start).count();
    }

    void recycle(bool scrub) {
        state = SCRUBBING;
        request = nil;
        flight.reset();
        if (perfSurface) perfSurface.reset(); // Unsubmitted or failed request.
        if (scrub) {
            bool ok = inSurf.scrub();
            ok &= outSurf.scrub();
            if (!ok) {
                quarantined = true;
                throw runtime_error("ANE slot wipe failed");
            }
        }
        state = FREE;
    }
};

// Own one acquisition until it is consumed. A failure in another lane or
// in host allocation must also drain this request. Never recycle WAITING
// (device ownership uncertain) or a later acquisition of the same slot.
struct PendingSlot {
    Slot *slot = nullptr;
    uint64_t generation = 0;

    Slot &track(Slot &s) {
        slot = &s;
        generation = s.generation;
        return s;
    }

    ~PendingSlot() {
        if (!slot || slot->generation != generation || slot->state == Slot::FREE) return;
        attemptCleanup([&] {
            if (slot->state == Slot::SUBMITTED) slot->fence(Clock::now() + timeout);
            if (slot->state == Slot::DEVICE_DONE || slot->state == Slot::CONSUMING ||
                slot->state == Slot::WRITING) slot->recycle(true);
        });
    }
};

struct AneEpisode : std::enable_shared_from_this<AneEpisode> {
    id lastPerf = nil;
    vector<Program> lanes;
    vector<std::unique_ptr<Slot>> slots;
    dispatch_queue_t queues[2];
    int depth;
    int active_ops = 0;
    bool scrub, closing = false, closed = false, fault = false, verified = true;
    size_t wiped = 0;

    AneEpisode(PyObject *models, int d, bool s) : depth(d), scrub(s) {
        if (d < 1 || d > 4 || !PyTuple_Check(models) || PyTuple_GET_SIZE(models) < 1 ||
            PyTuple_GET_SIZE(models) > 2) throw runtime_error("expected 1-2 lanes and depth 1-4");
        for (int i = 0; i < PyTuple_GET_SIZE(models); ++i) {
            auto p = program(PyTuple_GET_ITEM(models, i));
            lanes.push_back(p);
            auto attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                                 QOS_CLASS_USER_INTERACTIVE, 0);
            queues[i] = dispatch_queue_create("selkie.ane.lane", attr);
            if (!queues[i]) throw runtime_error("ANE dispatch queue unavailable");
            for (int j = 0; j < depth; ++j) slots.push_back(std::make_unique<Slot>(p.get(), lastPerf));
        }
    }

    Slot &acquire(int lane) {
        requireHealthy();
        if (closing || lane < 0 || lane >= int(lanes.size())) throw runtime_error("invalid lane or closed episode");
        for (int i = 0; i < depth; ++i) {
            Slot &s = *slots[lane * depth + i];
            if (s.state == Slot::FREE) {
                s.state = Slot::WRITING;
                s.start = Clock::now();
                s.ticket = 0; // Only submitAsync publishes a waitable ticket.
                ++s.generation;
                return s;
            }
        }
        throw runtime_error("no free ANE slot");
    }

    Slot &submit(int lane, PyObject *x) {
        if (lane < 0 || lane >= int(lanes.size())) throw runtime_error("invalid ANE lane");
        Buffer input(x, lanes[lane]->input);
        auto &s = acquire(lane);
        try { s.submit(queues[lane], input.b.buf); }
        catch (...) {
            if (s.state == Slot::WRITING) s.recycle(true);
            throw;
        }
        return s;
    }

    void close() {
        if (closed) return;
        if (active_ops > 0) throw runtime_error("ANE episode has active operations");
        if (closing) throw runtime_error("ANE episode pinned after drain failure");
        closing = true;
        auto limit = Clock::now() + timeout;
        bool uncertain = false;
        for (auto &s : slots) {
            if (s->state == Slot::SUBMITTED) attemptCleanup([&] { s->fence(limit); });
            if (s->state == Slot::WAITING || s->state == Slot::SUBMITTED) {
                // Retain the flight and its program, but scrub unrelated slots.
                uncertain = true;
                continue;
            }
            s->state = Slot::SCRUBBING;
            s->request = nil;
            s->flight.reset();
            for (Surface *surface : {&s->inSurf, &s->outSurf}) {
                bool ok = surface->scrub(fault);
                fault = false;
                if (!ok) {
                    quarantined = true;
                    verified = false;
                    continue;  // Keep the reference for the destructor's retry.
                }
                wiped += IOSurfaceGetAllocSize(surface->ref);
                surface->release();
            }
            s->event = nil;
            if (!s->inSurf.ref && !s->outSurf.ref) s->state = Slot::FREE;
        }
        if (uncertain) {
            quarantined = true;
            verified = false;
            throw runtime_error("ANE completion uncertain");
        }
        for (auto &p : lanes) --p->users;
        lanes.clear();
        closed = true;
        episodes.erase(shared_from_this());
    }
};

struct ActiveOperation {
    AneEpisode &ep;
    explicit ActiveOperation(AneEpisode &ep) : ep(ep) { ++ep.active_ops; }
    ~ActiveOperation() { --ep.active_ops; }
    ActiveOperation(const ActiveOperation &) = delete;
};

AneEpisode &episode(PyObject *obj) {
    auto ptr = static_cast<std::shared_ptr<AneEpisode> *>(PyCapsule_GetPointer(obj, epName));
    if (!ptr || (*ptr)->closing) throw runtime_error("expected open AneEpisode");
    return **ptr;
}

// _ANEDeviceInfo does not expose bonding. Read the same DeviceProperties
// dictionary that ioreg reports, without adding an IOKit link dependency.
PyObject *bondedSupported() {
    auto match = (decltype(&IOServiceNameMatching))dlsym(RTLD_DEFAULT, "IOServiceNameMatching");
    auto find = (decltype(&IOServiceGetMatchingService))dlsym(RTLD_DEFAULT, "IOServiceGetMatchingService");
    auto read = (decltype(&IORegistryEntryCreateCFProperty))dlsym(RTLD_DEFAULT, "IORegistryEntryCreateCFProperty");
    auto release = (decltype(&IOObjectRelease))dlsym(RTLD_DEFAULT, "IOObjectRelease");
    if (!match || !find || !read || !release) return Py_None;
    io_service_t svc = find(kIOMainPortDefault, match("H11ANE"));
    if (!svc) return Py_None;
    NSDictionary *properties = CFBridgingRelease(read(svc, CFSTR("DeviceProperties"), nullptr, 0));
    release(svc);
    NSNumber *bonded = properties[@"ANEDevicePropertyBondedModeSupported"];
    if (!bonded) return Py_None;
    return bonded.boolValue ? Py_True : Py_False;
}

PyObject *deviceInfo(PyObject *) {
    auto device = api().device;
    size_t events = 0, outstanding = 0;
    for (const auto &ep : episodes) {
        for (const auto &slot : ep->slots) {
            events += slot->event != nil;
            outstanding += slot->state == Slot::WAITING || slot->state == Slot::SUBMITTED;
        }
    }
    return Py_BuildValue("{s:O,s:I,s:I,s:s,s:O,s:n,s:n,s:O,s:n,s:i,s:n,s:n,s:n}",
        "has_ane", [device hasANE] ? Py_True : Py_False,
        "num_anes", [device numANEs], "num_ane_cores", [device numANECores],
        "arch_type", [[device aneArchitectureType] description].UTF8String,
        "bonded_supported", bondedSupported(), "live_models", programs.size(),
        "live_iosurfaces", liveSurfaces, "quarantined", quarantined ? Py_True : Py_False,
        "temp_files_wiped", totalTempFilesWiped, "temp_wipe_status", lastTempWipeStatus,
        "live_episodes", episodes.size(), "live_events", events, "outstanding_waits", outstanding);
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
    auto p = std::make_shared<AneProgram>();
    p->input = Shape::parse(input);
    p->output = Shape::parse(output);
    p->digest = selkie_ane::logicalDigest(mil, blob, size);
    auto start = Clock::now();
    p->compile([NSString stringWithUTF8String:mil], [NSData dataWithBytes:blob length:size],
               PerfConfig::parseMask(mask), mode);
    p->compileNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    auto holder = std::make_unique<Program>(p);
    auto capsule = PyCapsule_New(holder.get(), progName, [](PyObject *obj) {
        @autoreleasepool { delete static_cast<Program *>(PyCapsule_GetPointer(obj, progName)); }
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
    p->unload();
    return Py_BuildValue("{s:s,s:n,s:[],s:i,s:n,s:n,s:i,s:O}",
        "hexStringIdentifier", p->identifier.c_str(), "wiped_bytes", p->tempBytesWiped,
        "cleanup_errors", "ane_temp_dirs_remaining", int(p->dir != nil),
        "temp_files_wiped", p->tempFilesWiped, "temp_bytes_wiped", p->tempBytesWiped,
        "temp_wipe_status", p->tempWipeStatus, "quarantined", quarantined ? Py_True : Py_False);
}

PyObject *openEpisode(PyObject *args, PyObject *kwargs) {
    requireHealthy();
    int depth = 4, scrub = 0;
    PyObject *models;
    static const char *keys[] = {"programs", "depth", "scrub", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|ip", const_cast<char **>(keys),
                                    &models, &depth, &scrub)) return nullptr;
    auto ep = std::make_shared<AneEpisode>(models, depth, scrub);
    auto holder = std::make_unique<std::shared_ptr<AneEpisode>>(ep);
    episodes.insert(ep);
    for (auto &p : ep->lanes) ++p->users;
    auto capsule = PyCapsule_New(holder.get(), epName, [](PyObject *obj) {
        @autoreleasepool {
            std::unique_ptr<std::shared_ptr<AneEpisode>> ptr(
                static_cast<std::shared_ptr<AneEpisode> *>(PyCapsule_GetPointer(obj, epName)));
            // Shutdown may already own the drain. A failed drain stays in episodes.
            if (ptr && !(*ptr)->closing) attemptCleanup([&] { (*ptr)->close(); });
        }
    });
    if (capsule) holder.release();
    else attemptCleanup([&] { ep->close(); });
    return capsule;
}

PyObject *lastPerfStats(PyObject *obj) {
    return selkie_ane::perfDict(episode(obj).lastPerf);
}

PyObject *closeEpisode(PyObject *obj) {
    auto &ep = episode(obj);
    ep.close();
    size_t wipedSlots = 0, allocations = ep.slots.size() * 2;
    for (auto &s : ep.slots) {
        if (s->state == Slot::FREE) ++wipedSlots;
        allocations += s->perfCount;
        ep.wiped += s->perfBytesWiped;
    }
    Ref ids(PyTuple_New(wipedSlots));
    if (!ids) return nullptr;
    size_t index = 0;
    for (size_t i = 0; i < ep.slots.size(); ++i) {
        if (ep.slots[i]->state != Slot::FREE) continue;
        auto slotId = PyLong_FromSize_t(i);
        if (!slotId) return nullptr;
        PyTuple_SET_ITEM(ids.get(), index, slotId);
        ++index;
    }
    return Py_BuildValue("{s:O,s:i,s:n,s:O,s:O,s:O,s:n,s:n,s:n,s:n,s:i}",
        "verified_zero", ep.verified ? Py_True : Py_False, "verify_zero_status", !ep.verified,
        "wiped_bytes", ep.wiped, "wiped_slots", ids.get(), "residency_detached", ep.verified ? Py_True : Py_False,
        "quarantine_triggered", quarantined ? Py_True : Py_False,
        "live_iosurfaces", liveSurfaces, "live_models", programs.size(),
        "allocation_count", allocations,
        "temp_files_wiped", totalTempFilesWiped, "temp_wipe_status", lastTempWipeStatus);
}

PyObject *evalSync(PyObject *args) {
    PyObject *obj, *x;
    if (!PyArg_ParseTuple(args, "OO", &obj, &x)) return nullptr;
    auto &ep = episode(obj);
    ActiveOperation op(ep);
    auto p = ep.lanes.front();
    Buffer input(x, p->input);
    Ref result = p->output.array();
    PendingOutputs pending;
    void *output = pending.track(result.get(), p->output);
    PendingSlot acquired;
    Slot &s = acquired.track(ep.acquire(0));
    s.inSurf.copy(input.b.buf, true);
    NSError *error = nil;
    id req = s.makeRequest();
    bool ok = s.evaluate(req, &error);
    if (s.perf) s.finishPerf(req);
    if (!ok || error) {
        s.recycle(true);
        throw runtime_error(errorText("evaluate", error));
    }
    s.outSurf.copy(output, false);
    s.recycle(ep.scrub);
    return pending.publish(result.release());
}

PyObject *submitAsync(PyObject *args) {
    PyObject *obj, *x;
    int lane;
    if (!PyArg_ParseTuple(args, "OiO", &obj, &lane, &x)) return nullptr;
    auto &ep = episode(obj);
    ActiveOperation op(ep);
    auto ticket = ++sequence;
    Ref value(PyLong_FromUnsignedLongLong(ticket));
    if (!value) return nullptr;
    ep.submit(lane, x).ticket = ticket;
    return value.release();
}

PyObject *waitAsync(PyObject *args) {
    PyObject *obj, *value;
    if (!PyArg_ParseTuple(args, "OO", &obj, &value)) return nullptr;
    auto ticket = PyLong_AsUnsignedLongLong(value);
    if (PyErr_Occurred()) return nullptr;
    auto &ep = episode(obj);
    ActiveOperation op(ep);
    for (size_t index = 0; index < ep.slots.size(); ++index) {
        auto &s = ep.slots[index];
        if (!ticket || s->ticket != ticket || s->state != Slot::SUBMITTED) continue;
        auto lane = index / ep.depth;
        if (lane >= ep.lanes.size() || s->p != ep.lanes[lane].get())
            throw runtime_error("invalid ANE ticket lane");
        auto generation = s->generation;
        PendingSlot acquired;
        acquired.track(*s);
        auto shape = s->p->output;
        Ref result = shape.array();
        PendingOutputs pending;
        void *output = pending.track(result.get(), shape);
        // NumPy allocation and buffer acquisition can run Python before fence().
        if (s->state != Slot::SUBMITTED || s->generation != generation || s->ticket != ticket)
            throw runtime_error("stale or foreign ANE ticket");
        double elapsed = s->consume(output, ep.scrub);
        return pending.publish(Py_BuildValue("(Od)", result.get(), elapsed));
    }
    throw runtime_error("stale or foreign ANE ticket");
}

PyObject *dualSharded(PyObject *args) {
    PyObject *obj, *x;
    if (!PyArg_ParseTuple(args, "OO", &obj, &x)) return nullptr;
    auto &ep = episode(obj);
    ActiveOperation op(ep);
    if (ep.lanes.size() != 2) throw runtime_error("expected two ANE lanes");
    auto left = ep.lanes[0]->output, right = ep.lanes[1]->output;
    if (left.spatial != right.spatial) throw runtime_error("different spatial widths");
    Shape combined{left.channels + right.channels, left.spatial};
    Ref result = combined.array();
    PendingOutputs pending;
    void *output = pending.track(result.get(), combined);
    PendingSlot leftSlot, rightSlot;
    Slot &first = leftSlot.track(ep.submit(0, x));
    Slot &second = rightSlot.track(ep.submit(1, x));
    first.consume(output, ep.scrub);
    second.consume(static_cast<char *>(output) + left.bytes(), ep.scrub);
    return pending.publish(result.release());
}

PyObject *pipeline(PyObject *args, PyObject *kwargs) {
    PyObject *obj, *inputs;
    int depth = 4;
    static const char *keys[] = {"ep", "inputs_list", "depth", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|i", const_cast<char **>(keys),
                                    &obj, &inputs, &depth)) return nullptr;
    auto &ep = episode(obj);
    ActiveOperation op(ep);
    if (depth < 1 || depth > ep.depth) throw runtime_error("invalid pipeline depth");
    Ref xs(PySequence_Tuple(inputs));
    if (!xs) return nullptr;
    Py_ssize_t count = PyTuple_GET_SIZE(xs.get());
    if (!count) throw runtime_error("empty pipeline");
    Ref ys(PyList_New(count));
    if (!ys) return nullptr;
    int lanes = int(ep.lanes.size());
    // At most D independent flights per lane. Reap in input order even if
    // the two queues complete out of order. No output shares surface memory.
    vector<PendingSlot> ring(depth * lanes);
    PendingOutputs pending;
    pending.copies.reserve(count);
    auto consume = [&](Py_ssize_t i) {
        auto &pendingSlot = ring[i % ring.size()];
        auto &s = *pendingSlot.slot;
        if (pendingSlot.generation != s.generation) throw runtime_error("stale ANE slot");
        Ref result = s.p->output.array();
        s.consume(pending.track(result.get(), s.p->output), ep.scrub);
        PyList_SET_ITEM(ys.get(), i, result.release());
    };
    auto start = Clock::now();
    Py_ssize_t head = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (i - head == Py_ssize_t(ring.size())) consume(head++);
        ring[i % ring.size()].track(ep.submit(i % lanes, PyTuple_GET_ITEM(xs.get(), i)));
    }
    while (head < count) consume(head++);
    double us = duration<double, std::micro>(Clock::now() - start).count();
    return pending.publish(Py_BuildValue("(O{s:d,s:d,s:i,s:i})", ys.get(), "wall_us", us,
                           "throughput", 1e6 * count / us, "depth", depth, "lanes", lanes));
}

PyObject *testWipeFault(PyObject *obj) {
    episode(obj).fault = true;
    Py_RETURN_NONE;
}

PyObject *testIsZero(PyObject *obj) {
    for (auto &s : episode(obj).slots) {
        if (s->state != Slot::FREE) throw runtime_error("cannot inspect a busy slot");
        if (!s->inSurf.scrub(false, true) || !s->outSurf.scrub(false, true)) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

PyObject *testModelPath(PyObject *obj) {
    return PyUnicode_FromString(program(obj)->dir.UTF8String);
}

PyObject *shutdown(PyObject *) {
    vector<std::shared_ptr<AneEpisode>> open(episodes.begin(), episodes.end());
    vector<Program> loaded;
    loaded.reserve(programs.size());
    for (auto p : programs) loaded.push_back(p->shared_from_this());
    for (auto &ep : open) attemptCleanup([&] { ep->close(); });
    for (auto &p : loaded) attemptCleanup([&] { p->unload(); });
    Py_RETURN_NONE;
}

template<auto Fn>
PyObject *guard(PyObject *, PyObject *args, PyObject *kw = nullptr) {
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

PyMethodDef methods[] = {
    {"program_info", call<programInfo>, METH_O, nullptr},
    {"probe_perf_stats_support", call<probePerfStatsSupport>, METH_NOARGS, nullptr},
    {"last_perf_stats", call<lastPerfStats>, METH_O, nullptr},
    {"device_info", call<deviceInfo>, METH_NOARGS, nullptr},
    {"compile_program", (PyCFunction)(void(*)(void))guard<compileProgram>, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"unload_program", call<unloadProgram>, METH_O, nullptr},
    {"open_episode", (PyCFunction)(void(*)(void))guard<openEpisode>, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"close_episode", call<closeEpisode>, METH_O, nullptr},
    {"eval_sync", call<evalSync>, METH_VARARGS, nullptr},
    {"submit_async", call<submitAsync>, METH_VARARGS, nullptr},
    {"wait_async", call<waitAsync>, METH_VARARGS, nullptr},
    {"eval_dual_sharded", call<dualSharded>, METH_VARARGS, nullptr},
    {"run_async_pipeline", (PyCFunction)(void(*)(void))guard<pipeline>, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"_test_wipe_fault", call<testWipeFault>, METH_O, nullptr},
    {"_test_is_zero", call<testIsZero>, METH_O, nullptr},
    {"_test_model_path", call<testModelPath>, METH_O, nullptr},
    {"_shutdown", call<shutdown>, METH_NOARGS, nullptr},
    {}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_selkie_apple_ane", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
} // namespace

PyMODINIT_FUNC PyInit__selkie_apple_ane() { return PyModule_Create(&module); }
