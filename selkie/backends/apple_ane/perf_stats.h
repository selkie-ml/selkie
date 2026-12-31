#pragma once

#include <Python.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>

@interface NSObject (SelkieANEPerf)
- (void)setPerfStatsMask:(unsigned)mask;
- (void)setPerfStats:(id)stats;
@end

namespace selkie_ane {

// No Python objects in a flight. The bridge also drains on native threads.
// Only translate our own snapshot, never an arbitrary framework object.
inline PyObject *perfDict(NSDictionary *snapshot) {
    PyObject *result = PyDict_New();
    if (!result) return nullptr;
    for (NSString *key in snapshot) {
        id value = snapshot[key];
        PyObject *item;
        if ([value isKindOfClass:NSDictionary.class]) item = perfDict(value);
        else if ([value isKindOfClass:NSString.class]) item = PyUnicode_FromString([value UTF8String]);
        else if (value == (__bridge id)kCFBooleanTrue || value == (__bridge id)kCFBooleanFalse)
            item = PyBool_FromLong([value boolValue]);
        else if ([value isKindOfClass:NSNumber.class]) {
            const char type = *[(NSNumber *)value objCType];
            if (std::strchr("fd", type)) item = PyFloat_FromDouble([value doubleValue]);
            else if (std::strchr("CSILQ", type))
                item = PyLong_FromUnsignedLongLong([value unsignedLongLongValue]);
            else item = PyLong_FromLongLong([value longLongValue]);
        } else item = Py_NewRef(Py_None);
        if (!item || PyDict_SetItemString(result, key.UTF8String, item) < 0) {
            Py_XDECREF(item);
            Py_DECREF(result);
            return nullptr;
        }
        Py_DECREF(item);
    }
    return result;
}

inline PyObject *probePerfStatsSupport(Class model, Class request) {
    @try {
        Class stats = NSClassFromString(@"_ANEPerformanceStats");
        Class surface = NSClassFromString(@"_ANEPerformanceStatsIOSurface");
        return perfDict(@{
            @"setPerfStatsMask:": @([model instancesRespondToSelector:@selector(setPerfStatsMask:)]),
            @"driverMaskForANEFMask:": @([stats respondsToSelector:NSSelectorFromString(@"driverMaskForANEFMask:")]),
            @"perfStats": @([request instancesRespondToSelector:NSSelectorFromString(@"perfStats")]),
            @"perfStatsArray": @([request instancesRespondToSelector:NSSelectorFromString(@"perfStatsArray")]),
            @"setPerfStats:": @([request instancesRespondToSelector:@selector(setPerfStats:)]),
            @"_ANEPerformanceStats": @(stats != Nil),
            @"_ANEPerformanceStatsIOSurface": @(surface != Nil),
            @"objectWithIOSurface:statType:": @([surface respondsToSelector:NSSelectorFromString(@"objectWithIOSurface:statType:")]),
            @"stats": @([surface instancesRespondToSelector:NSSelectorFromString(@"stats")]),
            @"hwExecutionTime": @([stats instancesRespondToSelector:NSSelectorFromString(@"hwExecutionTime")]),
            @"performanceCounters": @([stats instancesRespondToSelector:NSSelectorFromString(@"performanceCounters")]),
            @"perfCounterData": @([stats instancesRespondToSelector:NSSelectorFromString(@"perfCounterData")]),
            @"pStatsRawData": @([stats instancesRespondToSelector:NSSelectorFromString(@"pStatsRawData")]),
        });
    } @catch (NSException *) {
        return perfDict(@{@"perf_stats_error": @"ANE selector probe failed"});
    }
}

struct PerfConfig {
    unsigned mask = 0;
    NSNumber *driverMask = nil;
    NSString *error = nil;
    bool attach = false;

    static unsigned parseMask(PyObject *value) {
        if (!value) return 0;
        if (!PyLong_CheckExact(value)) throw std::invalid_argument("expected an unsigned perf_stats_mask");
        auto parsed = PyLong_AsUnsignedLong(value);
        if (PyErr_Occurred() || parsed > std::numeric_limits<unsigned>::max())
            throw std::invalid_argument("perf_stats_mask out of range");
        return static_cast<unsigned>(parsed);
    }

    NSDictionary *optionsWithPerfMask(NSDictionary *base, void *lib) {
        if (!mask) return base;
        @try {
            auto symbol = (NSString * __unsafe_unretained *)dlsym(lib, "kANEFPerformanceStatsMaskKey");
            NSString *key = symbol && *symbol ? *symbol : @"kANEFPerformanceStatsMask";
            NSMutableDictionary *options = [base mutableCopy];
            options[key] = @(mask);
            return [options copy];
        } @catch (NSException *) {
            error = @"ANE performance mask options failed";
            return base;
        }
    }

    void configureRawModel(id rawModel) {
        if (!mask) return;
        @try {
            if ([rawModel respondsToSelector:@selector(setPerfStatsMask:)])
                [rawModel setPerfStatsMask:mask];
            else error = @"raw model setPerfStatsMask: unavailable";
        } @catch (NSException *) {
            error = @"raw model setPerfStatsMask: failed";
        }
    }

    void configure(id model, unsigned requested, const char *mode) {
        mask = requested;
        if (std::strcmp(mode, "attach") && std::strcmp(mode, "readback"))
            throw std::invalid_argument("expected perf_stats_mode 'attach' or 'readback'");
        @try {
            if ([model respondsToSelector:@selector(setPerfStatsMask:)])
                [model setPerfStatsMask:mask];
            else error = @"setPerfStatsMask: unavailable";
        } @catch (NSException *) {
            error = @"setPerfStatsMask: failed";
        }
        if (!mask || error) return;
        attach = !std::strcmp(mode, "attach");
        @try {
            Class stats = NSClassFromString(@"_ANEPerformanceStats");
            SEL sel = NSSelectorFromString(@"driverMaskForANEFMask:");
            if ([stats respondsToSelector:sel]) {
                NSMethodSignature *sig = [stats methodSignatureForSelector:sel];
                if (sig.numberOfArguments == 3 && std::strchr("IiQq", *sig.methodReturnType) &&
                    std::strchr("IiQq", *[sig getArgumentTypeAtIndex:2])) {
                    // NSInvocation copies precisely the encoded width, including
                    // when the framework uses NSUInteger on little-endian arm64.
                    uint64_t input = mask, output = 0;
                    NSInvocation *call = [NSInvocation invocationWithMethodSignature:sig];
                    call.selector = sel;
                    [call setArgument:&input atIndex:2];
                    [call invokeWithTarget:stats];
                    [call getReturnValue:&output];
                    driverMask = @(output);
                } else error = @"unsupported driverMaskForANEFMask: signature";
            }
        } @catch (NSException *) {
            error = @"driverMaskForANEFMask: failed";
        }
    }
};

// Read object getters by exact selector (including pStatsRawData). KVC
// boxes scalar results. Never interpret a pointer return as an object.
inline id perfValue(id obj, NSString *name, NSMutableDictionary *record) {
    @try {
        SEL sel = NSSelectorFromString(name);
        if (![obj respondsToSelector:sel]) return nil;
        NSMethodSignature *sig = [obj methodSignatureForSelector:sel];
        if (sig.numberOfArguments != 2 || !std::strchr("@cCsSiIlLqQfdB", *sig.methodReturnType))
            return nil;
        if (*sig.methodReturnType == '@') {
            NSInvocation *call = [NSInvocation invocationWithMethodSignature:sig];
            call.selector = sel;
            [call invokeWithTarget:obj];
            __unsafe_unretained id result = nil;
            [call getReturnValue:&result];
            return result;
        }
        return [obj valueForKey:name];
    } @catch (NSException *) {
        record[@"perf_stats_error"] = [name stringByAppendingString:@" read failed"];
        return nil;
    }
}

inline bool perfNumber(id value) {
    return [value isKindOfClass:NSNumber.class] && std::isfinite([value doubleValue]);
}

inline NSDictionary *counterDeltas(NSDictionary *previous, NSDictionary *current) {
    NSMutableDictionary *deltas = [NSMutableDictionary dictionary];
    for (NSString *key in current) {
        NSNumber *before = previous[key], *after = current[key];
        if (!before) continue;
        if (std::strchr("fd", *before.objCType) || std::strchr("fd", *after.objCType)) {
            double delta = after.doubleValue - before.doubleValue;
            if (delta >= 0 && std::isfinite(delta)) deltas[key] = @(delta);
        } else {
            // Widen before subtracting so even mixed signed/unsigned NSNumbers
            // preserve single ticks above 2^53 and a reset cannot wrap around.
            auto integer = [](NSNumber *n) -> __int128 {
                if (std::strchr("CSILQ", *n.objCType)) return n.unsignedLongLongValue;
                return n.longLongValue;
            };
            auto delta = integer(after) - integer(before);
            if (delta >= 0 && delta <= std::numeric_limits<uint64_t>::max())
                deltas[key] = @(static_cast<uint64_t>(delta));
        }
    }
    return deltas;
}

inline void readPerfObject(id obj, NSMutableDictionary *record, NSMutableDictionary *counters) {
    if (!obj) return;
    NSNumber *ns = perfValue(obj, @"hwExecutionTime", record);
    if (perfNumber(ns) && ns.doubleValue >= 0 && [record[@"hw_exec_ns"] doubleValue] == 0) {
        record[@"hw_exec_ns"] = ns;
        record[@"hw_exec_us"] = @(ns.doubleValue / 1000.0);
        record[@"perf_stats_class"] = NSStringFromClass([obj class]);
    }
    id values = perfValue(obj, @"performanceCounters", record);
    if ([values isKindOfClass:NSDictionary.class]) {
        for (id key in values) {
            if (![key isKindOfClass:NSString.class] && ![key isKindOfClass:NSNumber.class]) continue;
            id value = [(NSDictionary *)values objectForKey:key];
            NSString *name = [key isKindOfClass:NSString.class] ? key : [(NSNumber *)key stringValue];
            if (perfNumber(value)) counters[name] = value;
        }
    } else if ([values isKindOfClass:NSArray.class]) {
        NSUInteger index = 0;
        for (id value in values) {
            if (perfNumber(value)) counters[@(index).stringValue] = value;
            ++index;
        }
    } else if (perfNumber(values)) counters[@"performanceCounters"] = values;
    NSData *data = perfValue(obj, @"perfCounterData", record);
    if ([data isKindOfClass:NSData.class]) {
        record[@"perf_counter_data_len"] = @(data.length);
        // Only the named hardware-counter payload can supply a prefix.
        // Never export bytes from raw stats, an IOSurface, or a request.
        if (data.length && data.length <= 64 &&
            [obj isKindOfClass:NSClassFromString(@"_ANEPerformanceStats")]) {
            NSMutableString *prefix = [NSMutableString string];
            const auto *bytes = static_cast<const unsigned char *>(data.bytes);
            for (NSUInteger i = 0; i < data.length && i < 16; ++i)
                [prefix appendFormat:@"%02x", unsigned(bytes[i])];
            record[@"perf_counter_data_hex_prefix"] = prefix;
        }
    }
    NSData *raw = perfValue(obj, @"pStatsRawData", record);
    if ([raw isKindOfClass:NSData.class]) record[@"p_stats_raw_data_len"] = @(raw.length);
}

struct PerfRequest {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t surfaceBytes = 64 * 1024;
    const PerfConfig &config;
    id __strong &last;
    id attached = nil;
    NSString *error = nil;
    Clock::time_point started, returned;

    PerfRequest(const PerfConfig &config, id __strong &last) : config(config), last(last) {}

    void prepare(id request, IOSurfaceRef surface) {
        error = config.error;
        attached = nil;
        if (!surface) return;
        @try {
            Class cls = NSClassFromString(@"_ANEPerformanceStatsIOSurface");
            SEL factory = NSSelectorFromString(@"objectWithIOSurface:statType:");
            if ([cls respondsToSelector:factory] &&
                [request respondsToSelector:@selector(setPerfStats:)]) {
                NSMethodSignature *sig = [cls methodSignatureForSelector:factory];
                NSMethodSignature *setter = [request methodSignatureForSelector:@selector(setPerfStats:)];
                if (sig.numberOfArguments != 4 || *sig.methodReturnType != '@' ||
                    !std::strchr("^@", *[sig getArgumentTypeAtIndex:2]) ||
                    !std::strchr("@iIQq", *[sig getArgumentTypeAtIndex:3]) ||
                    setter.numberOfArguments != 3 || *setter.methodReturnType != 'v' ||
                    *[setter getArgumentTypeAtIndex:2] != '@') {
                    error = @"unsupported ANE performance attachment signature";
                    return;
                }
                NSInvocation *call = [NSInvocation invocationWithMethodSignature:sig];
                call.selector = factory;
                [call setArgument:&surface atIndex:2];
                // statType:0 is boxed only for a framework expecting an object.
                uint64_t zero = 0;
                __unsafe_unretained NSNumber *boxed = @0;
                if (*[sig getArgumentTypeAtIndex:3] == '@') [call setArgument:&boxed atIndex:3];
                else [call setArgument:&zero atIndex:3];
                [call invokeWithTarget:cls];
                __unsafe_unretained id wrapper = nil;
                [call getReturnValue:&wrapper];
                if (wrapper) {
                    [request setPerfStats:@[wrapper]];
                    attached = wrapper;
                    return;
                }
            }
            error = @"performance attachment unavailable";
        } @catch (NSException *) {
            error = @"performance attachment rejected";
        }
    }

    void capturePerfStats(id request) {
        using Microseconds = std::chrono::duration<double, std::micro>;
        const auto completed = Clock::now();
        @try {
            NSMutableDictionary *counters = [NSMutableDictionary dictionary];
            NSMutableDictionary *record = [@{
                @"perf_stats_mask": @(config.mask),
                @"driver_mask": config.driverMask ?: (id)NSNull.null,
                @"perf_stats_mode_used": attached ? @"attach" : @"readback",
                @"perf_stats_available": @NO,
                @"perf_stats_class": NSNull.null,
                @"perf_stats_error": error ?: (id)NSNull.null,
                @"hw_exec_ns": @0, @"hw_exec_us": @0.0,
                @"host_enqueue_us": @(Microseconds(returned - started).count()),
                @"host_total_us": @(Microseconds(completed - started).count()),
                @"perf_counters": counters,
            } mutableCopy];
            auto inspect = [&](id candidate) {
                if (!candidate) return;
                if (record[@"perf_stats_class"] == NSNull.null)
                    record[@"perf_stats_class"] = NSStringFromClass([candidate class]);
                readPerfObject(candidate, record, counters);
                id stats = perfValue(candidate, @"stats", record);
                if (stats && stats != candidate) readPerfObject(stats, record, counters);
            };
            id primary = perfValue(request, @"perfStats", record);
            if ([primary isKindOfClass:NSArray.class]) {
                for (id candidate in primary) inspect(candidate);
            } else inspect(primary);
            id array = perfValue(request, @"perfStatsArray", record);
            if ([array isKindOfClass:NSArray.class])
                for (id candidate in array) inspect(candidate);
            inspect(attached);
            // The episode or bridge owns the baseline across all of its slots.
            // Every snapshot replaces it, including empty reads and resets.
            NSDictionary *previous = last;
            record[@"perf_counters_delta"] = counterDeltas(previous[@"perf_counters"], counters);
            if ([record[@"hw_exec_ns"] doubleValue] > 0 || counters.count ||
                [record[@"perf_counter_data_len"] unsignedIntegerValue])
                record[@"perf_stats_available"] = @YES;
            else if (record[@"perf_stats_error"] == NSNull.null)
                record[@"perf_stats_error"] = @"no usable ANE hardware counters";
            last = record;
        } @catch (NSException *) {
            last = @{@"perf_stats_mask": @(config.mask), @"perf_stats_available": @NO,
                     @"perf_stats_mode_used": attached ? @"attach" : @"readback",
                     @"perf_stats_class": NSNull.null, @"driver_mask": config.driverMask ?: (id)NSNull.null,
                     @"hw_exec_ns": @0, @"hw_exec_us": @0.0, @"perf_counters": @{}, @"perf_counters_delta": @{},
                     @"host_enqueue_us": @(Microseconds(returned - started).count()),
                     @"host_total_us": @(Microseconds(completed - started).count()),
                     @"perf_stats_error": @"ANE counter capture failed"};
        }
        attached = nil;
    }
};

} // namespace selkie_ane
