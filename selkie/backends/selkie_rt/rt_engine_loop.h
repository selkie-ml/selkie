#pragma once
#include "rt_arena.h"
#include "rt_kkt_conc.h"
#include "rt_prefix_sam.h"
#include "rt_tier0.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace rt {
inline uint64_t now_ns() noexcept {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
struct Barrier {
    int count;
    std::atomic<uint64_t> arrived{0};
    bool meet(double timeout) {
        uint64_t target=(arrived.fetch_add(1)/count+1)*count;
        auto start=now_ns();
        while(arrived.load()<target) {
            if(now_ns()-start>std::min(timeout,2000.)*1e6) return false;
            std::this_thread::yield();
        }
        return true;
    }
};
using Table=SelkieRtEngineVTable;
using Args=SelkieRtSubmitArgs;
using Result=SelkieRtWaitResult;
using Info=SelkieRtDeviceInfo;
struct Mock {
    char name[64]{};
    uint64_t ns=0,seed=0,nonzero=0;
    bool fail_run=false,fail_wipe=false,fail_drain=false,sleep=false;
    Barrier *barrier=nullptr;
    std::atomic<bool> bound{false};
};
inline Table make_mock_engine_vtable(Mock &m) {
    return {1,sizeof(Table),0,&m,
        [](void *p,const Args *a,uint64_t *ticket) {
            *ticket=static_cast<Mock*>(p)->seed^a->tick_id^a->seed;
            return 0;
        },
        [](void *p,uint64_t ticket,double ms,Result *r) {
            auto &x=*static_cast<Mock*>(p);
            r->hw_start_ns=now_ns();
            bool ok=!x.barrier || x.barrier->meet(ms);
            auto start=now_ns();
            if(x.sleep) std::this_thread::sleep_for(std::chrono::nanoseconds(x.ns));
            else while(now_ns()-start<x.ns) std::atomic_signal_fence(std::memory_order_seq_cst);
            r->checksum=(ticket+1)*0x9e3779b97f4a7c15ULL;
            r->output_tokens_count=1; r->output_tokens[0]=int(r->checksum&65535);
            r->hw_end_ns=now_ns(); r->hw_ms=(r->hw_end_ns-r->hw_start_ns)*1e-6;
            r->status=x.fail_run?-1:0;
            return ok && !x.fail_drain?0:-1;
        },
        [](void *p,Receipt *r) {
            auto &x=*static_cast<Mock*>(p);
            *r={x.nonzero,0,0,0,!x.nonzero && !x.fail_wipe,1,
                x.fail_wipe || x.nonzero || x.fail_drain,x.fail_drain,-int(x.fail_wipe)};
            return r->status;
        },
        [](void *p,Info *info) {
            auto &x=*static_cast<Mock*>(p);
            info->abi_version=1; info->unit_cap=1; info->healthy=1;
            std::memcpy(info->engine_id,x.name,64);
            return 0;
        },nullptr};
}
struct Tick {
    Request request;
    Curves curves;
    uint64_t seed=0;
    int root=-1;
    bool explicit_plan=false;
};
struct Batch {
    int n=0;
    double p50=0,p99=0,mean=0,high=0,low=0,total=0,overlap=0;
    uint64_t checksum=0,allocs=0,peak=0;
};
constexpr int max_batch=65536;
struct Episode {
    Tick tick;
    Trees trees;
    Result result[3]{};
    double times[max_batch],overlaps[max_batch];
    SamDraft wf_drafts[kPrefixSamMaxStreams]{};
    WaterFillPlan wf_plan{};
};
struct alignas(64) Worker {
    std::thread thread;
    std::atomic<uint64_t> epoch{0},done{0};
    Table *table=nullptr;
    Receipt wipe{};
    uint64_t allocs=0,start=0,end=0;
    bool ok=false;
};
class RtEngineLoop {
    std::mutex mutex;
    std::condition_variable wake,finished;
    bool stopping=false;
    uint64_t epoch=0;
    static constexpr uint64_t stop=UINT64_MAX;
    bool run_planners() noexcept {
        const auto &t=episode->tick;
        try {
            if(t.root>=0) tier->candidates(t.root);
            if(t.curves.n) allocate_ragged_trees(t.curves,lut.config,episode->trees,lut);
            return true;
        } catch(...) {return false;}
    }
    void execute(int i) noexcept {
        auto &w=workers[i];
        auto &t=episode->tick;
        auto &r=episode->result[i];
        w.allocs=0;
        Count guard(w.allocs);
        w.start=now_ns();
        r={}; w.ok=true;
        if(auto v=w.table) {
            Args args{tick_id,t.seed,0,1,0,nullptr,0};
            uint64_t ticket=0;
            try {
                w.ok=!v->submit(v->ctx,&args,&ticket) &&
                    !v->wait(v->ctx,ticket,fabric.timeout,&r) && !r.status && r.output_tokens_count<=16;
            } catch(...) {w.ok=false;}
            if(!secure_erase(&ticket,sizeof(ticket)) || verify_zero_u64(&ticket,sizeof(ticket))) w.ok=false;
        }
        if(i==2) w.ok&=run_planners();
        w.end=now_ns();
        if(!r.start_ns) r.start_ns=w.start;
        if(!r.end_ns) r.end_ns=w.end;
    }
    void work(int i) {
        auto &w=workers[i];
        uint64_t seen=0;
        for(;;) {
            for(int j=0;j<128 && w.epoch.load()==seen;j++) std::this_thread::yield();
            if(w.epoch.load()==seen) {
                std::unique_lock lock(mutex);
                wake.wait(lock,[&]{return w.epoch.load()!=seen;});
            }
            seen=w.epoch.load();
            if(seen==stop) return;
            execute(i);
            {
                std::lock_guard lock(mutex);
                w.done.store(seen);
            }
            finished.notify_one();
        }
    }
    void join() {
        if(stopping) return;
        stopping=true;
        {
            std::lock_guard lock(mutex);
            for(auto &w:workers) w.epoch.store(stop);
        }
        wake.notify_all();
        for(auto &w:workers) if(w.thread.joinable()) w.thread.join();
    }
public:
    Worker workers[3];
    Fabric fabric;
    KktLut lut;
    TierConfig config;
    PrefixSamConfig prefix_cfg;
    RtArena arena;
    Receipt wipe{};
    RtTier0 *tier=nullptr;
    RtPrefixSam *prefix_sam=nullptr;
    Episode *episode=nullptr;
    Plan plan;
    Batch batch;
    uint64_t tick_id=0,last_allocs=0,start=0,end=0;
    double overlap=0,duration=0;
    bool closed=false,quarantined=false;
    int bound=0,mask=0;

    RtEngineLoop(Fabric f,KktConfig k,TierConfig c,PrefixSamConfig p={}):fabric(f),lut(k),config(c),prefix_cfg(p) {
        try {
            for(int i=0;i<3;i++) workers[i].thread=std::thread(&RtEngineLoop::work,this,i);
        } catch(...) {join(); throw;}
    }
    ~RtEngineLoop(){close();}
    void bind(int i,Table *v) {workers[i].table=v; bound|=1<<i;}
    void init() {
        episode=arena.take<Episode>();
        tier=RtTier0::create(arena,config);
        prefix_sam=prefix_cfg.max_prefix_tokens>0?RtPrefixSam::create(arena,prefix_cfg):nullptr;
    }
    bool open(size_t bytes) {
        if(closed || quarantined || episode || !arena.open(bytes)) return false;
        try {init();} catch(...) {close(true); return false;}
        return true;
    }
    bool reset() {
        wipe=arena.wipe_and_verify();
        if(!clean(wipe)) {close(true); return false;}
        init();
        return true;
    }
    void close(bool failure=false) noexcept {
        if(closed) return;
        closed=true; quarantined|=failure;
        join();
        for(auto &w:workers) if(auto v=w.table) {
            Info info{};
            auto &r=w.wipe;
            try {if(v->wipe_and_verify(v->ctx,&r)) r.status=-1;}
            catch(...) {r.status=-1;}
            try {
                if(v->device_info(v->ctx,&info) || info.abi_version!=1 || !info.healthy ||
                   info.quarantined || info.live_episodes || info.live_iosurfaces || info.live_events ||
                   info.live_models) r.status=-1;
            } catch(...) {r.status=-1;}
            if(!clean(r)) {r.quarantined=1; quarantined=true;}
        }
        tier=nullptr; prefix_sam=nullptr; episode=nullptr;
        wipe=arena.wipe_and_verify();
        quarantined|=!clean(wipe);
    }
    bool run_tick() {
        if(!episode || closed) return false;
        last_allocs=0;
        Count guard(last_allocs);
        auto begin=now_ns();
        auto &t=episode->tick;
        ++tick_id;
        plan=plan_tick(fabric,t.request);
        mask=t.explicit_plan?plan.mask:bound;
        const bool need_plan=t.root>=0 || t.curves.n;
        if((mask&~bound&3) || ((plan.mask&4) && !(bound&4))) {close(true); return false;}
        ++epoch;
        {
            std::lock_guard lock(mutex);
            for(int i=0;i<3;i++) if(mask&(1<<i)) workers[i].epoch.store(epoch);
        }
        wake.notify_all();
        // Local planning shares the tick's time budget, but never admits an engine.
        bool ok=true;
        start=mask?UINT64_MAX:begin; end=begin;
        if(need_plan && !(mask&4)) {
            start=now_ns();
            ok=run_planners();
            end=now_ns();
        }
        auto drained=[&] {
            for(int i=0;i<3;i++) if((mask&(1<<i)) && workers[i].done.load()!=epoch) return false;
            return true;
        };
        for(int k=0;k<128 && !drained();k++) std::this_thread::yield();
        if(!drained()) {
            std::unique_lock lock(mutex);
            finished.wait(lock,drained);
        }
        ok&=now_ns()-begin<=fabric.timeout*1e6;
        uint64_t last=0,first=UINT64_MAX;
        for(int i=0;i<3;i++) if(mask&(1<<i)) {
            auto &w=workers[i];
            ok&=w.ok;
            last_allocs+=w.allocs;
            start=min(start,w.start); end=max(end,w.end);
            last=max(last,w.start); first=min(first,w.end);
        }
        duration=(end-start)*1e-6;
        overlap=(mask&(mask-1)) && first>last?(first-last)*1e-6:0.;
        if(!ok) close(true);
        return ok;
    }
    bool run_ticks_batch(int n) {
        if(!episode || n<1 || n>max_batch) return false;
        batch={}; batch.n=n;
        Count guard(batch.allocs);
        auto times=episode->times,overlaps=episode->overlaps;
        auto begin=now_ns();
        for(int i=0;i<n;i++) {
            auto ts=now_ns();
            if(!run_tick()) return false;
            times[i]=(now_ns()-ts)*.001; overlaps[i]=overlap;
            batch.mean+=times[i]; batch.allocs+=last_allocs; batch.peak=max(batch.peak,last_allocs);
            for(int j=0;j<3;j++) if(mask&(1<<j)) batch.checksum^=episode->result[j].checksum;
        }
        batch.total=(now_ns()-begin)*1e-6; batch.mean/=n;
        std::sort(times,times+n); std::sort(overlaps,overlaps+n);
        batch.low=times[0]; batch.high=times[n-1]; batch.p50=times[n/2];
        batch.p99=times[n*99/100]; batch.overlap=overlaps[n/2];
        return true;
    }
};
}
