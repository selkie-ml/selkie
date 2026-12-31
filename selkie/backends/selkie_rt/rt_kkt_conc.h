#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <functional>

namespace rt {
constexpr int kMaxEngines=16,kMaxJobs=16,kMaxStreams=64,kMaxNodesPerStream=16,kMaxLutBins=128;
using std::min,std::max;
struct Curve {
    double alpha=0, delay=0, rates[7]{};
    int n=0,nodes=16,path=8;
};
struct KktConfig {
    int nodes=16,path=8,factor=2,bins=101;
    double share=.25;
};
struct Node { int parent=-1,depth=0; double prob=1, gain=1; };
struct Routed { Node rows[16]; int size=1; };
inline Routed frontier(const Curve &c,int depth,const KktConfig &k) noexcept {
    Routed out;
    using Edge=std::tuple<double,int,int,int,double>;
    Edge heap[225];
    int n=0;
    while(out.size<16) {
        int id=out.size-1;
        auto parent=out.rows[id];
        int d=parent.depth+1;
        if(d<=depth) {
            double a=d<=c.n?c.rates[d-1]:c.alpha;
            double b=k.factor>1?min(a,(1-a)*k.share/(k.factor-1)):0;
            for(int r=0;r<(b?min(k.factor,15):1);++r) {
                double p=r?b:a, g=parent.gain*p;
                if(!g) continue;
                heap[n++]={-g,d,r,id,p};
                std::push_heap(heap,heap+n,std::greater<Edge>());
            }
        }
        if(!n) break;
        std::pop_heap(heap,heap+n,std::greater<Edge>());
        auto [negative,level,rank,parent_id,prob]=heap[--n];
        out.rows[out.size++]={parent_id,level,prob,-negative};
    }
    return out;
}
struct KktLut {
    KktConfig config;
    Routed entries[kMaxLutBins];
    explicit KktLut(KktConfig k={}):config(k) {
        for(int i=0;i<k.bins;i++) entries[i]=frontier(Curve{double(i)/(k.bins-1)},7,k);
    }
};
struct Curves { Curve c[64]; int n=0,budget=64; };
struct Trees {
    Routed streams[64];
    int width[64]{},depth=0,used=0;
    double expected=0,delay=0;
};
inline void allocate_ragged_trees(const Curves &in,const KktConfig &k,Trees &out,const KktLut &lut) noexcept {
    using Head=std::tuple<double,int,int>;
    Head heads[64];
    int n=0;
    auto push=[&](int i) {
        auto &f=out.streams[i];
        if(out.width[i]>=f.size) return;
        auto a=f.rows[out.width[i]];
        heads[n++]={-a.gain,a.depth,i};
        std::push_heap(heads,heads+n,std::greater<Head>());
    };
    out.used=in.n; out.expected=in.n; out.depth=0; out.delay=0;
    for(int i=0;i<in.n;i++) {
        auto &c=in.c[i];
        int limit=min(c.nodes,k.nodes);
        int d=limit>1 && in.budget>in.n?min(c.path,k.path)-1:0;
        int j=int(std::round(c.alpha*(k.bins-1)));
        bool hit=d==7 && !c.n && !c.delay && c.alpha==double(j)/(k.bins-1)
            && k.bins==lut.config.bins && k.factor==lut.config.factor && k.share==lut.config.share;
        auto &f=out.streams[i];
        f=hit?lut.entries[j]:frontier(c,d,k);
        f.size=min(f.size,limit);
        out.width[i]=1;
        push(i);
    }
    while(n && out.used<in.budget) {
        std::pop_heap(heads,heads+n,std::greater<Head>());
        auto [negative,d,i]=heads[--n];
        out.expected-=negative;
        out.depth=max(out.depth,d);
        out.delay=max(out.delay,d*in.c[i].delay);
        ++out.used; ++out.width[i];
        push(i);
    }
}

struct Engine {
    char id[64]{};
    int cap=1;
    double port=1,sigma=1,theta=1,slip=10;
    bool partition=false;
    uint64_t staging=0;
};
struct Fabric {
    Engine e[kMaxEngines];
    int n=0,primary=0;
    double bw=1,hs=0,ht=.025,limit=1.08,timeout=30000;
    bool staged=false;
    uint64_t ram=0;
    int chunk=256;
};
struct Job {
    int engine=0,groups=1,reserved=0;
    double solo=1,bw=0,chunk=0,limit=1.15;
    uint64_t staging=0;
    bool sla=false,cold=false;
    double chunks(double work) const {return chunk?std::floor(work/chunk+1e-12):0;}
    double complete(double work) const {return chunk?chunks(work)*chunk:work;}
};
using Vec=std::array<double,kMaxJobs>;
struct Jobs {
    Job j[kMaxJobs];
    int n=0;
    void add(Job v) { j[n++]=v; }
};
struct Service {
    Vec core{},stretch{},rate{};
    const char *blocked=nullptr;
};
struct Group {
    int ids[16]{},n=0;
    void add(int i) {ids[n++]=i;}
};
// CPython 3.12 switched built-in sum(float) to compensated summation.
struct Sum {
    double hi=0,lo=0;
    void operator+=(double x) {
        double next=hi+x;
#ifdef SELKIE_RT_COMPENSATED_SUM
        lo+=std::abs(hi)>=std::abs(x)?(hi-next)+x:(x-next)+hi;
#endif
        hi=next;
    }
    operator double() const {return std::isfinite(lo)?hi+lo:hi;}
};
inline void dram(const Fabric &f,const Jobs &jobs,Service &s,const Group &g,double bw) {
    Vec sigma,b,w;
    Sum total,fixed,weight;
    double least=INFINITY;
    for(int k=0;k<g.n;k++) {
        int i=g.ids[k];
        auto &e=f.e[jobs.j[i].engine];
        sigma[k]=e.sigma;
        b[k]=s.core[i]*jobs.j[i].bw;
        w[k]=e.theta*b[k]/bw;
        weight+=w[k]; total+=b[k];
        if(sigma[k]) least=min(least,sigma[k]); else fixed+=b[k];
    }
    double budget=bw/1.045,hi=0,lo=0;
    if(total>bw && fixed<budget) {
        hi=(total-fixed)/(budget-fixed)/least;
        for(int t=0;t<56;t++) {
            double mid=(lo+hi)/2;
            Sum sum;
            for(int k=0;k<g.n;k++) sum+=b[k]/(1+sigma[k]*mid);
            if(sum>budget) lo=mid; else hi=mid;
        }
    }
    for(int k=0;k<g.n;k++) {
        double v=1;
        if(total<=bw) v=1+.18*sigma[k]*b[k]*(weight-w[k])/(bw-.95*b[k]);
        else if(b[k]) v=fixed>=budget?(sigma[k]?INFINITY:fixed/budget):1+sigma[k]*hi;
        auto &a=s.stretch[g.ids[k]];
        a=max(a,v);
    }
}
inline Service predict_n_engine_rates(const Fabric &f,const Jobs &jobs) {
    Service s;
    s.stretch.fill(1);
    if(!jobs.n) return s;
    Group all,groups[16];
    uint64_t space=f.e[0].staging;
    for(int i=0;i<jobs.n;i++) {
        auto &j=jobs.j[i];
        if(f.staged && j.staging>space) {s.blocked="staging capacity exceeded"; return s;}
        space-=j.staging;
        all.add(i); groups[j.engine].add(i);
    }
    for(int h=0;h<f.n;h++) {
        auto &g=groups[h];
        if(!g.n) continue;
        auto &e=f.e[h];
        int64_t free=e.cap,total=0;
        Group wait;
        Vec units{};
        for(int k=0;k<g.n;k++) {
            int i=g.ids[k];
            auto &j=jobs.j[i];
            total+=j.groups;
            units[i]=j.reserved; free-=j.reserved;
            if(!j.reserved) {
                int r=wait.n++;
                while(r && jobs.j[wait.ids[r-1]].groups>j.groups) {
                    wait.ids[r]=wait.ids[r-1]; --r;
                }
                wait.ids[r]=i;
            }
        }
        if(g.n>1 && e.cap>1 && e.partition) {
            if(free<wait.n) {s.blocked="infeasible unit reservations"; continue;}
            for(int r=0;r<wait.n;r++) {
                int i=wait.ids[r];
                auto u=min<int64_t>(jobs.j[i].groups,free/(wait.n-r));
                units[i]=u; free-=u;
            }
        }
        for(int k=0;k<g.n;k++) {
            int i=g.ids[k];
            double count=jobs.j[i].groups;
            if(g.n==1) s.core[i]=1;
            else if(e.cap==1) s.core[i]=1./g.n;
            else if(!e.partition && total<=e.cap) s.core[i]=1;
            else {
                double u=e.partition?units[i]:max(min(count,min(e.slip,double(e.cap)/g.n)),e.cap*count/total);
                s.core[i]=min(1.,count<=e.cap?u/count:std::ceil(count/e.cap)/std::ceil(count/u));
            }
        }
    }
    if(s.blocked) return s;
    dram(f,jobs,s,all,f.bw);
    for(int h=0;h<f.n;h++) if(groups[h].n) dram(f,jobs,s,groups[h],f.e[h].port);
    for(int i=0;i<jobs.n;i++) s.rate[i]=s.core[i]/s.stretch[i];
    return s;
}
inline double solo_scale(const Fabric &f,Job j) {
    double r=predict_n_engine_rates(f,Jobs{{j},1}).rate[0];
    return r?1./r:INFINITY;
}
struct Joint {
    Service s;
    double cost=0,overlap=0,na=0,nb=0;
    bool win=false;
    const char *reason=nullptr;
};
inline Joint joint_rates(const Fabric &f,Job a,Job b,double scale_a,double scale_b) {
    Joint r;
    r.s=predict_n_engine_rates(f,Jobs{{a,b},2});
    double solo_a=a.solo*scale_a,solo_b=b.solo*scale_b;
    if(r.s.blocked) {r.cost=solo_a+solo_b+f.ht; r.reason=r.s.blocked; return r;}
    double x=r.s.rate[0],y=r.s.rate[1];
    double t=r.overlap=min(x?a.solo/x:INFINITY,y?b.solo/y:INFINITY);
    double ta=max(0.,a.solo-x*t)*scale_a,tb=max(0.,b.solo-y*t)*scale_b;
    r.cost=f.hs+t+max(ta,tb);
    double wa=a.complete(x*t),wb=b.complete(y*t);
    r.na=a.chunks(x*t); r.nb=b.chunks(y*t);
    if(!min(x,y)) r.reason="no simultaneous progress";
    else if(a.engine==b.engine && f.e[a.engine].cap==1) r.reason="single execution unit";
    else if(r.cost>=solo_a+solo_b+f.ht) r.reason="overlap does not repay handoff";
    else if((a.chunk || b.chunk) && (wa*scale_a+wb*scale_b-t<=f.hs-f.ht || !min(wa,wb)))
        r.reason="insufficient complete chunks";
    else if((a.sla && f.hs+t+ta>a.solo*a.limit) || (b.sla && f.hs+t+tb>b.solo*b.limit))
        r.reason="primary stretch limit exceeded";
    else {r.win=true; r.reason="profitable overlap";}
    return r;
}
inline Joint predict_joint_rates(const Fabric &f,Job a,Job b) {
    return joint_rates(f,a,b,solo_scale(f,a),solo_scale(f,b));
}
enum Mode { Idle,Single,Merge,Pair,Slice,Reject,Spatial };
constexpr const char *modes[]={"idle","single","merge","sibling_pair","time_slice","reject","spatial"};
struct Decision {
    Mode mode=Reject;
    double cost=0,serial=0;
    const char *reason="no safe overlap";
    Jobs admitted;
    Joint joint;
};
inline Decision decide_whole_chip_schedule(const Fabric &f,Job a,Job b,bool merge,double merged) {
    Decision d;
    auto &r=d.joint;
    double scale_a=solo_scale(f,a),scale_b=solo_scale(f,b);
    r=joint_rates(f,a,b,scale_a,scale_b);
    double solo_a=a.solo*scale_a,solo_b=b.solo*scale_b;
    d.serial=solo_a+solo_b+f.ht;
    if(!merged) merged=max(solo_a,solo_b);
    if(merge && (a.cold || b.cold) && std::isfinite(merged)
       && merged<=(r.win?min(d.serial,r.cost):d.serial)
       && (!a.sla || merged<=a.solo*a.limit) && (!b.sla || merged<=b.solo*b.limit)) {
        d.mode=Merge; d.cost=merged; d.reason="reuse cold weights";
    } else {
        d.mode=r.win?Spatial:Slice; d.cost=r.win?r.cost:d.serial; d.reason=r.reason;
        if(r.win) d.admitted.add(b);
    }
    return d;
}
struct Completion {
    Vec finish{},work{},primary{},overlap{};
    double cost=0;
};
inline Completion simulate_n_engine_completion(const Fabric &f,const Jobs &jobs) {
    Completion r;
    r.finish.fill(INFINITY);
    Vec rem,t;
    Group active;
    for(int i=0;i<jobs.n;i++) {active.add(i); rem[i]=jobs.j[i].solo;}
    double elapsed=jobs.n>1?f.hs:0;
    while(active.n) {
        Jobs subset;
        for(int k=0;k<active.n;k++) subset.add(jobs.j[active.ids[k]]);
        auto rates=predict_n_engine_rates(f,subset).rate;
        double dt=INFINITY;
        for(int k=0;k<active.n;k++) {
            t[k]=rates[k]?rem[active.ids[k]]/rates[k]:INFINITY;
            dt=min(dt,t[k]);
        }
        if(!std::isfinite(dt)) {r.cost=INFINITY; break;}
        elapsed+=dt; r.cost=elapsed;
        Group pending;
        for(int k=0;k<active.n;k++) {
            int i=active.ids[k];
            if(!active.ids[0] && active.n>1) {
                r.work[i]+=rates[k]*dt;
                if(i) {r.primary[i]+=rates[0]*dt; r.overlap[i]+=dt;}
            }
            rem[i]-=rates[k]*dt;
            if(t[k]==dt || rem[i]<=0) r.finish[i]=elapsed;
            else pending.add(i);
        }
        active=pending;
    }
    return r;
}
// Both single-primary and sibling admission must recheck earlier chunks.
inline bool trial(const Fabric &f,const Jobs &jobs,int base,double &cost) {
    int last=jobs.n-1;
    auto &a=jobs.j[0],&b=jobs.j[last];
    for(int i=0;i<last;i++)
        if(b.engine==jobs.j[i].engine && f.e[b.engine].cap==1) return false;
    auto rates=predict_n_engine_rates(f,jobs).rate;
    for(int i=0;i<jobs.n;i++) if(!rates[i]) return false;
    auto r=simulate_n_engine_completion(f,jobs);
    double scale_a=solo_scale(f,a),scale_b=solo_scale(f,b);
    if(r.cost>=cost+b.solo*scale_b+f.ht) return false;
    for(int i=0;i<base;i++) {
        auto &d=jobs.j[i];
        if(r.finish[i]>d.solo*(d.sla?min(d.limit,f.limit):f.limit)) return false;
    }
    if(last==1 && !joint_rates(f,a,b,scale_a,scale_b).win) return false;
    for(int i=1;i<jobs.n;i++) {
        auto &d=jobs.j[i];
        if(!(a.chunk || d.chunk)) continue;
        double wa=a.complete(r.primary[i]),wb=d.complete(r.work[i]);
        double scale_d=i==last?scale_b:solo_scale(f,d);
        if(min(wa,wb)<=0 || wa*scale_a+wb*scale_d-r.overlap[i]<=f.hs-f.ht) return false;
    }
    cost=r.cost;
    return true;
}
inline Decision admit_bg_engines(const Fabric &f,Job a,const Jobs &bg) {
    Decision d;
    d.cost=d.serial=a.solo*solo_scale(f,a);
    d.admitted.add(a);
    for(int i=0;i<bg.n;i++) {
        auto b=bg.j[i];
        d.admitted.add(b);
        if(!trial(f,d.admitted,1,d.cost)) {--d.admitted.n; continue;}
        d.mode=Spatial; d.serial=d.serial+b.solo*solo_scale(f,b)+f.ht; d.reason="within primary stretch limit";
    }
    return d;
}
struct Chunk { Job job; int engine=0,units=0; uint64_t ram=0; bool accel=false; };
struct Request {
    Job a,b;
    bool primary=false,sibling=false,merge=false;
    double merged=0,now=0;
    uint64_t ram=0;
    Chunk bg[16];
    int n=0;
};
struct Plan {
    Mode mode=Idle;
    double primary=0,cost=0,serial=0,stretch=1;
    uint64_t ram=0;
    int waits=0,mask=0;
    const char *reject[16]{};
};
inline Plan plan_tick(const Fabric &f,const Request &q) {
    Plan p;
    Jobs jobs;
    bool busy[16]{};
    p.ram=q.ram;
    if(q.primary) {
        p.mode=Single; p.mask=1;
        jobs.add(q.a);
        p.cost=p.serial=q.a.solo;
        if(q.sibling) {
            auto d=decide_whole_chip_schedule(f,q.a,q.b,q.merge,q.merged);
            p.mode=d.mode==Spatial?Pair:d.mode;
            p.cost=d.cost; p.serial=d.serial;
            if(p.mode==Merge) jobs.j[0].solo=p.cost;
            if(p.mode==Pair) jobs.add(q.b);
        }
    }
    int base=jobs.n;
    for(int i=0;i<base;i++) busy[jobs.j[i].engine]=true;
    double window=base==2?p.cost:base?jobs.j[0].solo:0;
    for(int i=0;i<q.n;i++) {
        auto &c=q.bg[i];
        auto &reason=p.reject[i];
        if(c.engine<0 || c.job.engine<0) reason="unknown_engine";
        else if(busy[c.engine]) reason="engine_busy";
        else if(c.engine!=c.job.engine) reason="engine_mismatch";
        else if(c.accel && c.units<f.chunk) reason="below_min_chunk_units";
        else if(f.ram && (p.ram>f.ram || c.ram>f.ram-p.ram)) reason="ram_budget_exceeded";
        if(reason) continue;
        busy[c.engine]=true;
        double extra=c.job.solo+(jobs.n?f.ht:0.);
        jobs.add(c.job);
        if(!base) p.cost=max(p.cost,c.job.solo);
        else {
            if(!trial(f,jobs,base,window)) {--jobs.n; reason="no_safe_overlap"; continue;}
            p.cost=window;
            if(p.mode==Slice) p.cost+=q.b.solo+f.ht;
        }
        p.serial+=extra; p.ram+=c.ram;
        p.waits|=c.accel; p.mask|=c.accel?2:4;
    }
    if(base) {
        p.primary=simulate_n_engine_completion(f,jobs).finish[0];
        p.stretch=p.primary/jobs.j[0].solo;
    }
    return p;
}
}
