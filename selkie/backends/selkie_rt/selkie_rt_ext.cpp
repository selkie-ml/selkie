#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <memory>
#ifdef _WIN32
#include <process.h>
static inline int process_id() noexcept { return _getpid(); }
#else
#include <unistd.h>
static inline pid_t process_id() noexcept { return getpid(); }
#endif
#include "rt_engine_loop.h"
#include "rt_sha256.h"

namespace {
using namespace rt;
using Py=PyObject*;
struct Error {};
void check(bool ok,const char *msg="invalid argument") {
    if(ok) return;
    if(!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,msg);
    throw Error{};
}
struct Ref {
    Py p;
    explicit Ref(Py v):p(v) {check(p);}
    Ref(const Ref&)=delete;
    Ref(Ref&& v):p(std::exchange(v.p,nullptr)) {}
    ~Ref(){Py_XDECREF(p);}
    operator Py() const {return p;}
    Py release(){return std::exchange(p,nullptr);}
};
struct Release {
    PyThreadState *state=PyEval_SaveThread();
    ~Release(){PyEval_RestoreThread(state);}
};
struct Gil {
    PyGILState_STATE state=PyGILState_Ensure();
    ~Gil(){PyErr_Clear(); PyGILState_Release(state);}
};
template<class F> Py protect(F fn) noexcept {
    try {return fn();}
    catch(const Error&) {if(!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"invalid input");}
    catch(const std::bad_alloc&) {PyErr_NoMemory();}
    catch(...) {PyErr_SetString(PyExc_RuntimeError,"native runtime error");}
    return nullptr;
}
bool has(Py x) {return x && x!=Py_None;}
Py retain(Py x) {return Py_NewRef(x?x:Py_None);}
Ref field(Py x,const char *key) {
    if(!has(x)) return Ref(retain(nullptr));
    if(PyDict_Check(x)) return Ref(retain(PyDict_GetItemString(x,key)));
    Py v=PyObject_GetAttrString(x,key);
    if(!v && PyErr_ExceptionMatches(PyExc_AttributeError)) {PyErr_Clear(); v=retain(nullptr);}
    return Ref(v);
}
int len(Py x,int cap=INT_MAX) {
    check(x && (PyTuple_Check(x) || PyList_Check(x)),"expected tuple or list");
    auto n=PySequence_Size(x);
    check(n>=0 && n<=cap,"sequence exceeds capacity");
    return int(n);
}
Py at(Py x,int i) {return PyTuple_Check(x)?PyTuple_GET_ITEM(x,i):PyList_GET_ITEM(x,i);}
const char *str(Py);
struct Input {
    Py args,kw;
    void validate(int positional,std::initializer_list<const char*> names) const {
        check(PyTuple_GET_SIZE(args)<=positional,"too many positional arguments");
        if(!kw) return;
        Py_ssize_t pos=0;
        Py key,value;
        while(PyDict_Next(kw,&pos,&key,&value)) {
            const char *text=str(key);
            bool found=false;
            for(auto name:names) if(!std::strcmp(text,name)) {found=true; break;}
            check(found,"unknown argument");
        }
    }
    Py arg(int index,const char *name) const {
        Py v=kw?PyDict_GetItemString(kw,name):nullptr;
        if(index>=0 && index<PyTuple_GET_SIZE(args)) {check(!v); return at(args,index);}
        return v?v:Py_None;
    }
};
int integer(Py x,int fallback=0,int low=0,int high=INT_MAX) {
    if(!has(x)) return fallback;
    check(PyLong_Check(x) && !PyBool_Check(x),"expected integer");
    long v=PyLong_AsLong(x);
    check(!PyErr_Occurred() && v>=low && v<=high,"integer outside bounds");
    return int(v);
}
uint64_t number(Py x) {
    if(!has(x)) return 0;
    check(PyLong_Check(x) && !PyBool_Check(x));
    auto v=PyLong_AsUnsignedLongLong(x);
    check(!PyErr_Occurred());
    return v;
}
double real(Py x,double fallback=0,double low=0,double high=1e100) {
    if(!has(x)) return fallback;
    double v=PyFloat_AsDouble(x);
    check(!PyErr_Occurred() && v>=low && v<=high,"invalid number");
    return v;
}
bool flag(Py x,bool fallback=false) {
    if(!has(x)) return fallback;
    check(PyBool_Check(x),"expected boolean");
    return x==Py_True;
}
const char *str(Py x) {
    check(x && PyUnicode_Check(x),"expected string");
    Py_ssize_t n;
    auto s=PyUnicode_AsUTF8AndSize(x,&n);
    check(s && size_t(n)==std::strlen(s));
    return s;
}
void name64(char *out,Py x) {
    auto s=str(x);
    check(*s && std::strlen(s)<64);
    std::strcpy(out,s);
}
Py I(int v){return PyLong_FromLong(v);}
Py U(uint64_t v){return PyLong_FromUnsignedLongLong(v);}
Py D(double v){return PyFloat_FromDouble(v);}
Py B(bool v){return PyBool_FromLong(v);}
Py S(const char *v){return v?PyUnicode_FromString(v):retain(nullptr);}
struct Map {
    Ref d{PyDict_New()};
    void put(const char *k,Py obj) {
        Ref value(obj);
        check(!PyDict_SetItemString(d,k,value));
    }
    Py freeze(){return PyDictProxy_New(d);}
};
template<class F> Py tuple(int n,F fn) {
    Ref t(PyTuple_New(n));
    for(int i=0;i<n;i++) {
        Py item=fn(i);
        check(item);
        PyTuple_SET_ITEM(t.p,i,item);
    }
    return t.release();
}
Py ints(const int *v,int n){return tuple(n,[&](int i){return I(v[i]);});}
Py floats(const double *v,int n){return tuple(n,[&](int i){return D(v[i]);});}

Ref load_plan(Py data) {
    if(PyBytes_Check(data))
        check(verify_binary(reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(data)),PyBytes_GET_SIZE(data)),
              "invalid binary plan");
    else check(PyUnicode_Check(data));
    Ref mod(PyImport_ImportModule("selkie.runtime.frozen_plan"));
    return Ref(PyObject_CallMethod(mod,"verify_and_load_frozen_plan","O",data));
}
Py abi_info(Py,Input) {
    Map m;
    m.put("abi_version",I(1)); m.put("capsule_name",S(SELKIE_RT_VTABLE_CAPSULE_NAME));
    m.put("struct_size",I(sizeof(Table)));
#ifdef SELKIE_RT_COUNT_ALLOCS
    uint64_t n=0;
    {
        Count guard(n);
        void *(*alloc)(size_t)=&::operator new;
        void *p=alloc(8);
        ::operator delete(p);
    }
    m.put("tracked",B(true)); m.put("allocation_probe",U(n));
#else
    m.put("tracked",B(false)); m.put("allocation_probe",I(0));
#endif
    return m.freeze();
}
Py verify_frozen_plan(Py,Input a) {
    Map m;
    try {
        auto p=load_plan(a.arg(0,"data"));
        m.put("valid",B(true)); m.put("error",S(""));
        for(auto key:{"abi_version","capabilities","payload_sha256","primary_engine_id"})
            m.put(key,field(p,key).release());
        m.put("engine_count",I(len(field(p,"engines"))));
    } catch(Error&) {
        PyErr_Clear(); m.put("valid",B(false)); m.put("error",S("invalid plan or checksum"));
        for(auto k:{"abi_version","capabilities","engine_count"}) m.put(k,I(0));
        m.put("payload_sha256",S("")); m.put("primary_engine_id",S(""));
    }
    return m.freeze();
}
void curves(Curves &out,Py items,Py budget,Py nodes=Py_None,Py paths=Py_None) {
    out.n=len(items,64); check(out.n>0);
    out.budget=integer(budget,64,out.n);
    for(Py v:{nodes,paths}) if(has(v)) check(len(v)==out.n);
    for(int i=0;i<out.n;i++) {
        auto v=at(items,i);
        auto &c=out.c[i];
        c.alpha=real(field(v,"alpha"),0,0,1);
        c.delay=real(field(v,"draft_ms_per_token"));
        c.path=integer(field(v,"max_m"),8,1,16);
        if(has(nodes)) c.nodes=integer(at(nodes,i),16,1);
        if(has(paths)) c.path=min(c.path,integer(at(paths,i),8,1));
        auto rates=field(v,"accept_rates");
        if(has(rates)) {
            int n=len(rates);
            c.n=min(7,n);
            for(int j=0;j<n;j++) {
                double r=real(at(rates,j),0,0,1);
                if(j<7) c.rates[j]=r;
            }
        }
    }
}
Py trees(const Curves &in,const Trees &t) {
    Map m;
    m.put("stream_widths",ints(t.width,in.n));
    m.put("nodes_by_stream",tuple(in.n,[&](int i){
        return tuple(t.width[i],[&](int j){
            auto &v=t.streams[i].rows[j];
            return Py_BuildValue("(iiidd)",j,v.parent,v.depth,v.prob,j?in.c[i].delay:0.);
        });
    }));
    m.put("expected_tokens",D(t.expected)); m.put("draft_ms",D(t.delay));
    m.put("max_depth",I(t.depth)); m.put("m_eff",I(t.used)); m.put("bucket_rows",I(in.budget));
    return m.freeze();
}
thread_local uint64_t kkt_count=0;
Py kkt_allocate_ragged(Py,Input a) {
    static const KktLut lut;
    auto budget=a.arg(1,"row_budget");
    check(has(budget));
    Curves in;
    curves(in,a.arg(0,"curves"),budget,a.arg(9,"max_nodes_by_stream"),a.arg(10,"max_path_by_stream"));
    KktConfig k;
    k.nodes=min(16,integer(a.arg(2,"max_nodes_per_stream"),16,1));
    k.path=min(8,integer(a.arg(3,"max_path_len"),8,1));
    k.path=min(k.path,1+min(7,integer(a.arg(4,"max_depth_cap"),7)));
    k.factor=integer(a.arg(6,"branching_factor"),2,1);
    if(!flag(a.arg(5,"allow_branching"),true)) k.factor=1;
    k.share=real(a.arg(7,"sibling_share"),.25,0,1);
    k.bins=integer(a.arg(8,"lut_bins"),101,2,128);
    Trees t;
    kkt_count=0;
    {Count scope(kkt_count); allocate_ragged_trees(in,k,t,lut);}
    return trees(in,t);
}
Py last_kkt_alloc_count(Py,Input) {return U(kkt_count);}
constexpr const char *prefix_routes[]={"neural","sam_only","sam_neural_hybrid","binary_fork"};
Py prefix_sam_required_bytes(Py,Input a) {
    a.validate(1,{"max_prefix_tokens"});
    int n=integer(a.arg(0,"max_prefix_tokens"),0,0,65536);
    return U(RtPrefixSam::required_bytes(n));
}
void parse_wf_config(WaterFillConfig &cfg,Input a) {
    cfg={};
    cfg.max_budget=integer(a.arg(-1,"max_budget"),kPrefixSamMaxRows,1,kPrefixSamMaxRows);
    cfg.ctx_end=integer(a.arg(-1,"ctx_end"),0,0);
    cfg.prev_bucket=integer(a.arg(-1,"prev_bucket"),0,0,kPrefixSamMaxRows);
    cfg.fairness_alpha=real(a.arg(-1,"fairness_alpha"),0.25,0.0,4.0);
    cfg.promo_hysteresis=real(a.arg(-1,"promo_hysteresis"),0.03,0.0,1.0);
    cfg.neural_floor_h1=real(a.arg(-1,"neural_floor_h1"),0.50,0.0,1.0);
    auto b=a.arg(-1,"buckets");
    if(has(b)) {
        int nb=len(b,kPrefixSamMaxBuckets); check(nb>0,"empty buckets");
        cfg.n_buckets=nb;
        for(int i=0;i<nb;i++) cfg.buckets[i]=integer(at(b,i),0,1,kPrefixSamMaxRows);
    }
    auto bf=a.arg(-1,"bucket_fixed_ms");
    if(has(bf)) {
        check(len(bf)==cfg.n_buckets,"bucket_fixed_ms length mismatch");
        for(int i=0;i<cfg.n_buckets;i++) cfg.bucket_fixed_ms[i]=real(at(bf,i),0.0,1e-9,1e9);
    }
    auto ci=a.arg(-1,"c_intra_ms");
    if(has(ci)) {
        if(PyFloat_Check(ci) || (PyLong_Check(ci) && !PyBool_Check(ci))) {
            double v=real(ci,0.14,0.0,1e6);
            for(int i=0;i<cfg.n_buckets;i++) cfg.c_intra_ms[i]=v;
        } else {
            check(len(ci)==cfg.n_buckets,"c_intra_ms length mismatch");
            for(int i=0;i<cfg.n_buckets;i++) cfg.c_intra_ms[i]=real(at(ci,i),0.14,0.0,1e6);
        }
    }
}
void parse_wf_stream_item(Py v,int idx,WaterFillStreamInput &out) {
    out={};
    out.stream_id=integer(field(v,"stream_id"),idx,0,kPrefixSamMaxStreams-1);
    out.active=flag(field(v,"active"),true);
    out.base_pos=integer(field(v,"base_pos"),0,0);
    out.max_nodes=integer(field(v,"max_nodes"),kPrefixSamMaxDraft,1,kPrefixSamMaxDraft);
    out.sam_match_len=integer(field(v,"sam_match_len"),0,0);
    out.sam_draft_len=integer(field(v,"sam_draft_len"),0,0,kPrefixSamMaxDraft);
    out.binary_fork_root_bin=integer(field(v,"binary_fork_root_bin"),15,0,15);
    out.prev_m=integer(field(v,"prev_m"),0,0,kPrefixSamMaxDraft);
    out.allow_binary_fork=flag(field(v,"allow_binary_fork"),false);
    out.fork_child2_mass=real(field(v,"fork_child2_mass"),0.0,0.0,1.0);
    out.fork_child2_hazard=real(field(v,"fork_child2_hazard"),0.54,0.0,1.0);
    auto hz1=field(v,"hazard"),hz2=field(v,"hazards");
    Py hz=has(hz1)?Py(hz1):Py(hz2);
    if(has(hz)) {
        int nh=len(hz,kPrefixSamMaxDraft-1);
        for(int j=0;j<nh;j++) out.hazard[j]=real(at(hz,j),0.0,0.0,1.0);
    }
}
Py sam_draft_py(const SamDraft &d,int32_t depth) {
    int32_t clamped=std::clamp(depth,0,kPrefixSamMaxDraft);
    Map m;
    m.put("match_len",I(d.match_len));
    m.put("draft_len",I(d.draft_len));
    m.put("match_end",I(d.match_end));
    m.put("tokens",ints(d.tokens,d.draft_len));
    m.put("padded_tokens",ints(d.tokens,clamped));
    return m.freeze();
}
Py wf_plan_py(const WaterFillPlan &p) {
    Map m;
    m.put("bucket_rows",I(p.bucket_rows));
    m.put("live_rows",I(p.live_rows));
    m.put("n_streams",I(p.n_streams));
    m.put("m_s",ints(p.m_s,p.n_streams));
    m.put("route_s",tuple(p.n_streams,[&](int i){
        int r=std::clamp(p.route_s[i],0,3);
        return S(prefix_routes[r]);
    }));
    m.put("sam_used_s",ints(p.sam_used_s,p.n_streams));
    m.put("parents_s",tuple(p.n_streams,[&](int i){
        return ints(p.parents_s[i],p.m_s[i]);
    }));
    m.put("expected_tokens_s",floats(p.expected_tokens_s,p.n_streams));
    m.put("total_expected_tokens",D(p.total_expected_tokens));
    m.put("predicted_wave_ms",D(p.predicted_wave_ms));
    m.put("renewal_tok_per_ms",D(p.renewal_tok_per_ms));
    return m.freeze();
}
thread_local uint64_t wf_count=0;
Py plan_prefix_waterfill_py(Py,Input a) {
    a.validate(1,{"streams","max_budget","ctx_end","prev_bucket","buckets","bucket_fixed_ms",
        "c_intra_ms","fairness_alpha","promo_hysteresis","neural_floor_h1"});
    auto items=a.arg(0,"streams");
    int n=len(items,kPrefixSamMaxStreams); check(n>0,"empty streams");
    WaterFillStreamInput in[kPrefixSamMaxStreams]{};
    for(int i=0;i<n;i++) parse_wf_stream_item(at(items,i),i,in[i]);
    WaterFillConfig cfg;
    parse_wf_config(cfg,a);
    WaterFillPlan out{};
    wf_count=0;
    bool ok=false;
    {Count scope(wf_count); ok=plan_prefix_waterfill(in,n,cfg,out);}
    check(ok,"waterfill planning failed");
    return wf_plan_py(out);
}
Py last_waterfill_alloc_count(Py,Input) {return U(wf_count);}
int engine(const Fabric &f,Py id,bool optional=false) {
    auto name=str(id);
    for(int i=0;i<f.n;i++) if(!std::strcmp(name,f.e[i].id)) return i;
    check(optional,"unknown engine");
    return -1;
}
Fabric fabric(Py x) {
    Fabric f;
    f.bw=real(field(x,"chip_bw_gbs"),0,1e-100); check(f.bw>0);
    f.hs=real(field(x,"handoff_spatial_us"))/1000;
    f.ht=real(field(x,"handoff_timeslice_us"),25)/1000;
    f.staged=flag(field(x,"requires_explicit_staging"));
    auto engines=field(x,"engines");
    int n=len(engines,16); check(n>0);
    for(int i=0;i<n;i++) {
        auto &e=f.e[i];
        auto v=at(engines,i);
        auto id=field(v,"engine_id");
        check(engine(f,id,true)<0);
        name64(e.id,id);
        e.cap=integer(field(v,"unit_cap"),1,1);
        e.port=real(field(v,"port_bw_gbs"),f.bw,1e-100);
        e.sigma=real(field(v,"lat_sens_sigma"),1);
        e.theta=real(field(v,"req_weight_theta"),1);
        e.slip=real(field(v,"slip_units"),10);
        e.partition=flag(field(v,"has_core_partitioning"));
        e.staging=number(field(v,"staging_cap_bytes"));
        ++f.n;
    }
    auto sla=field(x,"sla");
    f.limit=real(field(sla,"max_primary_stretch"),1.08,1);
    f.ram=number(field(sla,"ram_budget_bytes"));
    f.chunk=integer(field(sla,"accel_min_chunk_units"),256);
    f.timeout=real(field(sla,"tick_timeout_ms"),30000,1e-9,1e12);
    auto id=field(x,"primary_engine_id");
    if(has(id)) f.primary=engine(f,id);
    return f;
}
Job job(const Fabric &f,Py x,bool optional=false) {
    Job j;
    j.engine=engine(f,field(x,"engine_id"),optional);
    j.groups=integer(field(x,"threads_or_tgs"),1,1);
    j.reserved=integer(field(x,"reserved_units"));
    j.solo=real(field(x,"solo_ms"),0,1e-100); check(j.solo>0);
    j.bw=real(field(x,"dram_gbs"));
    j.chunk=real(field(x,"chunk_ms"));
    j.limit=real(field(x,"max_stretch"),1.15,1);
    j.staging=number(field(x,"staging_bytes"));
    j.sla=flag(field(x,"is_primary_sla")); j.cold=flag(field(x,"shares_cold_weights"));
    return j;
}
Jobs jobs(const Fabric &f,Py x,int cap=16) {
    Jobs j;
    int n=len(x,cap);
    for(int i=0;i<n;i++) j.add(job(f,at(x,i)));
    return j;
}
Py joint(const Joint &r) {
    Map m;
    m.put("x",D(r.s.rate[0])); m.put("y",D(r.s.rate[1]));
    m.put("x_core",D(r.s.core[0])); m.put("y_core",D(r.s.core[1]));
    m.put("s_dram_a",D(r.s.stretch[0])); m.put("s_dram_b",D(r.s.stretch[1]));
    m.put("union_ms",D(r.cost)); m.put("overlap_ms",D(r.overlap));
    m.put("spatial_wins",B(r.win)); m.put("reason",S(r.reason));
    m.put("n_chunks_a",PyLong_FromDouble(r.na)); m.put("n_chunks_b",PyLong_FromDouble(r.nb));
    return m.freeze();
}
void prices(Map &m,double cost,double serial) {
    m.put("predicted_union_ms",D(cost)); m.put("predicted_serial_ms",D(serial));
    m.put("predicted_speedup",D(cost==serial?1.:cost?serial/cost:1.));
}
Py decision(const Fabric &f,const Decision &d,int skip) {
    Map m;
    m.put("mode",S(modes[d.mode])); m.put("reason",S(d.reason));
    auto &j=d.admitted;
    m.put("rates",!skip?joint(d.joint):j.n==1?retain(nullptr):
        floats(predict_n_engine_rates(f,j).rate.data(),j.n));
    m.put("bg_admitted",tuple(j.n-skip,[&](int i){return S(f.e[j.j[i+skip].engine].id);}));
    prices(m,d.cost,d.serial);
    return m.freeze();
}
Py conc_predict_n_rates(Py,Input a) {
    auto f=fabric(a.arg(0,"fabric_dict")); auto j=jobs(f,a.arg(1,"demands"));
    return floats(predict_n_engine_rates(f,j).rate.data(),j.n);
}
Py conc_simulate_completion(Py,Input a) {
    auto f=fabric(a.arg(0,"fabric_dict")); auto j=jobs(f,a.arg(1,"demands"));
    auto r=simulate_n_engine_completion(f,j);
    const Vec *v[]={&r.finish,nullptr,&r.work,&r.primary,&r.overlap};
    return tuple(5,[&](int i){return i==1?D(r.cost):floats(v[i]->data(),j.n);});
}
Py conc_predict_joint(Py,Input a) {
    auto f=fabric(a.arg(0,"fabric_dict"));
    return joint(predict_joint_rates(f,job(f,a.arg(1,"a")),job(f,a.arg(2,"b"))));
}
Py conc_decide_schedule(Py,Input a) {
    auto f=fabric(a.arg(0,"fabric_dict"));
    return decision(f,decide_whole_chip_schedule(f,job(f,a.arg(1,"a")),job(f,a.arg(2,"b")),
        flag(a.arg(3,"mergeable")),real(a.arg(4,"merged_solo_ms"),0,1e-100)),0);
}
Py conc_admit_bg(Py,Input a) {
    auto f=fabric(a.arg(0,"fabric_dict"));
    f.limit=real(a.arg(3,"max_primary_stretch"),1.08,1);
    return decision(f,admit_bg_engines(f,job(f,a.arg(1,"primary")),jobs(f,a.arg(2,"bg_candidates"),15)),1);
}
constexpr auto capsule=SELKIE_RT_VTABLE_CAPSULE_NAME;
constexpr auto barrier_name="selkie.rt.barrier";
Py create_test_barrier(Py,Input a) {
    int n=integer(a.arg(0,"count"),0,1,3); check(n>0);
    auto b=new Barrier{n};
    auto cap=PyCapsule_New(b,barrier_name,[](Py c){delete static_cast<Barrier*>(PyCapsule_GetPointer(c,barrier_name));});
    if(!cap) delete b;
    return cap;
}
struct MockOwner {
    Table table;
    Mock mock;
    Py barrier=nullptr;
    ~MockOwner(){Py_XDECREF(barrier);}
};
void destroy_mock(Py c){delete static_cast<MockOwner*>(PyCapsule_GetPointer(c,capsule));}
Py create_mock_engine_vtable(Py,Input a) {
    auto owner=std::make_unique<MockOwner>();
    auto &m=owner->mock;
    name64(m.name,a.arg(0,"name"));
    m.ns=number(a.arg(1,"work_ns")); m.seed=number(a.arg(2,"seed"));
    m.fail_run=flag(a.arg(3,"fail_run")); m.fail_wipe=flag(a.arg(4,"fail_wipe"));
    auto nz=a.arg(5,"fail_verify_nonzero");
    m.nonzero=PyBool_Check(nz)?uint64_t(nz==Py_True):number(nz);
    m.fail_drain=flag(a.arg(6,"fail_drain")); m.sleep=flag(a.arg(8,"sleep"));
    auto b=a.arg(7,"barrier_capsule");
    if(has(b)) {
        m.barrier=static_cast<Barrier*>(PyCapsule_GetPointer(b,barrier_name)); check(m.barrier);
        owner->barrier=retain(b);
    }
    owner->table=make_mock_engine_vtable(m);
    Ref c(PyCapsule_New(owner.get(),capsule,destroy_mock));
    owner.release();
    return c.release();
}
// The Python adapter is opt-in. A bare callable is stateless and synchronous.
// Stateful adapters implement submit(args), wait(ticket, ms), wipe(), device_info().
struct Adapter {
    Py obj=nullptr,ticket=nullptr;
    bool bare=false;
    Table table{};
    ~Adapter(){Py_XDECREF(ticket); Py_XDECREF(obj);}
    static int submit(void *p,const Args *a,uint64_t *ticket_out) {
        auto &x=*static_cast<Adapter*>(p);
        Gil gil;
        try {
            *ticket_out=a->tick_id;
            if(x.bare) x.ticket=PyObject_CallNoArgs(x.obj);
            else {
                Map m; m.put("tick_id",U(a->tick_id)); m.put("seed",U(a->seed)); m.put("work_units",I(a->work_units));
                Ref args(m.freeze());
                x.ticket=PyObject_CallMethod(x.obj,"submit","O",args.p);
            }
            return x.ticket?0:-1;
        } catch(...) {return -1;}
    }
    static int wait(void *p,uint64_t,double ms,Result *r) {
        auto &x=*static_cast<Adapter*>(p);
        Gil gil;
        try {
            Ref t(std::exchange(x.ticket,nullptr));
            Ref v(x.bare?retain(t):PyObject_CallMethod(x.obj,"wait","Od",t.p,ms));
            if(PyLong_Check(v.p)) r->checksum=number(v);
            else {
                r->status=integer(field(v,"status"),0,INT_MIN);
                r->checksum=number(field(v,"checksum"));
                auto tokens=field(v,"output_tokens");
                if(has(tokens)) {
                    int n=len(tokens,16); r->output_tokens_count=n;
                    for(int i=0;i<n;i++) r->output_tokens[i]=integer(at(tokens,i));
                }
            }
            return 0;
        } catch(...) {return -1;}
    }
    static int wipe(void *p,Receipt *r) {
        auto &x=*static_cast<Adapter*>(p);
        if(x.bare) {*r={0,0,0,0,1,1,0,0,0}; return 0;}
        Gil gil;
        try {
            Ref v(PyObject_CallMethod(x.obj,"wipe",nullptr));
            r->verify_zero_u64=number(field(v,"verify_zero_u64"));
            r->verified_zero=flag(field(v,"verified_zero"));
            r->residency_detached=flag(field(v,"residency_detached"));
            r->quarantined=flag(field(v,"quarantined"),true);
            r->allocation_count=integer(field(v,"allocation_count"),1);
            r->wiped_allocation_count=integer(field(v,"wiped_allocation_count"));
            r->wiped_bytes=number(field(v,"wiped_bytes"));
            r->live_resources=integer(field(v,"live_resources"),1);
            r->status=integer(field(v,"status"),0,INT_MIN);
            return r->status;
        } catch(...) {return -1;}
    }
    static int info(void *p,Info *d) {
        auto &x=*static_cast<Adapter*>(p);
        d->abi_version=1;
        if(x.bare) {d->healthy=1; return 0;}
        Gil gil;
        try {
            Ref v(PyObject_CallMethod(x.obj,"device_info",nullptr));
            d->healthy=flag(field(v,"healthy")); d->quarantined=flag(field(v,"quarantined"));
            d->live_episodes=integer(field(v,"live_episodes")); d->live_iosurfaces=integer(field(v,"live_iosurfaces"));
            d->live_events=integer(field(v,"live_events")); d->live_models=integer(field(v,"live_models"));
            return 0;
        } catch(...) {return -1;}
    }
    Table *bind(Py v) {
        if(PyCapsule_CheckExact(v)) {
            auto t=static_cast<Table*>(PyCapsule_GetPointer(v,capsule));
            check(t && t->abi_version==1 && t->struct_size>=sizeof(Table) && t->submit && t->wait &&
                  t->device_info && t->wipe_and_verify,"invalid engine table");
            if(PyCapsule_GetDestructor(v)==destroy_mock)
                check(!static_cast<Mock*>(t->ctx)->bound.exchange(true),"mock already bound");
            // The capsule's storage is shared even across separately loaded runtimes.
            constexpr uint64_t claimed=1ULL<<63;
            check(!(__atomic_fetch_or(&t->flags,claimed,__ATOMIC_ACQ_REL)&claimed),
                  "engine vtable already bound");
            obj=retain(v);
            return t;
        }
        bare=PyCallable_Check(v) && !PyObject_HasAttrString(v,"submit");
        if(!bare) for(auto k:{"submit","wait","wipe","device_info"}) {
            auto fn=field(v,k); check(PyCallable_Check(fn.p),"incomplete callback adapter");
        }
        obj=retain(v);
        table={1,sizeof(Table),0,this,submit,wait,wipe,info,nullptr};
        return &table;
    }
};
struct Session {
    PyObject_HEAD
    struct Process { const decltype(process_id()) owner=process_id(); } process;
    RtEngineLoop *loop;
    Adapter *adapters;
    size_t bytes;
    bool busy;
};
Py new_session(PyTypeObject *type,Py args,Py kw) {
    Py self=PyType_GenericNew(type,args,kw);
    // CPython allocates zeroed storage without running C++ member initializers.
    if(self) std::construct_at(&reinterpret_cast<Session*>(self)->process);
    return self;
}
bool local(Session *s) {
    if(s->process.owner==process_id()) return true;
    PyErr_SetString(PyExc_RuntimeError,"runtime session inherited across fork");
    return false;
}
void close_loop(Session *s,bool error=false) {
    if(s->process.owner!=process_id() || !s->loop || s->loop->closed) return;
#if PY_VERSION_HEX >= 0x030C0000
    Py exc=PyErr_GetRaisedException();
    {Release release; s->loop->close(error);}
    PyErr_SetRaisedException(exc);
#else
    Py type,value,trace;
    PyErr_Fetch(&type,&value,&trace);
    {Release release; s->loop->close(error);}
    PyErr_Restore(type,value,trace);
#endif
}
int traverse(Py self,visitproc visit,void *arg) {
    auto s=reinterpret_cast<Session*>(self);
    Py_VISIT(Py_TYPE(self));
    if(s->process.owner!=process_id()) return 0;
    if(s->adapters) for(int i=0;i<3;i++) {
        Py_VISIT(s->adapters[i].obj);
        // The worker-local ticket is accessed only with the GIL.
        Py_VISIT(s->adapters[i].ticket);
    }
    return 0;
}
void finalize(Py self) {
    auto s=reinterpret_cast<Session*>(self);
    if(s->process.owner!=process_id()) return;
    s->busy=true;
    close_loop(s);
    s->busy=false;
}
int clear(Py self) {
    auto s=reinterpret_cast<Session*>(self);
    // The parent's worker threads and their locks cannot be used in the child.
    if(s->process.owner!=process_id()) return 0;
    finalize(self);
    delete[] std::exchange(s->adapters,nullptr);
    return 0;
}
void dealloc(Py self) {
    if(PyObject_CallFinalizerFromDealloc(self)<0) return;
    PyObject_GC_UnTrack(self);
    auto s=reinterpret_cast<Session*>(self);
    clear(self);
    if(s->process.owner==process_id()) delete s->loop;
    auto type=Py_TYPE(self);
    type->tp_free(self);
    Py_DECREF(type);
}
int init(Py self,Py args,Py kw) {
    auto s=reinterpret_cast<Session*>(self);
    if(!local(s)) return -1;
    Py result=protect([&]() -> Py {
        check(!s->loop && !s->busy);
        Input a{args,kw};
        a.validate(9,{"plan","gpu","accel","cpu","arena_bytes","terminal_ids","vocab_size",
            "prefix_sam_max_tokens","prefix_sam_min_match"});
        auto data=a.arg(0,"plan");
        check(PyBytes_Check(data),"expected binary plan");
        auto p=load_plan(data);
        auto f=fabric(p);
        TierConfig c;
        auto t=field(p,"tier0");
        c.tokens=integer(field(t,"max_tokens")); c.pages=integer(field(t,"max_pages"));
        c.length=integer(field(t,"max_page_len")); c.dim=integer(field(t,"max_vec_dim"));
        c.vocab=integer(a.arg(6,"vocab_size"),integer(field(t,"vocab_size")));
        c.threshold=real(field(t,"idf_anchor_threshold")); c.best=real(field(t,"anchor_best_min"));
        c.margin=real(field(t,"anchor_margin_min")); c.miss=flag(field(t,"prior_miss_sampled"));
        auto terms=a.arg(5,"terminal_ids");
        if(has(terms)) {
            c.nt=len(terms,64);
            for(int i=0;i<c.nt;i++) c.terms[i]=integer(at(terms,i),0,INT_MIN);
        }
        PrefixSamConfig pc;
        pc.max_prefix_tokens=integer(a.arg(7,"prefix_sam_max_tokens"),0,0,65536);
        pc.min_match_len=integer(a.arg(8,"prefix_sam_min_match"),3,1,16);
        pc.max_streams=kPrefixSamMaxStreams;
        pc.vocab_size=c.vocab;
        pc.nt=c.nt;
        for(int i=0;i<c.nt;i++) pc.terms[i]=c.terms[i];
        KktConfig k;
        auto kc=field(p,"kkt");
        k.nodes=integer(field(kc,"max_nodes_per_stream")); k.path=integer(field(kc,"max_path_len"));
        k.factor=flag(field(kc,"allow_branching"))?integer(field(kc,"branching_factor")):1;
        k.bins=integer(field(kc,"lut_bins")); k.share=real(field(kc,"sibling_share"));
        s->bytes=integer(a.arg(4,"arena_bytes"),16<<20,1);
        s->loop=new RtEngineLoop(f,k,c,pc);
        s->adapters=new Adapter[3];
        const char *names[]={"gpu","accel","cpu"};
        for(int i=0;i<3;i++) {
            Py v=a.arg(i+1,names[i]);
            if(has(v)) {
                for(int j=0;j<i;j++) check(v!=s->adapters[j].obj,"duplicate engine");
                s->loop->bind(i,s->adapters[i].bind(v));
            }
        }
        return retain(nullptr);
    });
    if(!result) {
        if(!s->busy) close_loop(s,true);
        return -1;
    }
    Py_DECREF(result);
    return 0;
}

Py receipt(const Receipt &r) {
    Map m;
    m.put("verify_zero_u64",U(r.verify_zero_u64)); m.put("wiped_bytes",U(r.wiped_bytes));
    m.put("allocation_count",U(r.allocation_count)); m.put("wiped_allocation_count",U(r.wiped_allocation_count));
    m.put("verified_zero",B(r.verified_zero)); m.put("residency_detached",B(r.residency_detached));
    m.put("quarantined",B(r.quarantined)); m.put("live_resources",I(r.live_resources));
    m.put("status",I(r.status)); m.put("clean",B(clean(r)));
    return m.freeze();
}
constexpr const char *roles[]={"gpu","accel","cpu"};
Py close(Session *s,Input) {
    close_loop(s);
    auto &l=*s->loop;
    Map m,engines;
    uint64_t bits=l.wipe.verify_zero_u64,allocs=0;
    bool detached=true,verified=l.wipe.verified_zero;
    int64_t live=0;
    for(int i=0;i<3;i++) if(l.workers[i].table) {
        auto &r=l.workers[i].wipe;
        engines.put(roles[i],receipt(r));
        bits|=r.verify_zero_u64; allocs+=r.allocation_count; live+=r.live_resources;
        detached&=r.residency_detached==1; verified&=r.verified_zero==1;
    }
    m.put("engines",engines.freeze()); m.put("arena",receipt(l.wipe));
    m.put("verify_zero_u64",U(bits)); m.put("verified_zero",B(verified && !bits));
    m.put("allocation_count",U(allocs)); m.put("residency_detached",B(detached));
    m.put("live_resources",PyLong_FromLongLong(live)); m.put("all_clean",B(!l.quarantined));
    m.put("quarantined",B(l.quarantined));
    return m.freeze();
}
Py is_closed(Session *s,Input) {return B(s->loop->closed);}
Py is_quarantined(Session *s,Input) {return B(s->loop->quarantined);}
Py last_alloc_count(Session *s,Input) {return U(s->loop->last_allocs);}
Py reset_alloc_counter(Session *s,Input) {s->loop->last_allocs=0; return retain(nullptr);}
Py open_episode(Session *s,Input) {
    bool ok;
    {Release release; ok=s->loop->open(s->bytes);}
    check(ok,"cannot open episode (already open or insufficient capacity)");
    return retain(nullptr);
}
Py inject_arena_fault(Session *s,Input a) {
    auto &arena=s->loop->arena;
    arena.inject_wipe_fail(flag(a.arg(0,"wipe_fail")));
    arena.inject_verify_nonzero(number(a.arg(1,"verify_nonzero")));
    return retain(nullptr);
}
Py tier0_wipe(Session *s,Input) {
    s->loop->reset();
    return receipt(s->loop->wipe);
}
RtPrefixSam &require_prefix_sam(Session *s) {
    check(s->loop->prefix_sam!=nullptr,"prefix_sam disabled (set prefix_sam_max_tokens > 0)");
    return *s->loop->prefix_sam;
}
int32_t parse_query_tokens(Py seq,int32_t *out,int32_t cap) {
    int n=len(seq,cap);
    for(int i=0;i<n;i++) out[i]=integer(at(seq,i),0,INT_MIN);
    return n;
}
Py prefix_sam_build(Session *s,Input a) {
    a.validate(1,{"tokens"});
    auto &sam=require_prefix_sam(s);
    auto tok_obj=a.arg(0,"tokens");
    check(has(tok_obj),"expected tokens");
    uint64_t t0=now_ns();
    if(PyObject_CheckBuffer(tok_obj)) {
        struct View {
            Py_buffer b{};
            ~View(){if(b.obj) PyBuffer_Release(&b);}
        } view;
        auto &b=view.b;
        check(!PyObject_GetBuffer(tok_obj,&b,PyBUF_CONTIG_RO|PyBUF_FORMAT));
        check(b.ndim==1 && b.itemsize==4 && (!std::strcmp(b.format,"i") || !std::strcmp(b.format,"l")),
              "expected contiguous int32 buffer");
        int n=int(b.len/4);
        check(n>=0 && n<=sam.cfg.max_prefix_tokens,"prefix exceeds capacity");
        bool ok=false;
        {Release release; ok=sam.build_prefix(static_cast<const int32_t*>(b.buf),n);}
        check(ok,"prefix SAM build failed");
    } else {
        int n=len(tok_obj,sam.cfg.max_prefix_tokens);
        check(sam.begin_prefix(n),"prefix SAM wipe/begin failed");
        for(int i=0;i<n;i++) check(sam.set_prefix_token(i,integer(at(tok_obj,i),0,INT_MIN)));
        bool ok=false;
        {Release release; ok=sam.finish_prefix();}
        check(ok,"prefix SAM finish failed");
    }
    double build_us=(now_ns()-t0)*0.001;
    Map m;
    m.put("prefix_len",I(sam.prefix_len));
    m.put("used_states",I(sam.used_states));
    m.put("num_edges",I(sam.num_edges));
    m.put("bytes",U(sam.allocated_bytes()));
    m.put("build_us",D(build_us));
    return m.freeze();
}
Py prefix_sam_draft(Session *s,Input a) {
    a.validate(3,{"stream_id","query","depth"});
    auto &sam=require_prefix_sam(s);
    int sid=integer(a.arg(0,"stream_id"),0,0,sam.cfg.max_streams-1);
    int depth=integer(a.arg(2,"depth"),15,0,kPrefixSamMaxDraft);
    int32_t qbuf[kPrefixSamMaxDraft]{};
    int qlen=parse_query_tokens(a.arg(1,"query"),qbuf,kPrefixSamMaxDraft);
    SamDraft d{};
    check(sam.draft_stream(sid,qbuf,qlen,depth,d),"prefix SAM draft failed");
    return sam_draft_py(d,depth);
}
Py prefix_sam_draft_batch(Session *s,Input a) {
    a.validate(2,{"queries","depth"});
    auto &sam=require_prefix_sam(s);
    auto items=a.arg(0,"queries");
    int n=len(items,kPrefixSamMaxStreams);
    int depth=integer(a.arg(1,"depth"),15,0,kPrefixSamMaxDraft);
    auto &drafts=s->loop->episode->wf_drafts;
    for(int i=0;i<n;i++) {
        Py item=at(items,i);
        int sid=i;
        Py qseq=item;
        if(PyDict_Check(item)) {
            sid=integer(field(item,"stream_id"),i,0,sam.cfg.max_streams-1);
            Ref qr=field(item,"query");
            int32_t qbuf[kPrefixSamMaxDraft]{};
            int qlen=parse_query_tokens(qr,qbuf,kPrefixSamMaxDraft);
            check(sam.draft_stream(sid,qbuf,qlen,depth,drafts[i]),"prefix SAM draft failed");
            continue;
        }
        int32_t qbuf[kPrefixSamMaxDraft]{};
        int qlen=parse_query_tokens(qseq,qbuf,kPrefixSamMaxDraft);
        check(sam.draft_stream(sid,qbuf,qlen,depth,drafts[i]),"prefix SAM draft failed");
    }
    return tuple(n,[&](int i){return sam_draft_py(drafts[i],depth);});
}
Py prefix_sam_retire_stream(Session *s,Input a) {
    a.validate(1,{"stream_id"});
    auto &sam=require_prefix_sam(s);
    int sid=integer(a.arg(0,"stream_id"),0,0,sam.cfg.max_streams-1);
    uint64_t nz=0;
    bool ok=sam.retire_stream(sid,&nz);
    check(ok && nz==0,"stream cursor wipe failed");
    Map m;
    m.put("stream_id",I(sid));
    m.put("verify_zero_u64",U(nz));
    m.put("wiped_bytes",U(sizeof(RtPrefixSam::Cursor)));
    m.put("clean",B(ok && nz==0));
    return m.freeze();
}
Py prefix_sam_plan_wave(Session *s,Input a) {
    a.validate(1,{"streams","depth","max_budget","ctx_end","prev_bucket","buckets",
        "bucket_fixed_ms","c_intra_ms","fairness_alpha","promo_hysteresis","neural_floor_h1"});
    auto &sam=require_prefix_sam(s);
    auto items=a.arg(0,"streams");
    int n=len(items,kPrefixSamMaxStreams); check(n>0,"empty streams");
    int depth=integer(a.arg(-1,"depth"),15,1,kPrefixSamMaxDraft);
    WaterFillConfig cfg;
    parse_wf_config(cfg,a);

    WaterFillStreamInput wf_in[kPrefixSamMaxStreams]{};
    int32_t qbuf[kPrefixSamMaxStreams][kPrefixSamMaxDraft]{};
    int32_t qlen[kPrefixSamMaxStreams]{};
    bool has_query[kPrefixSamMaxStreams]{};
    bool explicit_hz[kPrefixSamMaxStreams]{};
    double neural_hz[kPrefixSamMaxStreams][kPrefixSamMaxDraft-1]{};
    int32_t n_neural[kPrefixSamMaxStreams]{};

    for(int i=0;i<n;i++) {
        Py item=at(items,i);
        parse_wf_stream_item(item,i,wf_in[i]);
        auto q=field(item,"query");
        if(has(q)) {
            has_query[i]=true;
            qlen[i]=parse_query_tokens(q,qbuf[i],kPrefixSamMaxDraft);
        }
        auto eh1=field(item,"hazard"),eh2=field(item,"hazards");
        explicit_hz[i]=has(eh1) || has(eh2);
        auto nh=field(item,"neural_hazards");
        if(has(nh)) {
            n_neural[i]=len(nh,kPrefixSamMaxDraft-1);
            for(int j=0;j<n_neural[i];j++) neural_hz[i][j]=real(at(nh,j),0.0,0.0,1.0);
        }
    }

    auto &e=*s->loop->episode;
    bool ok=false;
    uint64_t t0=0,t1=0;
    {
        Release release;
        t0=now_ns();
        for(int i=0;i<n;i++) {
            e.wf_drafts[i]={};
            for(int k=0;k<kPrefixSamMaxDraft;k++) e.wf_drafts[i].tokens[k]=kPrefixSamAbstain;
            if(wf_in[i].active && has_query[i]) {
                sam.draft_stream(wf_in[i].stream_id,qbuf[i],qlen[i],depth,e.wf_drafts[i]);
                wf_in[i].sam_match_len=e.wf_drafts[i].match_len;
                wf_in[i].sam_draft_len=e.wf_drafts[i].draft_len;
                if(!explicit_hz[i]) {
                    synthesize_sam_neural_hazards(
                        e.wf_drafts[i].match_len,e.wf_drafts[i].draft_len,sam.cfg.min_match_len,
                        neural_hz[i],n_neural[i],wf_in[i].hazard);
                }
            } else if(wf_in[i].active && !explicit_hz[i]) {
                synthesize_sam_neural_hazards(
                    wf_in[i].sam_match_len,wf_in[i].sam_draft_len,sam.cfg.min_match_len,
                    neural_hz[i],n_neural[i],wf_in[i].hazard);
            }
        }
        ok=plan_prefix_waterfill(wf_in,n,cfg,e.wf_plan);
        t1=now_ns();
    }
    check(ok,"prefix SAM wave planning failed");
    Map m;
    m.put("drafts",tuple(n,[&](int i){return sam_draft_py(e.wf_drafts[i],depth);}));
    m.put("plan",wf_plan_py(e.wf_plan));
    m.put("elapsed_us",D((t1-t0)*0.001));
    m.put("heap_allocs",U(s->loop->last_allocs));
    return m.freeze();
}
Py prefix_sam_bench_wave(Session *s,Input a) {
    a.validate(2,{"streams","waves","depth","max_budget","ctx_end","prev_bucket","buckets",
        "bucket_fixed_ms","c_intra_ms","fairness_alpha","promo_hysteresis","neural_floor_h1"});
    auto &sam=require_prefix_sam(s);
    auto items=a.arg(0,"streams");
    int n=len(items,kPrefixSamMaxStreams); check(n>0,"empty streams");
    int waves=integer(a.arg(1,"waves"),500,1,max_batch);
    int depth=integer(a.arg(-1,"depth"),15,1,kPrefixSamMaxDraft);
    WaterFillConfig cfg;
    parse_wf_config(cfg,a);

    WaterFillStreamInput base_in[kPrefixSamMaxStreams]{};
    int32_t qbuf[kPrefixSamMaxStreams][kPrefixSamMaxDraft]{};
    int32_t qlen[kPrefixSamMaxStreams]{};
    double neural_hz[kPrefixSamMaxStreams][kPrefixSamMaxDraft-1]{};
    int32_t n_neural[kPrefixSamMaxStreams]{};

    for(int i=0;i<n;i++) {
        Py item=at(items,i);
        parse_wf_stream_item(item,i,base_in[i]);
        auto q=field(item,"query");
        if(has(q)) qlen[i]=parse_query_tokens(q,qbuf[i],kPrefixSamMaxDraft);
        auto nh=field(item,"neural_hazards");
        if(has(nh)) {
            n_neural[i]=len(nh,kPrefixSamMaxDraft-1);
            for(int j=0;j<n_neural[i];j++) neural_hz[i][j]=real(at(nh,j),0.0,0.0,1.0);
        }
    }

    auto &e=*s->loop->episode;
    uint64_t bench_allocs=0;
    bool all_ok=true;
    double sum_us=0.0;
    {
        Release release;
        Count guard(bench_allocs);
        for(int w=0;w<waves;w++) {
            WaterFillStreamInput wf_in[kPrefixSamMaxStreams];
            for(int i=0;i<n;i++) wf_in[i]=base_in[i];
            uint64_t t0=now_ns();
            for(int i=0;i<n;i++) {
                sam.draft_stream(wf_in[i].stream_id,qbuf[i],qlen[i],depth,e.wf_drafts[i]);
                wf_in[i].sam_match_len=e.wf_drafts[i].match_len;
                wf_in[i].sam_draft_len=e.wf_drafts[i].draft_len;
                synthesize_sam_neural_hazards(
                    e.wf_drafts[i].match_len,e.wf_drafts[i].draft_len,sam.cfg.min_match_len,
                    neural_hz[i],n_neural[i],wf_in[i].hazard);
            }
            bool ok=plan_prefix_waterfill(wf_in,n,cfg,e.wf_plan);
            uint64_t t1=now_ns();
            all_ok&=ok;
            double us=(t1-t0)*0.001;
            e.times[w]=us;
            sum_us+=us;
        }
        std::sort(e.times,e.times+waves);
    }
    check(all_ok,"prefix SAM wave benchmark failed");
    Map m;
    m.put("waves",I(waves));
    m.put("min_us",D(e.times[0]));
    m.put("p50_us",D(e.times[waves/2]));
    m.put("p95_us",D(e.times[(waves*95)/100]));
    m.put("p99_us",D(e.times[(waves*99)/100]));
    m.put("max_us",D(e.times[waves-1]));
    m.put("mean_us",D(sum_us/waves));
    m.put("heap_allocs_total",U(bench_allocs));
    m.put("bucket_rows",I(e.wf_plan.bucket_rows));
    m.put("live_rows",I(e.wf_plan.live_rows));
    m.put("total_expected_tokens",D(e.wf_plan.total_expected_tokens));
    return m.freeze();
}
Py prefix_sam_stats(Session *s,Input) {
    Map m;
    auto *sam=s->loop->prefix_sam;
    m.put("enabled",B(sam!=nullptr));
    m.put("built",B(sam && sam->built));
    m.put("prefix_len",I(sam?sam->prefix_len:0));
    m.put("max_prefix_tokens",I(sam?sam->cfg.max_prefix_tokens:0));
    m.put("used_states",I(sam?sam->used_states:0));
    m.put("num_edges",I(sam?sam->num_edges:0));
    m.put("bytes",U(sam?sam->allocated_bytes():0));
    uint64_t nz_mask=0;
    if(sam) {
        for(int i=0;i<sam->cfg.max_streams;i++) {
            if(sam->cursor_nonzero_u64(i)) nz_mask|=(uint64_t(1)<<i);
        }
    }
    m.put("cursor_nonzero_mask",U(nz_mask));
    return m.freeze();
}
int vectors(Py v,float *out,int rows,int cap,int expected=0) {
    if(!has(v)) return 0;
    int n=0;
    if(PyObject_CheckBuffer(v)) {
        struct View {
            Py_buffer b{};
            ~View(){if(b.obj) PyBuffer_Release(&b);}
        } view;
        auto &b=view.b;
        check(!PyObject_GetBuffer(v,&b,PyBUF_CONTIG_RO|PyBUF_FORMAT));
        check((b.ndim==1 || (b.ndim==2 && b.shape[0]==rows)) &&
            (PyBytes_Check(v) || (b.itemsize==4 && !std::strcmp(b.format,"f"))) &&
            b.len>0 && b.len%4==0 && b.len<=4*rows*cap,"invalid float32 buffer");
        n=int(b.len/4);
        std::memcpy(out,b.buf,b.len);
    } else {
        int size=len(v,rows*cap); check(size>0);
        if(PyTuple_Check(at(v,0)) || PyList_Check(at(v,0))) {
            check(size==rows);
            int d=len(at(v,0),cap);
            for(int i=0;i<rows;i++) {
                auto row=at(v,i); check(len(row)==d);
                for(int j=0;j<d;j++) out[n++]=float(real(at(row,j),0,-1e30,1e30));
            }
        } else for(int i=0;i<size;i++) out[n++]=float(real(at(v,i),0,-1e30,1e30));
    }
    check(n>0 && n%rows==0 && (!expected || n==rows*expected),"dimension mismatch");
    for(int i=0;i<n;i++) check(std::isfinite(out[i]));
    return n/rows;
}
Py register_page(Session *s,Input a) {
    auto &t=*s->loop->tier;
    auto tokens=a.arg(0,"tokens");
    int n=len(tokens,t.cfg.length); check(n>0);
    auto ids=t.page_ids;
    for(int i=0;i<n;i++) ids[i]=integer(at(tokens,i),0,INT_MIN);
    int d=vectors(a.arg(1,"vectors"),t.input,n,t.cfg.dim,t.dim);
    check(t.register_page(ids,n,d?t.input:nullptr,d),"invalid page");
    return retain(nullptr);
}
Py finalize_pages(Session *s,Input) {s->loop->tier->finalize_pages(); return retain(nullptr);}
Py tier0_commit(Session *s,Input a) {
    auto &l=*s->loop;
    auto token=a.arg(0,"token"); check(has(token));
    int t=integer(token,0,INT_MIN);
    if(!l.tier->valid(t)) check(l.reset(),"terminal wipe failed");
    else check(l.tier->commit(t),"history capacity reached");
    return retain(nullptr);
}
Py candidates(const RtTier0 &t) {
    return tuple(t.count,[&](int i){
        auto &c=t.last[i];
        Ref tail(ints(c.tail,c.n)),reach(floats(c.reach,c.n));
        return Py_BuildValue("(OsiO)",tail.p,sources[c.source],c.order,reach.p);
    });
}
int query(RtTier0 &t,Input a,int offset) {
    auto x=a.arg(0,"root"); check(has(x));
    int root=integer(x,0,INT_MIN);
    int d=vectors(a.arg(offset,"root_vec"),t.input,1,t.cfg.dim,t.dim);
    auto recent=a.arg(offset+1,"recent_vecs");
    int rows=0;
    if(has(recent)) {
        check(d>0);
        if(PyObject_CheckBuffer(recent)) {
            auto n=PyObject_Size(recent);
            if(PyBytes_Check(recent)) n/=4*d;
            check(n>0 && n<=8); rows=int(n);
        } else rows=len(recent,8);
        check(rows>0);
        vectors(recent,t.input+d,rows,t.cfg.dim,d);
    }
    t.candidates(root,d?t.input:nullptr,rows?t.input+d:nullptr,rows);
    return root;
}
Py tier0_candidates(Session *s,Input a) {
    auto &t=*s->loop->tier;
    query(t,a,1);
    return candidates(t);
}
Py tier0_propose_plans(Session *s,Input a) {
    auto &t=*s->loop->tier;
    auto widths=a.arg(1,"widths");
    int size=len(widths);
    Ref plans(PyDict_New());
    if(size) t.propose_plans(query(t,a,2));
    auto &r=t.ranked;
    for(int i=0;i<size;i++) {
        int w=integer(at(widths,i),0,1,16);
        if(w!=1 && w!=4 && w!=8 && w!=12 && w!=16) continue;
        if(r.n<=(w==1?0:w==4?1:w-4)) continue;
        int n=min(r.n,w);
        Ref toks(ints(r.token,n)),parents(ints(r.parent,n));
        Ref tags(tuple(n,[&](int j){return S(sources[r.source[j]]);}));
        Ref value(Py_BuildValue("(OOisdO)",toks.p,parents.p,w,w==1?"R4":"R1",r.forecast[n-1],tags.p));
        check(!PyDict_SetItem(plans,at(widths,i),value));
    }
    return PyDictProxy_New(plans);
}
Py parse_tick(RtEngineLoop &l,Input a,int offset) {
    a.validate(1+offset,{"now_ms","primary_demand","sibling_demand","sibling_mergeable","merged_solo_ms",
        "bg_candidates","active_ram_bytes","primary_ram_bytes","max_unsatisfied_gpu_waits","seed",
        "tier0_root","kkt_curves","kkt_row_budget",offset?"n_ticks":"now_ms"});
    auto &t=l.episode->tick;
    t={};
    auto &q=t.request;
    q.now=real(a.arg(offset,"now_ms"));
    auto primary=a.arg(-1,"primary_demand"),sibling=a.arg(-1,"sibling_demand");
    auto bg=a.arg(-1,"bg_candidates");
    t.explicit_plan=has(bg) || has(primary) || has(a.arg(offset,"now_ms")) ||
        (a.kw && PyDict_GetItemString(a.kw,"primary_demand"));
    if(has(primary)) {
        q.primary=true; q.a=job(l.fabric,primary);
        check(q.a.engine==l.fabric.primary,"primary engine mismatch");
    }
    if(has(sibling)) {check(q.primary); q.sibling=true; q.b=job(l.fabric,sibling);}
    q.merge=flag(a.arg(-1,"sibling_mergeable"));
    q.merged=real(a.arg(-1,"merged_solo_ms"),0,1e-100);
    auto charge=[&](uint64_t n) {
        check(n<=UINT64_MAX-q.ram,"RAM overflow");
        q.ram+=n;
    };
    charge(number(a.arg(-1,"active_ram_bytes"))); charge(number(a.arg(-1,"primary_ram_bytes")));
    auto initial=q.ram;
    q.n=has(bg)?len(bg,16-int(q.primary)-int(q.sibling)):0;
    for(int i=0;i<q.n;i++) {
        auto v=at(bg,i);
        auto &c=q.bg[i];
        c.engine=engine(l.fabric,field(v,"engine_id"),true);
        c.job=job(l.fabric,field(v,"demand"),true);
        c.units=integer(field(v,"complete_chunk_units"));
        c.ram=number(field(v,"ram_bytes")); charge(c.ram);
        auto kind=field(v,"slot_kind");
        c.accel=!std::strcmp(str(kind),"accel_bg");
        check(c.accel || !std::strcmp(str(kind),"host_bg"));
        integer(field(v,"max_unsatisfied_waits"),1,c.accel?1:0,1);
        str(field(v,"chunk_id"));
    }
    q.ram=initial;
    integer(a.arg(-1,"max_unsatisfied_gpu_waits"),1,1,1);
    t.seed=number(a.arg(-1,"seed"));
    t.root=integer(a.arg(-1,"tier0_root"),-1);
    auto items=a.arg(-1,"kkt_curves");
    if(has(items)) curves(t.curves,items,a.arg(-1,"kkt_row_budget"));
    return bg;
}
Py plan_result(RtEngineLoop &l,Py bg) {
    Map m;
    auto &q=l.episode->tick.request;
    auto &p=l.plan;
    check(!q.n || len(bg)==q.n);
    m.put("tick_id",U(l.tick_id)); m.put("now_ms",D(q.now)); m.put("primary_mode",S(modes[p.mode]));
    m.put("predicted_primary_ms",D(p.primary)); m.put("predicted_primary_stretch",D(p.stretch));
    prices(m,p.cost,p.serial);
    m.put("ram_used_bytes",U(p.ram)); m.put("ram_budget_bytes",U(l.fabric.ram));
    m.put("max_unsatisfied_gpu_waits",I(p.waits));
    int good[16],bad[16],ng=0,nb=0;
    for(int i=0;i<q.n;i++) {
        if(p.reject[i]) bad[nb++]=i; else good[ng++]=i;
    }
    m.put("bg_admitted",tuple(ng,[&](int i){return S(l.fabric.e[q.bg[good[i]].engine].id);}));
    m.put("bg_plans",tuple(ng,[&](int i){return S(str(field(at(bg,good[i]),"chunk_id")));}));
    m.put("rejected_bg",tuple(nb,[&](int i){
        int j=bad[i];
        return Py_BuildValue("(ss)",str(field(at(bg,j),"chunk_id")),p.reject[j]);
    }));
    return m.freeze();
}
Py plan_tick(Session *s,Input a) {
    auto &l=*s->loop;
    auto bg=parse_tick(l,a,0);
    l.plan=rt::plan_tick(l.fabric,l.episode->tick.request);
    ++l.tick_id;
    return plan_result(l,bg);
}
Py run_tick(Session *s,Input a) {
    auto &l=*s->loop;
    auto bg=parse_tick(l,a,0);
    Ref labels(has(bg)?PySequence_Tuple(bg):retain(nullptr));
    bool ok;
    {Release release; ok=l.run_tick();}
    if(!ok) {PyErr_SetString(PyExc_RuntimeError,"engine failure or timeout, session quarantined"); throw Error{};}
    Map m,timings;
    m.put("plan",plan_result(l,labels));
    auto &e=*l.episode;
    constexpr const char *keys[]={"gpu_result","accel_result","cpu_result"};
    for(int i=0;i<3;i++) {
        if(!(l.mask&(1<<i))) {m.put(keys[i],retain(nullptr)); continue;}
        auto &r=e.result[i];
        auto &w=l.workers[i];
        Map out;
        out.put("start_ns",U(r.start_ns)); out.put("end_ns",U(r.end_ns));
        out.put("hw_start_ns",U(r.hw_start_ns)); out.put("hw_end_ns",U(r.hw_end_ns));
        out.put("hw_ms",D(r.hw_ms)); out.put("checksum",U(r.checksum)); out.put("status",I(r.status));
        out.put("output_tokens",ints(r.output_tokens,r.output_tokens_count));
        out.put("output_tokens_count",U(r.output_tokens_count));
        m.put(keys[i],out.freeze());
        Map timing;
        timing.put("start_ns",U(w.start)); timing.put("end_ns",U(w.end)); timing.put("ms",D((w.end-w.start)*1e-6));
        timings.put(roles[i],timing.freeze());
    }
    m.put("timings",timings.freeze()); m.put("start_ns",U(l.start)); m.put("end_ns",U(l.end));
    m.put("union_ms",D(l.duration)); m.put("overlap_ms",D(l.overlap));
    m.put("heap_allocs",U(l.last_allocs));
    m.put("tier0_candidates",e.tick.root>=0?candidates(*l.tier):retain(nullptr));
    m.put("kkt_plan",e.tick.curves.n?trees(e.tick.curves,e.trees):retain(nullptr));
    return m.freeze();
}
Py run_ticks_batch(Session *s,Input a) {
    auto &l=*s->loop;
    int n=integer(a.arg(0,"n_ticks"),0,1,max_batch); check(n>0);
    parse_tick(l,a,1);
    bool ok;
    {Release release; ok=l.run_ticks_batch(n);}
    if(!ok) {PyErr_SetString(PyExc_RuntimeError,"batch failed, session quarantined"); throw Error{};}
    auto &b=l.batch;
    Map m;
    m.put("n_ticks",I(n)); m.put("p50_us",D(b.p50)); m.put("p99_us",D(b.p99));
    m.put("mean_us",D(b.mean)); m.put("max_us",D(b.high)); m.put("min_us",D(b.low));
    m.put("total_ms",D(b.total)); m.put("all_ok",B(true)); m.put("heap_allocs_total",U(b.allocs));
    m.put("heap_allocs_max",U(b.peak)); m.put("checksum_xor",U(b.checksum));
    m.put("overlap_ms_p50",D(b.overlap));
    return m.freeze();
}

template<Py (*fn)(Session*,Input),bool active=true> Py method(Py self,Py args,Py kw) {
    return protect([&]()->Py {
        auto s=reinterpret_cast<Session*>(self);
        if(!local(s)) return nullptr;
        if(!s->loop || s->busy || ((active || fn==open_episode) && s->loop->closed) ||
            (active && !s->loop->episode)) {
            PyErr_SetString(PyExc_RuntimeError,"session busy, closed, quarantined or not open");
            throw Error{};
        }
        struct Busy {Session *s; ~Busy(){s->busy=false;}} busy{s};
        s->busy=true;
        auto &l=*s->loop;
        if constexpr(active) l.last_allocs=0;
        Count scope(l.last_allocs);
        try {
            Ref result(fn(s,{args,kw}));
            return result.release();
        } catch(...) {close_loop(s,true); throw;}
    });
}
template<Py (*fn)(Py,Input)> Py function(Py self,Py args,Py kw) {
    return protect([&]{return fn(self,{args,kw});});
}
#define ENTRY(name,...) {#name,_PyCFunction_CAST((__VA_ARGS__)),METH_VARARGS|METH_KEYWORDS,nullptr}
#define ACTIVE(name) ENTRY(name,method<name>)
#define LIFE(name) ENTRY(name,method<name,false>)
#define FUNC(name) ENTRY(name,function<name>)
PyMethodDef methods[]={
    LIFE(open_episode),LIFE(close),LIFE(is_closed),LIFE(is_quarantined),
    LIFE(reset_alloc_counter),LIFE(last_alloc_count),ACTIVE(inject_arena_fault),
    ACTIVE(register_page),ACTIVE(finalize_pages),ACTIVE(tier0_commit),ACTIVE(tier0_candidates),
    ACTIVE(tier0_propose_plans),ACTIVE(tier0_wipe),ACTIVE(prefix_sam_build),
    ACTIVE(prefix_sam_draft),ACTIVE(prefix_sam_draft_batch),ACTIVE(prefix_sam_retire_stream),
    ACTIVE(prefix_sam_plan_wave),ACTIVE(prefix_sam_bench_wave),ACTIVE(prefix_sam_stats),
    ACTIVE(plan_tick),ACTIVE(run_tick),ACTIVE(run_ticks_batch),{nullptr,nullptr,0,nullptr}
};
PyMethodDef functions[]={
    FUNC(abi_info),FUNC(verify_frozen_plan),FUNC(kkt_allocate_ragged),FUNC(last_kkt_alloc_count),
    {"prefix_sam_required_bytes",_PyCFunction_CAST(function<prefix_sam_required_bytes>),METH_VARARGS|METH_KEYWORDS,nullptr},
    {"plan_prefix_waterfill",_PyCFunction_CAST(function<plan_prefix_waterfill_py>),METH_VARARGS|METH_KEYWORDS,nullptr},
    FUNC(last_waterfill_alloc_count),
    FUNC(conc_predict_n_rates),FUNC(conc_simulate_completion),FUNC(conc_predict_joint),
    FUNC(conc_decide_schedule),FUNC(conc_admit_bg),FUNC(create_mock_engine_vtable),
    FUNC(create_test_barrier),{nullptr,nullptr,0,nullptr}
};
PyType_Slot slots[]={
    {Py_tp_traverse,reinterpret_cast<void*>(traverse)},{Py_tp_clear,reinterpret_cast<void*>(clear)},
    {Py_tp_finalize,reinterpret_cast<void*>(finalize)},{Py_tp_methods,methods},{Py_tp_init,reinterpret_cast<void*>(init)},
    {Py_tp_dealloc,reinterpret_cast<void*>(dealloc)},{Py_tp_new,reinterpret_cast<void*>(new_session)},
    {0,nullptr}
};
PyType_Spec spec={"_selkie_rt.Session",sizeof(Session),0,Py_TPFLAGS_DEFAULT|Py_TPFLAGS_HAVE_GC,slots};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_selkie_rt",nullptr,-1,functions,nullptr,nullptr,nullptr,nullptr};
}
PyMODINIT_FUNC PyInit__selkie_rt() {
    return protect([]{
        Ref m(PyModule_Create(&module)),type(PyType_FromSpec(&spec));
        check(!PyModule_AddObjectRef(m,"Session",type));
        return m.release();
    });
}
