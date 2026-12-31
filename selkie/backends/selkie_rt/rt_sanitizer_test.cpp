#include "rt_engine_loop.h"
#include "rt_sha256.h"
#include <cassert>
#include <cstdio>
using namespace rt;

static void wire() {
    constexpr uint8_t abc[]={'a','b','c'};
    constexpr Digest expected={0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad};
    static_assert(sha256(abc,3)==expected);
    uint8_t data[70]={'S','R','T','P',1};
    data[16]=1;
    std::memcpy(data+52,"CORE",4);
    data[60]=68; data[64]=2; data[68]='{'; data[69]='}';
    std::memcpy(data+20,sha256(data+52,18).data(),32);
    assert(verify_binary(data,70));
    for(auto i:{0,4,16,20,52,69}) {
        data[i]^=1; assert(!verify_binary(data,70)); data[i]^=1;
    }
}
static void arena_test() {
    for(int fault=0;fault<3;fault++) {
        RtArena a;
        assert(a.open(513));
        auto b=a.take<unsigned char>(511);
        assert(!(uintptr_t(b)%64) && !a.alloc(65));
        std::memset(b,0xaa,511);
        assert(verify_zero_u64(b+1,509));
        assert(secure_erase(b+1,509) && !verify_zero_u64(b+1,509));
        a.inject_wipe_fail(fault==1); a.inject_verify_nonzero(fault==2?7:0);
        RtArena moved(std::move(a));
        assert(clean(moved.wipe_and_verify())==!fault && !verify_zero_u64(b,511));
        if(fault) assert(!moved.alloc(1));
    }
    try {
        RtArena a;
        assert(a.open(128));
        *a.take<int>()=55;
        throw 1;
    } catch(int) {}
}
static void scheduler() {
    KktLut lut;
    Curves c;
    c.n=64; c.budget=1024;
    Trees t;
    for(int i=0;i<64;i++) c.c[i].alpha=(i+1)/100.;
    allocate_ragged_trees(c,lut.config,t,lut);
    assert(t.used==1024 && t.expected>64);
    allocate_ragged_trees(c,{16,8,19,128,1},t,lut);
    assert(t.used==1024);
    Fabric f;
    f.n=3; f.bw=100;
    for(auto &e:f.e) {e.cap=8; e.port=100;}
    Job a,b;
    b.engine=1;
    auto joint=[&]{return predict_joint_rates(f,a,b);};
    assert(joint().win);
    b.cold=true;
    assert(decide_whole_chip_schedule(f,a,b,true,0).mode==Merge);
    b.chunk=2;
    assert(!joint().win);
    b.chunk=0; f.hs=2;
    assert(!joint().win);
    f.hs=0; f.staged=true; a.staging=1;
    assert(!joint().s.rate[0]);
    f.staged=false; b.engine=0; f.e[0].cap=1;
    assert(!joint().win && joint().s.rate[0]==.5);
    f.e[0].cap=8; f.e[0].partition=true; a.reserved=8;
    assert(!joint().s.rate[0]);
    a.reserved=4; b.groups=8;
    assert(joint().s.rate[1]==.5);
    b.engine=1; a.bw=b.bw=90;
    assert(joint().s.rate[0]<.6);
    f.e[1].sigma=0; b.bw=110;
    assert(!joint().s.rate[0]);
    a.bw=b.bw=0;
    Jobs bg; bg.add(b);
    assert(admit_bg_engines(f,a,bg).mode==Spatial);
    Request q;
    assert(plan_tick(f,q).mode==Idle);
    q.primary=true; q.a=a; q.n=1;
    q.bg[0]={b,1,255,5,true};
    assert(plan_tick(f,q).reject[0]);
    q.bg[0].units=256; f.ram=4;
    assert(plan_tick(f,q).reject[0]);
    f.ram=5;
    assert(plan_tick(f,q).waits==1);
    q.bg[0].engine=0;
    assert(plan_tick(f,q).reject[0]);
    q.bg[0].engine=-1;
    assert(plan_tick(f,q).reject[0]);
    q.bg[0].engine=2;
    assert(plan_tick(f,q).reject[0]);
    q.sibling=true; q.b=b;
    assert(plan_tick(f,q).mode==Pair);
    assert(simulate_n_engine_completion(f,{}).cost==0);
}
static void exercise(int fault) {
    Fabric f;
    TierConfig cfg;
    cfg.terms[0]=999; cfg.nt=1;
    if(fault==5) f.timeout=.01;
    Mock m[3];
    Barrier barrier{3};
    Table tables[3];
    RtEngineLoop l(f,{},cfg);
    for(int i=0;i<3;i++) {
        m[i].barrier=fault==5?nullptr:&barrier;
        m[i].ns=fault==5?1000000:500;
        tables[i]=make_mock_engine_vtable(m[i]);
        l.bind(i,&tables[i]);
    }
    m[0].fail_run=fault==1; m[1].fail_wipe=fault==2;
    m[2].nonzero=fault==3; m[2].fail_drain=fault==4;
    assert(l.open(16<<20));
    if(!fault) {
        auto &t=*l.tier;
        int ids[64]; float vec[64][64]{};
        for(int i=0;i<64;i++) {ids[i]=i; vec[i][i]=1;}
        assert(t.register_page(ids,64,vec[0],64));
        t.finalize_pages(); t.candidates(0,vec[0]);
        assert(t.count && t.last[0].source==1);
        for(int i=0;i<300;i++) {
            t.candidates(i%7); t.propose_plans(i%7);
            assert(t.commit(i%7));
        }
        assert(t.queued && !t.valid(999));
        assert(l.reset() && !l.tier->total);
        l.episode->tick.root=3;
        l.episode->tick.curves.n=1;
        assert(l.run_ticks_batch(250) && l.batch.overlap>0);
    } else assert(l.run_tick()==(fault==2 || fault==3));
    l.close();
    assert(l.quarantined==bool(fault) && !l.run_tick() && !l.open(1024));
    for(auto &w:l.workers) assert(w.wipe.residency_detached);
}
static void prefix_sam_test() {
    // 1. 32K prefix SAM fits inside default 16 MiB RtArena alongside Episode + RtTier0(8192).
    const size_t req = RtPrefixSam::required_bytes(32768);
    assert(req <= 3803264u); // <= 3.63 MiB

    Fabric f;
    TierConfig tcfg;
    PrefixSamConfig pcfg;
    pcfg.max_prefix_tokens = 32768;
    pcfg.vocab_size = 200058;
    pcfg.min_match_len = 3;
    pcfg.terms[0] = 199998;
    pcfg.terms[1] = 199999;
    pcfg.terms[2] = 200006;
    pcfg.nt = 3;

    RtEngineLoop loop(f, {}, tcfg, pcfg);
    assert(loop.open(16u << 20));
    assert(loop.prefix_sam != nullptr);
    auto &sam = *loop.prefix_sam;

    // 2. Build 32K prefix containing valid token 0, Sparse MoE terminals, and end-of-prefix match.
    static int32_t prefix_buf[32768];
    for (int i = 0; i < 32768; ++i) {
        prefix_buf[i] = (i * 131 + 17) % 10000;
    }
    // Pattern A: valid token 0 right inside the continuation!
    prefix_buf[100] = 42; prefix_buf[101] = 43; prefix_buf[102] = 44;
    prefix_buf[103] = 0;  prefix_buf[104] = 77; prefix_buf[105] = 0;
    prefix_buf[106] = 88;
    // Pattern B: Sparse MoE terminal token 199998 right after 2 valid tokens!
    prefix_buf[200] = 500; prefix_buf[201] = 501; prefix_buf[202] = 502;
    prefix_buf[203] = 503; prefix_buf[204] = 504; prefix_buf[205] = 199998;
    prefix_buf[206] = 506;
    // Pattern C: unique suffix right at end == n - 1 (avail_len == 0).
    prefix_buf[32764] = 9001; prefix_buf[32765] = 9002;
    prefix_buf[32766] = 9003; prefix_buf[32767] = 9004;

    assert(sam.build_prefix(prefix_buf, 32768));
    assert(sam.built && sam.prefix_len == 32768);

    // Check valid token 0 + abstain sentinel (-1).
    const int32_t q_zero[3] = {42, 43, 44};
    SamDraft d_zero{};
    assert(sam.draft_stream(0, q_zero, 3, 6, d_zero));
    assert(d_zero.match_len == 3 && d_zero.draft_len == 6);
    assert(d_zero.tokens[0] == 0 && d_zero.tokens[1] == 77 && d_zero.tokens[2] == 0 && d_zero.tokens[3] == 88);
    assert(d_zero.tokens[6] == kPrefixSamAbstain);

    // Check terminal token stop (199998).
    const int32_t q_term[3] = {500, 501, 502};
    SamDraft d_term{};
    assert(sam.draft_stream(1, q_term, 3, 8, d_term));
    assert(d_term.match_len == 3 && d_term.draft_len == 2);
    assert(d_term.tokens[0] == 503 && d_term.tokens[1] == 504);
    assert(d_term.tokens[2] == kPrefixSamAbstain);

    // Check end == n - 1 yields match_len == 4 but draft_len == 0!
    const int32_t q_end[4] = {9001, 9002, 9003, 9004};
    SamDraft d_end{};
    assert(sam.draft_stream(2, q_end, 4, 8, d_end));
    assert(d_end.match_len == 4 && d_end.draft_len == 0);
    assert(d_end.tokens[0] == kPrefixSamAbstain);

    // 3. Per-stream cursor wipe isolation (retire_stream(1) wipes ONLY cursors[1]).
    assert(sam.cursor_nonzero_u64(0) != 0 && sam.cursor_nonzero_u64(1) != 0);
    uint64_t nz = 1;
    assert(sam.retire_stream(1, &nz) && nz == 0);
    assert(sam.cursor_nonzero_u64(1) == 0);
    assert(sam.cursor_nonzero_u64(0) != 0);
    // Shared prefix remains completely intact after retiring stream 1.
    SamDraft d_recheck{};
    assert(sam.draft_stream(3, q_zero, 3, 4, d_recheck));
    assert(d_recheck.draft_len == 4 && d_recheck.tokens[0] == 0);

    // 4. Concurrent const read stress under TSan (proving zero races on read-only shared SAM).
    const RtPrefixSam &const_sam = sam;
    std::thread readers[4];
    for (int t = 0; t < 4; ++t) {
        readers[t] = std::thread([&const_sam, t]() {
            RtPrefixSam::Cursor cur{};
            SamDraft d{};
            const int32_t q0[3] = {42, 43, 44};
            const int32_t q1[3] = {500, 501, 502};
            for (int iter = 0; iter < 500; ++iter) {
                const_sam.lookup_const((iter + t) & 1 ? q0 : q1, 3, 8, cur, d);
                assert(d.match_len == 3);
            }
        });
    }
    for (auto &th : readers) th.join();

    // 5. Prefix rebuild wipes old prefix completely (no cross-prefix leakage).
    const int32_t new_prefix[8] = {701, 702, 703, 704, 705, 706, 707, 708};
    assert(sam.build_prefix(new_prefix, 8));
    SamDraft d_old{};
    assert(sam.draft_stream(0, q_zero, 3, 4, d_old));
    assert(d_old.match_len == 0 && d_old.draft_len == 0);

    // 6. Water-filling planner: context clamp, avail_len==0 cap, Track-20 M=8 binary fork, anti-starvation.
    WaterFillStreamInput wf[16]{};
    for (int s = 0; s < 16; ++s) {
        wf[s].stream_id = s;
        wf[s].active = true;
        wf[s].base_pos = (s == 0) ? 4095 : 1000; // Stream 0 at ctx_end - 1 -> clamped to M_0 = 1!
        wf[s].max_nodes = 16;
        double nh[15];
        for (int j = 0; j < 15; ++j) nh[j] = 0.54;
        if (s == 1) {
            // High match_len=12 but avail_len=0 (end == n-1): MUST NOT get SAM hazards!
            wf[s].sam_match_len = 12;
            wf[s].sam_draft_len = 0;
        } else if (s >= 2 && s < 10) {
            wf[s].sam_match_len = 12;
            wf[s].sam_draft_len = 15;
        } else if (s == 10) {
            wf[s].allow_binary_fork = true;
            wf[s].binary_fork_root_bin = 4;
            wf[s].fork_child2_mass = 0.25;
            wf[s].fork_child2_hazard = 0.54;
        }
        synthesize_sam_neural_hazards(wf[s].sam_match_len, wf[s].sam_draft_len, 3, nh, 15, wf[s].hazard);
    }
    WaterFillConfig wcfg;
    wcfg.ctx_end = 4096;
    WaterFillPlan plan{};
    assert(plan_prefix_waterfill(wf, 16, wcfg, plan));
    assert(plan.m_s[0] == 1); // Context-end clamped!
    assert(plan.sam_used_s[1] == 0); // avail_len=0 capped!
    assert(plan.live_rows <= plan.bucket_rows && plan.bucket_rows <= 128);
    for (int s = 1; s < 16; ++s) {
        assert(plan.m_s[s] >= 2); // Soft neural floor M_s >= 2 when h_{s,1} >= 0.50!
    }

    // 7. Close & verify RtArena full wipe (allocation_count == 0, verify_zero_u64 == 0, clean == true).
    loop.close();
    assert(clean(loop.wipe));
    assert(loop.wipe.allocation_count == 0 && loop.wipe.verify_zero_u64 == 0);
}
int main() {
    wire(); arena_test(); scheduler(); prefix_sam_test();
    for(int fault=0;fault<6;fault++) exercise(fault);
    std::puts("native stress passed");
}
