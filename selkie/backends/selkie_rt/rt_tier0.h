#pragma once
#include "rt_arena.h"
#include <algorithm>
#include <cmath>
#include <tuple>
namespace rt {
struct TierConfig {
    int tokens=8192,pages=16,length=64,dim=256,vocab=0,miss=0;
    double threshold=3.5,best=.62,margin=.12;
    int terms[64]{},nt=0;
};
constexpr const char *sources[]={"exact","anchor","hybrid","root"};
struct Candidate {
    int tail[15]{},n=0,source=0,order=0,group=0;
    double reach[15]{},conditional=0;
};
struct Ranked {
    int token[16]{},parent[16]{},source[16]{},n=1;
    double forecast[16]{};
};
struct RtTier0 {
    struct Page {int start,n; bool vectors;};
    struct Position {
        int token,start,end,prev[5],run;
        struct Match {int time,root,length;} match[2];
    };
    struct Slot {int head,count,latest;};
    struct Mode {int index,n,count,pos;};
    struct Hit {int index,n,order;};
    struct Pending {int group,n,depth,tail[15];};
    struct Stats {int a,n,s,trials;};
    struct Winner {double score; int length,index;};
    struct Edge {int first,source,parent,depth,mask; double weight;};
    TierConfig cfg;
    Position *pos;
    Slot *table,*freq,*votes;
    Hit *hits;
    Mode *modes;
    int page_ids[64]{};
    int mask,live=0,total=0,mounted=0,np=0,dim=0,selected=-8,active[2]{},na=0;
    Page *page;
    float *raw,*unit,*atoms,*mean,*gram,*query,*input;
    double *scores;
    bool ready=false;
    Stats stats[9]{},pool[3]{};
    Pending pending[180]{};
    Candidate last[12]{};
    int count=0,queued=0,queried=-1;
    Ranked ranked;
    Edge edges[12]{},fork[12]{};

    static RtTier0 *create(RtArena &arena,const TierConfig &c) {
        auto s=arena.take<RtTier0>();
        s->cfg=c;
        int rows=c.pages*c.length,cap=c.tokens+rows;
        int size=2;
        while(size<2*cap) size*=2;
        s->mask=size-1;
        s->pos=arena.take<Position>(cap);
        s->table=arena.take<Slot>(5*size);
        s->freq=arena.take<Slot>(size);
        s->votes=arena.take<Slot>(size);
        s->hits=arena.take<Hit>(cap);
        s->modes=arena.take<Mode>(size);
        s->page=arena.take<Page>(c.pages);
        s->raw=arena.take<float>(rows*c.dim);
        s->unit=arena.take<float>(rows*c.dim);
        s->atoms=arena.take<float>(4*c.pages*c.dim);
        s->mean=arena.take<float>(c.dim);
        s->gram=arena.take<float>(16*c.pages*c.pages);
        s->query=arena.take<float>(c.dim);
        s->input=arena.take<float>(std::max(c.length,9)*c.dim);
        s->scores=arena.take<double>(4*c.pages);
        return s;
    }
    bool valid(int t) const {
        if(t<0 || (cfg.vocab && t>=cfg.vocab)) return false;
        for(int i=0;i<cfg.nt;i++) if(t==cfg.terms[i]) return false;
        return true;
    }
    Slot &lookup(Slot *t,int token) {
        unsigned h=(uint32_t(token)*2654435761u)&mask;
        while(t[h].head && pos[t[h].head-1].token!=token) h=(h+1)&mask;
        return t[h];
    }
    static constexpr int widths[]={2,3,4,6,8};
    // Hash reversed suffixes. Verify every key against the underlying run.
    Slot &suffix(int level,int i,int root=-1) {
        auto token=[&](int j) {return j==0 && root>=0?root:pos[i-j].token;};
        unsigned h=2166136261u;
        for(int j=0;j<widths[level];j++) h=(h^uint32_t(token(j)))*16777619u;
        auto tab=table+level*(mask+1);
        h&=mask;
        while(tab[h].head) {
            int end=tab[h].head-1,j=0;
            while(j<widths[level] && token(j)==pos[end-j].token) ++j;
            if(j==widths[level]) break;
            h=(h+1)&mask;
        }
        return tab[h];
    }
    void index(int i,int t,int start,int end) {
        auto &p=pos[i];
        p.token=t; p.start=start; p.end=end;
        if(!valid(t)) return;
        p.run=i>start && pos[i-1].token==t?pos[i-1].run+1:1;
        auto &v=lookup(freq,t);
        v.head=i+1; ++v.count; ++total;
        for(int k=0;k<5 && i-start+1>=widths[k];k++) {
            auto &s=suffix(k,i);
            p.prev[k]=s.head; s.head=i+1;
        }
    }
    double idf(int token) {return std::log((total+1.)/(lookup(freq,token).count+.5));}
    bool register_page(const int *tokens,int n,const float *v=nullptr,int d=0) {
        if(np>=cfg.pages || n<1 || n>cfg.length || d<0 || d>cfg.dim || (dim && d && dim!=d)) return false;
        if(v) {
            dim=d;
            std::copy_n(v,n*d,raw+mounted*d);
        }
        page[np++]={mounted,n,bool(v)};
        int start=0,end=0;
        for(int i=0;i<n;i++) {
            if(!valid(tokens[i])) start=i+1;
            else if(i>=end) {end=i+1; while(end<n && valid(tokens[end])) ++end;}
            int off=cfg.tokens+mounted;
            index(off+i,tokens[i],off+start,off+end);
        }
        mounted+=n; ready=false; na=count=0; queried=-1; selected=-8;
        return true;
    }
    float dot(const float *a,const float *b) const {
        float v=0;
        for(int j=0;j<dim;j++) v+=a[j]*b[j];
        return v;
    }
    void normalize(float *v) {
        float norm=std::max(std::sqrt(dot(v,v)),1e-12f);
        for(int j=0;j<dim;j++) v[j]/=norm;
    }
    void finalize_pages() {
        if(!dim || ready) return;
        std::fill_n(mean,dim,0.f);
        int n=0;
        for(int p=0;p<np;p++) if(page[p].vectors) for(int i=page[p].start;i<page[p].start+page[p].n;i++) {
            if(!valid(pos[cfg.tokens+i].token)) continue;
            for(int j=0;j<dim;j++) mean[j]+=raw[i*dim+j];
            ++n;
        }
        if(!n) return;
        for(int j=0;j<dim;j++) mean[j]/=n;
        std::fill_n(atoms,4*np*dim,0.f);
        for(int p=0;p<np;p++) {
            int row=page[p].start,len=page[p].n;
            for(int k=0;k<4;k++) {
                auto a=atoms+(4*p+k)*dim;
                for(int m=0;m<len/4+(k<len%4);m++,row++) {
                    if(!page[p].vectors || !valid(pos[cfg.tokens+row].token)) continue;
                    auto u=unit+row*dim;
                    for(int j=0;j<dim;j++) u[j]=raw[row*dim+j]-mean[j];
                    normalize(u);
                    for(int j=0;j<dim;j++) a[j]+=u[j];
                }
                normalize(a);
            }
        }
        for(int i=0;i<4*np;i++) for(int j=0;j<4*np;j++)
            gram[i*4*np+j]=dot(atoms+i*dim,atoms+j*dim);
        ready=true;
    }
    void select(const float *v,int n) {
        na=0; selected=live;
        for(int j=0;j<dim;j++) {
            float sum=0;
            for(int i=0;i<n;i++) sum+=v[i*dim+j];
            query[j]=sum/n;
        }
        int a=0;
        for(int i=0;i<4*np;i++) {
            scores[i]=dot(atoms+i*dim,query)-dot(atoms+i*dim,mean);
            if(scores[i]>scores[a]) a=i;
        }
        if(scores[a]<=1e-8) return;
        active[na++]=a/4;
        double best=1e-8;
        for(int i=0;i<4*np;i++) if(i/4!=a/4) {
            double val=scores[i]-scores[a]*gram[a*4*np+i];
            if(val>best) {active[1]=i/4; na=2; best=val;}
        }
    }
    bool same(int i,int j,int n) const {
        for(int k=0;k<n;k++) if(pos[i+k].token!=pos[j+k].token) return false;
        return true;
    }
    void emit(int i,int n,int source,int order,double prior) {
        int b=order<=2?0:order<=5?1:2,g=source*3+b;
        for(int j=0;j<count;j++) {
            auto &c=last[j];
            if(c.n!=n || (source && c.group!=g) || c.source!=source) continue;
            int k=0;
            while(k<n && c.tail[k]==pos[i+k].token) ++k;
            if(k==n) return;
        }
        auto [a,m,s,trials]=stats[g];
        auto [hits0,starts,continued,exposed]=pool[b];
        double p0=(4*prior+hits0-a)/(4+cfg.miss+starts-m);
        double p=(4*p0+a)/(4+m);
        constexpr double base[]={.38,.68,.88};
        double s0=(6*base[b]+continued-s)/(6+cfg.miss+exposed-trials);
        double survival=(6*s0+s)/(6+trials);
        auto &c=last[count++];
        c.conditional=survival; c.source=source; c.group=g; c.order=order; c.n=n;
        for(int j=0;j<n;j++) {c.tail[j]=pos[i+j].token; c.reach[j]=p; p*=survival;}
    }
    int recover(int i,int n) const {
        while(n<=i-pos[i].start && n<=live && pos[i-n].token==pos[live-n].token) ++n;
        return n;
    }
    // Reuse the previous match on the same diagonal of a periodic block.
    // A discarded occurrence is recovered from the run, never approximated.
    int order_at(int i,int root,int known) {
        auto &p=pos[i];
        auto &last_pos=pos[live-1];
        auto &prev=pos[i-1].match[(live-1)&1];
        auto &current=p.match[live&1];
        int repeat=last_pos.token==root?last_pos.run+1:1;
        int length;
        if(p.run!=repeat) length=std::min(p.run,repeat);
        else if(prev.length && prev.time==live-1 && prev.root==last_pos.token)
            length=prev.length+1;
        else length=recover(i,std::max(known,repeat));
        current={live,root,length};
        return length;
    }
    void exact(int root) {
        if(!live) return;
        int nh=0,floor=2,level=0;
        // A full tail at higher order dominates every shorter key.
        for(int k=4;k>0;k--) if(widths[k]<=live+1) {
            int h=suffix(k,live,root).head;
            if(!h) continue;
            int i=h-1;
            if((i<cfg.tokens?live:pos[i].end)-i>15) {level=k; break;}
        }
        for(int h=suffix(level,live,root).head;h;) {
            int i=h-1;
            h=pos[i].prev[level];
            int len=std::min(15,(i<cfg.tokens?live:pos[i].end)-1-i);
            if(!len || i-pos[i].start+1<floor) continue;
            int order=order_at(i,root,widths[level]);
            if(order<floor) continue;
            hits[nh++]={i+1,len,order};
            if(len==15) floor=order;
        }
        if(!nh) return;
        int previous=-1;
        for(int width:{1,3,7,11,15}) {
            int best=floor,eligible=0;
            for(int j=0;j<nh;j++) if(hits[j].n>=width && hits[j].order>=floor) {
                best=std::max(best,hits[j].order); ++eligible;
            }
            if(!eligible) break;
            if(eligible==previous) continue;
            previous=eligible;
            int nm=0,latest=-1,modal=-1,sum=0;
            for(int j=0;j<nh;j++) {
                auto [i,n,order]=hits[j];
                if(order!=best || n<width) continue;
                unsigned hash=n;
                for(int k=0;k<n;k++) hash=hash*16777619u^uint32_t(pos[i+k].token);
                int l=hash&mask;
                while(modes[l].count && (modes[l].n!=n || !same(i,modes[l].index,n))) l=(l+1)&mask;
                auto &m=modes[l];
                if(!m.count) {m={i,n,0,i}; votes[nm++].latest=l;}
                ++m.count; ++sum;
                m.pos=std::max(i,m.pos);
                auto &v=lookup(votes,pos[i].token);
                v.head=i+1; ++v.count;
                if(latest<0 || m.pos>modes[latest].pos) latest=l;
            }
            auto key=[&](int l) {
                auto &m=modes[l];
                return std::tuple(lookup(votes,pos[m.index].token).count,m.count,m.pos);
            };
            for(int j=0;j<nm;j++) {
                int l=votes[j].latest;
                if(l!=latest && (modal<0 || key(l)>key(modal))) modal=l;
            }
            for(int l:{latest,modal}) if(l>=0) {
                auto &m=modes[l];
                double escape=std::ldexp(1.,1-std::min(best-1,5));
                emit(m.index,m.n,0,best,std::get<0>(key(l))/(sum+escape));
            }
            for(int j=0;j<nm;j++) {
                auto &m=modes[votes[j].latest];
                lookup(votes,pos[m.index].token).count=0;
                m.count=0;
            }
        }
    }
    void anchor(int root,const float *vec,const float *recent,int rows) {
        finalize_pages();
        if(!ready) return;
        if(live-selected>=8) select(recent?recent:vec,recent?rows:1);
        if(!na || idf(root)<cfg.threshold || (count && last[0].order>=5)) return;
        double uu=dot(vec,vec),mm=dot(mean,mean);
        double diff=uu-2.*dot(vec,mean)+mm;
        bool fused=mounted<=256 && np<=64 && diff>=.01*(uu+mm);
        double inv=fused?1./std::max(std::sqrt(diff),1e-12):0.;
        if(!fused) {
            for(int j=0;j<dim;j++) query[j]=vec[j]-mean[j];
            normalize(query);
        }
        Winner wins[2]{};
        int nw=0,nt=0,tokens[4]{};
        double values[4]{};
        for(int k=0;k<na;k++) {
            auto pg=page[active[k]];
            int tok=-1,second=-1,index0=0;
            double best=0,sec=0;
            for(int j=pg.start;j<pg.start+pg.n;j++) {
                int i=cfg.tokens+j;
                if(i+1>=pos[i].end || !valid(pos[i].token)) continue;
                auto row=unit+j*dim;
                double sc=fused?(dot(row,vec)-dot(row,mean))*inv:dot(row,query);
                if(sc<.50) continue;
                int t=pos[i+1].token;
                if(sc>best) {
                    if(t!=tok) {second=tok; sec=best;}
                    tok=t; best=sc; index0=i;
                } else if(t!=tok && sc>sec) {second=t; sec=sc;}
            }
            if(tok<0) continue;
            tokens[nt]=tok; values[nt++]=best;
            if(second>=0) {tokens[nt]=second; values[nt++]=sec;}
            if(best>=cfg.best && best-sec>=cfg.margin && idf(pos[index0].token)>=cfg.threshold)
                wins[nw++]={best,recover(index0,1),index0+1};
        }
        if(!nw) return;
        auto less=[&](Winner a,Winner b) {
            if(a.score!=b.score) return a.score<b.score;
            if(a.length!=b.length) return a.length<b.length;
            for(int j=0;j<15;j++) {
                bool x=a.index+j>=pos[a.index].end,y=b.index+j>=pos[b.index].end;
                if(x || y) return x && !y;
                if(pos[a.index+j].token!=pos[b.index+j].token)
                    return pos[a.index+j].token<pos[b.index+j].token;
            }
            return false;
        };
        if(nw==2 && less(wins[0],wins[1])) std::swap(wins[0],wins[1]);
        for(int j=0;j<nt;j++) if(tokens[j]!=pos[wins[0].index].token && wins[0].score-values[j]<cfg.margin) return;
        bool hybrid=nw==2 && std::min(wins[0].length,wins[1].length)>=2;
        for(int j=0;j<(hybrid?2:1);j++) {
            auto [sc,n,i]=wins[j];
            emit(i,std::min(hybrid?6:3,pos[i].end-i),hybrid?2:1,n,(hybrid?.57:.48)*sc);
        }
    }
    void candidates(int root,const float *v=nullptr,const float *recent=nullptr,int rows=0) {
        count=0; queried=root;
        if(!valid(root)) return;
        exact(root);
        if(v) anchor(root,v,recent,rows);
    }
    bool commit(int t) {
        if(!valid(t) || live>=cfg.tokens) return false; // owner resets the entire slab
        if(queried!=t) candidates(t);
        int next=0;
        // Process in reverse for deduplication before compacting survivors.
        for(int i=queued-1;i>=0;i--) {
            auto &p=pending[i];
            int g=p.group,d=p.depth,token=p.tail[d];
            bool seen=false;
            for(int j=0;j<i;j++) if(pending[j].group==g && pending[j].depth==d && pending[j].tail[d]==token) {
                seen=true; break;
            }
            if(!seen) for(auto cell:{&stats[g],&pool[g%3]}) {
                if(d) {cell->s+=t==token; ++cell->trials;}
                else {cell->a+=t==token; ++cell->n;}
            }
        }
        for(int i=0;i<queued;i++) {
            auto &p=pending[i];
            if(p.tail[p.depth]==t && ++p.depth<p.n) pending[next++]=p;
        }
        for(int i=0;i<count;i++) {
            auto &c=last[i]; auto &p=pending[next++];
            p.group=c.group; p.n=c.n; p.depth=0;
            std::copy_n(c.tail,c.n,p.tail);
        }
        queued=next; count=0; queried=-1;
        index(live,t,0,0); ++live;
        return true;
    }
    void propose_plans(int root) {
        auto &r=ranked;
        r.n=1; r.token[0]=root; r.parent[0]=-1; r.forecast[0]=1; r.source[0]=3;
        if(count==1) {
            auto &c=last[0];
            for(int i=0;i<c.n;i++) {
                r.token[i+1]=c.tail[i]; r.parent[i+1]=i;
                r.source[i+1]=c.source; r.forecast[i+1]=r.forecast[i]+c.reach[i];
            }
            r.n=c.n+1;
            return;
        }
        int n=0,group=(1<<count)-1,depth=0;
        double mass=1;
        while(r.n<16) {
            int nf=0;
            for(int i=0;i<count;i++) if(group&(1<<i)) {
                auto &c=last[i];
                if(c.n<=depth) continue;
                // Vector scores can differ by a float rounding unit across
                // dot-product kernels. Equal calibrated hazards retain source order.
                double p=!depth?c.reach[0]:c.source?c.conditional:c.reach[depth]/c.reach[depth-1];
                int j=0;
                while(j<nf && last[fork[j].first].tail[depth]!=c.tail[depth]) ++j;
                if(j==nf) fork[nf++]={i,c.source,r.n-1,depth,0,p};
                auto &e=fork[j];
                if(p>e.weight) {e.weight=p; e.source=c.source;}
                e.mask|=1<<i;
            }
            for(int j=0;j<nf;j++) {
                int k=j;
                for(int i=j+1;i<nf;i++) if(fork[i].weight>fork[k].weight ||
                    (fork[i].weight==fork[k].weight && fork[i].first<fork[k].first)) k=i;
                std::swap(fork[k],fork[j]);
                auto &e=edges[n++];
                e=fork[j]; e.weight*=mass; mass-=e.weight;
            }
            if(!n) break;
            int k=0;
            for(int i=1;i<n;i++) if(edges[i].weight>edges[k].weight ||
                (edges[i].weight==edges[k].weight && edges[i].first<edges[k].first)) k=i;
            auto e=edges[k]; edges[k]=edges[--n];
            r.parent[r.n]=e.parent; r.token[r.n]=last[e.first].tail[e.depth];
            r.source[r.n]=e.source; r.forecast[r.n]=r.forecast[r.n-1]+e.weight;
            ++r.n; group=e.mask; depth=e.depth+1; mass=e.weight;
        }
    }
};
}
