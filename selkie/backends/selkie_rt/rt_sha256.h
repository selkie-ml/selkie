#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
namespace rt {
using Digest=std::array<uint8_t,32>;
constexpr Digest sha256(const uint8_t *p,size_t n) noexcept {
    constexpr uint32_t k[]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const size_t len=(n+72)&~size_t(63);
    using std::rotr;
    for(size_t off=0;off<len;off+=64) {
        uint32_t w[64]{};
        for(size_t j=0;j<64;j++) {
            auto i=off+j;
            uint8_t v=i<n?p[i]:i==n?128:i<len-8?0:uint8_t((uint64_t(n)*8)>>(8*(len-i-1)));
            w[j/4]=(w[j/4]<<8)|v;
        }
        auto [a,b,c,d,e,f,g,z]=h;
        for(int i=0;i<64;i++) {
            if(i>=16) {
                auto x=w[i-15],y=w[i-2];
                w[i]=w[i-16]+(rotr(x,7)^rotr(x,18)^(x>>3))+w[i-7]+(rotr(y,17)^rotr(y,19)^(y>>10));
            }
            auto t=z+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            auto u=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c));
            z=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=z;
    }
    Digest out{};
    for(int i=0;i<32;i++) out[i]=uint8_t(h[i/4]>>(24-8*(i%4)));
    return out;
}
inline uint32_t le(const uint8_t *p) noexcept {
    return p[0]|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
inline bool verify_binary(const uint8_t *p,size_t n) noexcept {
    if(n<52 || std::memcmp(p,"SRTP",4) || le(p+4)!=1 || le(p+16)>(n-52)/16) return false;
    if(std::memcmp(p+20,sha256(p+52,n-52).data(),32)) return false;
    size_t end=52+size_t(le(p+16))*16;
    bool core=false;
    for(size_t i=52;i<end;i+=16) {
        auto d=p+i;
        size_t pos=le(d+8),len=le(d+12);
        if(pos<end || pos>n || len>n-pos) return false;
        if(!std::memcmp(d,"CORE",4)) {
            if(core || le(d+4) || !len) return false;
            core=true;
        } else if(!(le(d+4)&1)) return false;
    }
    return core;
}
}
