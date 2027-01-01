// p3d_audio.cpp — single-file 3D positional audio library for macOS / Linux / Windows
// ============================================================================
//
// FEATURES
//   * Float32 stereo mixer on a background audio thread
//   * Backends: CoreAudio (AudioUnit) on macOS, ALSA on Linux, WASAPI on Windows
//   * 3D spatialization per source:
//       - clamped inverse-distance attenuation (refDist / maxDist / rolloff)
//       - equal-power stereo panning relative to listener orientation
//       - Doppler pitch shift (listener + source velocity)
//       - distance & rear low-pass (cheap air-absorption / front-back cue)
//       - per-block gain ramps and stop fades (click-free)
//   * WAV loader (PCM 8/16/24/32-bit, float32; any channel count -> mono)
//   * MIDI player (built in): SMF format 0/1 parser + lightweight GM synth —
//     instrument families get different waveforms/envelopes, channel 10 gets
//     synthesized drums, tempo map / pitch bend / volume & expression CCs.
//     Songs are rendered to a Sound, so MIDI can be placed in 3D too.
//   * MP3 / OGG via optional vendored public-domain decoders (see below)
//
// OPTIONAL MP3 / OGG SUPPORT
//   MP3 and Vorbis are table-driven codecs too large to embed responsibly,
//   so plug in the standard public-domain single-file decoders instead:
//     MP3: put minimp3.h + minimp3_ex.h (github.com/lieff/minimp3, CC0)
//          next to this file, compile with -DP3D_WITH_MINIMP3
//     OGG: put stb_vorbis.c (github.com/nothings/stb, public domain)
//          next to this file, compile with -DP3D_WITH_STB_VORBIS
//   loadSound() detects the format from magic bytes automatically.
//
// BUILD THE DEMO
//   Linux:
//     g++ -std=c++11 -O2 p3d_audio.cpp -DP3D_AUDIO_IMPLEMENTATION \
//         -DP3D_AUDIO_DEMO -lasound -lpthread -o demo
//   macOS:
//     clang++ -std=c++11 -O2 p3d_audio.cpp -DP3D_AUDIO_IMPLEMENTATION \
//         -DP3D_AUDIO_DEMO -framework CoreAudio -framework AudioUnit \
//         -framework AudioToolbox -framework CoreFoundation -o demo
//   Windows:
//     Build via CMake, or compile with MSVC ensuring ole32.lib is linked.
//   ./demo                  (synth tone orbiting the listener)
//   ./demo sound.wav|.mid   (any supported file orbiting the listener)
//
// NOTES / LIMITATIONS
//   * Basic pan + attenuation + Doppler model: no HRTF, no reverb.
//   * Multi-channel WAV/MP3/OGG are downmixed to mono at load time.
//   * MIDI synth is GM-lite: a handful of subtractive archetypes + drums,
//     no wavetable/soundfonts, no sustain-pedal or aftertouch handling.
//

//clang++ -std=c++17 -O2 -DP3D_AUDIO_DEMO main.cpp -o a3demo     -framework AudioUnit -framework CoreAudio -DP3D_AUDIO_IMPLEMENTATION
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace p3d {

// ---------------------------------------------------------------- math ------
struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() {}
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(Vec3 o) const { return Vec3(x + o.x, y + o.y, z + o.z); }
    Vec3 operator-(Vec3 o) const { return Vec3(x - o.x, y - o.y, z - o.z); }
    Vec3 operator*(float s) const { return Vec3(x * s, y * s, z * s); }
};

// ============================================================================
// p3d_acoustics.hpp - ray-traced acoustics add-on for the p3d audio engine
// Paste INSIDE `namespace p3d { ... }`, after Vec3 + math helpers, before Engine.
// Needs only Vec3{x,y,z} and <vector> <cmath> <cstdint> <algorithm> <cstring>.
// Adds: triangle scene + materials, BVH ray tracer, direct-path occlusion,
// 1st-order image-source early reflections (8 panned taps/voice), listener-
// centric ray-traced late reverb (per-band RT60 -> 8-line Hadamard FDN with
// Jot-style absorptive filters), reverb zones + manual override.
// ============================================================================
namespace ac {
inline Vec3  vadd(const Vec3& a, const Vec3& b){ return Vec3(a.x+b.x, a.y+b.y, a.z+b.z); }
inline Vec3  vsub(const Vec3& a, const Vec3& b){ return Vec3(a.x-b.x, a.y-b.y, a.z-b.z); }
inline Vec3  vmul(const Vec3& a, float s){ return Vec3(a.x*s, a.y*s, a.z*s); }
inline float vdot(const Vec3& a, const Vec3& b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3  vcrs(const Vec3& a, const Vec3& b){
    return Vec3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
inline float vlen(const Vec3& a){ return std::sqrt(vdot(a,a)); }
inline Vec3  vnorm(const Vec3& a){ float l=vlen(a); return l>1e-9f ? vmul(a,1.0f/l) : Vec3(0,0,0); }
inline float aclamp(float v, float lo, float hi){ return v<lo?lo:(v>hi?hi:v); }
inline Vec3  vmin3(const Vec3& a, const Vec3& b){ return Vec3(a.x<b.x?a.x:b.x, a.y<b.y?a.y:b.y, a.z<b.z?a.z:b.z); }
inline Vec3  vmax3(const Vec3& a, const Vec3& b){ return Vec3(a.x>b.x?a.x:b.x, a.y>b.y?a.y:b.y, a.z>b.z?a.z:b.z); }

static const float kAcPi = 3.14159265358979f;
static const float kSoundSpeed = 343.3f;
static const int   kMaxTaps = 8;
static const int   kFDNLines = 8;

struct Material { float absorption[3]; float scattering; float transmission; };
inline Material matPreset(float lo, float mid, float hi, float scat = 0.15f, float trans = 0.0f){
    Material m; m.absorption[0]=lo; m.absorption[1]=mid; m.absorption[2]=hi;
    m.scattering=scat; m.transmission=trans; return m;
}
namespace materials {
    inline Material generic()  { return matPreset(0.10f,0.10f,0.10f,0.20f); }
    inline Material plaster()  { return matPreset(0.06f,0.08f,0.12f,0.15f); }
    inline Material brick()    { return matPreset(0.03f,0.04f,0.06f,0.25f); }
    inline Material concrete() { return matPreset(0.02f,0.02f,0.04f,0.10f); }
    inline Material wood()     { return matPreset(0.15f,0.10f,0.12f,0.25f); }
    inline Material glass()    { return matPreset(0.12f,0.06f,0.03f,0.05f); }
    inline Material curtain()  { return matPreset(0.15f,0.35f,0.55f,0.60f); }
    inline Material metal()    { return matPreset(0.02f,0.02f,0.02f,0.05f); }
    inline Material open()     { return matPreset(1.00f,1.00f,1.00f,0.00f,1.00f); }
}

struct Triangle { Vec3 a, b, c, n; Vec3 bmin, bmax; float area; int mat; };

struct Scene {
    std::vector<Material> mats;
    std::vector<Triangle> tris;
    Vec3 bmin, bmax;
    bool dirty;
    struct Node { Vec3 bmin, bmax; int left; int start; int count; };
    std::vector<Node> nodes;
    std::vector<int>  order;
    Scene() : bmin(1e9f,1e9f,1e9f), bmax(-1e9f,-1e9f,-1e9f), dirty(true) {}
    int addMaterial(const Material& m){ mats.push_back(m); return (int)mats.size()-1; }
    void addTriangle(const Vec3& a, const Vec3& b, const Vec3& c, int mat){
        Triangle t; t.a=a; t.b=b; t.c=c; t.mat=mat;
        Vec3 cr=vcrs(vsub(b,a),vsub(c,a));
        float l=vlen(cr);
        if (l < 1e-10f) return;
        t.n=vmul(cr,1.0f/l); t.area=0.5f*l;
        t.bmin=vmin3(a,vmin3(b,c)); t.bmax=vmax3(a,vmax3(b,c));
        bmin=vmin3(bmin,t.bmin); bmax=vmax3(bmax,t.bmax);
        tris.push_back(t); dirty=true;
    }
    void addQuad(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, int mat){
        addTriangle(a,b,c,mat); addTriangle(a,c,d,mat);
    }
    void addBox(const Vec3& mn, const Vec3& mx, int mat, bool inward=false){
        Vec3 p[8] = {
            Vec3(mn.x,mn.y,mn.z), Vec3(mx.x,mn.y,mn.z), Vec3(mx.x,mn.y,mx.z), Vec3(mn.x,mn.y,mx.z),
            Vec3(mn.x,mx.y,mn.z), Vec3(mx.x,mx.y,mn.z), Vec3(mx.x,mx.y,mx.z), Vec3(mn.x,mx.y,mx.z)
        };
        int f[6][4] = { {0,3,2,1},{4,5,6,7},{0,1,5,4},{2,3,7,6},{1,2,6,5},{3,0,4,7} };
        for (int i=0;i<6;++i){
            if (inward) addQuad(p[f[i][3]],p[f[i][2]],p[f[i][1]],p[f[i][0]],mat);
            else        addQuad(p[f[i][0]],p[f[i][1]],p[f[i][2]],p[f[i][3]],mat);
        }
    }
    void clear(){
        tris.clear(); nodes.clear(); order.clear();
        bmin=Vec3(1e9f,1e9f,1e9f); bmax=Vec3(-1e9f,-1e9f,-1e9f); dirty=true;
    }
    bool empty() const { return tris.empty(); }
    void build(){
        nodes.clear(); order.resize(tris.size());
        for (size_t i=0;i<tris.size();++i) order[i]=(int)i;
        if (!tris.empty()) buildRec(0,(int)tris.size(),0);
        dirty=false;
    }
    int buildRec(int start,int count,int depth){
        Node nd; nd.left=-1; nd.start=start; nd.count=count;
        Vec3 mn(1e9f,1e9f,1e9f), mx(-1e9f,-1e9f,-1e9f);
        for (int i=start;i<start+count;++i){
            const Triangle& t=tris[order[i]];
            mn=vmin3(mn,t.bmin); mx=vmax3(mx,t.bmax);
        }
        nd.bmin=mn; nd.bmax=mx;
        int idx=(int)nodes.size(); nodes.push_back(nd);
        if (count<=4 || depth>40) return idx;
        Vec3 ext=vsub(mx,mn);
        int axis = ext.x>ext.y ? (ext.x>ext.z?0:2) : (ext.y>ext.z?1:2);
        int mid=start+count/2;
        struct Cmp { const std::vector<Triangle>* tris; int axis;
            bool operator()(int a,int b) const {
                const Triangle& ta=(*tris)[a]; const Triangle& tb=(*tris)[b];
                float ca = axis==0?(ta.bmin.x+ta.bmax.x):(axis==1?(ta.bmin.y+ta.bmax.y):(ta.bmin.z+ta.bmax.z));
                float cb = axis==0?(tb.bmin.x+tb.bmax.x):(axis==1?(tb.bmin.y+tb.bmax.y):(tb.bmin.z+tb.bmax.z));
                return ca<cb;
            } } cmp{&tris,axis};
        std::nth_element(order.begin()+start, order.begin()+mid, order.begin()+start+count, cmp);
        int left=buildRec(start,mid-start,depth+1);
        int right=buildRec(mid,count-(mid-start),depth+1);
        nodes[idx].left=left; nodes[idx].start=right; nodes[idx].count=0;
        return idx;
    }
    static inline bool rayAABB(const Vec3& o,const Vec3& invD,const Vec3& mn,const Vec3& mx,float maxT){
        float t1=(mn.x-o.x)*invD.x, t2=(mx.x-o.x)*invD.x;
        float tmin=t1<t2?t1:t2, tmax=t1>t2?t1:t2;
        t1=(mn.y-o.y)*invD.y; t2=(mx.y-o.y)*invD.y;
        tmin=tmin>(t1<t2?t1:t2)?tmin:(t1<t2?t1:t2);
        tmax=tmax<(t1>t2?t1:t2)?tmax:(t1>t2?t1:t2);
        t1=(mn.z-o.z)*invD.z; t2=(mx.z-o.z)*invD.z;
        tmin=tmin>(t1<t2?t1:t2)?tmin:(t1<t2?t1:t2);
        tmax=tmax<(t1>t2?t1:t2)?tmax:(t1>t2?t1:t2);
        return tmax>=tmin && tmax>=0.0f && tmin<=maxT;
    }
    static inline bool rayTri(const Vec3& o,const Vec3& d,const Triangle& t,float maxT,float& tOut){
        Vec3 e1=vsub(t.b,t.a), e2=vsub(t.c,t.a);
        Vec3 p=vcrs(d,e2);
        float det=vdot(e1,p);
        if (det>-1e-9f && det<1e-9f) return false;
        float inv=1.0f/det;
        Vec3 s=vsub(o,t.a);
        float u=vdot(s,p)*inv;
        if (u<0.0f||u>1.0f) return false;
        Vec3 q=vcrs(s,e1);
        float v=vdot(d,q)*inv;
        if (v<0.0f||u+v>1.0f) return false;
        float tt=vdot(e2,q)*inv;
        if (tt<1e-4f||tt>maxT) return false;
        tOut=tt; return true;
    }
    struct Hit { float t; int tri; };
    bool closest(const Vec3& o,const Vec3& d,float maxT,Hit& h) const {
        if (tris.empty()) return false;
        Vec3 invD(1.0f/(d.x==0?1e-12f:d.x), 1.0f/(d.y==0?1e-12f:d.y), 1.0f/(d.z==0?1e-12f:d.z));
        bool found=false; float best=maxT; int bestTri=-1;
        int stack[64]; int sp=0; stack[sp++]=0;
        while (sp>0){
            const Node& nd=nodes[stack[--sp]];
            if (!rayAABB(o,invD,nd.bmin,nd.bmax,best)) continue;
            if (nd.count>0){
                for (int i=nd.start;i<nd.start+nd.count;++i){
                    int ti=order[i]; float tt;
                    if (rayTri(o,d,tris[ti],best,tt)){ best=tt; bestTri=ti; found=true; }
                }
            } else if (sp<62){ stack[sp++]=nd.left; stack[sp++]=nd.start; }
        }
        if (found){ h.t=best; h.tri=bestTri; }
        return found;
    }
};

struct ReverbParams {
    float rt60[3]; float preDelayMs; float wet; float latePan;
    ReverbParams(){ rt60[0]=rt60[1]=rt60[2]=0.4f; preDelayMs=10.0f; wet=0.0f; latePan=0.0f; }
};
struct ReverbZone {
    Vec3 center; float radius; float falloff; ReverbParams params;
    ReverbZone(): center(0,0,0), radius(5.0f), falloff(2.0f) {}
};

inline uint32_t acRand(uint32_t& s){ s^=s<<13; s^=s>>17; s^=s<<5; return s; }
inline float acRandF(uint32_t& s){ return (acRand(s)>>8) * (1.0f/16777216.0f); }
inline Vec3 randDir(uint32_t& s){
    float z=2.0f*acRandF(s)-1.0f, ph=2.0f*kAcPi*acRandF(s);
    float r=std::sqrt(1.0f-z*z);
    return Vec3(r*std::cos(ph), z, r*std::sin(ph));
}

inline ReverbParams estimateReverb(const Scene& sc, const Vec3& pos, const Vec3& right,
                                   int numRays, int maxBounces, uint32_t& rng,
                                   float* enclosureOut = 0, float* mfpOut = 0)
{
    ReverbParams rp;
    if (sc.empty()){ rp.wet=0.0f; if(enclosureOut)*enclosureOut=0; if(mfpOut)*mfpOut=0; return rp; }
    const float airAbs[3]={0.0002f,0.0006f,0.0030f};
    double totalPath=0; long hits=0;
    double aSum[3]={0,0,0}, eSum[3]={0,0,0};
    double firstLen=0; long firstN=0;
    double panNum=0, panDen=0;
    long enclosed=0;
    const float maxLen=120.0f;
    for (int r=0;r<numRays;++r){
        Vec3 o=pos, d=randDir(rng);
        float e[3]={1,1,1};
        float path=0; bool any=false;
        for (int b=0;b<maxBounces;++b){
            Vec3 oo=vadd(o,vmul(d,2e-3f));
            Scene::Hit h;
            if (!sc.closest(oo,d,maxLen-path,h)) break;
            any=true;
            const Triangle& t=sc.tris[h.tri];
            const Material& m=sc.mats[t.mat];
            path+=h.t;
            if (b==0){ firstLen+=path; ++firstN; panNum+=vdot(d,right); panDen+=1.0; }
            ++hits; totalPath+=h.t;
            for (int k=0;k<3;++k){
                float ab=aclamp(m.absorption[k],0.0f,0.999f);
                aSum[k]+=e[k]*ab; eSum[k]+=e[k];
                e[k]*=(1.0f-ab)*std::exp(-h.t*airAbs[k]);
            }
            if (e[1]<0.002f) break;
            Vec3 p=vadd(o,vmul(d,h.t));
            Vec3 spec=vsub(d,vmul(t.n,2.0f*vdot(d,t.n)));
            Vec3 diff=vnorm(vadd(t.n,randDir(rng)));
            if (vdot(diff,t.n)<0) diff=vmul(diff,-1.0f);
            d=vnorm(vadd(vmul(spec,1.0f-m.scattering),vmul(diff,m.scattering)));
            o=p;
            if (path>=maxLen) break;
        }
        if (any) ++enclosed;
    }
    float enclosure=(float)enclosed/(float)numRays;
    if (hits<4 || enclosure<0.05f){
        rp.wet=0.0f; if(enclosureOut)*enclosureOut=enclosure; if(mfpOut)*mfpOut=0; return rp;
    }
    float mfp=(float)(totalPath/(double)hits);
    if (mfp<0.1f) mfp=0.1f;
    for (int k=0;k<3;++k){
        float abar=(float)(aSum[k]/(eSum[k]>1e-9?eSum[k]:1e-9));
        float alog=-std::log(1.0f-aclamp(abar,0.0f,0.98f));
        if (alog<0.02f) alog=0.02f;
        rp.rt60[k]=aclamp(13.8155f*mfp/(kSoundSpeed*alog),0.12f,10.0f);
    }
    float abarMid=(float)(aSum[1]/(eSum[1]>1e-9?eSum[1]:1e-9));
    rp.preDelayMs=aclamp(1000.0f*(float)(firstLen/(double)(firstN?firstN:1))/kSoundSpeed,0.0f,80.0f);
    rp.wet=aclamp(enclosure*(1.0f-abarMid)*1.15f,0.0f,1.0f)*aclamp(rp.rt60[1]/0.35f,0.0f,1.0f);
    rp.latePan=panDen>1e-9?aclamp((float)(panNum/panDen),-1.0f,1.0f)*0.5f:0.0f;
    if (enclosureOut)*enclosureOut=enclosure;
    if (mfpOut)*mfpOut=mfp;
    return rp;
}

struct FDN {
    int sr;
    std::vector<float> buf[kFDNLines];
    int len[kFDNLines]; int w[kFDNLines];
    float lp[kFDNLines];
    float ll[kFDNLines];
    float hpx[kFDNLines], hpy[kFDNLines];
    float gmCur[kFDNLines], gmTgt[kFDNLines];
    float glCur[kFDNLines], glTgt[kFDNLines];
    float aCur[kFDNLines], aTgt[kFDNLines];
    float bCur[kFDNLines], bTgt[kFDNLines];
    float aLow;
    float modPh[kFDNLines];
    std::vector<float> pre; int preW;
    float preCur, preTgt;
    float wetCur, wetTgt, panCur, panTgt;
    float outGain;
    float c125, c1k, c8k;
    FDN(): sr(48000), aLow(0.0322f), preW(0), preCur(0), preTgt(0), wetCur(0), wetTgt(0),
           panCur(0), panTgt(0), outGain(0.8f), c125(1), c1k(1), c8k(0.5f) {}
    static bool isPrime(int n){ if(n<2)return false; for(int i=2;i*i<=n;++i) if(n%i==0)return false; return true; }
    static int nextPrime(int n){ while(!isPrime(n)) ++n; return n; }
    void init(int sampleRate){
        sr=sampleRate;
        c125=std::cos(2.0f*kAcPi*125.0f/sr);
        c1k =std::cos(2.0f*kAcPi*1000.0f/sr);
        c8k =std::cos(2.0f*kAcPi*8000.0f/sr);
        aLow=1.0f-std::exp(-2.0f*kAcPi*250.0f/sr);
        const float baseMs[kFDNLines]={31.7f,37.3f,41.9f,47.1f,53.7f,61.3f,71.9f,83.3f};
        for (int j=0;j<kFDNLines;++j){
            len[j]=nextPrime((int)(baseMs[j]*0.001f*sr)+8);
            buf[j].assign(len[j]+8,0.0f);
            w[j]=0; lp[j]=0; ll[j]=0; hpx[j]=0; hpy[j]=0;
            gmCur[j]=gmTgt[j]=0.5f; glCur[j]=glTgt[j]=0.0f;
            aCur[j]=aTgt[j]=1.0f; bCur[j]=bTgt[j]=0.9995f;
            modPh[j]=0.13f*j;
        }
        pre.assign(sr/8,0.0f); preW=0;
        preCur=preTgt=0.001f*sr;
        wetCur=wetTgt=0; panCur=panTgt=0;
    }
    void flush(){
        for (int j=0;j<kFDNLines;++j){ std::fill(buf[j].begin(),buf[j].end(),0.0f); lp[j]=ll[j]=hpx[j]=hpy[j]=0; }
        std::fill(pre.begin(),pre.end(),0.0f); wetCur=0;
    }
    static float lpMag(float a,float c){ float b=1.0f-a; return a/std::sqrt(1.0f+b*b-2.0f*b*c); }
    static float hpMag(float b,float c){ return b*std::sqrt(2.0f*(1.0f-c))/std::sqrt(1.0f+b*b-2.0f*b*c); }
    static float bisectLP(float target,float cHi,float cLo){
        float lo=0.02f, hi=1.0f;
        for (int i=0;i<30;++i){
            float mid=0.5f*(lo+hi);
            if (lpMag(mid,cHi)/lpMag(mid,cLo)>target) hi=mid; else lo=mid;
        }
        return 0.5f*(lo+hi);
    }
    static float bisectHP(float target,float cLo){
        float lo=0.5f, hi=0.9995f;
        for (int i=0;i<30;++i){
            float mid=0.5f*(lo+hi);
            if (hpMag(mid,cLo)<target) lo=mid; else hi=mid;
        }
        return 0.5f*(lo+hi);
    }
    void setTarget(const ReverbParams& rp,float gain){
        for (int j=0;j<kFDNLines;++j){
            float D=(float)len[j]/sr;
            float rl=aclamp(rp.rt60[0],0.10f,12.0f);
            float rm=aclamp(rp.rt60[1],0.12f,10.0f);
            float rh=aclamp(rp.rt60[2],0.10f,10.0f);
            float b=0.9995f;
            if (rl<rm*0.98f){
                float m=std::pow(10.0f,-3.0f*D*(1.0f/rl-1.0f/rm));
                b=bisectHP(aclamp(m,0.02f,0.9999f),c125);
            }
            float h1=hpMag(b,c1k), h8=hpMag(b,c8k);
            float a=1.0f;
            if (rh<rm*0.999f){
                float rH=std::pow(10.0f,-3.0f*D*(1.0f/rh-1.0f/rm))*h1/h8;
                a=bisectLP(aclamp(rH,0.02f,0.9999f),c8k,c1k);
            }
            float A1=lpMag(a,c1k)*h1;
            float Tm=std::pow(10.0f,-3.0f*D/rm);
            float gm, gl=0.0f;
            if (rl>rm*1.02f){
                float A0=lpMag(a,c125)*hpMag(b,c125);
                float B1=lpMag(aLow,c1k), B0=lpMag(aLow,c125);
                float Tl=std::pow(10.0f,-3.0f*D/rl);
                float det=A1*B0-A0*B1;
                if (det>1e-4f){
                    gm=(Tm*B0-Tl*B1)/det;
                    gl=(Tl*A1-Tm*A0)/det;
                    if (gl<0){ gl=0; gm=Tm/A1; }
                } else gm=Tm/A1;
                if (gm+gl>0.995f){ float s=0.995f/(gm+gl); gm*=s; gl*=s; }
            } else gm=Tm/A1;
            gmTgt[j]=aclamp(gm,0.02f,0.995f);
            glTgt[j]=aclamp(gl,0.0f,0.5f);
            aTgt[j]=a; bTgt[j]=b;
        }
        preTgt=aclamp(rp.preDelayMs,0.0f,100.0f)*0.001f*sr;
        wetTgt=aclamp(rp.wet,0.0f,1.0f)*gain;
        panTgt=rp.latePan;
    }
    static void hadamard8(float* x){
        for (int h=1;h<8;h*=2)
            for (int i=0;i<8;i+=2*h)
                for (int j=i;j<i+h;++j){ float a=x[j],b=x[j+h]; x[j]=a+b; x[j+h]=a-b; }
        const float s=0.35355339f;
        for (int i=0;i<8;++i) x[i]*=s;
    }
    void process(float* out,int frames,const float* in){
        const float k=1.0f-std::exp(-(float)frames/(sr*0.25f));
        const float inPat[8]={ 1,-1, 1,-1, 1,-1, 1,-1};
        const float oL[8]  ={ 1, 1,-1,-1, 1, 1,-1,-1};
        const float oR[8]  ={ 1,-1,-1, 1, 1,-1,-1, 1};
        const float inv=0.35355339f;
        const float modDepth=0.0004f*sr, modRate[2]={0.61f,0.83f};
        for (int i=0;i<frames;++i){
            wetCur+=(wetTgt-wetCur)*k; panCur+=(panTgt-panCur)*k;
            preCur+=(preTgt-preCur)*k;
            pre[preW]=in[i];
            float rp=preW-preCur; while(rp<0) rp+=(float)pre.size();
            int p0=(int)rp; float pf=rp-p0; int p1=(p0+1)%(int)pre.size();
            float x=pre[p0]+(pre[p1]-pre[p0])*pf;
            preW=(preW+1)%(int)pre.size();
            float y[8], z[8];
            for (int j=0;j<8;++j){
                aCur[j]+=(aTgt[j]-aCur[j])*k; bCur[j]+=(bTgt[j]-bCur[j])*k;
                gmCur[j]+=(gmTgt[j]-gmCur[j])*k; glCur[j]+=(glTgt[j]-glCur[j])*k;
                float rd;
                if (j>=6){
                    modPh[j]+=2.0f*kAcPi*modRate[j-6]/sr;
                    if (modPh[j]>2.0f*kAcPi) modPh[j]-=2.0f*kAcPi;
                    rd=w[j]+modDepth*std::sin(modPh[j]);
                } else rd=(float)w[j];
                if (rd<0) rd+=len[j]; else if (rd>=(float)len[j]) rd-=len[j];
                int r0=(int)rd; float rf=rd-r0; int r1=(r0+1)%len[j];
                float s=buf[j][r0]+(buf[j][r1]-buf[j][r0])*rf;
                y[j]=s;
                lp[j]+=aCur[j]*(s-lp[j]);
                float hp=bCur[j]*(hpy[j]+lp[j]-hpx[j]);
                hpx[j]=lp[j]; hpy[j]=hp;
                ll[j]+=aLow*(s-ll[j]);
                z[j]=gmCur[j]*hp + glCur[j]*ll[j];
            }
            hadamard8(z);
            for (int j=0;j<8;++j){
                buf[j][w[j]]=x*inPat[j]*inv+z[j];
                w[j]=(w[j]+1)%len[j];
            }
            float L=0,R=0;
            for (int j=0;j<8;++j){ L+=y[j]*oL[j]; R+=y[j]*oR[j]; }
            L*=inv; R*=inv;
            float ang=(panCur+1.0f)*(kAcPi*0.25f);
            float gL=wetCur*std::cos(ang)*outGain, gR=wetCur*std::sin(ang)*outGain;
            out[2*i]+=L*gL; out[2*i+1]+=R*gR;
        }
    }
};

struct TapTgt { float delay, gainL, gainR, a; };
struct VoiceAc {
    std::uint32_t gen;
    std::vector<float> ring; int w; int mask;
    TapTgt tgt[kMaxTaps];
    float curDelay[kMaxTaps], curGL[kMaxTaps], curGR[kMaxTaps], curA[kMaxTaps], lp[kMaxTaps];
    float occCur, occTgt, cutCur, cutTgt;
    float wetSend;
    VoiceAc(): gen(0), w(0), mask(0), occCur(1), occTgt(1), cutCur(1), cutTgt(1), wetSend(1) {
        for (int k=0;k<kMaxTaps;++k){
            tgt[k].delay=48; tgt[k].gainL=tgt[k].gainR=0; tgt[k].a=1;
            curDelay[k]=48; curGL[k]=curGR[k]=0; curA[k]=1; lp[k]=0;
        }
    }
    void ensureRing(int sr){
        if (!ring.empty()) return;
        int n=1024; while (n < sr/4) n<<=1;
        ring.assign(n,0.0f); mask=n-1; w=0;
    }
    void reset(std::uint32_t g){
        gen=g;
        std::fill(ring.begin(),ring.end(),0.0f); w=0;
        for (int k=0;k<kMaxTaps;++k){
            tgt[k].gainL=tgt[k].gainR=0; curGL[k]=curGR[k]=0; lp[k]=0;
            curDelay[k]=tgt[k].delay=48; curA[k]=tgt[k].a=1;
        }
        occCur=occTgt=1; cutCur=cutTgt=1; wetSend=1;
    }
};
struct VoiceBlock {
    bool  active; float occ; float occCut; float wet; VoiceAc* v;
    float d0[kMaxTaps], dS[kMaxTaps];
    float l0[kMaxTaps], lS[kMaxTaps];
    float r0[kMaxTaps], rS[kMaxTaps];
    float a0[kMaxTaps], aS[kMaxTaps];
    VoiceBlock(): active(false), occ(1), occCut(1), wet(0), v(0) {}
};
struct Stats {
    float rt60[3]; float wet; float preDelayMs; float enclosure;
    Stats(){ rt60[0]=rt60[1]=rt60[2]=0; wet=0; preDelayMs=0; enclosure=0; }
};
struct System {
    Scene scene; FDN fdn;
    std::vector<VoiceAc> va;
    std::vector<float> wetIn;
    std::vector<ReverbZone> zones;
    ReverbParams overrideParams;
    bool overrideOn, enabled;
    int rays, bounces;
    float reflGain, revGain, occStrength;
    int sr, tickAccum, tickEvery;
    bool tickDue;
    int reflRR;
    std::uint32_t rng;
    Vec3 listPos, listFwd, listRight;
    Stats stats;
    bool activeFlag;
    System(): overrideOn(false), enabled(true), rays(96), bounces(4),
              reflGain(0.8f), revGain(1.0f), occStrength(1.0f), sr(48000),
              tickAccum(0), tickEvery(4800), tickDue(false), reflRR(-1),
              rng(0x9E3779B9u), listPos(0,0,0), listFwd(0,0,-1), listRight(1,0,0), activeFlag(false) {}
    void init(int sampleRate){ sr=sampleRate; fdn.init(sr); tickEvery=(int)(0.10f*sr); tickAccum=tickEvery; }
    bool active() const { return activeFlag; }
    void setVoiceSend(int idx,float s){ if(idx>=0&&idx<(int)va.size()) va[idx].wetSend=aclamp(s,0.0f,4.0f); }
    void setQuality(int r,int b){ rays=(int)aclamp((float)r,16,1024); bounces=(int)aclamp((float)b,1,12); }
    void beginBlock(int frames,const Vec3& lp,const Vec3& fwd,const Vec3& right,int voiceCount){
        activeFlag = enabled && (!scene.empty() || !zones.empty() || overrideOn);
        if (!activeFlag) return;
        listPos=lp; listFwd=fwd; listRight=right;
        if ((int)va.size()<voiceCount) va.resize(voiceCount);
        if ((int)wetIn.size()<frames) wetIn.resize(frames);
        std::memset(wetIn.data(),0,sizeof(float)*frames);
        if (scene.dirty) scene.build();
        tickAccum+=frames; tickDue=false;
        if (tickAccum>=tickEvery){
            tickAccum=0; tickDue=true;
            ReverbParams rp; float enc=0,mfp=0;
            if (!scene.empty()) rp=estimateReverb(scene,listPos,listRight,rays,bounces,rng,&enc,&mfp);
            for (size_t i=0;i<zones.size();++i){
                const ReverbZone& z=zones[i];
                float d=vlen(vsub(listPos,z.center));
                float w=1.0f-aclamp((d-z.radius)/(z.falloff>0.01f?z.falloff:0.01f),0.0f,1.0f);
                w=w*w*(3.0f-2.0f*w);
                if (w<=0) continue;
                for (int k=0;k<3;++k) rp.rt60[k]+=(z.params.rt60[k]-rp.rt60[k])*w;
                rp.preDelayMs+=(z.params.preDelayMs-rp.preDelayMs)*w;
                rp.wet+=(z.params.wet-rp.wet)*w;
                rp.latePan+=(z.params.latePan-rp.latePan)*w;
            }
            if (overrideOn) rp=overrideParams;
            fdn.setTarget(rp,revGain);
            stats.rt60[0]=rp.rt60[0]; stats.rt60[1]=rp.rt60[1]; stats.rt60[2]=rp.rt60[2];
            stats.wet=rp.wet; stats.preDelayMs=rp.preDelayMs; stats.enclosure=enc;
            if (voiceCount>0) reflRR=(reflRR+1)%voiceCount;
        }
    }
    void updateOcclusion(VoiceAc& s,const Vec3& src){
        Vec3 dv=vsub(src,listPos); float dist=vlen(dv);
        if (dist<1e-4f || scene.empty()){ s.occTgt=1; s.cutTgt=1; return; }
        Vec3 d=vmul(dv,1.0f/dist); Vec3 o=listPos; float trans=1.0f;
        for (int i=0;i<8;++i){
            Scene::Hit h;
            if (!scene.closest(vadd(o,vmul(d,2e-3f)),d,dist-4e-3f,h)) break;
            const Material& m=scene.mats[scene.tris[h.tri].mat];
            trans*=aclamp(m.transmission,0.0f,1.0f);
            if (trans<0.003f){ trans=0; break; }
            o=vadd(o,vmul(d,h.t+2e-3f)); dist-=h.t+2e-3f;
            if (dist<=0) break;
        }
        s.occTgt=aclamp(1.0f-occStrength*(1.0f-trans),0.0f,1.0f);
        s.cutTgt=0.12f+0.88f*std::sqrt(aclamp(trans,0.0f,1.0f));
    }
    void updateReflections(VoiceAc& s,const Vec3& src,float refD,float maxD,float rolloff){
        for (int k=0;k<kMaxTaps;++k){ s.tgt[k].gainL=0; s.tgt[k].gainR=0; }
        if (scene.empty()) return;
        s.ensureRing(sr);
        float directDist=vlen(vsub(src,listPos));
        const float maxPath=80.0f, candRadius=45.0f;
        struct Cand { int tri; float score; };
        Cand cands[64]; int nc=0;
        for (size_t i=0;i<scene.tris.size();++i){
            const Triangle& t=scene.tris[i];
            Vec3 cen=vmul(vadd(vadd(t.a,t.b),t.c),1.0f/3.0f);
            float d=vlen(vsub(cen,src));
            if (d>candRadius) continue;
            float score=t.area/(1.0f+d*d);
            if (nc<64){ cands[nc].tri=(int)i; cands[nc].score=score; ++nc; }
            else {
                int worst=0;
                for (int j=1;j<nc;++j) if (cands[j].score<cands[worst].score) worst=j;
                if (score>cands[worst].score){ cands[worst].tri=(int)i; cands[worst].score=score; }
            }
        }
        TapTgt best[kMaxTaps]; int nb=0;
        for (int ci=0;ci<nc;++ci){
            const Triangle& t=scene.tris[cands[ci].tri];
            const Material& m=scene.mats[t.mat];
            float dsrc=vdot(vsub(src,t.a),t.n);
            if (std::fabs(dsrc)<0.05f) continue;
            Vec3 img=vsub(src,vmul(t.n,2.0f*dsrc));
            Vec3 seg=vsub(listPos,img);
            float denom=vdot(seg,t.n);
            if (std::fabs(denom)<1e-6f) continue;
            float u=vdot(vsub(t.a,img),t.n)/denom;
            if (u<=0.001f||u>=0.999f) continue;
            Vec3 P=vadd(img,vmul(seg,u));
            if (vdot(vcrs(vsub(t.b,t.a),vsub(P,t.a)),t.n)<-1e-6f) continue;
            if (vdot(vcrs(vsub(t.c,t.b),vsub(P,t.b)),t.n)<-1e-6f) continue;
            if (vdot(vcrs(vsub(t.a,t.c),vsub(P,t.c)),t.n)<-1e-6f) continue;
            float pathLen=vlen(vsub(listPos,img));
            if (pathLen>maxPath||pathLen<directDist+0.05f) continue;
            Vec3 s2p=vsub(P,src); float l1=vlen(s2p); Scene::Hit h;
            if (l1>1e-3f && scene.closest(vadd(src,vmul(s2p,2e-3f/l1)),vmul(s2p,1.0f/l1),l1-4e-3f,h)) continue;
            Vec3 p2l=vsub(listPos,P); float l2=vlen(p2l);
            if (l2>1e-3f && scene.closest(vadd(P,vmul(p2l,2e-3f/l2)),vmul(p2l,1.0f/l2),l2-4e-3f,h)) continue;
            float cd=aclamp(pathLen,refD,maxD);
            float att=refD/(refD+rolloff*(cd-refD));
            float eMid=(1.0f-aclamp(m.absorption[1],0.0f,0.999f))*(1.0f-0.5f*m.scattering);
            float eHi =(1.0f-aclamp(m.absorption[2],0.0f,0.999f));
            float gain=att*eMid*std::exp(-pathLen*0.0006f);
            Vec3 dir=vnorm(vsub(P,listPos));
            float pan=aclamp(vdot(dir,listRight),-1.0f,1.0f);
            float front=aclamp(vdot(dir,listFwd),-1.0f,1.0f);
            float rear=0.75f+0.25f*front;
            float ang=(pan+1.0f)*(kAcPi*0.25f);
            TapTgt tp;
            tp.delay=aclamp((pathLen-directDist)/kSoundSpeed*sr,2.0f,(float)(s.mask-1));
            tp.gainL=gain*std::cos(ang)*rear;
            tp.gainR=gain*std::sin(ang)*rear;
            float ratio=eHi/(eMid>1e-4f?eMid:1e-4f);
            float cutoff=aclamp(16000.0f*ratio*ratio,400.0f,16000.0f);
            tp.a=1.0f-std::exp(-2.0f*kAcPi*cutoff/sr);
            float g=tp.gainL+tp.gainR;
            if (nb<kMaxTaps){ best[nb++]=tp; }
            else {
                int worst=0;
                for (int j=1;j<nb;++j) if (best[j].gainL+best[j].gainR<best[worst].gainL+best[worst].gainR) worst=j;
                if (g>best[worst].gainL+best[worst].gainR) best[worst]=tp;
            }
        }
        for (int k=0;k<nb;++k) s.tgt[k]=best[k];
    }
    VoiceBlock voiceBlock(int vi,std::uint32_t gen,const Vec3& srcPos,float srcGain,
                          float refD,float maxD,float rolloff,int frames){
        VoiceBlock vb;
        if (!activeFlag || vi>=(int)va.size()) return vb;
        VoiceAc& s=va[vi];
        bool fresh=(s.gen!=gen);
        if (fresh){ s.ensureRing(sr); s.reset(gen); }
        if (tickDue||fresh) updateOcclusion(s,srcPos);
        if (fresh || (vi==reflRR && tickDue)) updateReflections(s,srcPos,refD,maxD,rolloff);
        const float kOcc=1.0f-std::exp(-(float)frames/(sr*0.06f));
        s.occCur+=(s.occTgt-s.occCur)*kOcc;
        s.cutCur+=(s.cutTgt-s.cutCur)*kOcc;
        const float kTap=1.0f-std::exp(-(float)frames/(sr*0.05f));
        vb.active=true; vb.v=&s;
        vb.occ=s.occCur; vb.occCut=s.cutCur;
        vb.wet=srcGain*s.wetSend*(0.35f+0.65f*s.occCur);
        float gs=srcGain*reflGain;
        for (int k=0;k<kMaxTaps;++k){
            float tGL=s.tgt[k].gainL*gs, tGR=s.tgt[k].gainR*gs;
            if (s.curGL[k]+s.curGR[k]<1e-4f && tGL+tGR>=1e-4f) s.curDelay[k]=s.tgt[k].delay;
            float nd=s.curDelay[k]+(s.tgt[k].delay-s.curDelay[k])*kTap;
            float nl=s.curGL[k]+(tGL-s.curGL[k])*kTap;
            float nr=s.curGR[k]+(tGR-s.curGR[k])*kTap;
            float na=s.curA[k]+(s.tgt[k].a-s.curA[k])*kTap;
            vb.d0[k]=s.curDelay[k]; vb.dS[k]=(nd-s.curDelay[k])/frames;
            vb.l0[k]=s.curGL[k];    vb.lS[k]=(nl-s.curGL[k])/frames;
            vb.r0[k]=s.curGR[k];    vb.rS[k]=(nr-s.curGR[k])/frames;
            vb.a0[k]=s.curA[k];     vb.aS[k]=(na-s.curA[k])/frames;
            s.curDelay[k]=nd; s.curGL[k]=nl; s.curGR[k]=nr; s.curA[k]=na;
        }
        return vb;
    }
    inline void voiceFrame(VoiceBlock& vb,float dry,int frame,float* outFrame){
        VoiceAc& s=*vb.v;
        s.ring[s.w]=dry;
        for (int k=0;k<kMaxTaps;++k){
            float gl=vb.l0[k], gr=vb.r0[k];
            if (gl>1e-7f||gr>1e-7f){
                float rd=(float)s.w-vb.d0[k];
                if (rd<0) rd+=(float)(s.mask+1);
                int r0=(int)rd; float fr=rd-(float)r0;
                r0&=s.mask; int r1=(r0+1)&s.mask;
                float x=s.ring[r0]+(s.ring[r1]-s.ring[r0])*fr;
                s.lp[k]+=vb.a0[k]*(x-s.lp[k]);
                outFrame[0]+=s.lp[k]*gl;
                outFrame[1]+=s.lp[k]*gr;
            }
            vb.d0[k]+=vb.dS[k]; vb.l0[k]+=vb.lS[k]; vb.r0[k]+=vb.rS[k]; vb.a0[k]+=vb.aS[k];
        }
        wetIn[frame]+=dry*vb.wet;
        s.w=(s.w+1)&s.mask;
    }
    void finishBlock(float* out,int frames){ fdn.process(out,frames,wetIn.data()); }
};
} // namespace ac

inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) {
    float l = length(a);
    return l > 1e-8f ? a * (1.0f / l) : Vec3(0, 0, 0);
}

// --------------------------------------------------------------- asset ------
struct Sound {
    std::vector<float> samples;   // mono float32
    int sampleRate = 48000;
    float duration() const { return sampleRate > 0 ? samples.size() / float(sampleRate) : 0.0f; }
};

struct SourceParams {
    float gain    = 1.0f;
    float pitch   = 1.0f;   // playback-rate multiplier
    bool  loop    = false;
    float refDist = 1.0f;   // full gain within this distance (meters)
    float maxDist = 50.0f;  // attenuation clamps beyond this
    float rolloff = 1.0f;   // inverse-distance rolloff factor
};

typedef std::uint32_t SourceHandle;   // 0 = invalid

// -------------------------------------------------------------- engine ------
class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool init(int sampleRate = 48000, int blockSize = 256);
    void shutdown();
    bool isInitialized() const { return initialized_; }
    int  sampleRate()    const { return sampleRate_; }
    const char* lastError() const { return err_.c_str(); }

    // assets ----------------------------------------------------------------
    std::shared_ptr<Sound> loadSound(const char* path, std::string* err = nullptr); // sniffs type
    std::shared_ptr<Sound> loadWav(const char* path, std::string* err = nullptr);
    std::shared_ptr<Sound> loadMidi(const char* path, std::string* err = nullptr);  // built-in synth
    std::shared_ptr<Sound> loadMp3(const char* path, std::string* err = nullptr);   // needs P3D_WITH_MINIMP3
    std::shared_ptr<Sound> loadOgg(const char* path, std::string* err = nullptr);   // needs P3D_WITH_STB_VORBIS
    std::shared_ptr<Sound> makeTone(double freqHz, double seconds,
                                    double gain = 0.5, bool fadeEdges = true);
    std::shared_ptr<Sound> makeNoise(double seconds, double gain = 0.3);

    // sources ---------------------------------------------------------------
    SourceHandle play(std::shared_ptr<Sound> sound, Vec3 position,
                      SourceParams params = SourceParams());
    void stop(SourceHandle h, double fadeSec = 0.02);
    void stopAll(double fadeSec = 0.05);
    bool isPlaying(SourceHandle h) const;
    void setPosition(SourceHandle h, Vec3 p);
    void setVelocity(SourceHandle h, Vec3 v);
    void setGain(SourceHandle h, float g);
    void setPitch(SourceHandle h, float p);
    void setLooping(SourceHandle h, bool loop);
    void setParams(SourceHandle h, const SourceParams& p);
    int  activeSourceCount() const;

    // listener ---------------------------------------------------------------
    void setListener(Vec3 position, Vec3 forward, Vec3 up);
    void setListenerVelocity(Vec3 v);

    // global settings ----------------------------------------------------------
    void setMasterGain(float g);
    void setDopplerFactor(float f);      // 0 disables Doppler (default 1)
    void setSpeedOfSound(float mps);     // default 343.3 m/s

    // internal: called by the platform audio backend
    void renderPublic(float* interleavedStereoOut, int frames);


// ---- acoustics ----------------------------------------------------------
int  addAcousticMaterial(const ac::Material& m){ std::lock_guard<std::mutex> lk(mutex_); return ac_.scene.addMaterial(m); }
void addAcousticTriangle(Vec3 a, Vec3 b, Vec3 c, int mat){ std::lock_guard<std::mutex> lk(mutex_); ac_.scene.addTriangle(a,b,c,mat); }
void addAcousticQuad(Vec3 a, Vec3 b, Vec3 c, Vec3 d, int mat){ std::lock_guard<std::mutex> lk(mutex_); ac_.scene.addQuad(a,b,c,d,mat); }
void addAcousticBox(Vec3 mn, Vec3 mx, int mat, bool inward=false){ std::lock_guard<std::mutex> lk(mutex_); ac_.scene.addBox(mn,mx,mat,inward); }
void clearAcousticGeometry(){ std::lock_guard<std::mutex> lk(mutex_); ac_.scene.clear(); }
void setAcousticMaterialTransmission(int mat, float t){ std::lock_guard<std::mutex> lk(mutex_);
    if (mat>=0 && mat<(int)ac_.scene.mats.size()) ac_.scene.mats[mat].transmission = ac::aclamp(t,0,1); }
void setAcousticsEnabled(bool e){ std::lock_guard<std::mutex> lk(mutex_); ac_.enabled = e; }
void setAcousticsQuality(int rays, int bounces){ std::lock_guard<std::mutex> lk(mutex_); ac_.setQuality(rays,bounces); }
void setReflectionsGain(float g){ std::lock_guard<std::mutex> lk(mutex_); ac_.reflGain = ac::aclamp(g,0,2); }
void setReverbGain(float g){ std::lock_guard<std::mutex> lk(mutex_); ac_.revGain = ac::aclamp(g,0,2); }
void setOcclusionStrength(float s){ std::lock_guard<std::mutex> lk(mutex_); ac_.occStrength = ac::aclamp(s,0,1); }
void setSourceReverbSend(SourceHandle h, float s){ std::lock_guard<std::mutex> lk(mutex_);
    Voice* v = findVoice(h); if (v) ac_.setVoiceSend((int)(v - voices_.data()), s); }
int  addReverbZone(const ac::ReverbZone& z){ std::lock_guard<std::mutex> lk(mutex_); ac_.zones.push_back(z); return (int)ac_.zones.size()-1; }
void clearReverbZones(){ std::lock_guard<std::mutex> lk(mutex_); ac_.zones.clear(); }
void setReverbOverride(bool on, const ac::ReverbParams& p){ std::lock_guard<std::mutex> lk(mutex_); ac_.overrideOn=on; ac_.overrideParams=p; }
ac::Stats acousticsStats() const { std::lock_guard<std::mutex> lk(mutex_); return ac_.stats; }

private:
    struct Voice {
        std::shared_ptr<Sound> sound;
        Vec3 pos, vel;
        SourceParams params;
        double   readPos  = 0.0;    // fractional sample position
        float    fade     = 1.0f;
        float    fadeStep = 0.0f;
        float    lastL = 0, lastR = 0;
        float    lpState = 0.0f;
        std::uint32_t gen = 0;
        bool     active = false;
        bool     stopping = false;
    };

    const Voice* findVoice(SourceHandle h) const;
    Voice*       findVoice(SourceHandle h);
    void renderMix(float* out, int frames);   // call with mutex_ held
    void alsaLoop();                          // Linux writer thread

    int  sampleRate_ = 48000;
    int  blockSize_  = 256;
    bool initialized_ = false;
    std::string err_;

    mutable std::mutex mutex_;
    std::mutex lastBufMutex_;
    std::vector<Voice> voices_;
    ac::System ac_;
        std::vector<int>   freeList_;
    std::vector<int>   freeScratch_;
    std::vector<float> lastBlock_;

    // listener + globals (guarded by mutex_)
    Vec3  listPos_, listFwd_{0, 0, -1}, listUp_{0, 1, 0}, listVel_;
    float masterGain_    = 0.9f;
    float dopplerFactor_ = 1.0f;
    float speedOfSound_  = 343.3f;

    // platform state
    void* device_ = nullptr;          // AudioUnit (mac) / snd_pcm_t* (linux)
    std::thread worker_;              // ALSA writer thread
    std::atomic<bool> running_{false};
#if defined(_WIN32)
    void* winAudioClient_ = nullptr;
    void* winRenderClient_ = nullptr;
    void* winEvent_ = nullptr;
    int   winBufFrames_ = 0;
    bool  winIsFloat_ = true;
    void  wasapiLoop();
#endif
};

} // namespace p3d

// ============================================================================
// ============================== IMPLEMENTATION ==============================
// ============================================================================
#ifdef P3D_AUDIO_IMPLEMENTATION

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
  #include <AudioUnit/AudioUnit.h>
#elif defined(__linux__)
  #include <alsa/asoundlib.h>
#elif defined(_WIN32)
  #include <windows.h>
  #include <mmdeviceapi.h>
  #include <audioclient.h>
  #include <mmreg.h>
#else
  #error "p3d_audio: unsupported platform (macOS, Linux, or Windows required)"
#endif

#ifdef P3D_WITH_MINIMP3
  #define MINIMP3_IMPLEMENTATION
  #include "minimp3.h"
  #include "minimp3_ex.h"
#endif
#ifdef P3D_WITH_STB_VORBIS
  #include "stb_vorbis.c"
#endif

namespace p3d {

static const float kPi = 3.14159265358979323846f;

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

#if defined(__APPLE__)
// forward declaration; definition lives further down in this namespace
OSStatus p3d_auRenderCB(void* refCon, AudioUnitRenderActionFlags* flags,
                        const AudioTimeStamp* ts, UInt32 bus,
                        UInt32 frames, AudioBufferList* abl);
#endif

// ------------------------------------------------------- lifetime / device --

Engine::Engine() {}
Engine::~Engine() { shutdown(); }

bool Engine::init(int sampleRate, int blockSize) {
    if (initialized_) return true;
    sampleRate_ = sampleRate > 0 ? sampleRate : 48000;
    blockSize_  = blockSize < 16 ? 16 : blockSize;
ac_.init(sampleRate_);
#if defined(__APPLE__)
    AudioComponentDescription desc{};
    desc.componentType         = kAudioUnitType_Output;
    desc.componentSubType      = kAudioUnitSubType_DefaultOutput;
    desc.componentManufacturer = kAudioUnitManufacturer_Apple;
    AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
    if (!comp) { err_ = "CoreAudio: no output component"; return false; }

    AudioUnit au = nullptr;
    if (AudioComponentInstanceNew(comp, &au) != noErr) {
        err_ = "CoreAudio: cannot open output component"; return false;
    }

    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate       = sampleRate_;
    fmt.mFormatID         = kAudioFormatLinearPCM;
    fmt.mFormatFlags      = kLinearPCMFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mChannelsPerFrame = 2;
    fmt.mBitsPerChannel   = 32;
    fmt.mBytesPerFrame    = 8;
    fmt.mBytesPerPacket   = 8;
    fmt.mFramesPerPacket  = 1;
    AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat,
                         kAudioUnitScope_Input, 0, &fmt, sizeof(fmt));

    AURenderCallbackStruct cb{};
    cb.inputProc       = p3d_auRenderCB;
    cb.inputProcRefCon = this;
    AudioUnitSetProperty(au, kAudioUnitProperty_SetRenderCallback,
                         kAudioUnitScope_Input, 0, &cb, sizeof(cb));

    if (AudioUnitInitialize(au) != noErr) {
        AudioComponentInstanceDispose(au);
        err_ = "CoreAudio: AudioUnitInitialize failed"; return false;
    }
    if (AudioOutputUnitStart(au) != noErr) {
        AudioUnitUninitialize(au);
        AudioComponentInstanceDispose(au);
        err_ = "CoreAudio: AudioOutputUnitStart failed"; return false;
    }
    device_ = au;

#elif defined(__linux__)
    snd_pcm_t* pcm = nullptr;
    int e = snd_pcm_open(&pcm, "default", SND_PCM_STREAM_PLAYBACK, 0);
    if (e < 0) { err_ = std::string("ALSA open: ") + snd_strerror(e); return false; }

    e = snd_pcm_set_params(pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED,
                           2, sampleRate_, 1 /*soft resample*/, 100 * 1000 /*~100 ms*/);
    if (e < 0) {
        err_ = std::string("ALSA params: ") + snd_strerror(e);
        snd_pcm_close(pcm);
        return false;
    }
    device_ = pcm;
    running_ = true;
    worker_  = std::thread(&Engine::alsaLoop, this);
#elif defined(_WIN32)
    auto cleanup = [this]() {
        if (winAudioClient_) {
            IAudioClient* pAC = (IAudioClient*)winAudioClient_;
            pAC->Stop();
            if (winRenderClient_) { ((IAudioRenderClient*)winRenderClient_)->Release(); winRenderClient_ = nullptr; }
            if (winEvent_) { CloseHandle((HANDLE)winEvent_); winEvent_ = nullptr; }
            pAC->Release(); winAudioClient_ = nullptr;
        }
        CoUninitialize();
    };

    HRESULT hr = CoInitializeEx(NULL, COINIT_MULTITHREADED);
    if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) {
        err_ = "WASAPI: CoInitializeEx failed"; return false;
    }

    IMMDeviceEnumerator* pEnum = nullptr;
    hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), NULL, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator), (void**)&pEnum);
    if (FAILED(hr)) { CoUninitialize(); err_ = "WASAPI: failed to get device enumerator"; return false; }

    IMMDevice* pDev = nullptr;
    hr = pEnum->GetDefaultAudioEndpoint(eRender, eConsole, &pDev);
    if (FAILED(hr)) { pEnum->Release(); CoUninitialize(); err_ = "WASAPI: no default audio endpoint"; return false; }

    IAudioClient* pAC = nullptr;
    hr = pDev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, NULL, (void**)&pAC);
    pDev->Release(); pEnum->Release();
    if (FAILED(hr)) { CoUninitialize(); err_ = "WASAPI: Activate failed"; return false; }

    WAVEFORMATEX* pwfx = nullptr;
    hr = pAC->GetMixFormat(&pwfx);
    if (FAILED(hr)) { pAC->Release(); CoUninitialize(); err_ = "WASAPI: GetMixFormat failed"; return false; }

    REFERENCE_TIME hnsReq = 1000000;
    hr = pAC->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, hnsReq, 0, pwfx, NULL);
    if (FAILED(hr)) { CoTaskMemFree(pwfx); pAC->Release(); CoUninitialize(); err_ = "WASAPI: Initialize failed"; return false; }

    UINT32 bufFrames = 0;
    hr = pAC->GetBufferSize(&bufFrames);
    if (FAILED(hr)) { CoTaskMemFree(pwfx); pAC->Release(); CoUninitialize(); err_ = "WASAPI: GetBufferSize failed"; return false; }

    IAudioRenderClient* pRC = nullptr;
    hr = pAC->GetService(__uuidof(IAudioRenderClient), (void**)&pRC);
    if (FAILED(hr)) { CoTaskMemFree(pwfx); pAC->Release(); CoUninitialize(); err_ = "WASAPI: GetService failed"; return false; }

    HANDLE hEv = CreateEvent(NULL, FALSE, FALSE, NULL);
    if (!hEv) { pRC->Release(); CoTaskMemFree(pwfx); pAC->Release(); CoUninitialize(); err_ = "WASAPI: CreateEvent failed"; return false; }
    pAC->SetEventHandle(hEv);

    winAudioClient_ = pAC; winRenderClient_ = pRC; winEvent_ = hEv; winBufFrames_ = bufFrames;

    if (pwfx->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
        WAVEFORMATEXTENSIBLE* wfxExt = (WAVEFORMATEXTENSIBLE*)pwfx;
        static const GUID SUBTYPE_IEEE_FLOAT = {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
        static const GUID SUBTYPE_PCM = {0x00000001, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
        if (memcmp(&wfxExt->SubFormat, &SUBTYPE_IEEE_FLOAT, sizeof(GUID)) == 0) winIsFloat_ = true;
        else if (memcmp(&wfxExt->SubFormat, &SUBTYPE_PCM, sizeof(GUID)) == 0 && wfxExt->Format.wBitsPerSample == 16) winIsFloat_ = false;
        else { cleanup(); err_ = "WASAPI: Unsupported mix format (need Float32 or 16-bit PCM)"; return false; }
    } else if (pwfx->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) winIsFloat_ = true;
    else if (pwfx->wFormatTag == WAVE_FORMAT_PCM && pwfx->wBitsPerSample == 16) winIsFloat_ = false;
    else { cleanup(); err_ = "WASAPI: Unsupported mix format (need Float32 or 16-bit PCM)"; return false; }
    
    CoTaskMemFree(pwfx);

    hr = pAC->Start();
    if (FAILED(hr)) { cleanup(); err_ = "WASAPI: Start failed"; return false; }

    running_ = true;
    worker_ = std::thread(&Engine::wasapiLoop, this);
#endif

    initialized_ = true;
    return true;
}

void Engine::shutdown() {
    if (!initialized_) return;
#if defined(__APPLE__)
    if (device_) {
        AudioUnit au = (AudioUnit)device_;
        AudioOutputUnitStop(au);
        AudioUnitUninitialize(au);
        AudioComponentInstanceDispose(au);
        device_ = nullptr;
    }
#elif defined(__linux__)
    running_ = false;
    if (worker_.joinable()) worker_.join();
    if (device_) { snd_pcm_close((snd_pcm_t*)device_); device_ = nullptr; }
#elif defined(_WIN32)
    running_ = false;
    if (winEvent_) SetEvent((HANDLE)winEvent_);
    if (worker_.joinable()) worker_.join();
    if (winAudioClient_) {
        IAudioClient* pAC = (IAudioClient*)winAudioClient_;
        pAC->Stop();
        if (winRenderClient_) { ((IAudioRenderClient*)winRenderClient_)->Release(); winRenderClient_ = nullptr; }
        if (winEvent_) { CloseHandle((HANDLE)winEvent_); winEvent_ = nullptr; }
        pAC->Release(); winAudioClient_ = nullptr;
    }
    CoUninitialize();
#endif
    {
        std::lock_guard<std::mutex> lk(mutex_);
        voices_.clear(); freeList_.clear(); lastBlock_.clear();
    }
    initialized_ = false;
}

// ---------------------------------------------------------------- byte i/o --

static std::uint16_t rd16(const std::uint8_t* p) {
    return std::uint16_t(p[0] | (p[1] << 8));
}
static std::uint32_t rd32(const std::uint8_t* p) {
    return std::uint32_t(p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24));
}
static std::uint32_t readVlq(const std::uint8_t*& p, const std::uint8_t* end) {
    std::uint32_t v = 0;
    for (int i = 0; i < 5 && p < end; ++i) {
        std::uint8_t b = *p++;
        v = (v << 7) | (b & 0x7F);
        if (!(b & 0x80)) break;
    }
    return v;
}

static bool slurpFile(const char* path, std::vector<std::uint8_t>& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return false; }
    out.resize((size_t)sz);
    bool ok = std::fread(out.data(), 1, (size_t)sz, f) == (size_t)sz;
    std::fclose(f);
    return ok;
}

// ------------------------------------------------------------------- wav ----

std::shared_ptr<Sound> Engine::loadWav(const char* path, std::string* errOut) {
    auto fail = [&](const char* m) -> std::shared_ptr<Sound> {
        err_ = m; if (errOut) *errOut = m; return nullptr;
    };
    std::vector<std::uint8_t> buf;
    if (!slurpFile(path, buf)) return fail("cannot open file");
    if (buf.size() < 44) return fail("file too small for WAV");
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 ||
        std::memcmp(buf.data() + 8, "WAVE", 4) != 0)
        return fail("not a RIFF/WAVE file");

    int fmt = -1, ch = 0, bits = 0;
    std::uint32_t rate = 0;
    const std::uint8_t* dataPtr = nullptr;
    std::uint32_t dataLen = 0;

    size_t off = 12;
    while (off + 8 <= buf.size()) {
        const std::uint8_t* c = buf.data() + off;
        std::uint32_t csize = rd32(c + 4);
        if (off + 8 + csize > buf.size()) break;
        if (std::memcmp(c, "fmt ", 4) == 0 && csize >= 16) {
            fmt  = rd16(c + 8);
            ch   = rd16(c + 10);
            rate = rd32(c + 12);
            bits = rd16(c + 22);
            if (fmt == 0xFFFE && csize >= 40)          // WAVE_FORMAT_EXTENSIBLE
                fmt = rd16(c + 8 + 24);                // subformat GUID, first 2 bytes
        } else if (std::memcmp(c, "data", 4) == 0) {
            dataPtr = c + 8;
            dataLen = csize;
        }
        off += 8 + csize + (csize & 1);
    }

    if (fmt < 0 || ch <= 0 || rate == 0 || !dataPtr || dataLen == 0)
        return fail("missing or invalid fmt/data chunk");
    if (fmt != 1 && fmt != 3)
        return fail("unsupported WAV format (need PCM or IEEE float)");
    int bps = bits / 8;
    if (bps == 0) return fail("bad bit depth");
    size_t frameBytes = (size_t)bps * ch;
    size_t nFrames = dataLen / frameBytes;

    auto snd = std::make_shared<Sound>();
    snd->sampleRate = (int)rate;
    snd->samples.resize(nFrames);

    for (size_t i = 0; i < nFrames; ++i) {
        double acc = 0;
        const std::uint8_t* p = dataPtr + i * frameBytes;
        for (int c2 = 0; c2 < ch; ++c2) {
            double v = 0;
            if (fmt == 3 && bits == 32) {
                float fv; std::memcpy(&fv, p + c2 * 4, 4); v = fv;
            } else if (bits == 8) {
                v = (int(p[c2]) - 128) / 128.0;
            } else if (bits == 16) {
                v = std::int16_t(rd16(p + c2 * 2)) / 32768.0;
            } else if (bits == 24) {
                const std::uint8_t* q = p + c2 * 3;
                std::int32_t s = q[0] | (q[1] << 8) | (q[2] << 16);
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = s / 8388608.0;
            } else if (bits == 32) {
                v = std::int32_t(rd32(p + c2 * 4)) / 2147483648.0;
            } else {
                return fail("unsupported bit depth");
            }
            acc += v;
        }
        snd->samples[i] = float(acc / ch);   // downmix to mono
    }
    return snd;
}

// ----------------------------------------------------------- synth helpers --

std::shared_ptr<Sound> Engine::makeTone(double freqHz, double seconds,
                                        double gain, bool fadeEdges) {
    if (freqHz <= 0) freqHz = 1;
    double cycles = std::max(1.0, std::round(seconds * freqHz));  // loop-seamless
    double dur = cycles / freqHz;
    auto snd = std::make_shared<Sound>();
    snd->sampleRate = sampleRate_;
    size_t n = std::max<size_t>(1, size_t(dur * sampleRate_));
    snd->samples.resize(n);
    size_t fade = fadeEdges ? std::min<size_t>(n / 2, size_t(0.004 * sampleRate_) + 1) : 0;
    double ph = 0, dph = 2.0 * kPi * freqHz / sampleRate_;
    for (size_t i = 0; i < n; ++i, ph += dph) {
        double env = 1.0;
        if (fade) {
            if (i < fade) env = i / double(fade);
            else if (i + fade >= n) env = double(n - i) / double(fade);
        }
        snd->samples[i] = float(std::sin(ph) * gain * env);
    }
    return snd;
}

std::shared_ptr<Sound> Engine::makeNoise(double seconds, double gain) {
    auto snd = std::make_shared<Sound>();
    snd->sampleRate = sampleRate_;
    size_t n = size_t(seconds * sampleRate_);
    snd->samples.resize(n);
    std::uint32_t st = 0x9e3779b9u;   // xorshift32
    for (size_t i = 0; i < n; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        snd->samples[i] = float(std::int32_t(st) / 2147483648.0) * float(gain);
    }
    return snd;
}

// --------------------------------------------------------- MIDI: synth ------

struct Patch {                       // subtractive synth recipe
    int   wave;                      // 0 saw, 1 square, 2 sine, 3 triangle
    float attack, decay, sustain, release;
    float cutoff, cutoffEnv;         // one-pole LP base + envelope amount
    float detune, gain;
};

static Patch patchFor(int prog) {    // GM program -> archetype
    Patch p{0, .003f, .6f, .5f, .25f, 5000, 0, 1.0015f, .5f};
    if      (prog <= 7)  { p.wave=2; p.attack=.001f; p.decay=.8f;  p.sustain=.15f; p.release=.35f; p.cutoff=4500; p.cutoffEnv=2500; p.detune=1.0008f; }           // piano
    else if (prog <= 15) { p.wave=2; p.attack=.001f; p.decay=.5f;  p.sustain=0;    p.release=.4f;  p.cutoff=12000; p.gain=.6f; }                                 // mallets
    else if (prog <= 23) { p.wave=2; p.attack=.02f;  p.decay=.1f;  p.sustain=.9f;  p.release=.1f;  p.cutoff=7000;  p.gain=.45f; }                                // organ
    else if (prog <= 31) { p.wave=0; p.attack=.002f; p.decay=.5f;  p.sustain=.12f; p.release=.2f;  p.cutoff=2400;  p.cutoffEnv=2200; }                           // guitar
    else if (prog <= 39) { p.wave=0; p.attack=.002f; p.decay=.4f;  p.sustain=.4f;  p.release=.15f; p.cutoff=1100;  p.cutoffEnv=900; p.gain=.6f; }                // bass
    else if (prog <= 47) { p.wave=0; p.attack=.06f;  p.decay=.2f;  p.sustain=.85f; p.release=.35f; p.cutoff=2000;  p.detune=1.004f; p.gain=.35f; }               // strings
    else if (prog <= 55) { p.wave=0; p.attack=.12f;  p.decay=.3f;  p.sustain=.8f;  p.release=.5f;  p.cutoff=1500;  p.detune=1.006f; p.gain=.3f; }                // choir
    else if (prog <= 63) { p.wave=0; p.attack=.03f;  p.decay=.15f; p.sustain=.85f; p.release=.2f;  p.cutoff=2800;  p.cutoffEnv=1200; }                           // brass
    else if (prog <= 71) { p.wave=0; p.attack=.04f;  p.decay=.2f;  p.sustain=.85f; p.release=.25f; p.cutoff=2200; }                                              // reed
    else if (prog <= 79) { p.wave=2; p.attack=.05f;  p.decay=.1f;  p.sustain=.9f;  p.release=.2f;  p.cutoff=8000;  p.gain=.4f; }                                 // flute
    else if (prog <= 87) { p.wave=1; p.attack=.01f;  p.decay=.1f;  p.sustain=.9f;  p.release=.2f;  p.cutoff=3200;  p.gain=.35f; }                                // lead
    else if (prog <= 95) { p.wave=0; p.attack=.25f;  p.decay=.4f;  p.sustain=.9f;  p.release=.7f;  p.cutoff=1600;  p.detune=1.007f; p.gain=.3f; }                // pad
    else                 { p.wave=0; p.attack=.002f; p.decay=.5f;  p.sustain=.2f;  p.release=.3f;  p.cutoff=3000;  p.cutoffEnv=1500; }                           // fx/ethnic
    return p;
}

static inline float oscSample(int wave, double ph) {
    double f = ph - std::floor(ph);
    switch (wave) {
        case 0:  return float(2 * f - 1);                              // saw
        case 1:  return f < 0.5 ? 0.7f : -0.7f;                        // square
        case 2:  return float(std::sin(f * 2.0 * kPi));                // sine
        default: return float(4.0 * std::fabs(f - 0.5) - 1.0);         // triangle
    }
}

struct MVoice {
    Patch  p;
    double ph1 = 0, ph2 = 0;
    float  env = 0, relFrom = 1, lp = 0, gain = 0, baseFreq = 440;
    int    stage = 0, note = 60, ch = 0;      // stage: 0 atk 1 dec 2 sus 3 rel
    bool   dead = false;
};

static float mvSample(MVoice& v, float sr, float bendMul) {
    if (v.dead) return 0.0f;
    switch (v.stage) {
    case 0: v.env += 1.0f / (v.p.attack * sr + 1.0f);
            if (v.env >= 1.0f) { v.env = 1.0f; v.stage = 1; } break;
    case 1: v.env -= (1.0f - v.p.sustain) / (v.p.decay * sr + 1.0f);
            if (v.env <= v.p.sustain) { v.env = v.p.sustain; v.stage = 2; } break;
    case 3: v.env -= v.relFrom / (v.p.release * sr + 1.0f);
            if (v.env <= 0.0f) { v.env = 0.0f; v.dead = true; return 0.0f; }
    }
    float freq = v.baseFreq * bendMul;
    v.ph1 += freq / sr;
    v.ph2 += freq * v.p.detune / sr;
    float x = oscSample(v.p.wave, v.ph1) * 0.6f + oscSample(v.p.wave, v.ph2) * 0.4f;
    float fc = v.p.cutoff + v.p.cutoffEnv * v.env;
    if (fc > sr * 0.45f) fc = sr * 0.45f;
    float a = 1.0f - std::exp(-2.0f * kPi * fc / sr);
    v.lp += a * (x - v.lp);
    return v.lp * v.env * v.gain;
}

// --------------------------------------------------------- MIDI: drums ------

struct DrumVoice {
    int    type = 10;
    double age = 0, dur = 0, ph = 0;
    float  f0 = 0, f1 = 0, gain = 0, lp = 0;
    std::uint32_t seed = 1;
};
enum { DKICK=0, DSNARE, DHAT_C, DHAT_O, DCRASH, DRIDE, DTOM, DCLAP, DRIM, DCOW, DGEN };

static int drumTypeFor(int note) {
    switch (note) {
    case 35: case 36: return DKICK;
    case 38: case 40: return DSNARE;
    case 37: return DRIM;
    case 42: case 44: return DHAT_C;
    case 46: return DHAT_O;
    case 49: case 52: case 55: case 57: return DCRASH;
    case 51: case 53: case 59: return DRIDE;
    case 41: case 43: case 45: case 47: case 48: case 50: return DTOM;
    case 39: return DCLAP;
    case 56: return DCOW;
    default: return DGEN;
    }
}

static DrumVoice spawnDrum(int note, float vel, std::uint32_t& seedCounter) {
    DrumVoice d{};
    d.type = drumTypeFor(note);
    switch (d.type) {
    case DKICK:  d.f0=160; d.f1=45;           d.dur=.35; d.gain=.95f; break;
    case DSNARE:                                d.dur=.28; d.gain=.85f; break;
    case DHAT_C:                                d.dur=.07; d.gain=.5f;  break;
    case DHAT_O:                                d.dur=.4;  d.gain=.5f;  break;
    case DCRASH:                                d.dur=1.4; d.gain=.5f;  break;
    case DRIDE:                                 d.dur=.7;  d.gain=.4f;  break;
    case DTOM:   d.f0=55+(note-41)*11; d.f1=d.f0*.55f; d.dur=.35; d.gain=.8f; break;
    case DCLAP:                                 d.dur=.35; d.gain=.75f; break;
    case DRIM:                                  d.dur=.06; d.gain=.5f;  break;
    case DCOW:                                  d.dur=.25; d.gain=.5f;  break;
    default:                                    d.dur=.1;  d.gain=.4f;  break;
    }
    d.gain *= vel * vel * 0.9f;
    seedCounter = seedCounter * 1664525u + 1013904223u;
    d.seed = seedCounter | 1u;
    return d;
}

static float drumSample(DrumVoice& d, float sr) {
    if (d.age >= d.dur) return 0.0f;
    float t = (float)d.age;
    auto nz = [&]() { d.seed ^= d.seed << 13; d.seed ^= d.seed >> 17; d.seed ^= d.seed << 5;
                      return float((std::int32_t)d.seed) / 2147483648.0f; };
    float x = 0;
    switch (d.type) {
    case DKICK: { float f = d.f1 + (d.f0 - d.f1) * std::exp(-t * 35.0f);
                  d.ph += f / sr;
                  x = float(std::sin(d.ph * 2.0 * kPi)) * std::exp(-t * 9.0f); break; }
    case DSNARE: { float n = nz(); d.lp += 0.3f * (n - d.lp); d.ph += 190.0f / sr;
                   x = (n - d.lp) * std::exp(-t * 22.0f) * 0.8f
                     + float(std::sin(d.ph * 2.0 * kPi)) * std::exp(-t * 30.0f) * 0.35f; break; }
    case DHAT_C: { float n = nz(); d.lp += 0.12f * (n - d.lp);
                   x = (n - d.lp) * std::exp(-t * 60.0f); break; }
    case DHAT_O: { float n = nz(); d.lp += 0.12f * (n - d.lp);
                   x = (n - d.lp) * std::exp(-t * 7.0f); break; }
    case DCRASH: { float n = nz(); d.lp += 0.10f * (n - d.lp);
                   x = (n - d.lp) * std::exp(-t * 2.5f); break; }
    case DRIDE:  { float n = nz(); d.lp += 0.10f * (n - d.lp);
                   x = (n - d.lp) * std::exp(-t * 5.0f) * 0.7f; break; }
    case DTOM:   { float f = d.f1 + (d.f0 - d.f1) * std::exp(-t * 25.0f);
                   d.ph += f / sr;
                   x = float(std::sin(d.ph * 2.0 * kPi)) * std::exp(-t * 11.0f); break; }
    case DCLAP:  { float n = nz(); d.lp += 0.15f * (n - d.lp);
                   float amp = t < 0.03f ? 1.0f : std::exp(-(t - 0.03f) * 18.0f);
                   x = (n - d.lp) * amp; break; }
    case DRIM:   { float n = nz(); d.lp += 0.2f * (n - d.lp);
                   x = (n - d.lp) * std::exp(-t * 90.0f); break; }
    case DCOW:   { d.ph += 560.0f / sr;
                   x = (float(std::sin(d.ph * 2.0 * kPi))
                      + 0.6f * float(std::sin(d.ph * 3.0 * kPi))) * std::exp(-t * 16.0f) * 0.6f; break; }
    default:     { float n = nz(); d.lp += 0.15f * (n - d.lp);
                   x = (n - d.lp) * std::exp(-t * 30.0f); break; }
    }
    d.age += 1.0 / sr;
    return x * d.gain;
}

// --------------------------------------------------------- MIDI: parser -----

struct MidiEv { std::uint64_t tick; double time; std::uint8_t hi, ch, d1, d2; };
struct TempoPt { std::uint64_t tick; double usq; };   // microseconds / quarter

std::shared_ptr<Sound> Engine::loadMidi(const char* path, std::string* errOut) {
    auto fail = [&](const char* m) -> std::shared_ptr<Sound> {
        err_ = m; if (errOut) *errOut = m; return nullptr;
    };
    std::vector<std::uint8_t> buf;
    if (!slurpFile(path, buf)) return fail("cannot open file");
    if (buf.size() < 14 || std::memcmp(buf.data(), "MThd", 4) != 0)
        return fail("not a MIDI file");

    std::uint32_t hdrlen = rd32(buf.data() + 4);
    int ntrks   = rd16(buf.data() + 10);
    int division = rd16(buf.data() + 12);

    bool smpte = false; double ticksPerSec = 0, tpq = 96;
    if (division & 0x8000) {                              // SMPTE timing
        int fps = -(std::int8_t)((division >> 8) & 0xFF);
        int tpf = division & 0xFF;
        if (fps <= 0 || tpf <= 0) return fail("bad SMPTE division");
        smpte = true; ticksPerSec = fps * tpf;
    } else if (division > 0) tpq = division;

    std::vector<MidiEv> evs;
    std::vector<TempoPt> tempos;

    size_t off = 8 + hdrlen;
    for (int t = 0; t < ntrks && off + 8 <= buf.size(); ++t) {
        std::uint32_t len = rd32(buf.data() + off + 4);
        const std::uint8_t* p   = buf.data() + off + 8;
        const std::uint8_t* end = p + std::min<size_t>(len, buf.size() - off - 8);

        if (std::memcmp(buf.data() + off, "MTrk", 4) == 0) {
            std::uint64_t tick = 0;
            std::uint8_t status = 0;
            while (p < end) {
                tick += readVlq(p, end);
                if (p >= end) break;
                std::uint8_t b = *p;
                if (b & 0x80) { status = b; if (++p >= end) break; }
                if (status == 0xFF) {                     // meta event
                    if (p >= end) break;
                    std::uint8_t mtype = *p++;
                    std::uint32_t mlen = readVlq(p, end);
                    const std::uint8_t* md = p;
                    if (mlen > (std::uint32_t)(end - p)) mlen = (std::uint32_t)(end - p);
                    p += mlen;
                    if (mtype == 0x51 && mlen == 3)
                        tempos.push_back({tick, double((md[0] << 16) | (md[1] << 8) | md[2])});
                    if (mtype == 0x2F) break;             // end of track
                } else if (status == 0xF0 || status == 0xF7) {   // sysex
                    std::uint32_t slen = readVlq(p, end);
                    if (slen > (std::uint32_t)(end - p)) slen = (std::uint32_t)(end - p);
                    p += slen;
                } else {
                    std::uint8_t hi = status & 0xF0, ch = status & 0x0F;
                    int n = (hi == 0xC0 || hi == 0xD0) ? 1 : 2;
                    if (p + n > end) break;
                    std::uint8_t d1 = *p++;
                    std::uint8_t d2 = n == 2 ? *p++ : 0;
                    if (hi == 0x80 || hi == 0x90 || hi == 0xB0 || hi == 0xC0 || hi == 0xE0)
                        evs.push_back({tick, 0.0, hi, ch, d1, d2});
                }
            }
        }
        off += 8 + len;
        if (off > buf.size()) off = buf.size();
    }

    std::stable_sort(evs.begin(), evs.end(),
                     [](const MidiEv& a, const MidiEv& b) { return a.tick < b.tick; });
    std::stable_sort(tempos.begin(), tempos.end(),
                     [](const TempoPt& a, const TempoPt& b) { return a.tick < b.tick; });

    // ticks -> seconds using the tempo map
    if (!smpte) {
        double curT = 0, usq = 500000.0;
        std::uint64_t curTick = 0;
        size_t ti = 0;
        for (auto& e : evs) {
            while (ti < tempos.size() && tempos[ti].tick <= e.tick) {
                curT += double(tempos[ti].tick - curTick) * usq * 1e-6 / tpq;
                curTick = tempos[ti].tick; usq = tempos[ti].usq; ++ti;
            }
            curT += double(e.tick - curTick) * usq * 1e-6 / tpq;
            curTick = e.tick; e.time = curT;
        }
    } else {
        for (auto& e : evs) e.time = e.tick / ticksPerSec;
    }
    if (evs.empty()) return fail("MIDI file has no events");

    // --- offline render into a Sound ----------------------------------------
    auto snd = std::make_shared<Sound>();
    snd->sampleRate = sampleRate_;
    const float sr = (float)sampleRate_;
    double totalTime = evs.back().time;
    snd->samples.reserve(size_t(std::min(totalTime + 4.0, 240.0) * sampleRate_));

    int   prog[16] = {};
    float chVol[16], chExpr[16], chBend[16];
    for (int i = 0; i < 16; ++i) { chVol[i] = 1.0f; chExpr[i] = 1.0f; chBend[i] = 1.0f; }

    std::vector<MVoice> voices;
    std::vector<DrumVoice> drums;
    std::uint32_t seedCounter = 0x1234abcdu;
    double curT = 0.0;

    auto renderTo = [&](double tEnd) {
        std::int64_t frames = (std::int64_t)((tEnd - curT) * sr + 0.5);
        if (frames <= 0) return;
        if (frames > (std::int64_t)sampleRate_ * 1800)
            frames = (std::int64_t)sampleRate_ * 1800;    // safety cap: 30 min
        for (std::int64_t i = 0; i < frames; ++i) {
            float acc = 0.0f;
            for (auto& v : voices) acc += mvSample(v, sr, chBend[v.ch]);
            for (auto& d : drums)  acc += drumSample(d, sr);
            snd->samples.push_back(acc);
        }
        voices.erase(std::remove_if(voices.begin(), voices.end(),
                     [](const MVoice& v) { return v.dead; }), voices.end());
        drums.erase(std::remove_if(drums.begin(), drums.end(),
                     [](const DrumVoice& d) { return d.age >= d.dur; }), drums.end());
        curT += frames / (double)sampleRate_;
    };

    auto releaseNote = [&](int ch, int note) {
        for (auto it = voices.rbegin(); it != voices.rend(); ++it) {
            if (it->ch == ch && it->note == note && it->stage != 3) {
                it->stage = 3;
                it->relFrom = it->env > 0.001f ? it->env : 0.001f;
                break;
            }
        }
    };

    for (const auto& e : evs) {
        if (e.time > curT) renderTo(e.time);
        switch (e.hi) {
        case 0x80: releaseNote(e.ch, e.d1); break;
        case 0x90: {
            if (e.d2 == 0) { releaseNote(e.ch, e.d1); break; }
            float vel = e.d2 / 127.0f;
            if (e.ch == 9) {
                drums.push_back(spawnDrum(e.d1, vel, seedCounter));
            } else {
                if (voices.size() >= 64) voices.erase(voices.begin());  // steal oldest
                MVoice v;
                v.p = patchFor(prog[e.ch]);
                v.note = e.d1; v.ch = e.ch;
                v.baseFreq = 440.0f * std::pow(2.0f, (e.d1 - 69) / 12.0f);
                v.gain = vel * vel * 0.9f * chVol[e.ch] * chExpr[e.ch] * v.p.gain;
                voices.push_back(v);
            }
            break;
        }
        case 0xC0: prog[e.ch] = e.d1; break;
        case 0xB0:
            if (e.d1 == 7)       { float q = e.d2 / 127.0f; chVol[e.ch]  = q * q; }
            else if (e.d1 == 11) { float q = e.d2 / 127.0f; chExpr[e.ch] = q * q; }
            else if (e.d1 >= 120) {
                for (auto& v : voices)
                    if (v.ch == e.ch && v.stage != 3) { v.stage = 3; v.relFrom = v.env; }
            }
            break;
        case 0xE0: {
            int raw = e.d1 | (e.d2 << 7);
            chBend[e.ch] = std::pow(2.0f, ((raw - 8192) / 8192.0f) * (2.0f / 12.0f));
            break;
        }
        }
    }

    int guard = 0;                                        // ring out releases
    while ((!voices.empty() || !drums.empty()) && guard++ < 64)
        renderTo(curT + 0.25);

    float peak = 0.0f;                                    // normalize
    for (float s : snd->samples) peak = std::max(peak, std::fabs(s));
    if (peak > 1e-6f) {
        float k = 0.85f / peak;
        for (float& s : snd->samples) s *= k;
    }
    return snd;
}

// ------------------------------------------------ MP3 / OGG (vendored) ------

std::shared_ptr<Sound> Engine::loadMp3(const char* path, std::string* errOut) {
#ifndef P3D_WITH_MINIMP3
    err_ = "MP3 support not built: compile with -DP3D_WITH_MINIMP3 "
           "(needs minimp3.h + minimp3_ex.h next to this file)";
    if (errOut) *errOut = err_;
    return nullptr;
#else
    auto fail = [&](const char* m) -> std::shared_ptr<Sound> {
        err_ = m; if (errOut) *errOut = m; return nullptr;
    };
    
    mp3dec_t dec;
    mp3dec_init(&dec); // Ensure decoder state is initialized
    
    mp3dec_file_info_t info;
    std::memset(&info, 0, sizeof(info));
    
    // Pass nullptr for the optional progress callback and user data 
    // to match the 5-argument signature in newer minimp3 versions
    if (mp3dec_load(&dec, path, &info, nullptr, nullptr) != 0) 
        return fail("MP3 decode failed");
        
    if (info.samples == 0 || !info.buffer) { 
        std::free(info.buffer); 
        return fail("empty MP3"); 
    }
    
    auto snd = std::make_shared<Sound>();
    snd->sampleRate = (int)info.hz;
    int ch = info.channels > 0 ? info.channels : 1;
    size_t frames = info.samples / ch;
    snd->samples.resize(frames);
    
    for (size_t i = 0; i < frames; ++i) {
        double acc = 0;
        for (int c = 0; c < ch; ++c) acc += info.buffer[i * ch + c];
        snd->samples[i] = float(acc / (32768.0 * ch));
    }
    
    std::free(info.buffer);
    return snd;
#endif
}

std::shared_ptr<Sound> Engine::loadOgg(const char* path, std::string* errOut) {
#ifndef P3D_WITH_STB_VORBIS
    err_ = "OGG support not built: compile with -DP3D_WITH_STB_VORBIS "
           "(needs stb_vorbis.c next to this file)";
    if (errOut) *errOut = err_;
    return nullptr;
#else
    auto fail = [&](const char* m) -> std::shared_ptr<Sound> {
        err_ = m; if (errOut) *errOut = m; return nullptr;
    };
    int ch = 0, rate = 0;
    short* pcm = nullptr;
    int n = stb_vorbis_decode_filename(path, &ch, &rate, &pcm);
    if (n <= 0 || !pcm) return fail("OGG decode failed");
    auto snd = std::make_shared<Sound>();
    snd->sampleRate = rate;
    snd->samples.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        double acc = 0;
        for (int c = 0; c < ch; ++c) acc += pcm[i * ch + c];
        snd->samples[i] = float(acc / (32768.0 * ch));
    }
    std::free(pcm);
    return snd;
#endif
}

std::shared_ptr<Sound> Engine::loadSound(const char* path, std::string* errOut) {
    unsigned char h[16] = {};
    size_t got = 0;
    FILE* f = std::fopen(path, "rb");
    if (f) { got = std::fread(h, 1, sizeof(h), f); std::fclose(f); }
    if (got >= 4) {
        if (!std::memcmp(h, "RIFF", 4)) return loadWav(path, errOut);
        if (!std::memcmp(h, "MThd", 4)) return loadMidi(path, errOut);
        if (!std::memcmp(h, "OggS", 4)) return loadOgg(path, errOut);
        if (!std::memcmp(h, "ID3", 3))  return loadMp3(path, errOut);
        if (h[0] == 0xFF && (h[1] & 0xE0) == 0xE0) return loadMp3(path, errOut);
    }
    std::string s = path;                                 // extension fallback
    size_t dot = s.find_last_of('.');
    if (dot != std::string::npos) {
        std::string ext = s.substr(dot + 1);
        for (size_t i = 0; i < ext.size(); ++i) ext[i] = (char)std::tolower((unsigned char)ext[i]);
        if (ext == "mp3") return loadMp3(path, errOut);
        if (ext == "ogg") return loadOgg(path, errOut);
        if (ext == "mid" || ext == "midi") return loadMidi(path, errOut);
    }
    return loadWav(path, errOut);
}

// --------------------------------------------------------- playback control --

SourceHandle Engine::play(std::shared_ptr<Sound> snd, Vec3 position, SourceParams p) {
    if (!snd || snd->samples.empty()) return 0;
    std::lock_guard<std::mutex> lk(mutex_);
    int idx;
    if (!freeList_.empty()) { idx = freeList_.back(); freeList_.pop_back(); }
    else { idx = (int)voices_.size(); voices_.push_back(Voice()); }
    Voice& v = voices_[idx];
    v.gen++; if ((v.gen & 0xFFFF) == 0) v.gen = 1;
    v.sound = snd; v.pos = position; v.vel = Vec3(0, 0, 0);
    v.params = p; v.readPos = 0; v.fade = 1.0f; v.fadeStep = 0.0f;
    v.lastL = v.lastR = 0.0f; v.lpState = 0.0f;
    v.active = true; v.stopping = false;
    return (SourceHandle)((v.gen & 0xFFFF) << 16) | (SourceHandle)(idx & 0xFFFF);
}

void Engine::stop(SourceHandle h, double fadeSec) {
    std::lock_guard<std::mutex> lk(mutex_);
    Voice* v = findVoice(h);
    if (!v) return;
    if (fadeSec <= 0) {
        v->active = false;
        freeList_.push_back(int(h & 0xFFFF));
    } else {
        v->stopping = true;
        v->fadeStep = float(1.0 / (fadeSec * sampleRate_));
    }
}

void Engine::stopAll(double fadeSec) {
    std::lock_guard<std::mutex> lk(mutex_);
    for (size_t i = 0; i < voices_.size(); ++i) {
        Voice& v = voices_[i];
        if (!v.active) continue;
        if (fadeSec <= 0) { v.active = false; freeList_.push_back((int)i); }
        else { v.stopping = true; v.fadeStep = float(1.0 / (fadeSec * sampleRate_)); }
    }
}

bool Engine::isPlaying(SourceHandle h) const {
    std::lock_guard<std::mutex> lk(mutex_);
    const Voice* v = findVoice(h);
    return v && v->active && !v->stopping;
}

const Engine::Voice* Engine::findVoice(SourceHandle h) const {
    int idx = int(h & 0xFFFF);
    std::uint32_t gen = (h >> 16) & 0xFFFF;
    if (idx < 0 || idx >= (int)voices_.size()) return nullptr;
    const Voice& v = voices_[idx];
    if ((v.gen & 0xFFFF) != gen || !v.active) return nullptr;
    return &v;
}
Engine::Voice* Engine::findVoice(SourceHandle h) {
    return const_cast<Voice*>(static_cast<const Engine*>(this)->findVoice(h));
}

void Engine::setPosition(SourceHandle h, Vec3 p) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Voice* v = findVoice(h)) v->pos = p;
}
void Engine::setVelocity(SourceHandle h, Vec3 vel) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Voice* v = findVoice(h)) v->vel = vel;
}
void Engine::setGain(SourceHandle h, float g) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Voice* v = findVoice(h)) v->params.gain = g;
}
void Engine::setPitch(SourceHandle h, float p) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Voice* v = findVoice(h)) v->params.pitch = p;
}
void Engine::setLooping(SourceHandle h, bool loop) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Voice* v = findVoice(h)) v->params.loop = loop;
}
void Engine::setParams(SourceHandle h, const SourceParams& p) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Voice* v = findVoice(h)) v->params = p;
}
int Engine::activeSourceCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    int n = 0;
    for (const Voice& v : voices_) if (v.active) ++n;
    return n;
}

void Engine::setListener(Vec3 position, Vec3 forward, Vec3 up) {
    std::lock_guard<std::mutex> lk(mutex_);
    listPos_ = position; listFwd_ = forward; listUp_ = up;
}
void Engine::setListenerVelocity(Vec3 v) {
    std::lock_guard<std::mutex> lk(mutex_);
    listVel_ = v;
}
void Engine::setMasterGain(float g)    { std::lock_guard<std::mutex> lk(mutex_); masterGain_ = g; }
void Engine::setDopplerFactor(float f) { std::lock_guard<std::mutex> lk(mutex_); dopplerFactor_ = f; }
void Engine::setSpeedOfSound(float s)  { std::lock_guard<std::mutex> lk(mutex_); speedOfSound_ = s > 1 ? s : 343.3f; }

// ----------------------------------------------------------------- mixing ---

void Engine::renderMix(float* out, int frames) {
    std::memset(out, 0, sizeof(float) * frames * 2);

    Vec3 fwd   = normalize(listFwd_);
    Vec3 right = normalize(cross(fwd, normalize(listUp_)));

    freeScratch_.clear();

    // [ac] listener-centric reverb update + ray-work scheduling for this block
    ac_.beginBlock(frames, listPos_, fwd, right, (int)voices_.size());
    const bool acOn = ac_.active();

    for (size_t vi = 0; vi < voices_.size(); ++vi) {
        Voice& v = voices_[vi];
        if (!v.active || !v.sound) continue;
        const Sound& s = *v.sound;
        const int slen = (int)s.samples.size();
        if (slen == 0) { v.active = false; freeScratch_.push_back((int)vi); continue; }
        const SourceParams& p = v.params;

        float refD = p.refDist < 0.01f ? 0.01f : p.refDist;
        float maxD = p.maxDist < refD ? refD : p.maxDist;

        Vec3 dv = v.pos - listPos_;
        float dist = length(dv);
        Vec3 dir = dist > 1e-6f ? dv * (1.0f / dist) : Vec3(0, 0, 0);

        float cd = clampf(dist, refD, maxD);                       // attenuation
        float att = refD / (refD + p.rolloff * (cd - refD));

        float pan = clampf(dot(dir, right), -1.0f, 1.0f);          // pan law
        float ang = (pan + 1.0f) * (kPi * 0.25f);
        float gL = std::cos(ang), gR = std::sin(ang);

        float front = clampf(dot(dir, fwd), -1.0f, 1.0f);          // rear cue
        float rearGain = 0.7f + 0.3f * front;

        // [ac] occlusion + early-reflection taps (vb is neutral when acoustics off)
        ac::VoiceBlock vb;
        if (acOn) {
            vb = ac_.voiceBlock((int)vi, v.gen, v.pos,
                                p.gain * masterGain_, refD, maxD, p.rolloff, frames);
        }

        float g = att * p.gain * masterGain_ * rearGain * vb.occ;  // [ac] occlusion gain
        gL *= g; gR *= g;

        float shift = 1.0f;                                        // Doppler
        if (dopplerFactor_ > 0.0f) {
            float vl = dot(listVel_, dir);
            float vs = dot(v.vel, dir);
            float num = speedOfSound_ + dopplerFactor_ * vl;
            float den = speedOfSound_ + dopplerFactor_ * vs;
            if (den < speedOfSound_ * 0.25f) den = speedOfSound_ * 0.25f;
            shift = clampf(num / den, 0.25f, 4.0f);
        }

        double rate = (double)s.sampleRate / (double)sampleRate_ *
                      (double)p.pitch * (double)shift;
        if (rate < 0.01) rate = 0.01;
        if (rate > 64.0) rate = 64.0;

        float span = maxD - refD; if (span < 1e-3f) span = 1e-3f;  // low-pass
        float t = clampf((dist - refD) / span, 0.0f, 1.0f);
        float cutoff = 16000.0f + (500.0f - 16000.0f) * (t * t);
        cutoff *= (front < 0 ? 0.45f : 0.45f + 0.55f * front);
        cutoff *= vb.occCut;                                       // [ac] occlusion muffle
        float a = 1.0f - std::exp(-2.0f * kPi * cutoff / (float)sampleRate_);
        a = clampf(a, 0.001f, 1.0f);

        float stepL = (gL - v.lastL) / (float)frames;              // gain ramp
        float stepR = (gR - v.lastR) / (float)frames;
        float cl = v.lastL, cr = v.lastR;

        const float* data = s.samples.data();
        double rp = v.readPos;
        float lp = v.lpState;
        float fade = v.fade;
        bool done = false;

        for (int i = 0; i < frames; ++i) {
            if (v.stopping) {
                fade -= v.fadeStep;
                if (fade <= 0.0f) { done = true; break; }
            }
            int i0 = (int)rp;
            float fr = (float)(rp - (double)i0);
            float x0 = data[i0];
            float x1 = p.loop ? data[(i0 + 1) % slen]
                              : (i0 + 1 < slen ? data[i0 + 1] : 0.0f);
            float x = x0 + (x1 - x0) * fr;
            lp += a * (x - lp);
            // [ac] early-reflection taps + late-reverb send (post-fader mono)
            if (vb.active) ac_.voiceFrame(vb, lp * fade, i, out + 2 * i);
            out[2 * i]     += lp * cl * fade;
            out[2 * i + 1] += lp * cr * fade;
            cl += stepL; cr += stepR;
            rp += rate;
            if (rp >= (double)slen) {
                if (p.loop) {
                    rp = std::fmod(rp, (double)slen);
                } else {
                    v.stopping = true;
                    if (v.fadeStep <= 0.0f)
                        v.fadeStep = 1.0f / float(sampleRate_ * 0.005);
                    rp = (double)(slen - 1);
                }
            }
        }

        v.readPos = rp;
        v.lpState = lp;
        if (done) {
            v.active = false; v.fade = 0.0f; v.lastL = v.lastR = 0.0f;
            freeScratch_.push_back((int)vi);
        } else {
            v.fade = fade; v.lastL = cl; v.lastR = cr;
        }
    }

    for (int idx : freeScratch_) freeList_.push_back(idx);

    if (acOn) ac_.finishBlock(out, frames);                        // [ac] late reverb

    for (int i = 0; i < frames * 2; ++i) out[i] = std::tanh(out[i]); // soft limit
}


void Engine::renderPublic(float* out, int frames) {
    std::unique_lock<std::mutex> lk(mutex_, std::try_to_lock);
    if (!lk.owns_lock()) {
        std::lock_guard<std::mutex> lb(lastBufMutex_);
        int n = std::min<int>(frames * 2, (int)lastBlock_.size());
        if (n > 0) std::memcpy(out, lastBlock_.data(), n * sizeof(float));
        if (frames * 2 > n) std::memset(out + n, 0, (frames * 2 - n) * sizeof(float));
        return;
    }
    renderMix(out, frames);
    {
        std::lock_guard<std::mutex> lb(lastBufMutex_);
        lastBlock_.assign(out, out + frames * 2);
    }
}

#if defined(__APPLE__)
OSStatus p3d_auRenderCB(void* refCon, AudioUnitRenderActionFlags* flags,
                        const AudioTimeStamp* ts, UInt32 bus,
                        UInt32 frames, AudioBufferList* abl) {
    (void)flags; (void)ts; (void)bus;
    Engine* e = (Engine*)refCon;
    if (abl->mNumberBuffers > 0 && abl->mBuffers[0].mData)
        e->renderPublic((float*)abl->mBuffers[0].mData, (int)frames);
    return noErr;
}
#endif

// ------------------------------------------------------------ ALSA thread ---
#if defined(__linux__)
void Engine::alsaLoop() {
    snd_pcm_t* pcm = (snd_pcm_t*)device_;
    std::vector<float> fbuf(blockSize_ * 2);
    std::vector<std::int16_t> ibuf(blockSize_ * 2);

    while (running_) {
        renderPublic(fbuf.data(), blockSize_);
        for (int i = 0; i < blockSize_ * 2; ++i) {
            float s = clampf(fbuf[i], -1.0f, 1.0f);
            ibuf[i] = (std::int16_t)lrintf(s * 32767.0f);
        }
        snd_pcm_sframes_t w = snd_pcm_writei(pcm, ibuf.data(),
                                             (snd_pcm_uframes_t)blockSize_);
        if (w < 0) {
            if (snd_pcm_recover(pcm, (int)w, 1) < 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        if (w < blockSize_)
            snd_pcm_writei(pcm, ibuf.data() + w * 2,
                           (snd_pcm_uframes_t)(blockSize_ - w));
    }
}
#else
void Engine::alsaLoop() {}
#endif

#if defined(_WIN32)
void Engine::wasapiLoop() {
    IAudioClient* pAC = (IAudioClient*)winAudioClient_;
    IAudioRenderClient* pRC = (IAudioRenderClient*)winRenderClient_;
    HANDLE hEv = (HANDLE)winEvent_;

    std::vector<float> tmpBuf;
    if (!winIsFloat_) tmpBuf.resize(winBufFrames_ * 2);

    UINT32 numFramesPadding = 0;
    pAC->GetCurrentPadding(&numFramesPadding);
    UINT32 numFramesAvailable = winBufFrames_ - numFramesPadding;
    if (numFramesAvailable > 0) {
        BYTE* pData;
        if (SUCCEEDED(pRC->GetBuffer(numFramesAvailable, &pData))) {
            if (winIsFloat_) renderPublic((float*)pData, numFramesAvailable);
            else {
                renderPublic(tmpBuf.data(), numFramesAvailable);
                short* pShort = (short*)pData;
                for (UINT32 i = 0; i < numFramesAvailable * 2; ++i) {
                    float v = tmpBuf[i];
                    if (v > 1.0f) v = 1.0f; if (v < -1.0f) v = -1.0f;
                    pShort[i] = (short)(v * 32767.0f);
                }
            }
            pRC->ReleaseBuffer(numFramesAvailable, 0);
        }
    }

    while (running_) {
        DWORD waitResult = WaitForSingleObject(hEv, 2000);
        if (!running_) break;
        if (waitResult != WAIT_OBJECT_0) continue;

        pAC->GetCurrentPadding(&numFramesPadding);
        numFramesAvailable = winBufFrames_ - numFramesPadding;
        if (numFramesAvailable == 0) continue;

        BYTE* pData;
        if (SUCCEEDED(pRC->GetBuffer(numFramesAvailable, &pData))) {
            if (winIsFloat_) renderPublic((float*)pData, numFramesAvailable);
            else {
                renderPublic(tmpBuf.data(), numFramesAvailable);
                short* pShort = (short*)pData;
                for (UINT32 i = 0; i < numFramesAvailable * 2; ++i) {
                    float v = tmpBuf[i];
                    if (v > 1.0f) v = 1.0f; if (v < -1.0f) v = -1.0f;
                    pShort[i] = (short)(v * 32767.0f);
                }
            }
            pRC->ReleaseBuffer(numFramesAvailable, 0);
        }
    }
}
#endif

} // namespace p3d

#endif // P3D_AUDIO_IMPLEMENTATION

// ============================================================================
// ============================== DEMO PROGRAM ================================
// ============================================================================
// Any supported file orbits the listener (pan / attenuation / Doppler).
//   ./demo            synthesized tone
//   ./demo song.mid   built-in MIDI synth, positioned in 3D
//   ./demo track.mp3  (if built with -DP3D_WITH_MINIMP3)
#ifdef P3D_AUDIO_DEMO
#include <cstdio>
#include <chrono>
#include <thread>

// wall from p0->p1 (floor line), height h, optional centered doorway
static void wall(p3d::Engine& e, p3d::Vec3 p0, p3d::Vec3 p1, float h, int mat,
                 float doorW = 0, float doorH = 0) {
    using p3d::Vec3;
    Vec3 up(0, h, 0);
    if (doorW <= 0) { e.addAcousticQuad(p0, p1, p1+up, p0+up, mat); return; }
    Vec3 d = p1 - p0; float L = std::sqrt(d.x*d.x + d.z*d.z);
    Vec3 u = d * (1.0f/L);
    Vec3 a = p0 + u*((L-doorW)*0.5f), b = p0 + u*((L+doorW)*0.5f);
    Vec3 dh(0, doorH, 0);
    e.addAcousticQuad(p0, a, a+up, p0+up, mat);          // left of door
    e.addAcousticQuad(b, p1, p1+up, b+up, mat);          // right of door
    e.addAcousticQuad(a+dh, b+dh, b+up, a+up, mat);      // header
}

int main(int argc, char** argv) {
    p3d::Engine eng;
    if (!eng.init(48000, 256)) { std::fprintf(stderr, "audio init failed: %s\n", eng.lastError()); return 1; }

    // ---- scene: Room A [-5,5]x[0,4]x[-5,3], corridor x[-1,1] z[3,13], Hall B [-8,8]x[0,7]x[13,29]
    int plaster  = eng.addAcousticMaterial(p3d::ac::materials::plaster());
    int concrete = eng.addAcousticMaterial(p3d::ac::materials::concrete());
    int brick    = eng.addAcousticMaterial(p3d::ac::materials::brick());
    int curtain  = eng.addAcousticMaterial(p3d::ac::materials::curtain());
    using p3d::Vec3;
    // floors / ceilings
    eng.addAcousticQuad(Vec3(-5,0,-5),Vec3(5,0,-5),Vec3(5,0,3),Vec3(-5,0,3),plaster);
    eng.addAcousticQuad(Vec3(-5,4,-5),Vec3(-5,4,3),Vec3(5,4,3),Vec3(5,4,-5),plaster);
    eng.addAcousticQuad(Vec3(-1,0,3),Vec3(1,0,3),Vec3(1,0,13),Vec3(-1,0,13),concrete);
    eng.addAcousticQuad(Vec3(-1,2.5,3),Vec3(-1,2.5,13),Vec3(1,2.5,13),Vec3(1,2.5,3),concrete);
    eng.addAcousticQuad(Vec3(-8,0,13),Vec3(8,0,13),Vec3(8,0,29),Vec3(-8,0,29),brick);
    eng.addAcousticQuad(Vec3(-8,7,13),Vec3(-8,7,29),Vec3(8,7,29),Vec3(8,7,13),brick);
    // Room A walls (front wall has a doorway into the corridor)
    wall(eng, Vec3(-5,0,-5), Vec3(5,0,-5), 4, plaster);
    wall(eng, Vec3(-5,0,-5), Vec3(-5,0,3), 4, plaster);
    wall(eng, Vec3(5,0,-5),  Vec3(5,0,3),  4, plaster);
    wall(eng, Vec3(-5,0,3),  Vec3(5,0,3),  4, plaster, 2.0f, 2.2f);
    // corridor sides
    wall(eng, Vec3(-1,0,3), Vec3(-1,0,13), 2.5f, concrete);
    wall(eng, Vec3(1,0,3),  Vec3(1,0,13),  2.5f, concrete);
    // Hall B walls (front doorway, curtained back wall)
    wall(eng, Vec3(-8,0,13), Vec3(8,0,13), 7, brick, 2.0f, 2.2f);
    wall(eng, Vec3(-8,0,29), Vec3(8,0,29), 7, curtain);
    wall(eng, Vec3(-8,0,13), Vec3(-8,0,29), 7, brick);
    wall(eng, Vec3(8,0,13),  Vec3(8,0,29),  7, brick);   // east wall (source hides behind it)

    // a lush artistic zone in the middle of the hall
    p3d::ac::ReverbZone z; z.center = Vec3(0,1.8f,22); z.radius = 4; z.falloff = 3;
    z.params.rt60[0]=3.6f; z.params.rt60[1]=2.8f; z.params.rt60[2]=1.6f;
    z.params.preDelayMs=28; z.params.wet=1.0f;
    eng.addReverbZone(z);
    eng.setReflectionsGain(0.8f);
    eng.setAcousticsQuality(128, 5);

    // ---- sounds
    std::shared_ptr<p3d::Sound> snd;
    if (argc > 1) { std::string err; snd = eng.loadSound(argv[1], &err);
        if (!snd) { std::fprintf(stderr, "loadSound: %s\n", err.c_str()); return 1; } }
    else snd = eng.makeTone(220.0, 2.0, 0.6, false);

    p3d::SourceParams sp; sp.loop = true; sp.refDist = 1.5f; sp.maxDist = 40.0f; sp.rolloff = 1.0f;
    auto hA = eng.play(snd, Vec3(2, 1.2f, -2), sp);    // in Room A
    auto hB = eng.play(snd, Vec3(10, 1.5f, 21), sp);   // behind Hall B east wall (occluded)
    eng.setSourceReverbSend(hB, 1.2f);

    // ---- listener walkthrough
    struct WP { float t; Vec3 p; };
    WP path[] = { {0,Vec3(0,1.6f,-1)}, {6,Vec3(0,1.6f,-1)}, {8,Vec3(0,1.6f,3)},
                  {11,Vec3(0,1.4f,8)}, {14,Vec3(0,1.6f,13)}, {18,Vec3(0,1.8f,21)}, {26,Vec3(0,1.8f,21)} };
    Vec3 prev = path[0].p; double t = 0; const double total = 26.0;
    while (t < total) {
        Vec3 lp = path[0].p;
        for (int i = 0; i < 6; ++i) if (t >= path[i].t && t <= path[i+1].t) {
            float u = (float)((t - path[i].t) / (path[i+1].t - path[i].t));
            lp = path[i].p + (path[i+1].p - path[i].p) * u; break;
        }
        Vec3 dv = lp - prev;
        Vec3 fwd = (dv.x*dv.x+dv.y*dv.y+dv.z*dv.z) > 1e-8f ? p3d::normalize(dv) : Vec3(0,0,1);
        prev = lp;
        eng.setListener(lp, fwd, Vec3(0,1,0));
        if (t >= 12.0 && t < 12.05) eng.setAcousticMaterialTransmission(brick, 0.6f); // "open a window"
        if (std::fmod(t, 1.0) < 0.02) {
            auto st = eng.acousticsStats();
            std::printf("t=%4.1f  RT60mid=%.2fs wet=%.0f%% pre=%.0fms  srcB occluded=%s\n",
                t, st.rt60[1], st.wet*100, st.preDelayMs, (t<12?"yes":"partial"));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        t += 0.02;
    }
    eng.stop(hA, 0.4f); eng.stop(hB, 0.4f);
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    eng.shutdown();
    return 0;
}
#endif // P3D_AUDIO_DEMO