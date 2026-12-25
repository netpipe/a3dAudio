// p3d_audio.cpp — single-file 3D positional audio library for macOS / Linux
// ============================================================================
//
// FEATURES
//   * Self-contained float32 stereo mixer on a background audio thread
//   * Backends: CoreAudio (AudioUnit) on macOS, ALSA on Linux
//   * 3D spatialization per source:
//       - clamped inverse-distance attenuation (refDist / maxDist / rolloff)
//       - equal-power stereo panning relative to listener orientation
//       - Doppler pitch shift (listener + source velocity)
//       - distance & rear low-pass (cheap air-absorption / front-back cue)
//       - per-block gain ramps and stop fades (click-free)
//   * WAV loader (PCM 8/16/24/32-bit, float32; any channel count -> mono)
//   * Tone / noise synth helpers for testing without assets
//
// BUILD THE DEMO
//   Linux:
//     g++ -std=c++11 -O2 p3d_audio.cpp -DP3D_AUDIO_IMPLEMENTATION \
//         -DP3D_AUDIO_DEMO -lasound -lpthread -o demo
//   macOS:
//     clang++ -std=c++11 -O2 p3d_audio.cpp -DP3D_AUDIO_IMPLEMENTATION \
//         -DP3D_AUDIO_DEMO -framework CoreAudio -framework AudioUnit \
//         -framework AudioToolbox -framework CoreFoundation -o demo
//
// USE AS A LIBRARY
//   Copy this file into your project and #define P3D_AUDIO_IMPLEMENTATION
//   in exactly one .cpp before including it.
//
//     p3d::Engine eng;
//     eng.init();                                     // open default device
//     auto snd = eng.loadWav("explosion.wav");
//     eng.setListener({0,0,0}, {0,0,-1}, {0,1,0});    // pos, forward, up
//     auto h = eng.play(snd, {2,0,-3});               // source in 3D
//     // per frame:
//     eng.setPosition(h, newPos); eng.setVelocity(h, newVel);
//
// NOTES / LIMITATIONS
//   * Basic pan + attenuation + Doppler model: no HRTF, no reverb.
//   * Multi-channel WAVs are downmixed to mono at load time.
//   * All public methods are thread-safe. The audio callback uses try_lock;
//     if the API thread briefly holds the lock it replays the last block.
//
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

    // assets ---------------------------------------------------------------
    std::shared_ptr<Sound> loadWav(const char* path, std::string* err = nullptr);
    std::shared_ptr<Sound> makeTone(double freqHz, double seconds,
                                    double gain = 0.5, bool fadeEdges = true);
    std::shared_ptr<Sound> makeNoise(double seconds, double gain = 0.3);

    // sources --------------------------------------------------------------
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

    // listener -------------------------------------------------------------
    void setListener(Vec3 position, Vec3 forward, Vec3 up);
    void setListenerVelocity(Vec3 v);

    // global settings --------------------------------------------------------
    void setMasterGain(float g);
    void setDopplerFactor(float f);      // 0 disables Doppler (default 1)
    void setSpeedOfSound(float mps);     // default 343.3 m/s

    // internal: called by the platform audio backend
    void renderPublic(float* interleavedStereoOut, int frames);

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
};

} // namespace p3d

// ============================================================================
// ============================== IMPLEMENTATION ==============================
// ============================================================================
#ifdef P3D_AUDIO_IMPLEMENTATION

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#if defined(__APPLE__)
  #include <AudioUnit/AudioUnit.h>
#elif defined(__linux__)
  #include <alsa/asoundlib.h>
#else
  #error "p3d_audio: unsupported platform (macOS or Linux required)"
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

#else // __linux__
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
#else
    running_ = false;
    if (worker_.joinable()) worker_.join();
    if (device_) { snd_pcm_close((snd_pcm_t*)device_); device_ = nullptr; }
#endif
    {
        std::lock_guard<std::mutex> lk(mutex_);
        voices_.clear(); freeList_.clear(); lastBlock_.clear();
    }
    initialized_ = false;
}

// ------------------------------------------------------------------ assets --

static std::uint16_t rd16(const std::uint8_t* p) {
    return std::uint16_t(p[0] | (p[1] << 8));
}
static std::uint32_t rd32(const std::uint8_t* p) {
    return std::uint32_t(p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24));
}

std::shared_ptr<Sound> Engine::loadWav(const char* path, std::string* errOut) {
    auto fail = [&](const char* m) -> std::shared_ptr<Sound> {
        err_ = m; if (errOut) *errOut = m; return nullptr;
    };

    FILE* f = std::fopen(path, "rb");
    if (!f) return fail("cannot open file");
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 44) { std::fclose(f); return fail("file too small for WAV"); }
    std::vector<std::uint8_t> buf((size_t)sz);
    if (std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f); return fail("read error");
    }
    std::fclose(f);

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

std::shared_ptr<Sound> Engine::makeTone(double freqHz, double seconds,
                                        double gain, bool fadeEdges) {
    if (freqHz <= 0) freqHz = 1;
    // quantize to whole cycles so looped playback is seamless
    double cycles = std::max(1.0, std::round(seconds * freqHz));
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

    for (size_t vi = 0; vi < voices_.size(); ++vi) {
        Voice& v = voices_[vi];
        if (!v.active || !v.sound) continue;
        const Sound& s = *v.sound;
        const int slen = (int)s.samples.size();
        if (slen == 0) { v.active = false; freeScratch_.push_back((int)vi); continue; }
        const SourceParams& p = v.params;

        float refD = p.refDist < 0.01f ? 0.01f : p.refDist;
        float maxD = p.maxDist < refD ? refD : p.maxDist;

        // --- geometry -------------------------------------------------------
        Vec3 dv = v.pos - listPos_;
        float dist = length(dv);
        Vec3 dir = dist > 1e-6f ? dv * (1.0f / dist) : Vec3(0, 0, 0);

        // --- clamped inverse-distance attenuation ---------------------------
        float cd = clampf(dist, refD, maxD);
        float att = refD / (refD + p.rolloff * (cd - refD));

        // --- equal-power pan over listener's right axis ----------------------
        float pan = clampf(dot(dir, right), -1.0f, 1.0f);
        float ang = (pan + 1.0f) * (kPi * 0.25f);
        float gL = std::cos(ang), gR = std::sin(ang);

        // --- slight rear attenuation (cheap front/back cue) ------------------
        float front = clampf(dot(dir, fwd), -1.0f, 1.0f);
        float rearGain = 0.7f + 0.3f * front;

        float g = att * p.gain * masterGain_ * rearGain;
        gL *= g; gR *= g;

        // --- Doppler ----------------------------------------------------------
        float shift = 1.0f;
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

        // --- distance + rear low-pass (air absorption) -----------------------
        float span = maxD - refD; if (span < 1e-3f) span = 1e-3f;
        float t = clampf((dist - refD) / span, 0.0f, 1.0f);
        float cutoff = 16000.0f + (500.0f - 16000.0f) * (t * t);
        cutoff *= (front < 0 ? 0.45f : 0.45f + 0.55f * front);
        float a = 1.0f - std::exp(-2.0f * kPi * cutoff / (float)sampleRate_);
        a = clampf(a, 0.001f, 1.0f);

        // --- per-block gain ramp (click-free movement) ------------------------
        float stepL = (gL - v.lastL) / (float)frames;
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
            lp += a * (x - lp);                          // one-pole low-pass
            out[2 * i]     += lp * cl * fade;
            out[2 * i + 1] += lp * cr * fade;
            cl += stepL; cr += stepR;
            rp += rate;
            if (rp >= (double)slen) {
                if (p.loop) {
                    rp = std::fmod(rp, (double)slen);
                } else {                                 // natural end: quick fade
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

    for (int i = 0; i < frames * 2; ++i) out[i] = std::tanh(out[i]); // soft limit
}

void Engine::renderPublic(float* out, int frames) {
    std::unique_lock<std::mutex> lk(mutex_, std::try_to_lock);
    if (!lk.owns_lock()) {
        // API thread holds the lock: replay the previous block instead of silence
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
// CoreAudio render callback — same linkage/scope as the forward declaration above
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
        if (w < blockSize_)   // finish a partial write
            snd_pcm_writei(pcm, ibuf.data() + w * 2,
                           (snd_pcm_uframes_t)(blockSize_ - w));
    }
}
#else
void Engine::alsaLoop() {}
#endif

} // namespace p3d

#endif // P3D_AUDIO_IMPLEMENTATION

// ============================================================================
// ============================== DEMO PROGRAM ================================
// ============================================================================
// A looping tone orbits the listener: panning, attenuation and Doppler.
// Optionally: ./demo my_sound.wav
#ifdef P3D_AUDIO_DEMO

#include <cstdio>

int main(int argc, char** argv) {
    p3d::Engine eng;
    if (!eng.init(48000, 256)) {
        std::fprintf(stderr, "audio init failed: %s\n", eng.lastError());
        return 1;
    }

    std::shared_ptr<p3d::Sound> snd;
    if (argc > 1) {
        std::string err;
        snd = eng.loadWav(argv[1], &err);
        if (!snd) { std::fprintf(stderr, "loadWav: %s\n", err.c_str()); return 1; }
        std::printf("loaded '%s' (%.2fs @ %d Hz)\n", argv[1], snd->duration(), snd->sampleRate);
    } else {
        snd = eng.makeTone(523.25, 0.5, 0.55, false);  // loop-friendly C5
        std::printf("no wav given, using synthesized tone (pass a .wav to use a file)\n");
    }

    // Listener at the origin, facing -Z, up +Y (right-handed, right = +X)
    eng.setListener(p3d::Vec3(0, 0, 0), p3d::Vec3(0, 0, -1), p3d::Vec3(0, 1, 0));

    p3d::SourceParams sp;
    sp.loop    = true;
    sp.refDist = 1.5f;
    sp.maxDist = 30.0f;
    sp.rolloff = 1.0f;

    // Orbit the source around a point in front of the listener.
    const p3d::Vec3 center(0, 0, -3);
    const float radius = 3.5f, omega = 2.5f;   // tangential speed ~8.75 m/s
    auto h = eng.play(snd, center + p3d::Vec3(radius, 0, 0), sp);
    if (!h) { std::fprintf(stderr, "play failed\n"); return 1; }

    std::printf("orbiting source for 12 s — listen for pan, attenuation, doppler\n");
    const double totalSec = 12.0;
    double t = 0, lastPrint = -1;
    while (t < totalSec) {
        double a = omega * t;
        p3d::Vec3 pos = center + p3d::Vec3(radius * std::cos(a), 0, radius * std::sin(a));
        p3d::Vec3 vel(-radius * omega * std::sin(a), 0, radius * omega * std::cos(a));
        eng.setPosition(h, pos);
        eng.setVelocity(h, vel);
        if ((int)t != (int)lastPrint) {
            std::printf("t=%4.1fs  dist=%5.2f m  active=%d\n",
                        t, p3d::length(pos), eng.activeSourceCount());
            lastPrint = t;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        t += 0.02;
    }

    eng.stop(h, 0.4);
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    eng.shutdown();
    std::printf("done.\n");
    return 0;
}
#endif // P3D_AUDIO_DEMO