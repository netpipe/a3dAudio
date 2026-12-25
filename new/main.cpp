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

        float g = att * p.gain * masterGain_ * rearGain;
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

int main(int argc, char** argv) {
    p3d::Engine eng;
    if (!eng.init(48000, 256)) {
        std::fprintf(stderr, "audio init failed: %s\n", eng.lastError());
        return 1;
    }

    std::shared_ptr<p3d::Sound> snd;
    if (argc > 1) {
        std::string err;
        snd = eng.loadSound(argv[1], &err);
        if (!snd) { std::fprintf(stderr, "loadSound: %s\n", err.c_str()); return 1; }
        std::printf("loaded '%s' (%.2fs @ %d Hz)\n", argv[1], snd->duration(), snd->sampleRate);
    } else {
        snd = eng.makeTone(523.25, 0.5, 0.55, false);
        std::printf("no file given, using synthesized tone\n"
                    "usage: %s <file.wav|mid|mp3|ogg>\n", argv[0]);
    }

    eng.setListener(p3d::Vec3(0, 0, 0), p3d::Vec3(0, 0, -1), p3d::Vec3(0, 1, 0));

    p3d::SourceParams sp;
    sp.loop    = snd->duration() < 4.0;    // loop short clips only
    sp.refDist = 1.5f;
    sp.maxDist = 30.0f;
    sp.rolloff = 1.0f;

    const p3d::Vec3 center(0, 0, -3);
    const float radius = 3.5f, omega = 2.5f;
    auto h = eng.play(snd, center + p3d::Vec3(radius, 0, 0), sp);
    if (!h) { std::fprintf(stderr, "play failed\n"); return 1; }

    const double totalSec = std::min(12.0, (double)snd->duration() + 1.0);
    std::printf("orbiting source for %.0f s\n", totalSec);
    double t = 0, lastPrint = -1;
    while (t < totalSec) {
        double a = omega * t;
        p3d::Vec3 pos = center + p3d::Vec3(radius * std::cos(a), 0, radius * std::sin(a));
        p3d::Vec3 vel(-radius * omega * std::sin(a), 0, radius * omega * std::cos(a));
        eng.setPosition(h, pos);
        eng.setVelocity(h, vel);
        if ((int)t != (int)lastPrint) {
            std::printf("t=%4.1fs  dist=%5.2f m\n", t, p3d::length(pos));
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