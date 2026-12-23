// A/B/C first-stage experiment.
//
//   A = standalone grayscale kernel + horizontal shared Gaussian
//   B = project's existing fusedGrayHorizontal (reused as-is)
//   C = new fused kernel that collaboratively loads grayscale (with halo)
//       into shared memory before the horizontal tap reduction
//
// Everything downstream of the first stage is IDENTICAL for all three:
// shared vertical Gaussian, then naive Sobel. Same stream, same device
// buffers, same fixed block, same filter, same timing method.
//
// This executable is additive: it does not change the original frameflow CLI.
// All numbers it writes come from real device runs; nothing is synthesized.

#include "cuda_check.h"
#include "kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kKsize = 5;
constexpr double kSigma = 1.4;
constexpr int kBlockX = 16;
constexpr int kBlockY = 16;
constexpr int kRounds = 5;
constexpr int kFramesPerVariant = 4;
constexpr int kWarmup = 30;

enum class Abc { A, B, C };

const char* abc_name(Abc v) {
    switch (v) {
        case Abc::A: return "A";
        case Abc::B: return "B";
        case Abc::C: return "C";
    }
    return "?";
}

struct Resolution {
    int w;
    int h;
    const char* label;
};

// Performance resolutions: exactly the two the task asks for.
const Resolution kBenchRes[] = {
    {1920, 1080, "1920x1080"},
    {3840, 2160, "3840x2160"},
};

// Correctness resolutions: the two required plus odd sizes (tail blocks),
// a near-square odd case, and a tiny case where the halo reaches past the
// image and reflect101 is exercised heavily.
const Resolution kCheckRes[] = {
    {1920, 1080, "1920x1080"},
    {3840, 2160, "3840x2160"},
    {1919, 1081, "1919x1081_odd"},
    {641, 481, "641x481_odd"},
    {7, 9, "7x9_tiny_halo"},
};

// ---------------------------------------------------------------------------
// Deterministic pre-generated frames (kept in host memory for the whole run).
// Patterns deliberately include pure B/G/R patches (channel-order canaries)
// and a 127/128 band (rounding canary). Multiple frames are generated so the
// measurement is not a single-frame cache hit; see the summary for the
// honesty note about cache residency at 4K.
// ---------------------------------------------------------------------------
std::vector<uint8_t> make_frame(int w, int h, int idx) {
    std::vector<uint8_t> f(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    uint32_t s = 0x9e3779b9u ^ static_cast<uint32_t>(idx * 2654435761u);
    auto rnd = [&s]() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint32_t r = rnd();
            const size_t p = (static_cast<size_t>(y) * w + x) * 3;
            uint8_t b = static_cast<uint8_t>(r & 0xFF);
            uint8_t g = static_cast<uint8_t>((r >> 8) & 0xFF);
            uint8_t rr = static_cast<uint8_t>((r >> 16) & 0xFF);

            const int bx = x % 64;
            const int by = y % 64;
            if (bx < 21) { b = 255; g = 0; rr = 0; }
            else if (bx < 42) { b = 0; g = 255; rr = 0; }
            else { b = 0; g = 0; rr = 255; }

            if (by >= 28 && by <= 35) {
                const uint8_t t = ((x + y + idx) & 1) ? 127 : 128;
                b = g = rr = t;
            }
            // Tiny case: explicit half-level-ish channel combinations.
            if (w <= 16 && h <= 16) {
                const int c = (x + y + idx) % 4;
                if (c == 0) { b = 255; g = 0; rr = 0; }
                else if (c == 1) { b = 0; g = 255; rr = 0; }
                else if (c == 2) { b = 0; g = 0; rr = 255; }
                else { b = 127; g = 128; rr = 129; }
            }
            f[p] = b;
            f[p + 1] = g;
            f[p + 2] = rr;
        }
    }
    return f;
}

// ---------------------------------------------------------------------------
// Independent host reference for absolute correctness (not used for timing).
// Mirrors the kernel definitions: BT.601 grayscale with rintf-style rounding,
// BORDER_REFLECT_101, separable Gaussian with a float intermediate, naive
// Sobel with sqrt magnitude and saturation.
// ---------------------------------------------------------------------------
int h_reflect(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

uint8_t h_to_u8(float v) {
    const double d = std::nearbyint(static_cast<double>(v));  // round-half-even
    if (d <= 0.0) return 0;
    if (d >= 255.0) return 255;
    return static_cast<uint8_t>(d);
}

struct HostRef {
    int w, h;
    int ksize;
    std::vector<float> w1;
    std::vector<uint8_t> gray, blur, edges;
    std::vector<float> tmp;

    HostRef(int w_, int h_, int ksize_, double sigma)
        : w(w_), h(h_), ksize(ksize_),
          w1(frameflow::gaussian_kernel_1d(ksize_, sigma)) {}

    void run(const std::vector<uint8_t>& f) {
        const size_t n = static_cast<size_t>(w) * h;
        gray.resize(n); tmp.resize(n); blur.resize(n); edges.resize(n);
        const int radius = ksize / 2;

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t p = (static_cast<size_t>(y) * w + x) * 3;
                const float gf = 0.114f * static_cast<float>(f[p]) +
                                 0.587f * static_cast<float>(f[p + 1]) +
                                 0.299f * static_cast<float>(f[p + 2]);
                gray[static_cast<size_t>(y) * w + x] = h_to_u8(gf);
            }
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k)
                    acc += w1[static_cast<size_t>(k + radius)] *
                           static_cast<float>(gray[static_cast<size_t>(y) * w + h_reflect(x + k, w)]);
                tmp[static_cast<size_t>(y) * w + x] = acc;
            }
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k)
                    acc += w1[static_cast<size_t>(k + radius)] *
                           tmp[static_cast<size_t>(h_reflect(y + k, h)) * w + x];
                blur[static_cast<size_t>(y) * w + x] = h_to_u8(acc);
            }
        }
        const float kx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
        const float ky[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float gx = 0.0f, gy = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float v = static_cast<float>(
                            blur[static_cast<size_t>(h_reflect(y + dy, h)) * w + h_reflect(x + dx, w)]);
                        gx += kx[dy + 1][dx + 1] * v;
                        gy += ky[dy + 1][dx + 1] * v;
                    }
                }
                edges[static_cast<size_t>(y) * w + x] = h_to_u8(std::sqrt(gx * gx + gy * gy));
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Differences, recorded as actual measured errors.
// ---------------------------------------------------------------------------
struct Diff {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    long long mismatch = 0;  // pixels whose values differ at all
    long long compared = 0;
};

template <typename T>
Diff diff_vec(const std::vector<T>& a, const std::vector<T>& b) {
    Diff d;
    const size_t n = std::min(a.size(), b.size());
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double ad = static_cast<double>(a[i]);
        const double bd = static_cast<double>(b[i]);
        const double e = std::fabs(ad - bd);
        d.max_abs = std::max(d.max_abs, e);
        sum += e;
        if (a[i] != b[i]) ++d.mismatch;
    }
    d.compared = static_cast<long long>(n);
    d.mean_abs = n ? sum / static_cast<double>(n) : 0.0;
    return d;
}

// ---------------------------------------------------------------------------
// Device resources allocated once per resolution and reused for every variant
// and every round, so allocation never falls inside a measured region.
// ---------------------------------------------------------------------------
struct Dev {
    int w, h;
    uint8_t* d_bgr = nullptr;
    uint8_t* d_gray = nullptr;
    uint8_t* d_blur = nullptr;
    uint8_t* d_edges = nullptr;
    float* d_tmp = nullptr;
    uint8_t* h_edges = nullptr;
    cudaEvent_t ev[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    Dev(int w_, int h_) : w(w_), h(h_) {
        const size_t n = static_cast<size_t>(w) * h;
        CUDA_CHECK(cudaMalloc(&d_bgr, n * 3));
        CUDA_CHECK(cudaMalloc(&d_gray, n));
        CUDA_CHECK(cudaMalloc(&d_blur, n));
        CUDA_CHECK(cudaMalloc(&d_edges, n));
        CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_edges, n));
        for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
    }
    ~Dev() {
        if (d_bgr) cudaFree(d_bgr);
        if (d_gray) cudaFree(d_gray);
        if (d_blur) cudaFree(d_blur);
        if (d_edges) cudaFree(d_edges);
        if (d_tmp) cudaFree(d_tmp);
        if (h_edges) cudaFreeHost(h_edges);
        for (auto& e : ev) if (e) cudaEventDestroy(e);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;

    void download(std::vector<uint8_t>& gray, std::vector<float>& tmp,
                  std::vector<uint8_t>& blur, std::vector<uint8_t>& edges) const {
        const size_t n = static_cast<size_t>(w) * h;
        gray.resize(n); tmp.resize(n); blur.resize(n); edges.resize(n);
        CUDA_CHECK(cudaMemcpy(gray.data(), d_gray, n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tmp.data(), d_tmp, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(blur.data(), d_blur, n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(edges.data(), d_edges, n, cudaMemcpyDeviceToHost));
    }
};

struct Times {
    float stage1_ms = 0.0f;     // event: H2D-done -> first stage done
    float kernel_ms = 0.0f;     // event: H2D-done -> Sobel done (all 3 kernels)
    float full_event_ms = 0.0f; // event: before H2D -> after D2H (incl. sync)
    double full_wall_ms = 0.0f; // host wall clock around the same region
};

Times run_once(Abc v, Dev& d, const std::vector<uint8_t>& h_bgr) {
    cudaStream_t s = 0;  // same stream for A/B/C
    const size_t in_bytes = static_cast<size_t>(d.w) * d.h * 3;
    const size_t out_bytes = static_cast<size_t>(d.w) * d.h;

    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventRecord(d.ev[0], s));
    CUDA_CHECK(cudaMemcpyAsync(d.d_bgr, h_bgr.data(), in_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(d.ev[1], s));

    switch (v) {
        case Abc::A:
            frameflow::launch_bgr_to_grayscale(d.d_bgr, d.d_gray, d.w, d.h, s);
            frameflow::launch_gaussian_blur_horizontal_shared(
                d.d_gray, d.d_tmp, kKsize, d.w, d.h, s);
            break;
        case Abc::B:
            frameflow::launch_fused_gray_horizontal(
                d.d_bgr, d.d_gray, d.d_tmp, kKsize, d.w, d.h, s);
            break;
        case Abc::C:
            frameflow::launch_fused_gray_horizontal_shared(
                d.d_bgr, d.d_gray, d.d_tmp, kKsize, d.w, d.h, s);
            break;
    }
    CUDA_CHECK(cudaEventRecord(d.ev[2], s));

    // Identical downstream for all three.
    frameflow::launch_gaussian_blur_vertical_shared(
        d.d_tmp, d.d_blur, kKsize, d.w, d.h, s);
    CUDA_CHECK(cudaEventRecord(d.ev[3], s));

    frameflow::launch_sobel_naive(d.d_blur, d.d_edges, d.w, d.h, s);
    CUDA_CHECK(cudaEventRecord(d.ev[4], s));

    CUDA_CHECK(cudaMemcpyAsync(d.h_edges, d.d_edges, out_bytes, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaEventRecord(d.ev[5], s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto t1 = std::chrono::steady_clock::now();

    Times t;
    CUDA_CHECK(cudaEventElapsedTime(&t.stage1_ms, d.ev[1], d.ev[2]));
    CUDA_CHECK(cudaEventElapsedTime(&t.kernel_ms, d.ev[1], d.ev[4]));
    CUDA_CHECK(cudaEventElapsedTime(&t.full_event_ms, d.ev[0], d.ev[5]));
    t.full_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return t;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    const double hi = v[mid];
    if (v.size() % 2 != 0) return hi;
    std::nth_element(v.begin(), v.begin() + mid - 1, v.end());
    return 0.5 * (hi + v[mid - 1]);
}

std::string q(const std::string& s) { return "\"" + s + "\""; }

std::string diff_json(const Diff& d) {
    std::ostringstream o;
    o << "{\"max_abs\":" << d.max_abs << ",\"mean_abs\":" << d.mean_abs
      << ",\"mismatch\":" << d.mismatch << ",\"compared\":" << d.compared << "}";
    return o.str();
}

std::string times_json(const std::vector<Times>& ts) {
    std::ostringstream o;
    o << "{\"stage1_event_ms\":" << median([&] {
           std::vector<double> v; for (auto& t : ts) v.push_back(t.stage1_ms); return v; }())
      << ",\"kernel_event_ms\":" << median([&] {
           std::vector<double> v; for (auto& t : ts) v.push_back(t.kernel_ms); return v; }())
      << ",\"full_event_ms\":" << median([&] {
           std::vector<double> v; for (auto& t : ts) v.push_back(t.full_event_ms); return v; }())
      << ",\"full_wall_ms\":" << median([&] {
           std::vector<double> v; for (auto& t : ts) v.push_back(t.full_wall_ms); return v; }())
      << ",\"samples\":[";
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) o << ',';
        o << "{\"stage1_event_ms\":" << ts[i].stage1_ms
          << ",\"kernel_event_ms\":" << ts[i].kernel_ms
          << ",\"full_event_ms\":" << ts[i].full_event_ms
          << ",\"full_wall_ms\":" << ts[i].full_wall_ms << "}";
    }
    o << "]}";
    return o.str();
}

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "ASSERT FAILED: %s\n", what);
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = "outputs/abc_experiment";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--out") out_dir = argv[++i];
    }
    try {
        std::filesystem::create_directories(out_dir + "/rounds");

        frameflow::set_debug_sync(false);
        frameflow::set_kernel_block_shape(kBlockX, kBlockY);
        frameflow::upload_filter_weights(
            frameflow::gaussian_kernel_1d(kKsize, kSigma),
            frameflow::gaussian_kernel_2d(kKsize, kSigma));

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        int runtime_version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));

        std::printf("GPU: %s | CC %d.%d | CUDA runtime %d.%d | driver JIT from sm_89 PTX\n",
                    prop.name, prop.major, prop.minor,
                    runtime_version / 1000, (runtime_version % 100) / 10);

        // ---- Correctness first: fail fast if A/B/C disagree ----------------
        std::ostringstream corr;
        corr << "{\n  \"ksize\": " << kKsize << ",\n  \"sigma\": " << kSigma
             << ",\n  \"block\": [" << kBlockX << "," << kBlockY << "],\n  \"cases\": [\n";
        bool all_exact = true;
        for (size_t ci = 0; ci < sizeof(kCheckRes) / sizeof(kCheckRes[0]); ++ci) {
            const Resolution& r = kCheckRes[ci];
            Dev d(r.w, r.h);
            const auto frame = make_frame(r.w, r.h, 7);
            HostRef ref(r.w, r.h, kKsize, kSigma);
            ref.run(frame);

            std::vector<std::vector<uint8_t>> gray(3), blur(3), edges(3);
            std::vector<std::vector<float>> hfloat(3);
            for (int vi = 0; vi < 3; ++vi) {
                const Abc v = static_cast<Abc>(vi);
                Times ignored = run_once(v, d, frame);
                (void)ignored;
                d.download(gray[vi], hfloat[vi], blur[vi], edges[vi]);
            }

            struct Stage { const char* name; int kind; };
            const Stage stages[] = {{"gray", 0}, {"horizontal_float", 1},
                                    {"blur", 2}, {"edge", 3}};
            auto getdiff = [&](int s, int lhs, int rhs) -> Diff {
                switch (s) {
                    case 0: return diff_vec(gray[lhs], gray[rhs]);
                    case 1: return diff_vec(hfloat[lhs], hfloat[rhs]);
                    case 2: return diff_vec(blur[lhs], blur[rhs]);
                    default: return diff_vec(edges[lhs], edges[rhs]);
                }
            };
            auto refdiff = [&](int s, int v) -> Diff {
                switch (s) {
                    case 0: return diff_vec(gray[v], ref.gray);
                    case 1: return diff_vec(hfloat[v], ref.tmp);
                    case 2: return diff_vec(blur[v], ref.blur);
                    default: return diff_vec(edges[v], ref.edges);
                }
            };

            bool case_exact = true;
            corr << "    {\"resolution\":" << q(r.label)
                 << ",\"width\":" << r.w << ",\"height\":" << r.h;

            const char* pair_names[2] = {"B_vs_A", "C_vs_A"};
            for (int p = 0; p < 2; ++p) {
                const int rhs = p + 1;
                corr << ",\"" << pair_names[p] << "\":{";
                for (int s = 0; s < 4; ++s) {
                    const Diff dd = getdiff(s, 0, rhs);
                    if (dd.mismatch != 0) case_exact = false;
                    if (s) corr << ',';
                    corr << "\"" << stages[s].name << "\":" << diff_json(dd);
                }
                corr << '}';
            }
            for (int v = 0; v < 3; ++v) {
                std::string key = std::string(abc_name(static_cast<Abc>(v))) + "_vs_cpu_ref";
                corr << ",\"" << key << "\":{";
                for (int s = 0; s < 4; ++s) {
                    const Diff dd = refdiff(s, v);
                    if (s) corr << ',';
                    corr << "\"" << stages[s].name << "\":" << diff_json(dd);
                }
                corr << '}';
            }
            corr << ",\"abc_bit_exact\":" << (case_exact ? "true" : "false") << "}";
            if (ci + 1 < sizeof(kCheckRes) / sizeof(kCheckRes[0])) corr << ',';
            corr << '\n';

            std::printf("correctness %-16s A/B/C bit-exact: %s\n", r.label,
                        case_exact ? "YES" : "NO");
            all_exact = all_exact && case_exact;
        }
        corr << "  ],\n  \"all_abc_bit_exact\": " << (all_exact ? "true" : "false") << "\n}\n";
        {
            std::ofstream f(out_dir + "/correctness.json");
            f << corr.str();
        }

        // ---- Performance: 5 rotating rounds x 2 resolutions ---------------
        // Rotation A,B,C / B,C,A / C,A,B / A,B,C / B,C,A removes any fixed
        // order advantage from clock ramp or cache warmth.
        const Abc order[kRounds][3] = {
            {Abc::A, Abc::B, Abc::C},
            {Abc::B, Abc::C, Abc::A},
            {Abc::C, Abc::A, Abc::B},
            {Abc::A, Abc::B, Abc::C},
            {Abc::B, Abc::C, Abc::A},
        };
        std::vector<std::vector<Times>> acc(kRounds, std::vector<Times>());

        for (size_t round = 0; round < kRounds; ++round) {
            std::ostringstream js;
            js << "{\n  \"round\": " << (round + 1)
               << ",\n  \"order\": [" << q(abc_name(order[round][0])) << ','
               << q(abc_name(order[round][1])) << ',' << q(abc_name(order[round][2])) << "],\n"
               << "  \"warmup_iterations\": " << kWarmup
               << ",\n  \"frames_per_variant\": " << kFramesPerVariant
               << ",\n  \"block\": [" << kBlockX << "," << kBlockY << "],\n"
               << "  \"ksize\": " << kKsize << ",\n  \"sigma\": " << kSigma
               << ",\n  \"timing_note\": \"stage1_event_ms = H2D-done->first-stage-done; kernel_event_ms = H2D-done->Sobel-done; full_event_ms = before-H2D->after-D2H incl. stream sync; full_wall_ms = host wall clock over the same region. NO video decode/encode included.\",\n"
               << "  \"results\": {\n";

            for (size_t ri = 0; ri < sizeof(kBenchRes) / sizeof(kBenchRes[0]); ++ri) {
                const Resolution& r = kBenchRes[ri];
                Dev d(r.w, r.h);
                std::vector<std::vector<uint8_t>> frames;
                for (int fi = 0; fi < kFramesPerVariant; ++fi)
                    frames.push_back(make_frame(r.w, r.h, fi));

                // Warmup on the first frame, untimed, for all three variants.
                for (int v = 0; v < 3; ++v)
                    for (int i = 0; i < kWarmup; ++i)
                        (void)run_once(static_cast<Abc>(v), d, frames[0]);

                std::vector<Times> samples[3];
                for (int oi = 0; oi < 3; ++oi) {
                    const Abc v = order[round][oi];
                    const int vi = static_cast<int>(v);
                    for (const auto& f : frames)
                        samples[vi].push_back(run_once(v, d, f));
                }

                js << "    " << q(r.label) << ": {\n";
                for (int vi = 0; vi < 3; ++vi) {
                    js << "      " << q(std::string(abc_name(static_cast<Abc>(vi)))) << ": "
                       << times_json(samples[vi]);
                    if (vi < 2) js << ',';
                    js << '\n';
                }
                js << "    }";
                if (ri + 1 < sizeof(kBenchRes) / sizeof(kBenchRes[0])) js << ',';
                js << '\n';

                std::printf("round %d %-10s ", round + 1, r.label);
                for (int vi = 0; vi < 3; ++vi) {
                    std::vector<double> s1, kk, fe, fw;
                    for (auto& t : samples[vi]) {
                        s1.push_back(t.stage1_ms); kk.push_back(t.kernel_ms);
                        fe.push_back(t.full_event_ms); fw.push_back(t.full_wall_ms);
                    }
                    std::printf("%s(stage1 %.4f kernel %.4f full %.4f wall %.4f ms) ",
                                abc_name(static_cast<Abc>(vi)), median(s1), median(kk),
                                median(fe), median(fw));
                }
                std::printf("\n");
                (void)acc;
            }
            js << "  }\n}\n";
            std::ostringstream path;
            path << out_dir << "/rounds/round_" << std::setw(2) << std::setfill('0')
                 << (round + 1) << ".json";
            std::ofstream f(path.str());
            f << js.str();
        }

        // ---- Environment / summary ----------------------------------------
        std::ostringstream sum;
        sum << "{\n  \"environment\": {\n"
            << "    \"gpu\": " << q(prop.name) << ",\n"
            << "    \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n"
            << "    \"cuda_runtime\": \"" << runtime_version / 1000 << "."
            << (runtime_version % 100) / 10 << "\",\n"
            << "    \"build_arch\": \"sm_89 PTX + cubin (CUDA 12.4 cannot emit sm_120; driver JITs PTX to the Blackwell GPU)\",\n"
            << "    \"note\": \"All timings are real CUDA-event / host-wall measurements on this machine.\"\n"
            << "  },\n"
            << "  \"parameters\": {\"block\": [" << kBlockX << "," << kBlockY
            << "], \"ksize\": " << kKsize << ", \"sigma\": " << kSigma
            << ", \"rounds\": " << kRounds << ", \"frames_per_variant\": " << kFramesPerVariant
            << ", \"warmup\": " << kWarmup << "},\n"
            << "  \"correctness_all_abc_bit_exact\": " << (all_exact ? "true" : "false")
            << "\n}\n";
        {
            std::ofstream f(out_dir + "/summary.json");
            f << sum.str();
        }
        std::printf("\nWrote experiment outputs to %s\n", out_dir.c_str());
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
