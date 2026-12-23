#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <string>

namespace frameflow {

// Blur implementation selected by --kernel. Each variant computes the same
// result by a different memory strategy, so timings are directly comparable.
enum class Variant {
    Naive,      // direct 2D convolution, every tap from global memory
    Separable,  // two 1D passes: 2K taps instead of K*K
    Shared,     // separable + shared-memory tiling with halo regions
    Fused,      // fused BGR->grayscale and horizontal blur, then shared vertical blur
    FusedSobel, // grayscale -> separable Gaussian -> Sobel in one kernel
};

const char* variant_name(Variant v);
const char* variant_description(Variant v);

// Returns false if `s` is not a known variant name.
bool parse_variant(const std::string& s, Variant& out);

// Accessors for the per-launch synchronization mode. Host translation units use
// these rather than touching the flag directly, so that main.cpp does not have
// to include <cuda_runtime.h> -- it is compiled by the host compiler, which has
// no CUDA include path. See cuda_check.h for what the mode actually changes.
void set_debug_sync(bool enabled);
bool debug_sync();
void set_block_shape(int x, int y);

// Per-frame GPU timings in milliseconds, from cudaEvent records. A host timer
// around an asynchronous launch would measure the launch call, not the kernel.
//
// CAVEAT: uploads and downloads are synchronous copies from pageable memory, so
// the GPU is idle when the post-upload event is recorded. kernel_ms therefore
// includes the first kernel's launch latency and slightly over-estimates pure
// compute.
struct FrameTimings {
    float upload_ms = 0.0f;
    float gray_ms = 0.0f;
    float blur_ms = 0.0f;
    float sobel_ms = 0.0f;
    float kernel_ms = 0.0f;    // gray + blur + sobel
    float download_ms = 0.0f;
    float gpu_total_ms = 0.0f; // upload + kernels + download

    void accumulate(const FrameTimings& t);
    void divide(double n);
};

// Owns every device allocation for the pipeline and reuses them across frames.
// Allocating per frame would put a cudaMalloc/cudaFree pair -- both implicitly
// synchronizing -- inside the measured loop and dominate the timings.
class GpuPipeline {
public:
    // ksize must be positive and odd. sigma <= 0 selects OpenCV's default
    // sigma-from-ksize rule so the two implementations still agree.
    GpuPipeline(int width, int height, int ksize, double sigma, Variant variant,
                bool pinned_host = false);
    ~GpuPipeline();

    GpuPipeline(const GpuPipeline&) = delete;
    GpuPipeline& operator=(const GpuPipeline&) = delete;

    // Uploads one BGR frame, runs grayscale -> blur -> Sobel entirely on the
    // device, and downloads the final edge map. `out` is resized to CV_8UC1.
    // No intermediate result returns to the host.
    void process(const cv::Mat& bgr, cv::Mat& out, FrameTimings& timings);

    // Copies an intermediate stage back to the host. For --save-frames and for
    // per-stage validation only; never called inside a timed loop.
    void download_grayscale(cv::Mat& out) const;
    void download_blurred(cv::Mat& out) const;

    int width() const { return width_; }
    int height() const { return height_; }
    int ksize() const { return ksize_; }
    double sigma() const { return sigma_; }
    Variant variant() const { return variant_; }

private:
    void free_all() noexcept;

    int width_ = 0;
    int height_ = 0;
    int ksize_ = 5;
    double sigma_ = 1.4;
    Variant variant_ = Variant::Naive;

    bool pinned_host_ = false;
    uint8_t* h_bgr_pinned_ = nullptr;
    uint8_t* h_edges_pinned_ = nullptr;

    uint8_t* d_bgr_ = nullptr;    // width*height*3
    uint8_t* d_gray_ = nullptr;   // width*height
    uint8_t* d_blur_ = nullptr;   // width*height
    uint8_t* d_edges_ = nullptr;  // width*height
    float* d_tmp_ = nullptr;      // width*height, separable intermediate

    // Filter weights are NOT stored per object: they live in __constant__
    // memory, which belongs to the module. This counter enforces that only one
    // pipeline is live at a time, so a second one cannot overwrite the first's
    // weights and silently make it compute the wrong filter.
    static int live_instances_;

    // Reused across frames; creating events per frame is a measurable cost.
    void* ev_[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

class DoubleBufferedPipeline {
public:
    DoubleBufferedPipeline(int width, int height, int ksize, double sigma, Variant variant);
    ~DoubleBufferedPipeline();
    DoubleBufferedPipeline(const DoubleBufferedPipeline&) = delete;
    int submit(const cv::Mat& bgr);
    void wait(int slot, cv::Mat& out);
    int width() const { return width_; }
    int height() const { return height_; }
private:
    struct Slot {
        uint8_t* h_in = nullptr;
        uint8_t* h_out = nullptr;
        uint8_t* d_bgr = nullptr;
        uint8_t* d_gray = nullptr;
        uint8_t* d_blur = nullptr;
        uint8_t* d_edges = nullptr;
        float* d_tmp = nullptr;
        void* stream = nullptr;
        void* done = nullptr;
        bool busy = false;
    };
    int width_, height_, ksize_;
    double sigma_;
    Variant variant_;
    int next_ = 0;
    Slot slots_[2];
    void release() noexcept;
};

}  // namespace frameflow
