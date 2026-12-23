#include "pipeline.h"

#include "cuda_check.h"
#include "kernels.cuh"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace frameflow {

namespace {

inline cudaEvent_t ev(void* p) { return static_cast<cudaEvent_t>(p); }

enum EventSlot { kStart = 0, kAfterUpload, kAfterGray, kAfterBlur, kAfterSobel, kEnd };

}  // namespace

void set_debug_sync(bool enabled) { g_debug_sync = enabled; }
bool debug_sync() { return g_debug_sync; }
void set_block_shape(int x, int y) { frameflow::set_kernel_block_shape(x, y); }

const char* variant_name(Variant v) {
    switch (v) {
        case Variant::Naive: return "naive";
        case Variant::Separable: return "separable";
        case Variant::Shared: return "shared";
        case Variant::Fused: return "fused";
        case Variant::FusedSobel: return "fused_sobel";
    }
    return "unknown";
}

const char* variant_description(Variant v) {
    switch (v) {
        case Variant::Naive:
            return "direct 2D convolution, all taps from global memory";
        case Variant::Separable:
            return "two 1D passes, 2K taps instead of K*K";
        case Variant::Shared:
            return "separable + shared-memory tiling with halo regions";
        case Variant::Fused:
            return "fused grayscale + horizontal blur, shared vertical pass";
        case Variant::FusedSobel:
            return "fused grayscale + blur + Sobel, no blur writeback";
    }
    return "unknown";
}

bool parse_variant(const std::string& s, Variant& out) {
    if (s == "naive") { out = Variant::Naive; return true; }
    if (s == "separable") { out = Variant::Separable; return true; }
    if (s == "shared") { out = Variant::Shared; return true; }
    if (s == "fused") { out = Variant::Fused; return true; }
    if (s == "fused_sobel") { out = Variant::FusedSobel; return true; }
    return false;
}

void FrameTimings::accumulate(const FrameTimings& t) {
    upload_ms += t.upload_ms;
    gray_ms += t.gray_ms;
    blur_ms += t.blur_ms;
    sobel_ms += t.sobel_ms;
    kernel_ms += t.kernel_ms;
    download_ms += t.download_ms;
    gpu_total_ms += t.gpu_total_ms;
}

void FrameTimings::divide(double n) {
    const float d = static_cast<float>(n);
    upload_ms /= d;
    gray_ms /= d;
    blur_ms /= d;
    sobel_ms /= d;
    kernel_ms /= d;
    download_ms /= d;
    gpu_total_ms /= d;
}

void GpuPipeline::free_all() noexcept {
    // Used both by the destructor and by the constructor's failure path, so it
    // must tolerate being called with a partially built object.
    if (d_bgr_) { cudaFree(d_bgr_); d_bgr_ = nullptr; }
    if (d_gray_) { cudaFree(d_gray_); d_gray_ = nullptr; }
    if (d_blur_) { cudaFree(d_blur_); d_blur_ = nullptr; }
    if (d_edges_) { cudaFree(d_edges_); d_edges_ = nullptr; }
    if (d_tmp_) { cudaFree(d_tmp_); d_tmp_ = nullptr; }
    if (h_bgr_pinned_) { cudaFreeHost(h_bgr_pinned_); h_bgr_pinned_ = nullptr; }
    if (h_edges_pinned_) { cudaFreeHost(h_edges_pinned_); h_edges_pinned_ = nullptr; }
    for (auto& e : ev_) {
        if (e) { cudaEventDestroy(ev(e)); e = nullptr; }
    }
}

// Filter weights live in __constant__ memory, which belongs to the module
// rather than to any object. A second live pipeline with a different ksize or
// sigma would overwrite the first one's weights, and the first would then
// silently produce results for the wrong filter. Constructing two is refused
// rather than left as an undocumented rule.
int GpuPipeline::live_instances_ = 0;

GpuPipeline::GpuPipeline(int width, int height, int ksize, double sigma, Variant variant,
                         bool pinned_host)
    : width_(width), height_(height), ksize_(ksize), sigma_(sigma), variant_(variant),
      pinned_host_(pinned_host) {
    if (live_instances_ > 0) {
        throw std::runtime_error("only one GpuPipeline may exist at a time: filter "
                                 "weights are held in __constant__ memory, which is "
                                 "shared by the whole module");
    }
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("GpuPipeline requires a positive frame size");
    }
    if (ksize <= 0 || ksize % 2 == 0) {
        throw std::runtime_error("--ksize must be positive and odd, got " +
                                 std::to_string(ksize));
    }
    if (ksize > 31) {
        throw std::runtime_error("--ksize above 31 is not supported");
    }

    // Everything after this point can throw. If it does, the destructor will
    // NOT run -- the object never finished constructing -- so any allocation
    // already made would leak with no handle left to free it. Catching here and
    // releasing before rethrowing is what makes partial construction safe.
    try {
        const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        CUDA_CHECK(cudaMalloc(&d_bgr_, pixels * 3));
        CUDA_CHECK(cudaMalloc(&d_gray_, pixels));
        CUDA_CHECK(cudaMalloc(&d_blur_, pixels));
        CUDA_CHECK(cudaMalloc(&d_edges_, pixels));

        // The separable intermediate is float rather than uint8 so the two
        // 1D passes do not quantize twice. See kernels.cuh for the trade-off.
        CUDA_CHECK(cudaMalloc(&d_tmp_, pixels * sizeof(float)));

        if (pinned_host_) {
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_bgr_pinned_), pixels * 3));
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_edges_pinned_), pixels));
        }

        // Weights go to __constant__ memory, which is a single per-module
        // resource -- see the live-instance guard above.
        upload_filter_weights(gaussian_kernel_1d(ksize, sigma),
                              gaussian_kernel_2d(ksize, sigma));

        for (auto& slot : ev_) {
            cudaEvent_t e = nullptr;
            CUDA_CHECK(cudaEventCreate(&e));
            slot = e;  // stored immediately, so a later failure can still free it
        }
    } catch (...) {
        free_all();
        throw;
    }

    // Incremented last: a pipeline that failed to construct never ran its
    // destructor, so counting it earlier would leak the slot permanently.
    ++live_instances_;
}

GpuPipeline::~GpuPipeline() {
    free_all();
    if (live_instances_ > 0) --live_instances_;
}

void GpuPipeline::process(const cv::Mat& bgr, cv::Mat& out, FrameTimings& timings) {
    if (bgr.empty()) throw std::runtime_error("GpuPipeline::process got an empty frame");
    if (bgr.type() != CV_8UC3) {
        throw std::runtime_error("GpuPipeline::process expects CV_8UC3 (8-bit BGR)");
    }
    if (bgr.cols != width_ || bgr.rows != height_) {
        throw std::runtime_error("frame size changed mid-stream; device buffers are "
                                 "sized once at construction");
    }

    out.create(height_, width_, CV_8UC1);
    const size_t row_bytes = static_cast<size_t>(width_) * 3;
    const size_t edge_bytes = static_cast<size_t>(width_);
    if (pinned_host_) {
        for (int y = 0; y < height_; ++y) {
            std::memcpy(h_bgr_pinned_ + static_cast<size_t>(y) * row_bytes,
                        bgr.ptr<uint8_t>(y), row_bytes);
        }
    }

    CUDA_CHECK(cudaEventRecord(ev(ev_[kStart])));

    // cudaMemcpy2D, not cudaMemcpy: a cv::Mat may pad each row, so bgr.step can
    // exceed width*3. Copying linearly would shear the image whenever padding
    // is present. Device buffers are tightly packed.
    CUDA_CHECK(cudaMemcpy2D(d_bgr_, static_cast<size_t>(width_) * 3,
                            pinned_host_ ? h_bgr_pinned_ : bgr.data,
                            pinned_host_ ? row_bytes : bgr.step,
                            row_bytes, static_cast<size_t>(height_),
                            cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(ev(ev_[kAfterUpload])));

    // Three kernels, no host round-trip between them: grayscale writes d_gray_,
    // blur reads it and writes d_blur_, Sobel reads that and writes d_edges_.
    if (variant_ == Variant::Fused) {
        // Fused path intentionally has no d_gray write/read. It still records
        // the stage boundary for comparable timing output.
        launch_fused_gray_horizontal(d_bgr_, d_gray_, d_tmp_, ksize_, width_, height_, /*stream=*/0);
    } else {
        launch_bgr_to_grayscale(d_bgr_, d_gray_, width_, height_, /*stream=*/0);
    }
    CUDA_CHECK(cudaEventRecord(ev(ev_[kAfterGray])));

    switch (variant_) {
        case Variant::Naive:
            launch_gaussian_blur_naive(d_gray_, d_blur_, ksize_, width_, height_,
                                       /*stream=*/0);
            break;
        case Variant::Separable:
            launch_gaussian_blur_separable(d_gray_, d_tmp_, d_blur_, ksize_,
                                           width_, height_, /*stream=*/0);
            break;
        case Variant::Shared:
            launch_gaussian_blur_shared(d_gray_, d_tmp_, d_blur_, ksize_,
                                        width_, height_, /*stream=*/0);
            break;
        case Variant::Fused:
            // The fused kernel already produced the horizontal intermediate;
            // only the shared vertical pass remains.
            launch_gaussian_blur_vertical_shared(d_tmp_, d_blur_, ksize_,
                                                 width_, height_, /*stream=*/0);
            break;
    }
    CUDA_CHECK(cudaEventRecord(ev(ev_[kAfterBlur])));

    // Sobel is tiled only in the 'shared' variant. Per-stage timings are
    // reported separately, so pairing both changes under one variant name does
    // not hide which stage the improvement came from.
    if (variant_ == Variant::Shared) {
        launch_sobel_shared(d_blur_, d_edges_, width_, height_, /*stream=*/0);
    } else {
        launch_sobel_naive(d_blur_, d_edges_, width_, height_, /*stream=*/0);
    }
    CUDA_CHECK(cudaEventRecord(ev(ev_[kAfterSobel])));

    CUDA_CHECK(cudaMemcpy2D(pinned_host_ ? h_edges_pinned_ : out.data,
                            pinned_host_ ? edge_bytes : out.step,
                            d_edges_, edge_bytes,
                            edge_bytes, static_cast<size_t>(height_),
                            cudaMemcpyDeviceToHost));
    if (pinned_host_) {
        for (int y = 0; y < height_; ++y) {
            std::memcpy(out.ptr<uint8_t>(y), h_edges_pinned_ + static_cast<size_t>(y) * edge_bytes,
                        edge_bytes);
        }
    }

    CUDA_CHECK(cudaEventRecord(ev(ev_[kEnd])));
    CUDA_CHECK(cudaEventSynchronize(ev(ev_[kEnd])));

    auto span = [&](EventSlot a, EventSlot b) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(ev_[a]), ev(ev_[b])));
        return ms;
    };

    timings.upload_ms = span(kStart, kAfterUpload);
    timings.gray_ms = span(kAfterUpload, kAfterGray);
    timings.blur_ms = span(kAfterGray, kAfterBlur);
    timings.sobel_ms = span(kAfterBlur, kAfterSobel);
    timings.kernel_ms = span(kAfterUpload, kAfterSobel);
    timings.download_ms = span(kAfterSobel, kEnd);
    timings.gpu_total_ms = span(kStart, kEnd);
}

void GpuPipeline::download_grayscale(cv::Mat& out) const {
    out.create(height_, width_, CV_8UC1);
    CUDA_CHECK(cudaMemcpy2D(out.data, out.step, d_gray_, static_cast<size_t>(width_),
                            static_cast<size_t>(width_), static_cast<size_t>(height_),
                            cudaMemcpyDeviceToHost));
}

void GpuPipeline::download_blurred(cv::Mat& out) const {
    out.create(height_, width_, CV_8UC1);
    CUDA_CHECK(cudaMemcpy2D(out.data, out.step, d_blur_, static_cast<size_t>(width_),
                            static_cast<size_t>(width_), static_cast<size_t>(height_),
                            cudaMemcpyDeviceToHost));
}

DoubleBufferedPipeline::DoubleBufferedPipeline(int width, int height, int ksize,
                                               double sigma, Variant variant)
    : width_(width), height_(height), ksize_(ksize), sigma_(sigma), variant_(variant) {
    if (width <= 0 || height <= 0) throw std::runtime_error("invalid double-buffer size");
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    try {
        upload_filter_weights(gaussian_kernel_1d(ksize, sigma), gaussian_kernel_2d(ksize, sigma));
        for (auto& s : slots_) {
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_in), pixels * 3));
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_out), pixels));
            CUDA_CHECK(cudaMalloc(&s.d_bgr, pixels * 3));
            CUDA_CHECK(cudaMalloc(&s.d_gray, pixels));
            CUDA_CHECK(cudaMalloc(&s.d_blur, pixels));
            CUDA_CHECK(cudaMalloc(&s.d_edges, pixels));
            CUDA_CHECK(cudaMalloc(&s.d_tmp, pixels * sizeof(float)));
            cudaStream_t stream = nullptr;
            cudaEvent_t done = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            s.stream = stream;
            s.done = done;
        }
    } catch (...) { release(); throw; }
}

DoubleBufferedPipeline::~DoubleBufferedPipeline() { release(); }

void DoubleBufferedPipeline::release() noexcept {
    for (auto& s : slots_) {
        if (s.stream) cudaStreamSynchronize(static_cast<cudaStream_t>(s.stream));
        if (s.done) cudaEventDestroy(static_cast<cudaEvent_t>(s.done));
        if (s.stream) cudaStreamDestroy(static_cast<cudaStream_t>(s.stream));
        if (s.d_bgr) cudaFree(s.d_bgr); if (s.d_gray) cudaFree(s.d_gray);
        if (s.d_blur) cudaFree(s.d_blur); if (s.d_edges) cudaFree(s.d_edges);
        if (s.d_tmp) cudaFree(s.d_tmp);
        if (s.h_in) cudaFreeHost(s.h_in); if (s.h_out) cudaFreeHost(s.h_out);
        s = Slot{};
    }
}

int DoubleBufferedPipeline::submit(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.cols != width_ || bgr.rows != height_)
        throw std::runtime_error("DoubleBufferedPipeline frame shape/type mismatch");
    Slot& s = slots_[next_];
    if (s.busy) throw std::runtime_error("double-buffer slot is still busy");
    const size_t in_row = static_cast<size_t>(width_) * 3;
    const size_t out_row = static_cast<size_t>(width_);
    for (int y = 0; y < height_; ++y)
        std::memcpy(s.h_in + static_cast<size_t>(y) * in_row, bgr.ptr<uint8_t>(y), in_row);
    cudaStream_t stream = static_cast<cudaStream_t>(s.stream);
    CUDA_CHECK(cudaMemcpyAsync(s.d_bgr, s.h_in, in_row * height_, cudaMemcpyHostToDevice, stream));
    launch_bgr_to_grayscale(s.d_bgr, s.d_gray, width_, height_, stream);
    if (variant_ == Variant::Naive)
        launch_gaussian_blur_naive(s.d_gray, s.d_blur, ksize_, width_, height_, stream);
    else if (variant_ == Variant::Separable)
        launch_gaussian_blur_separable(s.d_gray, s.d_tmp, s.d_blur, ksize_, width_, height_, stream);
    else
        launch_gaussian_blur_shared(s.d_gray, s.d_tmp, s.d_blur, ksize_, width_, height_, stream);
    launch_sobel_naive(s.d_blur, s.d_edges, width_, height_, stream);
    CUDA_CHECK(cudaMemcpyAsync(s.h_out, s.d_edges, out_row * height_, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(s.done), stream));
    s.busy = true;
    const int submitted = next_;
    next_ = (next_ + 1) % 2;
    return submitted;
}

void DoubleBufferedPipeline::wait(int slot, cv::Mat& out) {
    if (slot < 0 || slot >= 2) throw std::runtime_error("invalid double-buffer slot");
    Slot& s = slots_[slot];
    if (!s.busy) throw std::runtime_error("double-buffer slot is not busy");
    CUDA_CHECK(cudaEventSynchronize(static_cast<cudaEvent_t>(s.done)));
    out.create(height_, width_, CV_8UC1);
    const size_t row = static_cast<size_t>(width_);
    for (int y = 0; y < height_; ++y)
        std::memcpy(out.ptr<uint8_t>(y), s.h_out + static_cast<size_t>(y) * row, row);
    s.busy = false;
}

}  // namespace frameflow
