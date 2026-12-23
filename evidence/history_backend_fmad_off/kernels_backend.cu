
__device__ __forceinline__ int reflect101(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

__device__ __forceinline__ unsigned char to_u8(float v) {
    float r = rintf(v);
    if (r < 0.0f) r = 0.0f;
    if (r > 255.0f) r = 255.0f;
    return (unsigned char)r;
}

// ===== 固定 C 前端（逐字复用 abc_experiment.py）============================
extern "C" __global__ void k_fused_gray_horizontal_shared(
        const unsigned char* bgr, unsigned char* gray_dst, float* dst,
        const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;
    int tileW = blockDim.x + 2 * radius;
    int x0 = blockIdx.x * blockDim.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < h) {
        int row = y * w;
        for (int i = threadIdx.x; i < tileW; i += blockDim.x) {
            int sx = reflect101(x0 - radius + i, w);
            int s = (row + sx) * 3;
            float gf = 0.114f * (float)bgr[s] + 0.587f * (float)bgr[s+1]
                     + 0.299f * (float)bgr[s+2];
            tile[threadIdx.y * tileW + i] = (float)to_u8(gf);
        }
    }
    __syncthreads();
    int x = x0 + threadIdx.x;
    if (x >= w || y >= h) return;
    int base = threadIdx.y * tileW + threadIdx.x;
    gray_dst[y * w + x] = (unsigned char)tile[base + radius];
    float acc = 0.0f;
    for (int k = 0; k < ksize; ++k)
        acc += weights[k] * tile[base + k];
    dst[y * w + x] = acc;
}

// ===== A 基线：原垂直共享高斯（逐字复用）==================================
extern "C" __global__ void k_vertical_shared(const float* src,
        unsigned char* dst, const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;
    int tileH = blockDim.y + 2 * radius;
    int y0 = blockIdx.y * blockDim.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < w) {
        for (int j = threadIdx.y; j < tileH; j += blockDim.y) {
            int sy = reflect101(y0 - radius + j, h);
            tile[j * blockDim.x + threadIdx.x] = src[sy * w + x];
        }
    }
    __syncthreads();
    int y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int k = 0; k < ksize; ++k)
        acc += weights[k] * tile[(threadIdx.y + k) * blockDim.x + threadIdx.x];
    dst[y * w + x] = to_u8(acc);
}

// ===== A 基线：原 naive Sobel（逐字复用）==================================
extern "C" __global__ void k_sobel_naive(const unsigned char* src,
        unsigned char* dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float kx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    float ky[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};
    float gx = 0.0f, gy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int sy = reflect101(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            int sx = reflect101(x + dx, w);
            float v = (float)src[sy * w + sx];
            gx += kx[dy+1][dx+1] * v;
            gy += ky[dy+1][dx+1] * v;
        }
    }
    dst[y * w + x] = to_u8(sqrtf(gx * gx + gy * gy));
}

// ===== V：每线程两行、复用 6 个寄存器值 ====================================
// block 16x16，每个线程负责相邻两行 yA=y0+2*ty 与 yB=yA+1。
// 两次 5 抽头的窗口共 6 个不同抽头：一次性取到 6 个寄存器 v0..v5，
// accA = w0v0+w1v1+w2v2+w3v3+w4v4，accB = w0v1+w1v2+w2v3+w3v4+w4v5。
// 共享 tile 由 16 个 y 线程覆盖 32 行 + 上下各 2 行 halo（共 36 行）。
extern "C" __global__ void k_vertical_2row(const float* src,
        unsigned char* dst, const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;              // 2
    int tileH = 2 * blockDim.y + 2 * radius;   // 36
    int y0 = blockIdx.y * (2 * blockDim.y);    // 每块 32 行
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < w) {
        for (int j = threadIdx.y; j < tileH; j += blockDim.y) {
            int sy = reflect101(y0 - radius + j, h);
            tile[j * blockDim.x + threadIdx.x] = src[sy * w + x];
        }
    }
    __syncthreads();
    if (x >= w) return;
    int base = 2 * threadIdx.y;         // yA-2 对应的 tile 行
    float v0 = tile[(base + 0) * blockDim.x + threadIdx.x];
    float v1 = tile[(base + 1) * blockDim.x + threadIdx.x];
    float v2 = tile[(base + 2) * blockDim.x + threadIdx.x];
    float v3 = tile[(base + 3) * blockDim.x + threadIdx.x];
    float v4 = tile[(base + 4) * blockDim.x + threadIdx.x];
    float v5 = tile[(base + 5) * blockDim.x + threadIdx.x];
    float accA = weights[0]*v0 + weights[1]*v1 + weights[2]*v2
               + weights[3]*v3 + weights[4]*v4;
    float accB = weights[0]*v1 + weights[1]*v2 + weights[2]*v3
               + weights[3]*v4 + weights[4]*v5;
    int yA = y0 + 2 * threadIdx.y;
    int yB = yA + 1;
    if (yA < h) dst[yA * w + x] = to_u8(accA);
    if (yB < h) dst[yB * w + x] = to_u8(accB);
}

// ===== S：Sobel 核内直读 + reflect101 =====================================
// 不用 3x3 局部数组、不用内层循环；8 个邻域直接读，系数内联。
// 累加顺序与 naive 完全一致（dy 外、dx 内），故 uint8 结果逐位一致。
extern "C" __global__ void k_sobel_direct(const unsigned char* src,
        unsigned char* dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int xm = reflect101(x - 1, w), xp = reflect101(x + 1, w);
    int ym = reflect101(y - 1, h), yp = reflect101(y + 1, h);
    float tl = (float)src[ym * w + xm], tc = (float)src[ym * w + x],
          tr = (float)src[ym * w + xp];
    float ml = (float)src[y  * w + xm],                       mr = (float)src[y  * w + xp];
    float bl = (float)src[yp * w + xm], bc = (float)src[yp * w + x],
          br = (float)src[yp * w + xp];
    float gx = -tl + tr - 2.0f * ml + 2.0f * mr - bl + br;
    float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
    dst[y * w + x] = to_u8(sqrtf(gx * gx + gy * gy));
}

// ===== F：vertical + Sobel 块内共享融合 ====================================
// 动态共享布局：[tmp_tile(float, TW*TH)] [blur_tile(uint8, BW*(BY+2))]
//   TW = BX+2, TH = BY+6  -> tmp 行 y0-3 .. y0+BY+2，列 x0-1 .. x0+BX
//   BW = BX+2            -> blur tile 行 y0-1 .. y0+BY，列 x0-1 .. x0+BX
// blur_tile 的每个元素 = to_u8(垂直 5 抽头)，先算好写共享，再 __syncthreads，
// Sobel 从 blur_tile 直读；halo 元素按 Xr=reflect(X)、Yr=reflect(Y) 计算，
// 因此 Sobel 的 reflect101 边界语义与基线完全一致（含 8bit 中间取整顺序）。
template<bool EMIT_BLUR>
__device__ __forceinline__ void fused_vs_core(
        const float* src, unsigned char* edges, unsigned char* blur_out,
        const float* weights, int w, int h) {
    extern __shared__ unsigned char smem[];
    const int BX = blockDim.x, BY = blockDim.y;
    const int TW = BX + 2;
    const int TH = BY + 6;
    const int BW = BX + 2;
    float* tt = (float*)smem;                       // 4 字节对齐
    unsigned char* bt = smem + TW * TH * sizeof(float);
    int x0 = blockIdx.x * BX;
    int y0 = blockIdx.y * BY;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * BX + tx;

    // 1) 载入 tmp tile（float，水平模糊结果），对 x/y 均 reflect101
    for (int p = tid; p < TW * TH; p += BX * BY) {
        int i = p % TW;
        int j = p / TW;
        int sx = reflect101(x0 - 1 + i, w);
        int sy = reflect101(y0 - 3 + j, h);
        tt[p] = src[sy * w + sx];
    }
    __syncthreads();   // tmp tile 必须由所有线程写完后才能被读取

    // 2) 计算 blur tile：对坐标 (X,Y) 先反射到 (Xr,Yr)，再做垂直 5 抽头 + to_u8
    for (int p = tid; p < BW * (BY + 2); p += BX * BY) {
        int i = p % BW;
        int j = p / BW;
        int X = x0 - 1 + i;
        int Y = y0 - 1 + j;
        int Xr = reflect101(X, w);
        int Yr = reflect101(Y, h);
        int col = Xr - (x0 - 1);
        // 部分块（w/h 非 16 倍数）中，超出图像的 halo 坐标 Xr/Yr 会反射到
        // 远离本 tile 的位置；这类 slot 不会被任何有效输出像素的 Sobel 读取，
        // 直接置 0 并跳过，避免越界访问共享内存。
        if (col < 0 || col >= TW) { bt[j * BW + i] = 0; continue; }
        float acc = 0.0f;
        bool ok = true;
        for (int k = 0; k < 5; ++k) {
            int Rr = reflect101(Yr + k - 2, h);
            int row = Rr - (y0 - 3);
            if (row < 0 || row >= TH) { ok = false; break; }
            acc += weights[k] * tt[row * TW + col];
        }
        bt[j * BW + i] = ok ? to_u8(acc) : 0;
    }
    __syncthreads();

    // 3) Sobel：从 blur tile 直读，累加顺序与 naive 一致
    int X = x0 + tx, Y = y0 + ty;
    if (X >= w || Y >= h) return;
    float gx = 0.0f, gy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int jj = ty + 1 + dy;
        for (int dx = -1; dx <= 1; ++dx) {
            int ii = tx + 1 + dx;
            float v = (float)bt[jj * BW + ii];
            float wx = (dy == 0) ? (float)(2 * dx) : (float)dx;
            float wy = (dx == 0) ? (float)(2 * dy) : (float)dy;
            gx += wx * v;
            gy += wy * v;
        }
    }
    edges[Y * w + X] = to_u8(sqrtf(gx * gx + gy * gy));
    if (EMIT_BLUR) {
        blur_out[Y * w + X] = bt[(ty + 1) * BW + (tx + 1)];
    }
}

// 计时核：edges-only（公平最终语义）
extern "C" __global__ void k_fused_vs(
        const float* src, unsigned char* edges, unsigned char* blur_out,
        const float* weights, int w, int h) {
    fused_vs_core<false>(src, edges, blur_out, weights, w, h);
}

// 校验核（不计时）：额外写出内部 blur uint8 中间量
extern "C" __global__ void k_fused_vs_dbg(
        const float* src, unsigned char* edges, unsigned char* blur_out,
        const float* weights, int w, int h) {
    fused_vs_core<true>(src, edges, blur_out, weights, w, h);
}
