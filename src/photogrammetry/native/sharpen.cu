// The inner loop of tie point sharpening (pipeline/refine.py) on the GPU.
// It does the same arithmetic as refine._align, one observation per thread.
// Positions are doubles so that results match the processor's to a tiny
// fraction of a pixel.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

#define MAX_PATTERN 441  // (2 * refine.HALF + 1) squared

__device__ float sample(const unsigned char* image, int width, int height, double x, double y) {
    // Pixel centres are at half numbers; outside the picture the edge repeats.
    double u = fmin(fmax(x - 0.5, 0.0), (double)(width - 1));
    double v = fmin(fmax(y - 0.5, 0.0), (double)(height - 1));
    int column = (int)u, row = (int)v;
    int right = min(column + 1, width - 1), below = min(row + 1, height - 1);
    float a = (float)(u - column), b = (float)(v - row);
    const unsigned char* top = image + (size_t)row * width;
    const unsigned char* bottom = image + (size_t)below * width;
    float upper = top[column] + a * (top[right] - (float)top[column]);
    float lower = bottom[column] + a * (bottom[right] - (float)bottom[column]);
    return upper + b * (lower - upper);
}

// Takes the mean off and returns the length of what is left.
__device__ float centre(float* values, int m) {
    float mean = 0;
    for (int k = 0; k < m; k++) mean += values[k];
    mean /= m;
    float square = 0;
    for (int k = 0; k < m; k++) {
        values[k] -= mean;
        square += values[k] * values[k];
    }
    return sqrtf(square);
}

// One step of Gauss-Newton for every observation.
__global__ void step_kernel(const unsigned char* image, int width, int height, int n, int m,
                            const float* patterns, const double* start, const double* shape,
                            const double* offsets, double furthest, double* shift, double* moved) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value[MAX_PATTERN], across[MAX_PATTERN], down[MAX_PATTERN];
    const double* s = shape + 4 * i;
    for (int k = 0; k < m; k++) {
        double ox = offsets[2 * k], oy = offsets[2 * k + 1];
        double x = start[2 * i] + s[0] * ox + s[1] * oy + shift[2 * i];
        double y = start[2 * i + 1] + s[2] * ox + s[3] * oy + shift[2 * i + 1];
        value[k] = sample(image, width, height, x, y);
        across[k] = sample(image, width, height, x + 0.5, y) - sample(image, width, height, x - 0.5, y);
        down[k] = sample(image, width, height, x, y + 0.5) - sample(image, width, height, x, y - 0.5);
    }
    float size = fmaxf(centre(value, m), 1e-6f);
    centre(across, m);
    centre(down, m);
    const float* pattern = patterns + (size_t)i * m;
    double hxx = 1e-9, hxy = 0, hyy = 1e-9, gx = 0, gy = 0;
    for (int k = 0; k < m; k++) {
        float ax = across[k] / size, ay = down[k] / size, off = value[k] / size - pattern[k];
        hxx += (double)(ax * ax);
        hxy += (double)(ax * ay);
        hyy += (double)(ay * ay);
        gx += (double)(ax * off);
        gy += (double)(ay * off);
    }
    double det = hxx * hyy - hxy * hxy;
    double dx = fmin(fmax(-(hyy * gx - hxy * gy) / det, -1.0), 1.0);
    double dy = fmin(fmax(-(hxx * gy - hxy * gx) / det, -1.0), 1.0);
    shift[2 * i] = fmin(fmax(shift[2 * i] + dx, -furthest), furthest);
    shift[2 * i + 1] = fmin(fmax(shift[2 * i + 1] + dy, -furthest), furthest);
    moved[i] = fmax(fabs(dx), fabs(dy));
}

// How alike the pattern and the picture are where each observation ended up.
__global__ void likeness_kernel(const unsigned char* image, int width, int height, int n, int m,
                                const float* patterns, const double* start, const double* shape,
                                const double* offsets, const double* shift, float* alike) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value[MAX_PATTERN];
    const double* s = shape + 4 * i;
    for (int k = 0; k < m; k++) {
        double ox = offsets[2 * k], oy = offsets[2 * k + 1];
        double x = start[2 * i] + s[0] * ox + s[1] * oy + shift[2 * i];
        double y = start[2 * i + 1] + s[2] * ox + s[3] * oy + shift[2 * i + 1];
        value[k] = sample(image, width, height, x, y);
    }
    float size = fmaxf(centre(value, m), 1e-6f);
    const float* pattern = patterns + (size_t)i * m;
    float sum = 0;
    for (int k = 0; k < m; k++) sum += value[k] / size * pattern[k];
    alike[i] = sum;
}

static char message[256] = "";

#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t status = (call);                                         \
        if (status != cudaSuccess) {                                         \
            snprintf(message, sizeof message, "%s", cudaGetErrorString(status)); \
            goto done;                                                       \
        }                                                                    \
    } while (0)

extern "C" __declspec(dllexport) const char* gpu_error() { return message; }

extern "C" __declspec(dllexport) int gpu_ready() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

// Returns 0, or 1 with the reason in gpu_error(). Not safe to call from two threads at once.
extern "C" __declspec(dllexport) int gpu_align(const unsigned char* image, int width, int height,
                                               int n, int m, const float* patterns,
                                               const double* start, const double* shape,
                                               const double* offsets, int iterations,
                                               double furthest, double still, double* shift,
                                               float* alike) {
    unsigned char* d_image = 0;
    float *d_patterns = 0, *d_alike = 0;
    double *d_start = 0, *d_shape = 0, *d_offsets = 0, *d_shift = 0, *d_moved = 0, *moved = 0;
    int result = 1;
    const int threads = 64, blocks = (n + threads - 1) / threads;
    if (m > MAX_PATTERN) {
        snprintf(message, sizeof message, "pattern too large");
        return 1;
    }
    CHECK(cudaMalloc(&d_image, (size_t)width * height));
    CHECK(cudaMalloc(&d_patterns, sizeof(float) * n * m));
    CHECK(cudaMalloc(&d_start, sizeof(double) * 2 * n));
    CHECK(cudaMalloc(&d_shape, sizeof(double) * 4 * n));
    CHECK(cudaMalloc(&d_offsets, sizeof(double) * 2 * m));
    CHECK(cudaMalloc(&d_shift, sizeof(double) * 2 * n));
    CHECK(cudaMalloc(&d_moved, sizeof(double) * n));
    CHECK(cudaMalloc(&d_alike, sizeof(float) * n));
    CHECK(cudaMemcpy(d_image, image, (size_t)width * height, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_patterns, patterns, sizeof(float) * n * m, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_start, start, sizeof(double) * 2 * n, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_shape, shape, sizeof(double) * 4 * n, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_offsets, offsets, sizeof(double) * 2 * m, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_shift, 0, sizeof(double) * 2 * n));
    moved = new double[n];
    for (int round = 0; round < iterations; round++) {
        step_kernel<<<blocks, threads>>>(d_image, width, height, n, m, d_patterns, d_start,
                                         d_shape, d_offsets, furthest, d_shift, d_moved);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(moved, d_moved, sizeof(double) * n, cudaMemcpyDeviceToHost));
        double largest = 0;
        for (int i = 0; i < n; i++) largest = fmax(largest, moved[i]);
        if (largest < still) break;
    }
    likeness_kernel<<<blocks, threads>>>(d_image, width, height, n, m, d_patterns, d_start,
                                         d_shape, d_offsets, d_shift, d_alike);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(shift, d_shift, sizeof(double) * 2 * n, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(alike, d_alike, sizeof(float) * n, cudaMemcpyDeviceToHost));
    result = 0;
done:
    delete[] moved;
    cudaFree(d_image);
    cudaFree(d_patterns);
    cudaFree(d_start);
    cudaFree(d_shape);
    cudaFree(d_offsets);
    cudaFree(d_shift);
    cudaFree(d_moved);
    cudaFree(d_alike);
    return result;
}
