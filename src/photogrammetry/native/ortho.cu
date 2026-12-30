// The heavy inner loops of the orthomosaic (pipeline/ortho.py) on the GPU: where a photo sees the
// surface grid, what the surface hides from it, blending a photo into the map, and redrawing
// roof edges pixel by pixel. Each does the same arithmetic as the numpy it stands in for, and
// positions are doubles so that results match the processor's.
//
// Calls are not safe to overlap: the Python side takes one at a time.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

#define THREADS 256
#define EXPORT extern "C" __declspec(dllexport)

static char message[256];

static int failed(cudaError_t error) {
    if (error == cudaSuccess) return 0;
    snprintf(message, sizeof message, "%s", cudaGetErrorString(error));
    cudaGetLastError();
    return 1;
}

#define CHECK(call) do { if (failed(call)) return 1; } while (0)
#define DONE() do { CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize()); return 0; } while (0)

static dim3 blocks(size_t n) { return dim3((unsigned)((n + THREADS - 1) / THREADS)); }

// A device buffer that only grows.
struct Buffer {
    void* at = nullptr;
    size_t room = 0;
    cudaError_t size(size_t bytes) {
        if (bytes <= room) return cudaSuccess;
        cudaFree(at);
        at = nullptr;
        room = 0;
        cudaError_t error = cudaMalloc(&at, bytes);
        if (error == cudaSuccess) room = bytes;
        return error;
    }
    cudaError_t put(const void* from, size_t bytes) {
        cudaError_t error = size(bytes);
        return error != cudaSuccess ? error : cudaMemcpy(at, from, bytes, cudaMemcpyHostToDevice);
    }
    void free() {
        cudaFree(at);
        at = nullptr;
        room = 0;
    }
};

struct Camera {
    double C[3], R[9], lens[9];
};

static Camera camera(const double* C, const double* R, const double* lens) {
    Camera made;
    for (int k = 0; k < 3; k++) made.C[k] = C[k];
    for (int k = 0; k < 9; k++) made.R[k] = R[k];
    for (int k = 0; k < 9; k++) made.lens[k] = lens[k];
    return made;
}

__device__ void project(const Camera& cam, double dx, double dy, double dz, double* at) {
    for (int k = 0; k < 3; k++)
        at[k] = dx * cam.R[3 * k] + dy * cam.R[3 * k + 1] + dz * cam.R[3 * k + 2];
}

__device__ void through_lens(const Camera& cam, double x, double y, double* u, double* v) {
    double fx = cam.lens[0], fy = cam.lens[1], cx = cam.lens[2], cy = cam.lens[3];
    double k1 = cam.lens[4], k2 = cam.lens[5], p1 = cam.lens[6], p2 = cam.lens[7], k3 = cam.lens[8];
    double r2 = x * x + y * y;
    double radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    *u = fx * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx;
    *v = fy * (y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy;
}

// ---- where a photo sees the grid ----

__global__ void view_kernel(int width, int height, const double* east, const double* north,
                            const float* ground, Camera cam, double edge, double above,
                            float* u, float* v, float* score, unsigned char* seen) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)width * height) return;
    double dx = east[i % width] - cam.C[0], dy = north[i / width] - cam.C[1];
    double at[3];
    project(cam, dx, dy, (double)ground[i] - cam.C[2], at);
    double safe = at[2] > 0.1 ? at[2] : 0.1;
    double x = at[0] / safe, y = at[1] / safe, pu, pv;
    bool sane = at[2] > 0.1 && hypot(x, y) < 1.2;
    through_lens(cam, x, y, &pu, &pv);
    double wide = 2 * cam.lens[2], tall = 2 * cam.lens[3], margin = edge * wide;
    seen[i] = sane && pu > margin && pu < wide - margin && pv > margin && pv < tall - margin;
    u[i] = (float)(sane ? pu : -1e6);
    v[i] = (float)(sane ? pv : -1e6);
    score[i] = (float)(-hypot(dx, dy) / above);
}

static Buffer b_east, b_north, b_ground, b_u, b_v, b_score, b_seen;

EXPORT int ortho_view(const double* east, const double* north, const float* ground, int width,
                      int height, const double* C, const double* R, const double* lens,
                      double edge, double above, float* u, float* v, float* score,
                      unsigned char* seen) {
    size_t n = (size_t)width * height;
    CHECK(b_east.put(east, width * sizeof(double)));
    CHECK(b_north.put(north, height * sizeof(double)));
    CHECK(b_ground.put(ground, n * sizeof(float)));
    CHECK(b_u.size(n * sizeof(float)));
    CHECK(b_v.size(n * sizeof(float)));
    CHECK(b_score.size(n * sizeof(float)));
    CHECK(b_seen.size(n));
    view_kernel<<<blocks(n), THREADS>>>(width, height, (double*)b_east.at, (double*)b_north.at,
                                        (float*)b_ground.at, camera(C, R, lens), edge, above,
                                        (float*)b_u.at, (float*)b_v.at, (float*)b_score.at,
                                        (unsigned char*)b_seen.at);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(u, b_u.at, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(v, b_v.at, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(score, b_score.at, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(seen, b_seen.at, n, cudaMemcpyDeviceToHost));
    DONE();
}

// ---- what the surface hides ----

__global__ void blocked_kernel(int width, int height, int full_width, int full_height, int row,
                               int column, const double* east, const double* north,
                               const float* ground, double Cx, double Cy, double Cz,
                               double spacing, double sight, double clearance, float top,
                               unsigned char* blocked) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)width * height) return;
    int r = (int)(i / width), c = (int)(i % width);
    double base = ground[(size_t)(row + r) * full_width + column + c];
    double dx = Cx - east[c], dy = Cy - north[r];
    double away = fmax(hypot(dx, dy), 1e-6);
    double step_e = dx / away, step_n = dy / away, rise = (Cz - base) / away;
    double start = 2 * spacing, step = fmax(2 * spacing, 0.3);
    int steps = (int)ceil((sight - start) / step);
    unsigned char found = 0;
    for (int k = 0; k < steps && !found; k++) {
        double along = start + k * step;
        double line = base + rise * along + clearance;
        if (away <= along || (rise >= 0 && line > top)) break;
        double at_row = (float)(row + r) - step_n * (along / spacing);
        double at_column = (float)(column + c) + step_e * (along / spacing);
        int y = (int)floor(at_row + 0.5), x = (int)floor(at_column + 0.5);
        y = min(max(y, 0), full_height - 1);
        x = min(max(x, 0), full_width - 1);
        found = ground[(size_t)y * full_width + x] > line;
    }
    blocked[i] = found;
}

EXPORT int ortho_blocked(const float* ground, int full_width, int full_height, int row, int column,
                         int width, int height, const double* east, const double* north,
                         const double* C, double spacing, double sight, double clearance,
                         float top, unsigned char* blocked) {
    size_t n = (size_t)width * height;
    CHECK(b_east.put(east, width * sizeof(double)));
    CHECK(b_north.put(north, height * sizeof(double)));
    CHECK(b_ground.put(ground, (size_t)full_width * full_height * sizeof(float)));
    CHECK(b_seen.size(n));
    blocked_kernel<<<blocks(n), THREADS>>>(width, height, full_width, full_height, row, column,
                                           (double*)b_east.at, (double*)b_north.at,
                                           (float*)b_ground.at, C[0], C[1], C[2], spacing, sight,
                                           clearance, top, (unsigned char*)b_seen.at);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(blocked, b_seen.at, n, cudaMemcpyDeviceToHost));
    DONE();
}

// ---- the photo being drawn from ----

static Buffer b_photo;
static int photo_width, photo_height;

EXPORT int ortho_photo(const unsigned char* image, int width, int height) {
    CHECK(b_photo.put(image, (size_t)width * height * 3));
    photo_width = width;
    photo_height = height;
    DONE();
}

__device__ float ease(float colour, float knee) {
    float room = 255 - knee;
    return colour > knee ? knee + room * (1 - expf(-(colour - knee) / room)) : colour;
}

// ---- blending a photo into the map, from values on the coarse grid ----

struct Nodes {
    const float *weight, *total, *u, *v, *lit;
};

__device__ float stretch(const float* nodes, int width, int row, int column, int step) {
    int r = row / step, c = column / step;
    float t = (column % step + 0.5f) / step, s = (row % step + 0.5f) / step;
    const float* top = nodes + (size_t)r * width + c;
    const float* bottom = top + width;
    float upper = top[0] * (1 - t) + top[1] * t;
    float lower = bottom[0] * (1 - t) + bottom[1] * t;
    return upper * (1 - s) + lower * s;
}

__global__ void blend_kernel(const unsigned char* image, int width, int height, Nodes nodes,
                             int across, int rows, int columns, int step, float3 gain,
                             float2 falloff, float knee, unsigned char* patch) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * columns) return;
    int row = (int)(i / columns), column = (int)(i % columns);
    float share = stretch(nodes.weight, across, row, column, step);
    if (!(share > 0)) return;
    float u = stretch(nodes.u, across, row, column, step) - 0.5f;
    float v = stretch(nodes.v, across, row, column, step) - 0.5f;
    u = fminf(fmaxf(u, 0.0f), (float)(width - 1.001));
    v = fminf(fmaxf(v, 0.0f), (float)(height - 1.001));
    int x = (int)u, y = (int)v;
    float fx = u - x, fy = v - y;
    float cx = width / 2.0f, cy = height / 2.0f;
    float out = ((u - cx) * (u - cx) + (v - cy) * (v - cy)) / (cx * cx + cy * cy);
    float shade = expf(-(falloff.x + falloff.y * out) * out);
    float light = stretch(nodes.lit, across, row, column, step);
    share = share / (share + stretch(nodes.total, across, row, column, step));
    const unsigned char* top = image + ((size_t)y * width + x) * 3;
    const unsigned char* bottom = top + (size_t)width * 3;
    float gains[3] = {gain.x, gain.y, gain.z};
    for (int k = 0; k < 3; k++) {
        float colour = (top[k] * (1 - fx) + top[k + 3] * fx) * (1 - fy)
                       + (bottom[k] * (1 - fx) + bottom[k + 3] * fx) * fy;
        colour = ease(colour * gains[k] * shade * light, knee);
        float before = patch[3 * i + k];
        patch[3 * i + k] = (unsigned char)(before + (colour - before) * share + 0.5f);
    }
}

static Buffer b_nodes[5], b_patch;

// patch: the map's pixels between the nodes, (nodes_high-1)*step by (nodes_wide-1)*step.
EXPORT int ortho_blend(unsigned char* patch, const float* weight, const float* total,
                       const float* u, const float* v, const float* lit, int nodes_high,
                       int nodes_wide, int step, const float* gain, const float* falloff,
                       float knee) {
    const float* from[5] = {weight, total, u, v, lit};
    size_t nodes = (size_t)nodes_high * nodes_wide;
    for (int k = 0; k < 5; k++) CHECK(b_nodes[k].put(from[k], nodes * sizeof(float)));
    int rows = (nodes_high - 1) * step, columns = (nodes_wide - 1) * step;
    size_t n = (size_t)rows * columns;
    CHECK(b_patch.put(patch, n * 3));
    Nodes at = {(float*)b_nodes[0].at, (float*)b_nodes[1].at, (float*)b_nodes[2].at,
                (float*)b_nodes[3].at, (float*)b_nodes[4].at};
    blend_kernel<<<blocks(n), THREADS>>>((unsigned char*)b_photo.at, photo_width, photo_height, at,
                                         nodes_wide, rows, columns, step,
                                         make_float3(gain[0], gain[1], gain[2]),
                                         make_float2(falloff[0], falloff[1]), knee,
                                         (unsigned char*)b_patch.at);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(patch, b_patch.at, n * 3, cudaMemcpyDeviceToHost));
    DONE();
}

// ---- roof edges, pixel by pixel ----

struct Edges {
    const double *east, *north, *z, *grid;
    const float *top, *out_e, *out_n, *light;
    int grid_width, grid_height;
    double low_e, low_n, cell;
    float *colour, *total, *best;
};

struct Rules {
    double edge, sight, past, drop;
    float feather, unseen, knee;
};

__device__ double height_at(const Edges& e, double east, double north, double drop) {
    double column = fmin(fmax((east - e.low_e) / e.cell - 0.5, 0.0), e.grid_width - 1.001);
    double row = fmin(fmax((north - e.low_n) / e.cell - 0.5, 0.0), e.grid_height - 1.001);
    int c = (int)column, r = (int)row;
    double fc = column - c, fr = row - r;
    const double* upper = e.grid + (size_t)r * e.grid_width + c;
    const double* lower = upper + e.grid_width;
    double a = upper[0], b = upper[1], d = lower[0], f = lower[1];
    double blend = (a * (1 - fc) + b * fc) * (1 - fr) + (d * (1 - fc) + f * fc) * fr;
    double top = fmax(fmax(a, b), fmax(d, f)), foot = fmin(fmin(a, b), fmin(d, f));
    return top - foot > drop ? (blend > (top + foot) / 2 ? top : foot) : blend;
}

// Whether something stands between a point and the camera.
__device__ bool hidden(const Edges& e, const Camera& cam, double east, double north, double z,
                       double top, const Rules& rules) {
    if (!(z < top - rules.drop)) return false;
    double dx = cam.C[0] - east, dy = cam.C[1] - north;
    double away = fmax(hypot(dx, dy), 1e-6);
    double step_e = dx / away, step_n = dy / away, rise = (cam.C[2] - z) / away;
    double start = 2 * rules.past, step = 1.5 * e.cell;
    int steps = (int)ceil((rules.sight - start) / step);
    for (int k = 0; k < steps; k++) {
        double along = start + k * step;
        double line = z + rise * along + e.cell;
        if (!(line <= top)) return false;
        if (height_at(e, east + step_e * along, north + step_n * along, rules.drop) > line)
            return true;
    }
    return false;
}

__global__ void edges_kernel(const unsigned char* image, int width, int height, Edges e,
                             const int* part, int count, Camera cam, float3 gain, float2 falloff,
                             Rules rules) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    int i = part[j];
    double east = e.east[i], north = e.north[i], z = e.z[i];
    double at[3];
    project(cam, east - cam.C[0], north - cam.C[1], z - cam.C[2], at);
    double depth = fmax(at[2], 0.1);
    double x = at[0] / depth, y = at[1] / depth, u, v;
    through_lens(cam, x, y, &u, &v);
    double margin = rules.edge * width;
    if (!(at[2] > 0.1 && hypot(x, y) < 1.2 && u > margin && u < width - margin && v > margin
          && v < height - margin))
        return;
    float score = (float)(-hypot(east - cam.C[0], north - cam.C[1]) / (cam.C[2] - z));
    float best = e.best[i];
    if (!(score > best - 8 * rules.feather)) return;  // no others can add anything
    if (hidden(e, cam, east, north, z, e.top[i], rules)) score -= rules.unseen;
    if ((cam.C[0] - east) * e.out_e[i] + (cam.C[1] - north) * e.out_n[i] < 0)
        score -= rules.unseen;
    if (!(score > best - 8 * rules.feather)) return;
    float newer = fmaxf(best, score);
    float keep = expf((best - newer) / rules.feather);  // what was there counts for this much
    float share = expf((score - newer) / rules.feather);
    e.best[i] = newer;
    u = fmin(fmax(u - 0.5, 0.0), width - 1.001);
    v = fmin(fmax(v - 0.5, 0.0), height - 1.001);
    int x0 = (int)u, y0 = (int)v;
    double fx = u - x0, fy = v - y0;
    double cx = width / 2.0, cy = height / 2.0;
    double out = ((u - cx) * (u - cx) + (v - cy) * (v - cy)) / (cx * cx + cy * cy);
    double shade = exp(-(falloff.x + falloff.y * out) * out);
    const unsigned char* top = image + ((size_t)y0 * width + x0) * 3;
    const unsigned char* bottom = top + (size_t)width * 3;
    float gains[3] = {gain.x, gain.y, gain.z};
    for (int k = 0; k < 3; k++) {
        double found = (top[k] * (1 - fx) + top[k + 3] * fx) * (1 - fy)
                       + (bottom[k] * (1 - fx) + bottom[k + 3] * fx) * fy;
        float lit = ease((float)(found * gains[k] * shade * e.light[i]), rules.knee);
        e.colour[3 * (size_t)i + k] = e.colour[3 * (size_t)i + k] * keep + lit * share;
    }
    e.total[i] = e.total[i] * keep + share;
}

static Buffer b_edges[11], b_part;
static Edges edges;
static size_t edge_count;

EXPORT void ortho_edges_close() {
    for (Buffer& buffer : b_edges) buffer.free();
    b_part.free();
}

EXPORT int ortho_edges_open(int count, const double* east, const double* north, const double* z,
                            const float* top, const float* out_e, const float* out_n,
                            const float* light, const double* grid, int grid_width,
                            int grid_height, double low_e, double low_n, double cell) {
    size_t n = count;
    edge_count = n;
    CHECK(b_edges[0].put(east, n * sizeof(double)));
    CHECK(b_edges[1].put(north, n * sizeof(double)));
    CHECK(b_edges[2].put(z, n * sizeof(double)));
    CHECK(b_edges[3].put(grid, (size_t)grid_width * grid_height * sizeof(double)));
    CHECK(b_edges[4].put(top, n * sizeof(float)));
    CHECK(b_edges[5].put(out_e, n * sizeof(float)));
    CHECK(b_edges[6].put(out_n, n * sizeof(float)));
    CHECK(b_edges[7].put(light, n * sizeof(float)));
    CHECK(b_edges[8].size(n * 3 * sizeof(float)));
    CHECK(b_edges[9].size(n * sizeof(float)));
    CHECK(b_edges[10].size(n * sizeof(float)));
    CHECK(cudaMemset(b_edges[8].at, 0, n * 3 * sizeof(float)));
    CHECK(cudaMemset(b_edges[9].at, 0, n * sizeof(float)));
    edges = {(double*)b_edges[0].at, (double*)b_edges[1].at, (double*)b_edges[2].at,
             (double*)b_edges[3].at, (float*)b_edges[4].at, (float*)b_edges[5].at,
             (float*)b_edges[6].at, (float*)b_edges[7].at, grid_width, grid_height, low_e, low_n,
             cell, (float*)b_edges[8].at, (float*)b_edges[9].at, (float*)b_edges[10].at};
    // best starts below everything
    float* best = edges.best;
    CHECK(cudaMemset(best, 0xff, n * sizeof(float)));
    DONE();
}

__global__ void lowest_kernel(float* best, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) best[i] = -INFINITY;
}

EXPORT int ortho_edges_start() {
    lowest_kernel<<<blocks(edge_count), THREADS>>>(edges.best, edge_count);
    DONE();
}

EXPORT int ortho_edges_add(const int* part, int count, const double* C, const double* R,
                           const double* lens, const float* gain, const float* falloff,
                           double edge, double sight, double past, double drop, float feather,
                           float unseen, float knee) {
    CHECK(b_part.put(part, (size_t)count * sizeof(int)));
    Rules rules = {edge, sight, past, drop, feather, unseen, knee};
    edges_kernel<<<blocks(count), THREADS>>>((unsigned char*)b_photo.at, photo_width, photo_height,
                                             edges, (int*)b_part.at, count, camera(C, R, lens),
                                             make_float3(gain[0], gain[1], gain[2]),
                                             make_float2(falloff[0], falloff[1]), rules);
    DONE();
}

EXPORT int ortho_edges_read(float* colour, float* total) {
    CHECK(cudaMemcpy(colour, edges.colour, edge_count * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(total, edges.total, edge_count * sizeof(float), cudaMemcpyDeviceToHost));
    DONE();
}

// ---- comparing the photos of one tile (pipeline/choose.py, _Stack) ----

#define SLOTS 4
#define LAYERS 48  // choose.MOST

struct Slot {
    int layers, rows, columns;
    Buffer u, v, seen, behind, close, colour, burnt, sees, clear, good, differ, spared;
    Buffer usual, views, few, agree, unburnt, leaf, odd, masks, a, b, c, d, weights, against;
};
static Slot slots[SLOTS];
static Buffer b_small;

EXPORT int ortho_small(const unsigned char* photos, long long bytes) {
    CHECK(b_small.put(photos, (size_t)bytes));
    DONE();
}

// One layer: where a small copy of the photo shows each node, and in what colour.
__global__ void sample_kernel(const unsigned char* small, int width, int height, float scale,
                              float3 gain, float2 falloff, int count, const float* uu,
                              const float* vv, const unsigned char* seen, float* colour,
                              float* burnt, unsigned char* sees) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float u = uu[i] * scale - 0.5f, v = vv[i] * scale - 0.5f;
    bool ok = seen[i] && u > 0 && v > 0 && u < width - 1 && v < height - 1;
    sees[i] = seen[i];
    burnt[i] = 0;
    if (!ok) {
        colour[3 * i] = colour[3 * i + 1] = colour[3 * i + 2] = NAN;
        return;
    }
    u = fminf(u, (float)(width - 1.001));
    v = fminf(v, (float)(height - 1.001));
    int x = (int)u, y = (int)v;
    float fx = u - x, fy = v - y;
    float w = (float)width, h = (float)height;
    float out = ((u - w / 2) * (u - w / 2) + (v - h / 2) * (v - h / 2)) / (w * w / 4 + h * h / 4);
    float shade = expf(-(falloff.x + falloff.y * out) * out);
    const unsigned char* top = small + ((size_t)y * width + x) * 3;
    const unsigned char* bottom = top + (size_t)width * 3;
    float gains[3] = {gain.x, gain.y, gain.z};
    float most = 0;
    for (int k = 0; k < 3; k++) {
        float raw = (top[k] * (1 - fx) + top[k + 3] * fx) * (1 - fy)
                    + (bottom[k] * (1 - fx) + bottom[k + 3] * fx) * fy;
        most = fmaxf(most, raw);
        colour[3 * i + k] = raw * gains[k] * shade;
    }
    burnt[i] = most > 249;
}

// The median of each colour over the layers that `use` picks; 0 where it picks none.
__device__ void middle(const float* colour, const unsigned char* use, int layers, size_t n,
                       size_t i, float* out) {
    for (int c = 0; c < 3; c++) {
        float ordered[LAYERS];
        int count = 0;
        for (int k = 0; k < layers; k++) {
            if (!use[k * n + i]) continue;
            float value = colour[3 * (k * n + i) + c];
            if (!isfinite(value)) continue;
            int at = count++;
            while (at > 0 && ordered[at - 1] > value) {
                ordered[at] = ordered[at - 1];
                at--;
            }
            ordered[at] = value;
        }
        out[c] = count ? (ordered[(count - 1) / 2] + ordered[count / 2]) / 2 : 0.0f;
    }
}

__global__ void first_kernel(int layers, size_t n, const float* colour, const float* burnt,
                             const unsigned char* sees, const unsigned char* close, int pale_above,
                             unsigned char* clear, unsigned char* good, float* differ,
                             float* usual, float* views, unsigned char* few, unsigned char* agree,
                             unsigned char* pale_at) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int clearly = 0, fairly = 0, seeing = 0;
    for (int k = 0; k < layers; k++) {
        size_t at = k * n + i;
        clear[at] = sees[at] && !close[at] && isfinite(colour[3 * at]);
        clearly += clear[at];
        seeing += sees[at] != 0;
    }
    bool scarce = clearly < 3;
    for (int k = 0; k < layers; k++) good[k * n + i] = scarce ? sees[k * n + i] : clear[k * n + i];
    float middling[3], fine[3];
    middle(colour, good, layers, n, i, middling);
    // good is used a second time to hold the fair ones, then set to whichever counts
    unsigned char fair[LAYERS];
    for (int k = 0; k < layers; k++) {
        fair[k] = clear[k * n + i] && burnt[k * n + i] < 0.5f;
        fairly += fair[k];
        unsigned char was = good[k * n + i];
        good[k * n + i] = fair[k];
        fair[k] = was;
    }
    middle(colour, good, layers, n, i, fine);
    bool pale = fairly >= 3 && fminf(fine[0], fminf(fine[1], fine[2])) > pale_above;
    for (int c = 0; c < 3; c++) usual[3 * i + c] = pale ? fine[c] : middling[c];
    int counted = 0, alike = 0;
    for (int k = 0; k < layers; k++) {
        size_t at = k * n + i;
        if (!pale) good[at] = fair[k];
        float most = 0;
        for (int c = 0; c < 3; c++) {
            float d = fabsf(logf(colour[3 * at + c] + 12) - logf(usual[3 * i + c] + 12));
            if (isnan(d) || d > most) most = d;
            if (isnan(most)) break;
        }
        differ[at] = most;
        counted += good[at] != 0;
        alike += good[at] && most < 0.18f;
    }
    views[i] = (float)clearly;
    few[i] = scarce;
    agree[i] = alike >= fmax(0.5 * counted, 2.0);
    pale_at[i] = pale;
}

__global__ void unburnt_kernel(int layers, size_t n, const unsigned char* clear,
                               const float* spared, unsigned char* pale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float least = 1;
    for (int k = 0; k < layers; k++) {
        float value = clear[k * n + i] ? spared[k * n + i] : 1.0f;
        if (k == 0 || value < least) least = value;
    }
    pale[i] = pale[i] && least < 0.1f;
}

// One pass of a filter along rows or columns of every layer, the edges mirrored as scipy does.
template <typename T>
__global__ void along_kernel(const T* in, T* out, size_t total, int rows, int columns, int down,
                             const double* weights, int before, int after) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int column = (int)(i % columns), row = (int)((i / columns) % rows);
    int length = down ? rows : columns, here = down ? row : column;
    size_t step = down ? columns : 1, start = i - (size_t)here * step;
    double sum = 0;
    for (int k = -before; k <= after; k++) {
        int at = here + k;
        while (at < 0 || at >= length) at = at < 0 ? -at - 1 : 2 * length - 1 - at;
        sum += weights[k + before] * (double)in[start + at * step];
    }
    out[i] = (T)sum;
}

// scipy.ndimage.gaussian_filter (sigma > 0) or uniform_filter (size > 0) on every layer.
template <typename T>
static int filtered(Slot& s, const T* in, T* out, double sigma, int size, int layers) {
    double weights[1024];
    int before, after;
    if (size > 0) {
        before = size / 2;
        after = size - 1 - before;
        for (int k = 0; k < size; k++) weights[k] = 1.0 / size;
    } else {
        before = after = (int)(4.0 * sigma + 0.5);
        double sum = 0;
        for (int k = -before; k <= after; k++) sum += weights[k + before] = exp(-0.5 * k * k / (sigma * sigma));
        for (int k = 0; k <= before + after; k++) weights[k] /= sum;
    }
    size_t total = (size_t)layers * s.rows * s.columns;
    CHECK(s.weights.put(weights, (before + after + 1) * sizeof(double)));
    CHECK(s.d.size(total * sizeof(T)));
    along_kernel<T><<<blocks(total), THREADS>>>(in, (T*)s.d.at, total, s.rows, s.columns, 1,
                                                (double*)s.weights.at, before, after);
    along_kernel<T><<<blocks(total), THREADS>>>((T*)s.d.at, out, total, s.rows, s.columns, 0,
                                                (double*)s.weights.at, before, after);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());  // weights and d are used again by the next filter
    return 0;
}

// Room for a tile's layers.
EXPORT int ortho_stack_open(int slot, int layers, int rows, int columns) {
    Slot& s = slots[slot];
    s.layers = layers;
    s.rows = rows;
    s.columns = columns;
    size_t n = (size_t)rows * columns, all = n * layers;
    CHECK(s.colour.size(all * 3 * sizeof(float)));
    CHECK(s.burnt.size(all * sizeof(float)));
    CHECK(s.sees.size(all));
    CHECK(s.clear.size(all));
    CHECK(s.good.size(all));
    CHECK(s.differ.size(all * sizeof(float)));
    CHECK(s.spared.size(all * sizeof(float)));
    CHECK(s.usual.size(n * 3 * sizeof(float)));
    CHECK(s.views.size(n * sizeof(float)));
    CHECK(s.few.size(n));
    CHECK(s.agree.size(n));
    CHECK(s.unburnt.size(n));
    DONE();
}

EXPORT int ortho_stack_layer(int slot, int layer, long long offset, int width, int height,
                             float scale, const float* gain, const float* falloff, const float* u,
                             const float* v, const unsigned char* seen) {
    Slot& s = slots[slot];
    size_t n = (size_t)s.rows * s.columns;
    CHECK(s.u.put(u, n * sizeof(float)));
    CHECK(s.v.put(v, n * sizeof(float)));
    CHECK(s.seen.put(seen, n));
    sample_kernel<<<blocks(n), THREADS>>>(
        (unsigned char*)b_small.at + offset, width, height, scale,
        make_float3(gain[0], gain[1], gain[2]), make_float2(falloff[0], falloff[1]), (int)n,
        (float*)s.u.at, (float*)s.v.at, (unsigned char*)s.seen.at,
        (float*)s.colour.at + 3 * n * layer, (float*)s.burnt.at + n * layer,
        (unsigned char*)s.sees.at + n * layer);
    DONE();
}

EXPORT int ortho_stack_first(int slot, const unsigned char* behind, const unsigned char* close,
                             double sigma, int pale_above, float* usual, float* views,
                             unsigned char* few, unsigned char* agree, unsigned char* unburnt) {
    Slot& s = slots[slot];
    size_t n = (size_t)s.rows * s.columns, all = n * s.layers;
    CHECK(s.behind.put(behind, all));
    CHECK(s.close.put(close, all));
    first_kernel<<<blocks(n), THREADS>>>(
        s.layers, n, (float*)s.colour.at, (float*)s.burnt.at, (unsigned char*)s.sees.at,
        (unsigned char*)s.close.at, pale_above, (unsigned char*)s.clear.at,
        (unsigned char*)s.good.at, (float*)s.differ.at, (float*)s.usual.at, (float*)s.views.at,
        (unsigned char*)s.few.at, (unsigned char*)s.agree.at, (unsigned char*)s.unburnt.at);
    CHECK(cudaGetLastError());
    if (filtered<float>(s, (float*)s.burnt.at, (float*)s.spared.at, sigma, 0, s.layers)) return 1;
    unburnt_kernel<<<blocks(n), THREADS>>>(s.layers, n, (unsigned char*)s.clear.at,
                                           (float*)s.spared.at, (unsigned char*)s.unburnt.at);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(usual, s.usual.at, n * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(views, s.views.at, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(few, s.few.at, n, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(agree, s.agree.at, n, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(unburnt, s.unburnt.at, n, cudaMemcpyDeviceToHost));
    DONE();
}

__global__ void leafy_kernel(const float* colour, size_t total, float* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float r = colour[3 * i], g = colour[3 * i + 1], b = colour[3 * i + 2];
    float green = (2 * g - r - b) / (r + g + b + 1);
    out[i] = green > 0.05f ? 1.0f : 0.0f;
}

__global__ void odd_kernel(size_t n, size_t total, const float* share, const float* differ,
                           const unsigned char* near_tree, const unsigned char* agree,
                           const unsigned char* level, const unsigned char* sees,
                           unsigned char* leaf, unsigned char* odd) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    size_t node = i % n;
    leaf[i] = share[i] > 0.3f && near_tree[node];
    float away = isnan(differ[i]) ? 0.0f : differ[i];
    odd[i] = away > 0.3f && agree[node] && level[node] && sees[i];
}

EXPORT int ortho_stack_second(int slot, int size, const unsigned char* near_tree,
                              const unsigned char* level, unsigned char* leaf,
                              unsigned char* odd) {
    Slot& s = slots[slot];
    size_t n = (size_t)s.rows * s.columns, all = n * s.layers;
    CHECK(s.a.size(all * sizeof(float)));
    CHECK(s.b.size(all * sizeof(float)));
    CHECK(s.leaf.size(all));
    CHECK(s.odd.size(all));
    CHECK(s.masks.size(2 * n));
    unsigned char* masks = (unsigned char*)s.masks.at;
    CHECK(cudaMemcpy(masks, near_tree, n, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(masks + n, level, n, cudaMemcpyHostToDevice));
    leafy_kernel<<<blocks(all), THREADS>>>((float*)s.colour.at, all, (float*)s.a.at);
    CHECK(cudaGetLastError());
    if (filtered<float>(s, (float*)s.a.at, (float*)s.b.at, 0, size, s.layers)) return 1;
    odd_kernel<<<blocks(all), THREADS>>>(n, all, (float*)s.b.at, (float*)s.differ.at, masks,
                                         (unsigned char*)s.agree.at, masks + n,
                                         (unsigned char*)s.sees.at, (unsigned char*)s.leaf.at,
                                         (unsigned char*)s.odd.at);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(leaf, s.leaf.at, all, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(odd, s.odd.at, all, cudaMemcpyDeviceToHost));
    DONE();
}

__global__ void doubt_kernel(size_t n, size_t total, const float* differ, const unsigned char* calm,
                             const unsigned char* leaf, float* doubt, float* same) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float d = differ[i];
    doubt[i] = calm[i % n] && !leaf[i] ? fminf(isnan(d) ? 0.0f : d, 1.0f) : 0.0f;
    same[i] = isnan(d) ? 1.0f : d;
}

__global__ void shut_kernel(size_t n, size_t total, const float* uniform, const unsigned char* agree,
                            const unsigned char* few, const unsigned char* tree, const float* rise,
                            const unsigned char* behind, const unsigned char* close,
                            double near_roof, double* shut) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    size_t node = i % n;
    bool same = agree[node] && !few[node] && !tree[node] && rise[node] < 0.5f && uniform[i] < 0.12f;
    shut[i] = same ? 0.0 : (1 - near_roof) * (behind[i] != 0) + near_roof * (close[i] != 0);
}

__global__ void total_kernel(size_t n, size_t total, const double* shut, const double* blurred,
                             const unsigned char* tree, const unsigned char* odd,
                             const float* doubt, const unsigned char* level,
                             const unsigned char* unburnt, const float* spared,
                             const unsigned char* cars, const unsigned char* behind,
                             const float* rise, int levels, unsigned char* against) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    size_t node = i % n;
    double held = blurred && tree[node] ? 0.6 * blurred[i] : shut[i];
    float unsure = fmaxf(doubt[i] - 0.06f, 0.0f);
    double value = held + 0.9 * (odd[i] != 0) + (double)(0.5f * unsure);
    if (level[node] && unburnt[node]) value += (double)(0.4f * fmaxf(spared[i] - 0.2f, 0.0f));
    if (cars[node]) value = (behind[i] != 0) + 0.9 * (odd[i] && rise[node] < 0.6f);
    against[i] = (unsigned char)fmin(fmax(value * levels + 0.5, 0.0), 255.0);
}

// masks: calm, level, tree, cars, one after another.
EXPORT int ortho_stack_third(int slot, double sigma, double wide, const unsigned char* odd,
                             const unsigned char* masks, const float* rise, double near_roof,
                             int levels, int any_tree, unsigned char* against) {
    Slot& s = slots[slot];
    size_t n = (size_t)s.rows * s.columns, all = n * s.layers;
    CHECK(s.odd.put(odd, all));
    CHECK(s.masks.put(masks, 4 * n));
    const unsigned char* mask = (unsigned char*)s.masks.at;
    const unsigned char *calm = mask, *level = mask + n, *tree = mask + 2 * n, *cars = mask + 3 * n;
    CHECK(s.views.put(rise, n * sizeof(float)));
    CHECK(s.against.size(all));
    CHECK(s.c.size(all * sizeof(float)));  // doubt
    CHECK(s.a.size(all * sizeof(float)));
    CHECK(s.b.size(all * sizeof(float)));
    doubt_kernel<<<blocks(all), THREADS>>>(n, all, (float*)s.differ.at, calm,
                                           (unsigned char*)s.leaf.at, (float*)s.a.at,
                                           (float*)s.b.at);
    CHECK(cudaGetLastError());
    if (filtered<float>(s, (float*)s.a.at, (float*)s.c.at, sigma, 0, s.layers)) return 1;
    if (filtered<float>(s, (float*)s.b.at, (float*)s.a.at, 0, 5, s.layers)) return 1;
    CHECK(s.colour.size(all * 3 * sizeof(float)));
    // colour is finished with: its room holds shut (and half of it is spare)
    double* shut = (double*)s.colour.at;
    shut_kernel<<<blocks(all), THREADS>>>(n, all, (float*)s.a.at, (unsigned char*)s.agree.at,
                                          (unsigned char*)s.few.at, tree, (float*)s.views.at,
                                          (unsigned char*)s.behind.at, (unsigned char*)s.close.at,
                                          near_roof, shut);
    CHECK(cudaGetLastError());
    double* blurred = nullptr;
    if (any_tree) {
        CHECK(s.b.size(all * sizeof(double)));
        blurred = (double*)s.b.at;
        if (filtered<double>(s, shut, blurred, wide, 0, s.layers)) return 1;
    }
    total_kernel<<<blocks(all), THREADS>>>(n, all, shut, blurred, tree, (unsigned char*)s.odd.at,
                                           (float*)s.c.at, level, (unsigned char*)s.unburnt.at,
                                           (float*)s.spared.at, cars,
                                           (unsigned char*)s.behind.at, (float*)s.views.at, levels,
                                           (unsigned char*)s.against.at);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(against, s.against.at, all, cudaMemcpyDeviceToHost));
    DONE();
}

static void release_stacks() {
    b_small.free();
    for (Slot& s : slots) {
        Buffer* all[] = {&s.u, &s.v, &s.seen, &s.behind, &s.close, &s.colour, &s.burnt, &s.sees,
                         &s.clear, &s.good, &s.differ, &s.spared, &s.usual, &s.views, &s.few,
                         &s.agree, &s.unburnt, &s.leaf, &s.odd, &s.masks, &s.a, &s.b, &s.c, &s.d,
                         &s.weights, &s.against};
        for (Buffer* buffer : all) buffer->free();
    }
}

// Everything held on the card, so the next step has all of its memory.
EXPORT void ortho_release() {
    ortho_edges_close();
    release_stacks();
    Buffer* rest[] = {&b_east, &b_north, &b_ground, &b_u, &b_v, &b_score, &b_seen, &b_photo,
                      &b_patch};
    for (Buffer* buffer : rest) buffer->free();
    for (Buffer& buffer : b_nodes) buffer.free();
}

EXPORT int ortho_ready() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

EXPORT const char* ortho_error() { return message; }
