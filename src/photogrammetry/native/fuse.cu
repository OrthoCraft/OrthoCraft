// Joins depth maps into one set of points (pipeline/fusion.py) on the GPU.
//
// One photo at a time: each of its pixels is a place in space, looked up in the depth maps
// of the photos around it. Every map that agrees adds its own estimate of the depth. The
// pixel becomes a point only if enough maps agree and no agreeing photo sees the place
// better, so each bit of surface is written once, by its best photo, and photos can be done
// in any order without knowing about each other.
//
// Maps live in numbered slots on the card. The caller decides which map is in which slot.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>

struct Map {
    float* depth;      // 0: none
    unsigned* normal;  // 10 bits an axis, in the photo's own frame
    unsigned* shade;   // red, green, blue, confidence
    int width, height;
    double K[9], R[9], C[3];
};

struct Pair {  // from the pixels of one photo to the pixels of another
    float A[9], b[3];         // its frame to the other's
    float fx, fy, cx, cy;     // the photo being joined
    float gx, gy, px, py;     // the other
    float Rw[9];              // the other's frame to the world's
};

struct Rules {
    float near_;    // largest difference in depth that still agrees, as a share of the depth
    float turn;     // smallest cosine between the normals
    float sharp;    // second look: how fast an estimate off the mean loses weight, as a share
    float through;  // a map that sees this much further (a share) sees through the point
    int least;      // photos that must agree, the photo itself included
    int most_through;  // points seen through by more than this many times the agreeing are dropped
};

struct Point {
    float xyz[3], normal[3];
    unsigned char rgb[3];
};
static_assert(sizeof(Point) == 28, "padded to 28 bytes; fusion.py reads it so");

struct Sum {  // what the maps say about each pixel
    float *weight, *depth, *nx, *ny, *nz, *r, *g, *b;
    unsigned short *agree, *through, *lost;
    float* mean;  // depth after the first look
};

static Map* maps = 0;
static int slots = 0, ref = -1, round_ = 0;
static size_t room = 0;
static const size_t LOAD = 1 << 22;  // pixels sent to the card at a time
static Sum sum;
static float* arena = 0;
static float *stage_depth = 0, *stage_normal = 0, *stage_conf = 0;
static unsigned char* stage_rgb = 0;
static Rules rules;
static char message[256] = "";

#define CHECK(call)                                                              \
    do {                                                                         \
        cudaError_t status = (call);                                             \
        if (status != cudaSuccess) {                                             \
            snprintf(message, sizeof message, "%s", cudaGetErrorString(status)); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

__device__ unsigned pack(float x, float y, float z) {
    float n = sqrtf(x * x + y * y + z * z);
    if (!(n > 0)) return 0;
    auto part = [n](float v) { return (unsigned)(int)roundf(v / n * 511.f + 512.f) & 1023u; };
    return part(x) | part(y) << 10 | part(z) << 20 | 1u << 30;
}

__device__ float3 unpack(unsigned v) {
    return make_float3(((int)(v & 1023) - 512) / 511.f, ((int)(v >> 10 & 1023) - 512) / 511.f,
                       ((int)(v >> 20 & 1023) - 512) / 511.f);
}

__global__ void pack_kernel(int n, const float* depth, const float* normal, const float* conf,
                            const unsigned char* rgb, float* d, unsigned* packed, unsigned* shade) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = depth[i];
    unsigned way = pack(normal[3 * i], normal[3 * i + 1], normal[3 * i + 2]);
    d[i] = isfinite(z) && z > 0 && way ? z : 0.f;
    packed[i] = way;
    unsigned c = (unsigned)(fminf(fmaxf(conf[i], 0.f), 1.f) * 255.f);
    shade[i] = rgb[3 * i] | rgb[3 * i + 1] << 8 | rgb[3 * i + 2] << 16 | c << 24;
}

__device__ float3 turned(const float* M, float3 v) {
    return make_float3(M[0] * v.x + M[1] * v.y + M[2] * v.z, M[3] * v.x + M[4] * v.y + M[5] * v.z,
                       M[6] * v.x + M[7] * v.y + M[8] * v.z);
}

__device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// One neighbour's say on every pixel of the photo being joined. The photo itself comes
// first, as its own neighbour. second: weigh by the distance from the first look's mean.
__global__ void look_kernel(Map m, Map o, Pair p, Rules rule, Sum s, bool second, bool itself) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m.width || y >= m.height) return;
    int i = y * m.width + x;
    float d = second ? s.mean[i] : m.depth[i];
    if (!(d > 0)) return;
    float3 ray = make_float3((x - p.cx) / p.fx, (y - p.cy) / p.fy, 1.f);
    float3 r = turned(p.A, ray);
    float3 at = make_float3(r.x * d + p.b[0], r.y * d + p.b[1], r.z * d + p.b[2]);
    if (!(at.z > 0)) return;
    int u = (int)floorf(p.gx * at.x / at.z + p.px + 0.5f);
    int v = (int)floorf(p.gy * at.y / at.z + p.py + 0.5f);
    if (itself) u = x, v = y;
    if (u < 0 || v < 0 || u >= o.width || v >= o.height) return;
    int j = v * o.width + u;
    float z = o.depth[j];
    if (!(z > 0)) return;
    if (z > at.z * (1.f + rule.through)) {
        if (!second) s.through[i]++;
        return;
    }
    // Where this ray meets the small plane the other map has there.
    float3 q = make_float3((u - p.px) / p.gx * z, (v - p.py) / p.gy * z, z);
    float3 n = unpack(o.normal[j]);
    float slope = dot(n, r);
    float t = itself ? z
                     : dot(n, make_float3(q.x - p.b[0], q.y - p.b[1], q.z - p.b[2])) / slope;
    // Seen almost edge on, the plane says little: take the difference along the other's axis.
    if (!itself && fabsf(slope) < 0.15f * sqrtf(dot(r, r))) t = d + (z - at.z);
    if (!(fabsf(t - d) <= rule.near_ * d)) return;
    float3 world = turned(p.Rw, n);
    // s.nx.. holds the first look's normal during the second look.
    float3 mine;
    if (second) {
        mine = make_float3(s.nx[i], s.ny[i], s.nz[i]);
    } else if (itself) {
        mine = world;
    } else {
        float length = sqrtf(s.nx[i] * s.nx[i] + s.ny[i] * s.ny[i] + s.nz[i] * s.nz[i]);
        mine = make_float3(s.nx[i] / length, s.ny[i] / length, s.nz[i] / length);
    }
    if (!(dot(mine, world) >= rule.turn)) return;
    unsigned c = o.shade[j];
    float w = 0.1f + (c >> 24) / 255.f;
    if (second) {
        float off = (t - d) / (rule.sharp * d);
        w /= 1.f + off * off;
    }
    s.weight[i] += w;
    s.depth[i] += w * (t - d);  // small numbers, so that floats are enough
    s.agree[i]++;
    if (!second) {
        s.nx[i] += w * world.x, s.ny[i] += w * world.y, s.nz[i] += w * world.z;
        return;
    }
    s.r[i] += w * (c & 255), s.g[i] += w * (c >> 8 & 255), s.b[i] += w * (c >> 16 & 255);
    if (itself) return;
    // Who sees the place better: more of its pixels on it, by distance and slant.
    float3 facing = make_float3(  // the mean normal in the other's frame
        p.Rw[0] * mine.x + p.Rw[3] * mine.y + p.Rw[6] * mine.z,
        p.Rw[1] * mine.x + p.Rw[4] * mine.y + p.Rw[7] * mine.z,
        p.Rw[2] * mine.x + p.Rw[5] * mine.y + p.Rw[8] * mine.z);
    float3 from = make_float3(at.x - p.b[0], at.y - p.b[1], at.z - p.b[2]);  // from this photo
    float here = fabsf(dot(facing, from)) / powf(dot(from, from), 1.5f) * p.fx * p.fx;
    float there = fabsf(dot(facing, at)) / powf(dot(at, at), 1.5f) * p.gx * p.gx;
    if (there > here) s.lost[i]++;
}

__global__ void turn_kernel(int n, const float* depth, Sum s, Rules rule) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = 0;
    if (s.agree[i] >= rule.least && s.through[i] <= rule.most_through * s.agree[i]) {
        d = depth[i] + s.depth[i] / s.weight[i];
        float length = sqrtf(s.nx[i] * s.nx[i] + s.ny[i] * s.ny[i] + s.nz[i] * s.nz[i]);
        s.nx[i] /= length, s.ny[i] /= length, s.nz[i] /= length;
    }
    s.mean[i] = d;
    s.weight[i] = s.depth[i] = 0;
    s.agree[i] = 0;
}

__global__ void flag_kernel(int n, Sum s, Rules rule, unsigned* flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    flag[i] = s.mean[i] > 0 && s.agree[i] >= rule.least && !s.lost[i];
}

__global__ void write_kernel(int width, int n, Pair p, float cx, float cy, float cz, Sum s,
                             const unsigned* place, unsigned total, Point* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned next = i + 1 < n ? place[i + 1] : total;
    if (place[i] == next) return;
    float d = s.mean[i] + s.depth[i] / s.weight[i];
    float3 ray = make_float3((i % width - p.cx) / p.fx * d, (i / width - p.cy) / p.fy * d, d);
    float3 at = turned(p.Rw, ray);
    Point& q = out[place[i]];
    q.xyz[0] = at.x + cx, q.xyz[1] = at.y + cy, q.xyz[2] = at.z + cz;
    q.normal[0] = s.nx[i], q.normal[1] = s.ny[i], q.normal[2] = s.nz[i];
    q.rgb[0] = (unsigned char)(s.r[i] / s.weight[i] + 0.5f);
    q.rgb[1] = (unsigned char)(s.g[i] / s.weight[i] + 0.5f);
    q.rgb[2] = (unsigned char)(s.b[i] / s.weight[i] + 0.5f);
}

static Pair pair(const Map& m, const Map& o) {
    Pair p;
    double apart[3] = {m.C[0] - o.C[0], m.C[1] - o.C[1], m.C[2] - o.C[2]};
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            double v = 0;
            for (int k = 0; k < 3; k++) v += o.R[3 * r + k] * m.R[3 * c + k];
            p.A[3 * r + c] = (float)v;
            p.Rw[3 * r + c] = (float)o.R[3 * c + r];
        }
        p.b[r] = (float)(o.R[3 * r] * apart[0] + o.R[3 * r + 1] * apart[1] + o.R[3 * r + 2] * apart[2]);
    }
    p.fx = (float)m.K[0], p.fy = (float)m.K[4], p.cx = (float)m.K[2], p.cy = (float)m.K[5];
    p.gx = (float)o.K[0], p.gy = (float)o.K[4], p.px = (float)o.K[2], p.py = (float)o.K[5];
    return p;
}

#define API extern "C" __declspec(dllexport)

API const char* fuse_error() { return message; }

API int fuse_ready() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

API void fuse_close() {
    for (int i = 0; i < slots; i++) cudaFree(maps[i].depth);
    delete[] maps;
    maps = 0;
    slots = 0;
    ref = -1;
    cudaFree(arena);
    cudaFree(stage_depth);
    arena = stage_depth = 0;
}

// Makes room for as many maps of up to pixels pixels as fit, at most most. Returns how many,
// or 0 with the reason in fuse_error(). spare: bytes of the card to leave alone.
API int fuse_open(long long pixels, int most, long long spare) {
    fuse_close();
    room = pixels;
    size_t extra = room * (4 * 9 + 2 * 3), staging = LOAD * 23 > room * 4 ? LOAD * 23 : room * 4;
    if (cudaMalloc(&arena, extra) != cudaSuccess || cudaMalloc(&stage_depth, staging) != cudaSuccess) {
        snprintf(message, sizeof message, "out of memory");
        fuse_close();
        return 0;
    }
    float* a = arena;
    float** parts[] = {&sum.weight, &sum.depth, &sum.nx, &sum.ny, &sum.nz, &sum.r, &sum.g, &sum.b, &sum.mean};
    for (float** part : parts) *part = a, a += room;
    sum.agree = (unsigned short*)a;
    sum.through = sum.agree + room;
    sum.lost = sum.through + room;
    stage_normal = stage_depth + LOAD;
    stage_conf = stage_normal + 3 * LOAD;
    stage_rgb = (unsigned char*)(stage_conf + LOAD);
    maps = new Map[most]();
    while (slots < most) {
        size_t left = 0, all = 0;
        cudaMemGetInfo(&left, &all);
        // What is left over has to hold the points of one photo.
        if (left < (size_t)spare + 12 * room) break;
        if (cudaMalloc(&maps[slots].depth, 12 * room) != cudaSuccess) break;
        maps[slots].normal = (unsigned*)(maps[slots].depth + room);
        maps[slots].shade = maps[slots].normal + room;
        slots++;
    }
    if (slots < 2) {
        snprintf(message, sizeof message, "out of memory");
        fuse_close();
        return 0;
    }
    return slots;
}

// depth, normal and conf as in an OpenMVS depth map; rgb is the photo at the same size.
API int fuse_load(int slot, int width, int height, const float* depth, const float* normal,
                  const float* conf, const unsigned char* rgb, const double* K, const double* R,
                  const double* C) {
    size_t n = (size_t)width * height;
    if (slot < 0 || slot >= slots || n > room) {
        snprintf(message, sizeof message, "no room for this depth map");
        return 1;
    }
    Map& m = maps[slot];
    m.width = width, m.height = height;
    for (int i = 0; i < 9; i++) m.K[i] = K[i], m.R[i] = R[i];
    for (int i = 0; i < 3; i++) m.C[i] = C[i];
    for (size_t at = 0; at < n; at += LOAD) {
        size_t k = n - at < LOAD ? n - at : LOAD;
        CHECK(cudaMemcpy(stage_depth, depth + at, 4 * k, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(stage_normal, normal + 3 * at, 12 * k, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(stage_conf, conf + at, 4 * k, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(stage_rgb, rgb + 3 * at, 3 * k, cudaMemcpyHostToDevice));
        pack_kernel<<<(unsigned)((k + 255) / 256), 256>>>(
            (int)k, stage_depth, stage_normal, stage_conf, stage_rgb, m.depth + at, m.normal + at,
            m.shade + at);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());  // the next part goes to the same place
    }
    CHECK(cudaDeviceSynchronize());
    return 0;
}

static int look(int slot) {
    const Map &m = maps[ref], &o = maps[slot];
    dim3 blocks((m.width + 15) / 16, (m.height + 15) / 16);
    look_kernel<<<blocks, dim3(16, 16)>>>(m, o, pair(m, o), rules, sum, round_ == 1, slot == ref);
    CHECK(cudaGetLastError());
    return 0;
}

// Starts a photo. Then fuse_look for each neighbour, fuse_turn, the same looks again, fuse_take.
API int fuse_start(int slot, float near_, float turn, float sharp, float through, int least,
                   int most_through) {
    ref = slot;
    round_ = 0;
    rules = {near_, turn, sharp, through, least, most_through};
    CHECK(cudaMemset(arena, 0, room * (4 * 9 + 2 * 3)));
    return look(ref);
}

API int fuse_look(int slot) { return look(slot); }

API int fuse_turn() {
    int n = maps[ref].width * maps[ref].height;
    turn_kernel<<<(n + 255) / 256, 256>>>(n, maps[ref].depth, sum, rules);
    CHECK(cudaGetLastError());
    round_ = 1;
    return look(ref);
}

// Writes the photo's points to out (room for capacity of them). Returns how many, or -1.
API int fuse_take(Point* out, int capacity) {
    const Map& m = maps[ref];
    int n = m.width * m.height;
    unsigned* place = (unsigned*)stage_depth;  // free until the next load
    unsigned last = 0, end = 0;
    flag_kernel<<<(n + 255) / 256, 256>>>(n, sum, rules, place);
    if (cudaMemcpy(&last, place + n - 1, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    try {
        thrust::device_ptr<unsigned> p(place);
        thrust::exclusive_scan(p, p + n, p);
    } catch (const std::exception& e) {
        snprintf(message, sizeof message, "%s", e.what());
        return -1;
    }
    if (cudaMemcpy(&end, place + n - 1, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    unsigned total = end + last;
    if ((int)total > capacity) {
        snprintf(message, sizeof message, "too many points");
        return -1;
    }
    if (!total) return 0;
    Point* made = 0;
    if (cudaMalloc(&made, sizeof(Point) * (size_t)total) != cudaSuccess) {
        snprintf(message, sizeof message, "out of memory");
        return -1;
    }
    write_kernel<<<(n + 255) / 256, 256>>>(m.width, n, pair(m, m), (float)m.C[0], (float)m.C[1],
                                           (float)m.C[2], sum, place, total, made);
    cudaError_t status = cudaMemcpy(out, made, sizeof(Point) * (size_t)total, cudaMemcpyDeviceToHost);
    cudaFree(made);
    if (status != cudaSuccess) {
        snprintf(message, sizeof message, "%s", cudaGetErrorString(status));
        return -1;
    }
    return (int)total;
}
