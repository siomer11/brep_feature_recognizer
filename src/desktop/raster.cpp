// Orthographic CPU renderer. Input vertices: screen x, y, depth, cut distance,
// directional light. A second depth range places translucent stock behind features.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
struct Vertex { float x, y, z, cut, light; };
struct Triangle { int a, b, c; };

inline unsigned shade(unsigned color, float light) {
    auto channel = [light](unsigned x) {
        return static_cast<unsigned>(std::min(255.f, (x & 255) * light));
    };
    return 0xff000000u | channel(color >> 16) << 16 | channel(color >> 8) << 8 | channel(color);
}
}

extern "C" __declspec(dllexport) void draw_mesh(
    int width, int height, int n, const Vertex *points, const Triangle *indices,
    const int *faces, const unsigned *colors, const int *ghost,
    unsigned *pixels, int *ids, float *depth) {
    for (int i = 0; i < n; ++i) {
        const int id = faces[i];
        if (!colors[id]) continue;
        const auto &tri = indices[i];
        const auto &a = points[tri.a], &b = points[tri.b], &c = points[tri.c];
        if (a.cut < 0 && b.cut < 0 && c.cut < 0) continue;
        float bx = b.x - a.x, by = b.y - a.y, cx = c.x - a.x, cy = c.y - a.y;
        float det = bx * cy - by * cx;
        if (std::abs(det) < 1e-6f) continue;
        float inv = 1.f / det;
        int left = std::max(0, int(std::min({a.x, b.x, c.x})));
        int right = std::min(width-1, int(std::max({a.x, b.x, c.x})));
        int top = std::max(0, int(std::min({a.y, b.y, c.y})));
        int bottom = std::min(height-1, int(std::max({a.y, b.y, c.y})));
        for (int y = top; y <= bottom; ++y) {
            float dy = y + .5f - a.y;
            for (int x = left; x <= right; ++x) {
                float dx = x + .5f - a.x;
                float v = (dx * cy - dy * cx) * inv;
                float w = (dy * bx - dx * by) * inv;
                float u = 1.f - v - w;
                if (u < -1e-5f || v < -1e-5f || w < -1e-5f) continue;
                if (u*a.cut + v*b.cut + w*c.cut < 0) continue;
                int k = y*width + x;
                float z = u*a.z + v*b.z + w*c.z - (ghost[id] ? 8.f : 0.f);
                if (z <= depth[k]) continue;
                float light = std::abs(u*a.light + v*b.light + w*c.light);
                pixels[k] = shade(colors[id], ghost[id] ? .91f + .09f*light : .69f + .41f*light);
                ids[k] = id;
                depth[k] = z;
            }
        }
    }
    // Draw boundaries between CAD faces, never the tessellation diagonals.
    for (int y = 1; y < height-1; ++y)
        for (int x = 1; x < width-1; ++x) {
            int k = y*width + x, f = ids[k];
            if (f < 0) continue;
            if (f != ids[k-1] || f != ids[k-width] || ids[k+1] < 0 || ids[k+width] < 0)
                pixels[k] = shade(pixels[k], ghost[f] ? .86f : .63f);
        }
}
