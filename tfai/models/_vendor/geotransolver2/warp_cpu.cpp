// CPU approximation of capped Warp hash-grid queries.
// Buckets retain original point order. The NVIDIA implementation can differ
// in bucket ordering or float rounding.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
constexpr int side = 128;

int cell(int x, int y, int z)
{
    return ((z & 127) * side + (y & 127)) * side + (x & 127);
}
}

extern "C" int capped_radius_query(const float* points, int count,
                                    const float* queries, int query_count,
                                    float radius, int cap, std::int32_t* output)
{
    try {
        const float inverse_width = 1.0f / (0.5f * radius);
        const float squared_radius = radius * radius;
        std::vector<int> ends(side * side * side + 1, 0);
        std::vector<int> cells(count);
        for (int i = 0; i < count; ++i) {
            const float* p = points + 3LL * i;
            cells[i] = cell(int(p[0] * inverse_width), int(p[1] * inverse_width),
                            int(p[2] * inverse_width));
            ++ends[cells[i] + 1];
        }
        for (std::size_t i = 1; i < ends.size(); ++i)
            ends[i] += ends[i - 1];
        auto cursor = ends;
        std::vector<int> ids(count);
        for (int i = 0; i < count; ++i)
            ids[cursor[cells[i]]++] = i;

        for (int i = 0; i < query_count; ++i) {
            const float* q = queries + 3LL * i;
            std::int32_t* row = output + 1LL * i * cap;
            int lo[3], hi[3];
            for (int axis = 0; axis < 3; ++axis) {
                lo[axis] = int((q[axis] - radius) * inverse_width);
                hi[axis] = std::min(int((q[axis] + radius) * inverse_width),
                                    lo[axis] + side - 1);
            }
            int found = 0;
            for (int z = lo[2]; z <= hi[2] && found < cap; ++z) {
                for (int y = lo[1]; y <= hi[1] && found < cap; ++y) {
                    for (int x = lo[0]; x <= hi[0] && found < cap; ++x) {
                        const int bucket = cell(x, y, z);
                        for (int p = ends[bucket]; p < ends[bucket + 1] && found < cap; ++p) {
                            const int id = ids[p];
                            const float* v = points + 3LL * id;
                            const float dx = q[0] - v[0];
                            const float dy = q[1] - v[1];
                            const float dz = q[2] - v[2];
                            if (dx * dx + dy * dy + dz * dz <= squared_radius)
                                row[found++] = id;
                        }
                    }
                }
            }
            std::fill(row + found, row + cap, -1);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
