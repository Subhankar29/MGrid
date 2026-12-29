#ifndef MGRID_METRICOBJECT_H
#define MGRID_METRICOBJECT_H

#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

enum class MetricType {
    L2,
    L1,
    CUSTOM
};

using MetricDistanceFn =
    std::function<double(const std::vector<double>&, const std::vector<double>&)>;

struct MetricObject {
    int id = -1;
    std::vector<double> features;
    double distance = 0.0;

    MetricObject() = default;

    MetricObject(int objectId, std::vector<double> objectFeatures, double dist = 0.0)
        : id(objectId), features(std::move(objectFeatures)), distance(dist) {}

    MetricObject(std::vector<double> objectFeatures)
        : id(-1), features(std::move(objectFeatures)), distance(0.0) {}

    bool operator==(const MetricObject& other) const noexcept {
        return id == other.id && features == other.features;
    }

    bool operator!=(const MetricObject& other) const noexcept {
        return !(*this == other);
    }
};

inline double computeL2DistanceRaw(const double* a, const double* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        const double d0 = a[i] - b[i];
        const double d1 = a[i + 1] - b[i + 1];
        const double d2 = a[i + 2] - b[i + 2];
        const double d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        const double d = a[i] - b[i];
        tail += d * d;
    }

    return std::sqrt(((s0 + s1) + (s2 + s3)) + tail);
}

inline double computeL1DistanceRaw(const double* a, const double* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        s0 += std::abs(a[i] - b[i]);
        s1 += std::abs(a[i + 1] - b[i + 1]);
        s2 += std::abs(a[i + 2] - b[i + 2]);
        s3 += std::abs(a[i + 3] - b[i + 3]);
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        tail += std::abs(a[i] - b[i]);
    }

    return ((s0 + s1) + (s2 + s3)) + tail;
}

inline double computeL2DistanceFloatRaw(const float* a, const float* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        const double d0 = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        const double d1 = static_cast<double>(a[i + 1]) - static_cast<double>(b[i + 1]);
        const double d2 = static_cast<double>(a[i + 2]) - static_cast<double>(b[i + 2]);
        const double d3 = static_cast<double>(a[i + 3]) - static_cast<double>(b[i + 3]);
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        tail += d * d;
    }

    return std::sqrt(((s0 + s1) + (s2 + s3)) + tail);
}

inline double computeL1DistanceFloatRaw(const float* a, const float* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        s0 += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        s1 += std::abs(static_cast<double>(a[i + 1]) - static_cast<double>(b[i + 1]));
        s2 += std::abs(static_cast<double>(a[i + 2]) - static_cast<double>(b[i + 2]));
        s3 += std::abs(static_cast<double>(a[i + 3]) - static_cast<double>(b[i + 3]));
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        tail += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    }

    return ((s0 + s1) + (s2 + s3)) + tail;
}

inline double computeL2DistanceDoubleFloatRaw(const double* a, const float* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        const double d0 = a[i] - static_cast<double>(b[i]);
        const double d1 = a[i + 1] - static_cast<double>(b[i + 1]);
        const double d2 = a[i + 2] - static_cast<double>(b[i + 2]);
        const double d3 = a[i + 3] - static_cast<double>(b[i + 3]);
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        const double d = a[i] - static_cast<double>(b[i]);
        tail += d * d;
    }

    return std::sqrt(((s0 + s1) + (s2 + s3)) + tail);
}

inline double computeL1DistanceDoubleFloatRaw(const double* a, const float* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        s0 += std::abs(a[i] - static_cast<double>(b[i]));
        s1 += std::abs(a[i + 1] - static_cast<double>(b[i + 1]));
        s2 += std::abs(a[i + 2] - static_cast<double>(b[i + 2]));
        s3 += std::abs(a[i + 3] - static_cast<double>(b[i + 3]));
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        tail += std::abs(a[i] - static_cast<double>(b[i]));
    }

    return ((s0 + s1) + (s2 + s3)) + tail;
}

// Pure float32 8-wide unrolled squared-L2 (no sqrt, auto-vectorizes to AVX2/NEON FMA)
inline float computeL2SquaredFloatRaw(const float* a, const float* b, std::size_t dim) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    float s4 = 0.0f;
    float s5 = 0.0f;
    float s6 = 0.0f;
    float s7 = 0.0f;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(7);
    for (; i < limit; i += 8) {
        const float d0 = a[i] - b[i];
        const float d1 = a[i + 1] - b[i + 1];
        const float d2 = a[i + 2] - b[i + 2];
        const float d3 = a[i + 3] - b[i + 3];
        const float d4 = a[i + 4] - b[i + 4];
        const float d5 = a[i + 5] - b[i + 5];
        const float d6 = a[i + 6] - b[i + 6];
        const float d7 = a[i + 7] - b[i + 7];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }

    float tail = 0.0f;
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        tail += d * d;
    }

    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail;
}

// Pure float32 8-wide unrolled L1 (auto-vectorizes to AVX2/NEON)
inline float computeL1FloatRaw(const float* a, const float* b, std::size_t dim) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    float s4 = 0.0f;
    float s5 = 0.0f;
    float s6 = 0.0f;
    float s7 = 0.0f;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(7);
    for (; i < limit; i += 8) {
        s0 += std::abs(a[i] - b[i]);
        s1 += std::abs(a[i + 1] - b[i + 1]);
        s2 += std::abs(a[i + 2] - b[i + 2]);
        s3 += std::abs(a[i + 3] - b[i + 3]);
        s4 += std::abs(a[i + 4] - b[i + 4]);
        s5 += std::abs(a[i + 5] - b[i + 5]);
        s6 += std::abs(a[i + 6] - b[i + 6]);
        s7 += std::abs(a[i + 7] - b[i + 7]);
    }

    float tail = 0.0f;
    for (; i < dim; ++i) {
        tail += std::abs(a[i] - b[i]);
    }

    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail;
}

// Double-precision squared-L2 (skips sqrt on rejected candidates)
inline double computeL2SquaredDoubleRaw(const double* a, const double* b, std::size_t dim) noexcept {
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    std::size_t i = 0;
    const std::size_t limit = dim & ~static_cast<std::size_t>(3);
    for (; i < limit; i += 4) {
        const double d0 = a[i] - b[i];
        const double d1 = a[i + 1] - b[i + 1];
        const double d2 = a[i + 2] - b[i + 2];
        const double d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }

    double tail = 0.0;
    for (; i < dim; ++i) {
        const double d = a[i] - b[i];
        tail += d * d;
    }

    return ((s0 + s1) + (s2 + s3)) + tail;
}

inline double computeL2Distance(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vectors must be of the same size for L2 distance");
    }
    return computeL2DistanceRaw(a.data(), b.data(), a.size());
}

inline double computeL1Distance(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vectors must be of the same size for L1 distance");
    }
    return computeL1DistanceRaw(a.data(), b.data(), a.size());
}

inline double computeMetricDistance(
    const std::vector<double>& a,
    const std::vector<double>& b,
    MetricType metricType,
    const MetricDistanceFn& customFn = nullptr) {
    switch (metricType) {
        case MetricType::L2:
            return computeL2Distance(a, b);
        case MetricType::L1:
            return computeL1Distance(a, b);
        case MetricType::CUSTOM:
            if (!customFn) {
                throw std::invalid_argument("Custom MetricDistanceFn must be non-null when MetricType::CUSTOM is used");
            }
            return customFn(a, b);
    }
    return computeL2Distance(a, b);
}

#endif // MGRID_METRICOBJECT_H
