#include "MGrid.h"
#include "../Pivot/PivotIncrementalSelection.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

struct MGridMMapRegion {
    const float* data = nullptr;
    std::size_t byteSize = 0;
    int fd = -1;
    std::string path;

    ~MGridMMapRegion() {
#if defined(__unix__) || defined(__APPLE__)
        if (data != nullptr && data != MAP_FAILED && byteSize > 0) {
            ::munmap(const_cast<float*>(data), byteSize);
        }
        if (fd >= 0) {
            ::close(fd);
        }
#endif
    }
};

namespace {

std::shared_ptr<MGridMMapRegion> mapFloatFileReadOnly(const std::string& path,
                                                      std::size_t expectedFloats) {
#if defined(__unix__) || defined(__APPLE__)
    const std::size_t expectedBytes = expectedFloats * sizeof(float);
    if (expectedBytes == 0) {
        return nullptr;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open mmap Level-3 file for reading: " + path);
    }
    void* mapped = ::mmap(nullptr, expectedBytes, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for Level-3 file: " + path);
    }
#ifdef MADV_RANDOM
    (void)::madvise(mapped, expectedBytes, MADV_RANDOM);
#endif
    auto region = std::make_shared<MGridMMapRegion>();
    region->data = static_cast<const float*>(mapped);
    region->byteSize = expectedBytes;
    region->fd = fd;
    region->path = path;
    return region;
#else
    (void)path;
    (void)expectedFloats;
    throw std::runtime_error("POSIX mmap is not supported on this platform");
#endif
}

double computePruningEpsForDim(std::size_t dim, double d_pq, double radius) noexcept {
    const double safeDim = static_cast<double>(std::max<std::size_t>(1, dim));
    const double scale = 8.0 + 2.0 * std::sqrt(safeDim);
    const double mag = std::max({1.0, std::abs(d_pq), std::abs(radius)});
    return scale * std::numeric_limits<double>::epsilon() * mag;
}

// Pure-C++17 Parallel Covariance + Householder Tridiagonalization (tred2) + Transposed Implicit QL (tql2)
// eigensolver -> exact orthogonal Q (||Q Q^T - I||_inf < 1e-12) ordered by descending eigenvalue,
// running in ~O(D^3) with 100% contiguous row-major eigenvector updates (fast up to D=1536+).
bool computePcaOrthogonalBasis(const float* data,
                               std::size_t count,
                               std::size_t dim,
                               std::uint64_t seed,
                               std::vector<double>& outMean,
                               std::vector<double>& outBasisRowMajor) {
    if (data == nullptr || count < 2 || dim < 2) {
        return false;
    }

    const std::size_t nThreads = std::max<std::size_t>(1u, std::thread::hardware_concurrency());
    const std::size_t targetSample = (dim >= 512u) ? 8192u : 16384u;
    const std::size_t sampleSize = std::min<std::size_t>(count, targetSample);
    std::vector<std::size_t> sampleIdx;
    sampleIdx.reserve(sampleSize);
    if (sampleSize == count) {
        sampleIdx.resize(count);
        std::iota(sampleIdx.begin(), sampleIdx.end(), static_cast<std::size_t>(0));
    } else {
        std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
        std::unordered_map<std::size_t, std::size_t> swapped;
        swapped.reserve(sampleSize * 2);
        for (std::size_t i = 0; i < sampleSize; ++i) {
            std::uniform_int_distribution<std::size_t> dist(i, count - 1);
            const std::size_t j = dist(rng);
            const std::size_t vi = swapped.count(i) ? swapped[i] : i;
            const std::size_t vj = swapped.count(j) ? swapped[j] : j;
            sampleIdx.push_back(vj);
            swapped[j] = vi;
        }
    }

    // 1. Sample mean
    std::vector<double> mean(dim, 0.0);
    for (std::size_t idx : sampleIdx) {
        const float* row = data + idx * dim;
        for (std::size_t d = 0; d < dim; ++d) {
            mean[d] += static_cast<double>(row[d]);
        }
    }
    const double invN = 1.0 / static_cast<double>(sampleSize);
    for (std::size_t d = 0; d < dim; ++d) {
        mean[d] *= invN;
    }

    // 2. Parallel symmetric sample covariance matrix A = (1/M) sum (x - mean)(x - mean)^T
    std::vector<double> A(dim * dim, 0.0);
    const std::size_t covThreads =
        (sampleSize >= 512u && dim >= 64u) ? std::min(nThreads, sampleSize / 256u) : 1u;
    if (covThreads <= 1u) {
        std::vector<double> centered(dim, 0.0);
        for (std::size_t idx : sampleIdx) {
            const float* row = data + idx * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                centered[d] = static_cast<double>(row[d]) - mean[d];
            }
            for (std::size_t i = 0; i < dim; ++i) {
                const double ci = centered[i];
                double* aRow = &A[i * dim];
                for (std::size_t j = i; j < dim; ++j) {
                    aRow[j] += ci * centered[j];
                }
            }
        }
    } else {
        std::vector<std::vector<double>> partialA(covThreads, std::vector<double>(dim * dim, 0.0));
        std::vector<std::thread> workers;
        workers.reserve(covThreads);
        for (std::size_t t = 0; t < covThreads; ++t) {
            const std::size_t begin = (sampleSize * t) / covThreads;
            const std::size_t end = (sampleSize * (t + 1)) / covThreads;
            workers.emplace_back([&, t, begin, end]() {
                auto& localA = partialA[t];
                std::vector<double> centered(dim, 0.0);
                for (std::size_t s = begin; s < end; ++s) {
                    const float* row = data + sampleIdx[s] * dim;
                    for (std::size_t d = 0; d < dim; ++d) {
                        centered[d] = static_cast<double>(row[d]) - mean[d];
                    }
                    for (std::size_t i = 0; i < dim; ++i) {
                        const double ci = centered[i];
                        double* aRow = &localA[i * dim];
                        for (std::size_t j = i; j < dim; ++j) {
                            aRow[j] += ci * centered[j];
                        }
                    }
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        for (std::size_t t = 0; t < covThreads; ++t) {
            const auto& localA = partialA[t];
            for (std::size_t i = 0; i < dim; ++i) {
                double* dstRow = &A[i * dim];
                const double* srcRow = &localA[i * dim];
                for (std::size_t j = i; j < dim; ++j) {
                    dstRow[j] += srcRow[j];
                }
            }
        }
    }
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = i; j < dim; ++j) {
            const double v = A[i * dim + j] * invN;
            A[i * dim + j] = v;
            A[j * dim + i] = v;
        }
    }

    // 3. Householder reduction to symmetric tridiagonal form (EISPACK tred2)
    //    Stores lower triangle of A in-place; accumulates transposed orthogonal Q (QT[col, row] = Q[row, col])
    //    for 100% contiguous row-major vector updates.
    std::vector<double> diag(dim, 0.0);
    std::vector<double> off(dim, 0.0);

    for (std::size_t i = dim - 1; i > 0; --i) {
        const std::size_t l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        double* aRowI = &A[i * dim];

        if (l > 0) {
            for (std::size_t k = 0; k <= l; ++k) {
                scale += std::abs(aRowI[k]);
            }
            if (scale == 0.0) {
                off[i] = aRowI[l];
            } else {
                const double invScale = 1.0 / scale;
                for (std::size_t k = 0; k <= l; ++k) {
                    aRowI[k] *= invScale;
                    h += aRowI[k] * aRowI[k];
                }
                double f = aRowI[l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                off[i] = scale * g;
                h -= f * g;
                aRowI[l] = f - g;
                f = 0.0;
                const double invH = 1.0 / h;
                for (std::size_t j = 0; j <= l; ++j) {
                    A[j * dim + i] = aRowI[j] * invH;
                    const double* aRowJ = &A[j * dim];
                    double sum = 0.0;
                    for (std::size_t k = 0; k <= j; ++k) {
                        sum += aRowJ[k] * aRowI[k];
                    }
                    for (std::size_t k = j + 1; k <= l; ++k) {
                        sum += A[k * dim + j] * aRowI[k];
                    }
                    off[j] = sum * invH;
                    f += off[j] * aRowI[j];
                }
                const double hh = f / (h + h);
                for (std::size_t j = 0; j <= l; ++j) {
                    const double fj = aRowI[j];
                    const double gj = off[j] - hh * fj;
                    off[j] = gj;
                    double* aRowJ = &A[j * dim];
                    for (std::size_t k = 0; k <= j; ++k) {
                        aRowJ[k] -= (fj * off[k] + gj * aRowI[k]);
                    }
                }
            }
        } else {
            off[i] = aRowI[l];
        }
        diag[i] = h;
    }
    diag[0] = 0.0;
    off[0] = 0.0;

    // Accumulate Householder reflections into transposed QT (QT[j * dim + k] = Q[k * dim + j])
    std::vector<double> QT(dim * dim, 0.0);
    std::vector<double> vBuf(dim, 0.0);
    for (std::size_t i = 0; i < dim; ++i) {
        if (diag[i] != 0.0) {
            const double* uRow = &A[i * dim];
            for (std::size_t k = 0; k < i; ++k) {
                vBuf[k] = A[k * dim + i];
            }
            for (std::size_t j = 0; j < i; ++j) {
                double* qRowJ = &QT[j * dim];
                double g = 0.0;
                for (std::size_t k = 0; k < i; ++k) {
                    g += uRow[k] * qRowJ[k];
                }
                for (std::size_t k = 0; k < i; ++k) {
                    qRowJ[k] -= g * vBuf[k];
                }
            }
        }
        diag[i] = A[i * dim + i];
        QT[i * dim + i] = 1.0;
    }
    std::vector<double>().swap(A);
    std::vector<double>().swap(vBuf);

    // 4. Symmetric tridiagonal implicit QL algorithm (EISPACK tql2) on contiguous rows of QT
    for (std::size_t i = 1; i < dim; ++i) {
        off[i - 1] = off[i];
    }
    off[dim - 1] = 0.0;

    double fShift = 0.0;
    double tst1 = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();

    for (std::size_t l = 0; l < dim; ++l) {
        tst1 = std::max(tst1, std::abs(diag[l]) + std::abs(off[l]));
        std::size_t m = l;
        while (m + 1 < dim && std::abs(off[m]) > eps * tst1) {
            ++m;
        }

        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 60) {
                    return false;
                }
                double g = diag[l];
                double p = (diag[l + 1] - g) / (2.0 * off[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0.0) {
                    r = -r;
                }
                diag[l] = off[l] / (p + r);
                diag[l + 1] = off[l] * (p + r);
                const double dl1 = diag[l + 1];
                const double h = g - diag[l];
                for (std::size_t i = l + 2; i < dim; ++i) {
                    diag[i] -= h;
                }
                fShift += h;

                // Implicit QL transformation
                p = diag[m];
                double c = 1.0;
                double c2 = c;
                double c3 = c;
                const double el1 = off[l + 1];
                double s = 0.0;
                double s2 = 0.0;
                for (std::size_t i = m; i-- > l;) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * off[i];
                    const double hi = c * p;
                    r = std::hypot(p, off[i]);
                    off[i + 1] = s * r;
                    s = off[i] / r;
                    c = p / r;
                    p = c * diag[i] - s * g;
                    diag[i + 1] = hi + s * (c * g + s * diag[i]);

                    // Rotate two contiguous eigenvector rows in QT
                    double* rowI = &QT[i * dim];
                    double* rowIp1 = &QT[(i + 1) * dim];
                    for (std::size_t k = 0; k < dim; ++k) {
                        const double vIp1 = rowIp1[k];
                        const double vI = rowI[k];
                        rowIp1[k] = s * vI + c * vIp1;
                        rowI[k] = c * vI - s * vIp1;
                    }
                }
                p = -s * s2 * c3 * el1 * off[l] / dl1;
                off[l] = s * p;
                diag[l] = c * p;
            } while (std::abs(off[l]) > eps * tst1);
        }
        diag[l] += fShift;
        off[l] = 0.0;
    }

    // 5. Sort eigenvectors by descending eigenvalue and pack row-major into Q
    std::vector<std::pair<double, std::size_t>> eigOrder(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        eigOrder[i] = {diag[i], i};
    }
    std::sort(eigOrder.begin(), eigOrder.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    outBasisRowMajor.assign(dim * dim, 0.0);
    for (std::size_t row = 0; row < dim; ++row) {
        const std::size_t srcRow = eigOrder[row].second;
        const double* src = &QT[srcRow * dim];
        double* dst = &outBasisRowMajor[row * dim];
        double normSq = 0.0;
        for (std::size_t j = 0; j < dim; ++j) {
            normSq += src[j] * src[j];
        }
        const double invNorm = (normSq > 0.0) ? (1.0 / std::sqrt(normSq)) : 0.0;
        for (std::size_t j = 0; j < dim; ++j) {
            dst[j] = src[j] * invNorm;
        }
    }
    std::vector<double>().swap(QT);

    // 6. Verify strict orthogonality ||Q Q^T - I||_inf < 1e-8 (parallelized for large D)
    double maxErr = 0.0;
    const std::size_t chkThreads = (dim >= 256u) ? std::min(nThreads, dim / 32u) : 1u;
    if (chkThreads <= 1u) {
        for (std::size_t i = 0; i < dim; ++i) {
            const double* qi = &outBasisRowMajor[i * dim];
            for (std::size_t j = i; j < dim; ++j) {
                const double* qj = &outBasisRowMajor[j * dim];
                double dot = 0.0;
                for (std::size_t d = 0; d < dim; ++d) {
                    dot += qi[d] * qj[d];
                }
                const double target = (i == j) ? 1.0 : 0.0;
                maxErr = std::max(maxErr, std::abs(dot - target));
            }
        }
    } else {
        std::vector<double> threadMax(chkThreads, 0.0);
        std::atomic<std::size_t> nextRow{0};
        std::vector<std::thread> workers;
        workers.reserve(chkThreads);
        for (std::size_t t = 0; t < chkThreads; ++t) {
            workers.emplace_back([&, t]() {
                double localMax = 0.0;
                while (true) {
                    const std::size_t i = nextRow.fetch_add(1, std::memory_order_relaxed);
                    if (i >= dim) {
                        break;
                    }
                    const double* qi = &outBasisRowMajor[i * dim];
                    for (std::size_t j = i; j < dim; ++j) {
                        const double* qj = &outBasisRowMajor[j * dim];
                        double dot = 0.0;
                        for (std::size_t d = 0; d < dim; ++d) {
                            dot += qi[d] * qj[d];
                        }
                        const double target = (i == j) ? 1.0 : 0.0;
                        localMax = std::max(localMax, std::abs(dot - target));
                    }
                }
                threadMax[t] = localMax;
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        for (double e : threadMax) {
            maxErr = std::max(maxErr, e);
        }
    }
    if (maxErr < 1e-8) {
        outMean = std::move(mean);
        return true;
    }
    return false;
}

// Cache-blocked batch centered orthogonal rotation (exact double accumulation):
// Processes up to 16 vectors per Q-row tile so Q is loaded 16x fewer times from L3/DRAM
// at D=768..1536 while keeping exact double precision.
void rotateBatchCenteredDoubleToFloat(const float* const* srcPtrs,
                                      std::size_t batchCount,
                                      const double* pcaMean,
                                      const double* pcaBasis,
                                      std::size_t dim,
                                      std::size_t outRows,
                                      std::vector<double>& centeredBatchScratch,
                                      float* dst,
                                      std::size_t dstStride) noexcept {
    constexpr std::size_t kMaxBatch = 16;
    if (centeredBatchScratch.size() < kMaxBatch * dim) {
        centeredBatchScratch.resize(kMaxBatch * dim);
    }

    for (std::size_t b0 = 0; b0 < batchCount; b0 += kMaxBatch) {
        const std::size_t bLen = std::min(kMaxBatch, batchCount - b0);
        for (std::size_t b = 0; b < bLen; ++b) {
            const float* src = srcPtrs[b0 + b];
            double* cen = &centeredBatchScratch[b * dim];
            for (std::size_t d = 0; d < dim; ++d) {
                cen[d] = static_cast<double>(src[d]) - pcaMean[d];
            }
        }

        const std::size_t lim4 = dim & ~static_cast<std::size_t>(3);
        for (std::size_t r = 0; r < outRows; ++r) {
            const double* qRow = pcaBasis + r * dim;
            std::size_t b = 0;
            for (; b + 4 <= bLen; b += 4) {
                const double* c0 = &centeredBatchScratch[(b + 0) * dim];
                const double* c1 = &centeredBatchScratch[(b + 1) * dim];
                const double* c2 = &centeredBatchScratch[(b + 2) * dim];
                const double* c3 = &centeredBatchScratch[(b + 3) * dim];
                double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
                std::size_t d = 0;
                for (; d < lim4; d += 4) {
                    const double q0 = qRow[d];
                    const double q1 = qRow[d + 1];
                    const double q2 = qRow[d + 2];
                    const double q3 = qRow[d + 3];
                    acc0 += q0 * c0[d] + q1 * c0[d + 1] + q2 * c0[d + 2] + q3 * c0[d + 3];
                    acc1 += q0 * c1[d] + q1 * c1[d + 1] + q2 * c1[d + 2] + q3 * c1[d + 3];
                    acc2 += q0 * c2[d] + q1 * c2[d + 1] + q2 * c2[d + 2] + q3 * c2[d + 3];
                    acc3 += q0 * c3[d] + q1 * c3[d + 1] + q2 * c3[d + 2] + q3 * c3[d + 3];
                }
                for (; d < dim; ++d) {
                    const double qv = qRow[d];
                    acc0 += qv * c0[d];
                    acc1 += qv * c1[d];
                    acc2 += qv * c2[d];
                    acc3 += qv * c3[d];
                }
                dst[(b0 + b + 0) * dstStride + r] = static_cast<float>(acc0);
                dst[(b0 + b + 1) * dstStride + r] = static_cast<float>(acc1);
                dst[(b0 + b + 2) * dstStride + r] = static_cast<float>(acc2);
                dst[(b0 + b + 3) * dstStride + r] = static_cast<float>(acc3);
            }
            for (; b < bLen; ++b) {
                const double* cen = &centeredBatchScratch[b * dim];
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                std::size_t d = 0;
                for (; d < lim4; d += 4) {
                    s0 += qRow[d] * cen[d];
                    s1 += qRow[d + 1] * cen[d + 1];
                    s2 += qRow[d + 2] * cen[d + 2];
                    s3 += qRow[d + 3] * cen[d + 3];
                }
                double tail = 0.0;
                for (; d < dim; ++d) {
                    tail += qRow[d] * cen[d];
                }
                dst[(b0 + b) * dstStride + r] = static_cast<float>(((s0 + s1) + (s2 + s3)) + tail);
            }
        }
    }
}

int mapDistToRingInMap(
    const std::map<int, std::pair<double, double>>& ringMap,
    double dist) {
    if (ringMap.empty()) {
        return 1;
    }
    for (const auto& kv : ringMap) {
        if (dist <= kv.second.second) {
            return kv.first;
        }
    }
    return ringMap.rbegin()->first;
}

} // namespace

MGrid::MGrid(const std::vector<std::vector<double>>& inputObjects,
             int requestedPivots,
             int requestedRings,
             int requestedClusters,
             MetricType metricType,
             MetricDistanceFn customDist,
             bool usePseudoGrid)
    : metricObjects(inputObjects),
      metricType_(metricType),
      customDist_(std::move(customDist)),
      usePseudoGrid_(usePseudoGrid) {
    if (metricType_ == MetricType::CUSTOM && !customDist_) {
        throw std::invalid_argument(
            "MGrid requires a non-null MetricDistanceFn when MetricType::CUSTOM is selected");
    }
    buildIndex(requestedPivots, requestedRings, requestedClusters);
}

MGrid::MGrid(const std::vector<std::vector<double>>& inputObjects,
             int requestedPivots,
             int requestedRings,
             int queryIndex,
             int requestedClusters)
    : metricObjects(inputObjects),
      metricType_(MetricType::L2),
      customDist_(nullptr),
      usePseudoGrid_(true) {
    buildIndex(requestedPivots, requestedRings, requestedClusters);

    if (queryIndex >= 0 && static_cast<std::size_t>(queryIndex) < metricObjects.size()) {
        (void)nnSearch(metricObjects[static_cast<std::size_t>(queryIndex)]);
    }
}

void MGrid::buildIndex(int requestedPivots, int requestedRings, int requestedClusters) {
    requestedClusters_ = std::max(1, requestedClusters);
    const std::size_t n = metricObjects.size();

    objects_.clear();
    slotActive_.clear();
    slotRingIds_.clear();
    slotGridCoords_.clear();
    slotPivotDists_.clear();
    slotClusterIdx_.clear();
    idToSlot_.clear();
    clusters.clear();
    mapOfPivotsToIndexRings.clear();
    mapOfPivotToListOfMinMaxDistancesToRings.clear();
    ringsFlat_.clear();
    pivots.clear();
    pivotObjects_.clear();
    pivotDatasetIds_.clear();
    mapOfPivotIndexToMapOfRingsToDataIndexes.clear();
    flatFeatures_.clear();
    flatFeaturesFloat_.clear();
    mmapRegion_.reset();
    idToFlatIdx_.clear();
    flatPivotDists_.clear();
    flatPivotDistsFloat_.clear();
    flatObjectIds_.clear();
    flatSlotIndices_.clear();
    compactFloatMode_ = false;
    pcaEnabled_ = false;
    useBallPruning_ = false;
    pcaHeadDim_ = 0;
    pcaTailDim_ = 0;
    pcaMean_.clear();
    pcaBasis_.clear();
    pcaBasisFloat_.clear();
    flatHeadFloat_.clear();
    flatTailFloat_.clear();
    flatCenterDistFloat_.clear();
    flatHeadCenterDistFloat_.clear();
    mmapTailRegion_.reset();
    epsScale_ = (8.0 + 2.0) * std::numeric_limits<double>::epsilon();

    if (n == 0) {
        numberOfPivots = 0;
        numberOfRings = 0;
        dim_ = 0;
        uniformDim_ = true;
        activeCount_ = 0;
        nextAutoId_ = 0;
        return;
    }

    dim_ = metricObjects[0].size();
    epsScale_ =
        (8.0 + 2.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(1, dim_)))) *
        std::numeric_limits<double>::epsilon();
    uniformDim_ = true;
    for (std::size_t i = 1; i < n; ++i) {
        if (metricObjects[i].size() != dim_) {
            if (metricType_ != MetricType::CUSTOM) {
                throw std::invalid_argument("All dataset vectors must have identical dimension");
            }
            uniformDim_ = false;
        }
    }

    numberOfPivots = std::clamp<int>(requestedPivots, 1, static_cast<int>(n));
    numberOfRings = std::clamp<int>(requestedRings, 1, static_cast<int>(n));
    const int effClusters = std::clamp<int>(requestedClusters, 1, static_cast<int>(n));

    objects_.reserve(n);
    slotActive_.assign(n, 1);
    idToSlot_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int id = static_cast<int>(i);
        objects_.emplace_back(id, metricObjects[i], 0.0);
        idToSlot_[id] = id;
    }
    activeCount_ = n;
    nextAutoId_ = static_cast<int>(n);

    const MetricDistanceFn distAdapter = [this](const std::vector<double>& a,
                                                const std::vector<double>& b) {
        return this->computeDistance(a, b);
    };

    // Step 1: Select pivots via Incremental Selection (ICDE 2005 Sec. 2.1, Bustos et al. [9])
    const int sampleSize = std::clamp<int>(static_cast<int>(n) / 4 + 16, 32, 256);
    PivotSelectionResult selected = PivotIncrementalSelection::selectPivotIndices(
        metricObjects, numberOfPivots, numberOfRings, sampleSize, distAdapter);
    pivots = std::move(selected.pivots);
    pivotDatasetIds_ = std::move(selected.indices);
    numberOfPivots = static_cast<int>(pivots.size());

    // Step 2: Precompute all object-to-pivot distances ONCE (N * k) & build balanced rings
    slotPivotDists_.assign(n * static_cast<std::size_t>(numberOfPivots), 0.0);
    slotRingIds_.assign(n, std::vector<int>(static_cast<std::size_t>(numberOfPivots), 1));
    slotGridCoords_.assign(n, std::vector<double>(static_cast<std::size_t>(numberOfPivots), 1.0));
    ringsFlat_.assign(static_cast<std::size_t>(numberOfPivots),
                      std::vector<Ring>(static_cast<std::size_t>(numberOfRings)));

    for (int p = 0; p < numberOfPivots; ++p) {
        std::vector<std::pair<int, double>> distList(n);
        for (std::size_t m = 0; m < n; ++m) {
            const double d = computeDistance(metricObjects[m], pivots[static_cast<std::size_t>(p)]);
            slotPivotDists_[m * static_cast<std::size_t>(numberOfPivots) + static_cast<std::size_t>(p)] = d;
            distList[m] = {static_cast<int>(m), d};
        }

        std::sort(distList.begin(), distList.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second < b.second;
            }
            return a.first < b.first;
        });

        const std::size_t baseCount = n / static_cast<std::size_t>(numberOfRings);
        const std::size_t remainder = n % static_cast<std::size_t>(numberOfRings);

        std::map<int, std::vector<int>> ringToPoints;
        std::map<int, std::pair<double, double>> ringToMinMax;
        std::vector<Ring> ringVec(static_cast<std::size_t>(numberOfRings));

        std::size_t cursor = 0;
        double currentMin = 0.0;

        for (int r = 1; r <= numberOfRings; ++r) {
            const std::size_t ringSize =
                baseCount + (static_cast<std::size_t>(r) <= remainder ? 1u : 0u);
            std::vector<int> pts;
            pts.reserve(ringSize);

            for (std::size_t t = 0; t < ringSize; ++t) {
                const int objIdx = distList[cursor + t].first;
                pts.push_back(objIdx);
                slotRingIds_[static_cast<std::size_t>(objIdx)][static_cast<std::size_t>(p)] = r;
                slotGridCoords_[static_cast<std::size_t>(objIdx)][static_cast<std::size_t>(p)] =
                    static_cast<double>(r);
            }

            const double currentMax = distList[cursor + ringSize - 1].second;
            cursor += ringSize;

            ringToPoints[r] = std::move(pts);
            ringToMinMax[r] = {currentMin, currentMax};
            ringVec[static_cast<std::size_t>(r - 1)] = Ring{currentMin, currentMax};
            currentMin = currentMax;
        }

        mapOfPivotIndexToMapOfRingsToDataIndexes[p] = std::move(ringToPoints);
        mapOfPivotToListOfMinMaxDistancesToRings[p] = std::move(ringToMinMax);
        ringsFlat_[static_cast<std::size_t>(p)] = ringVec;
        mapOfPivotsToIndexRings[p] = std::move(ringVec);
    }

    syncPivotObjects();

    // Step 3: Cluster objects on the k-D pseudo-grid (ICDE 2005 Fig. 4) or raw D-D space
    const int kMeansMaxIters = 100;
    if (usePseudoGrid_) {
        clusters = Cluster::clusterDataOnGrid(
            metricObjects, slotGridCoords_, effClusters, kMeansMaxIters);
    } else {
        if (!uniformDim_) {
            clusters = Cluster::clusterDataOnGrid(
                metricObjects, slotGridCoords_, effClusters, kMeansMaxIters);
            for (auto& c : clusters) {
                c.isPseudoGridClustered = false;
            }
        } else {
            clusters = Cluster::clusterData(metricObjects, effClusters, kMeansMaxIters);
            for (auto& c : clusters) {
                if (!c.listOfIndexes.empty()) {
                    c.gridMean.assign(static_cast<std::size_t>(numberOfPivots), 0.0);
                    for (int idx : c.listOfIndexes) {
                        for (int p = 0; p < numberOfPivots; ++p) {
                            c.gridMean[static_cast<std::size_t>(p)] +=
                                slotGridCoords_[static_cast<std::size_t>(idx)][static_cast<std::size_t>(p)];
                        }
                    }
                    const double inv = 1.0 / static_cast<double>(c.listOfIndexes.size());
                    for (int p = 0; p < numberOfPivots; ++p) {
                        c.gridMean[static_cast<std::size_t>(p)] *= inv;
                    }
                }
            }
        }
    }

    // Step 4: Record slot -> cluster mapping & compute exact Level-2 cluster metadata
    slotClusterIdx_.assign(n, -1);
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        for (int idx : clusters[c].listOfIndexes) {
            slotClusterIdx_[static_cast<std::size_t>(idx)] = static_cast<int>(c);
        }
        recomputeSingleClusterState(c);
    }

    // Step 5: Build contiguous cluster-ordered Level-3 buffers
    rebuildFlatLayout();
}

void MGrid::syncPivotObjects() {
    pivotObjects_.clear();
    pivotObjects_.reserve(static_cast<std::size_t>(numberOfPivots));

    for (int p = 0; p < numberOfPivots; ++p) {
        std::vector<double> ringUpperBounds;
        const auto& rVec = ringsFlat_[static_cast<std::size_t>(p)];
        ringUpperBounds.reserve(rVec.size());
        for (const auto& r : rVec) {
            ringUpperBounds.push_back(r.maxDist);
        }
        const double avgWidth =
            (!rVec.empty()) ? (rVec.back().maxDist / static_cast<double>(rVec.size())) : 0.0;
        const int dsId =
            (static_cast<std::size_t>(p) < pivotDatasetIds_.size()) ? pivotDatasetIds_[static_cast<std::size_t>(p)] : p;
        pivotObjects_.emplace_back(
            std::to_string(p),
            MetricObject(dsId, pivots[static_cast<std::size_t>(p)], 0.0),
            ringUpperBounds,
            avgWidth);
    }
}

void MGrid::recomputeSingleClusterState(std::size_t clusterIdx) {
    Cluster& cluster = clusters[clusterIdx];
    cluster.isPruned = false;
    cluster.pivotToRingResidingOfCluster.clear();
    cluster.pivotDistanceBounds.clear();
    cluster.ringBoundsFlat.clear();
    cluster.distBoundsFlat.clear();

    if (cluster.listOfIndexes.empty()) {
        cluster.flatCount = 0;
        return;
    }

    // Recompute k-D gridMean
    cluster.gridMean.assign(static_cast<std::size_t>(numberOfPivots), 0.0);
    for (int slot : cluster.listOfIndexes) {
        const auto& g = slotGridCoords_[static_cast<std::size_t>(slot)];
        for (int p = 0; p < numberOfPivots; ++p) {
            cluster.gridMean[static_cast<std::size_t>(p)] += g[static_cast<std::size_t>(p)];
        }
    }
    const double invCount = 1.0 / static_cast<double>(cluster.listOfIndexes.size());
    for (int p = 0; p < numberOfPivots; ++p) {
        cluster.gridMean[static_cast<std::size_t>(p)] *= invCount;
    }

    // Recompute raw D-D mean when uniform dimension holds
    if (uniformDim_) {
        cluster.mean.assign(dim_, 0.0);
        for (int slot : cluster.listOfIndexes) {
            const auto& feat = metricObjects[static_cast<std::size_t>(slot)];
            for (std::size_t d = 0; d < dim_; ++d) {
                cluster.mean[d] += feat[d];
            }
        }
        for (std::size_t d = 0; d < dim_; ++d) {
            cluster.mean[d] *= invCount;
        }
    } else {
        cluster.mean = metricObjects[static_cast<std::size_t>(cluster.listOfIndexes[0])];
    }

    cluster.centroid = usePseudoGrid_ ? cluster.gridMean : cluster.mean;
    cluster.isPseudoGridClustered = usePseudoGrid_;

    // Recompute Level-2 ring span & continuous pivot distance bounds per pivot
    cluster.ringBoundsFlat.resize(static_cast<std::size_t>(numberOfPivots));
    cluster.distBoundsFlat.resize(static_cast<std::size_t>(numberOfPivots));

    for (int p = 0; p < numberOfPivots; ++p) {
        int minRing = std::numeric_limits<int>::max();
        int maxRing = std::numeric_limits<int>::min();
        double minDist = std::numeric_limits<double>::max();
        double maxDist = 0.0;

        for (std::size_t idxPos = 0; idxPos < cluster.listOfIndexes.size(); ++idxPos) {
            const std::size_t slot = static_cast<std::size_t>(cluster.listOfIndexes[idxPos]);
            const int rId = slotRingIds_[slot][static_cast<std::size_t>(p)];
            const double dVal =
                slotPivotDists_[slot * static_cast<std::size_t>(numberOfPivots) + static_cast<std::size_t>(p)];

            if (rId < minRing) {
                minRing = rId;
            }
            if (rId > maxRing) {
                maxRing = rId;
            }
            if (idxPos == 0 || dVal < minDist) {
                minDist = dVal;
            }
            if (idxPos == 0 || dVal > maxDist) {
                maxDist = dVal;
            }
        }

        cluster.pivotToRingResidingOfCluster[p] = {minRing, maxRing};
        cluster.pivotDistanceBounds[p] = {minDist, maxDist};
        cluster.ringBoundsFlat[static_cast<std::size_t>(p)] = {minRing, maxRing};
        cluster.distBoundsFlat[static_cast<std::size_t>(p)] = {minDist, maxDist};
    }
}

void MGrid::rebuildFlatLayout() {
    const std::size_t k = static_cast<std::size_t>(numberOfPivots);
    if (uniformDim_ && dim_ > 0) {
        flatFeatures_.resize(activeCount_ * dim_);
    } else {
        flatFeatures_.clear();
    }
    flatPivotDists_.resize(activeCount_ * k);
    flatObjectIds_.resize(activeCount_);
    flatSlotIndices_.resize(activeCount_);

    std::size_t pos = 0;
    for (auto& cluster : clusters) {
        cluster.flatOffset = pos;
        for (int slotInt : cluster.listOfIndexes) {
            const std::size_t slot = static_cast<std::size_t>(slotInt);
            if (!slotActive_[slot]) {
                continue;
            }
            if (uniformDim_ && dim_ > 0) {
                const auto& feat = objects_[slot].features;
                std::copy(feat.begin(), feat.end(), &flatFeatures_[pos * dim_]);
            }
            if (k > 0) {
                const double* srcPiv = &slotPivotDists_[slot * k];
                std::copy(srcPiv, srcPiv + k, &flatPivotDists_[pos * k]);
            }
            flatObjectIds_[pos] = objects_[slot].id;
            flatSlotIndices_[pos] = slotInt;
            ++pos;
        }
        cluster.flatCount = pos - cluster.flatOffset;
    }

    activeCount_ = pos;
    if (uniformDim_ && dim_ > 0) {
        flatFeatures_.resize(pos * dim_);
    }
    flatPivotDists_.resize(pos * k);
    flatObjectIds_.resize(pos);
    flatSlotIndices_.resize(pos);
}

int MGrid::determineRingForDistance(int pivotIdx, double dist) const noexcept {
    if (pivotIdx < 0 || static_cast<std::size_t>(pivotIdx) >= ringsFlat_.size()) {
        return 1;
    }
    const auto& rVec = ringsFlat_[static_cast<std::size_t>(pivotIdx)];
    if (rVec.empty()) {
        return 1;
    }
    for (std::size_t r = 0; r < rVec.size(); ++r) {
        if (dist <= rVec[r].maxDist) {
            return static_cast<int>(r + 1);
        }
    }
    return static_cast<int>(rVec.size());
}

double MGrid::computeDistance(const std::vector<double>& a, const std::vector<double>& b) const {
    return computeMetricDistance(a, b, metricType_, customDist_);
}

const float* MGrid::flatFloatDataPtr() const noexcept {
    if (mmapRegion_ != nullptr) {
        return mmapRegion_->data;
    }
    return flatFeaturesFloat_.data();
}

const float* MGrid::flatTailFloatDataPtr() const noexcept {
    if (mmapTailRegion_ != nullptr) {
        return mmapTailRegion_->data;
    }
    return flatTailFloat_.data();
}

std::vector<double> MGrid::rotateQueryDouble(const std::vector<double>& query) const {
    if (!pcaEnabled_ || pcaBasis_.empty()) {
        return query;
    }
    if (query.size() != dim_) {
        throw std::invalid_argument("Query dimension mismatch in rotateQueryDouble");
    }
    std::vector<double> centered(dim_, 0.0);
    if (pcaMean_.size() == dim_) {
        for (std::size_t c = 0; c < dim_; ++c) {
            centered[c] = query[c] - pcaMean_[c];
        }
    } else {
        centered = query;
    }
    const double* qPtr = centered.data();
    std::vector<double> out(dim_, 0.0);
    for (std::size_t r = 0; r < dim_; ++r) {
        const double* row = &pcaBasis_[r * dim_];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        std::size_t c = 0;
        const std::size_t lim = dim_ & ~static_cast<std::size_t>(3);
        for (; c < lim; c += 4) {
            s0 += row[c] * qPtr[c];
            s1 += row[c + 1] * qPtr[c + 1];
            s2 += row[c + 2] * qPtr[c + 2];
            s3 += row[c + 3] * qPtr[c + 3];
        }
        double tail = 0.0;
        for (; c < dim_; ++c) {
            tail += row[c] * qPtr[c];
        }
        out[r] = ((s0 + s1) + (s2 + s3)) + tail;
    }
    return out;
}

std::vector<float> MGrid::rotateQueryFloat(const std::vector<double>& query) const {
    const std::vector<double> rotD = rotateQueryDouble(query);
    std::vector<float> out(rotD.size());
    for (std::size_t i = 0; i < rotD.size(); ++i) {
        out[i] = static_cast<float>(rotD[i]);
    }
    return out;
}

double MGrid::computeExactDistanceRotatedDouble(const std::vector<double>& rotatedQuery,
                                                std::size_t flatIdx) const {
    if (flatIdx >= activeCount_) {
        throw std::out_of_range("flatIdx out of range in computeExactDistanceRotatedDouble");
    }
    if (!pcaEnabled_) {
        return computeDistanceToFlatObject(rotatedQuery, flatIdx);
    }
    if (rotatedQuery.size() != dim_) {
        throw std::invalid_argument("Rotated query dimension mismatch");
    }
    double sumSq = 0.0;
    if (pcaHeadDim_ > 0) {
        const float* hPtr = flatHeadFloat_.data() + flatIdx * pcaHeadDim_;
        for (std::size_t d = 0; d < pcaHeadDim_; ++d) {
            const double diff = rotatedQuery[d] - static_cast<double>(hPtr[d]);
            sumSq += diff * diff;
        }
    }
    if (pcaTailDim_ > 0) {
        const float* tPtr = flatTailFloatDataPtr() + flatIdx * pcaTailDim_;
        for (std::size_t d = 0; d < pcaTailDim_; ++d) {
            const double diff = rotatedQuery[pcaHeadDim_ + d] - static_cast<double>(tPtr[d]);
            sumSq += diff * diff;
        }
    }
    return std::sqrt(sumSq);
}

double MGrid::computeDistanceToFlatObject(const std::vector<double>& query,
                                          std::size_t flatIdx) const {
    if (flatIdx >= activeCount_) {
        throw std::out_of_range("flatIdx out of range in computeDistanceToFlatObject");
    }

    if (pcaEnabled_) {
        return computeExactDistanceRotatedDouble(rotateQueryDouble(query), flatIdx);
    }

    if (compactFloatMode_) {
        if (query.size() != dim_) {
            throw std::invalid_argument("Query dimension mismatch for compact float MGrid");
        }
        if (dim_ == 0) {
            return 0.0;
        }
        const float* objPtr = flatFloatDataPtr() + flatIdx * dim_;
        if (metricType_ == MetricType::L1) {
            return computeL1DistanceDoubleFloatRaw(query.data(), objPtr, dim_);
        }
        return computeL2DistanceDoubleFloatRaw(query.data(), objPtr, dim_);
    }

    if (metricType_ == MetricType::L2 && uniformDim_) {
        if (query.size() != dim_) {
            throw std::invalid_argument("Query dimension mismatch for L2 distance");
        }
        if (dim_ == 0) {
            return 0.0;
        }
        return computeL2DistanceRaw(query.data(), &flatFeatures_[flatIdx * dim_], dim_);
    }

    if (metricType_ == MetricType::L1 && uniformDim_) {
        if (query.size() != dim_) {
            throw std::invalid_argument("Query dimension mismatch for L1 distance");
        }
        if (dim_ == 0) {
            return 0.0;
        }
        return computeL1DistanceRaw(query.data(), &flatFeatures_[flatIdx * dim_], dim_);
    }

    const int slot = flatSlotIndices_[flatIdx];
    return computeMetricDistance(
        query, objects_[static_cast<std::size_t>(slot)].features, metricType_, customDist_);
}

double MGrid::computePruningEpsilon(double d_pq, double radius) const noexcept {
    const double mag = std::max({1.0, std::abs(d_pq), std::abs(radius)});
    return (epsScale_ > 0.0 ? epsScale_ : computePruningEpsForDim(dim_, 1.0, 1.0)) * mag;
}

std::vector<double> MGrid::computeQueryPivotDistances(const std::vector<double>& query) const {
    std::vector<double> d_q(static_cast<std::size_t>(numberOfPivots), 0.0);
    for (int p = 0; p < numberOfPivots; ++p) {
        d_q[static_cast<std::size_t>(p)] =
            computeDistance(query, pivots[static_cast<std::size_t>(p)]);
    }
    return d_q;
}

std::vector<double> MGrid::computeGridCell(const std::vector<double>& pivotDistances) const {
    std::vector<double> cell(pivotDistances.size(), 1.0);
    for (std::size_t p = 0; p < pivotDistances.size(); ++p) {
        cell[p] = static_cast<double>(
            determineRingForDistance(static_cast<int>(p), pivotDistances[p]));
    }
    return cell;
}

double MGrid::computeClusterOrderDistance(
    const Cluster& cluster,
    const std::vector<double>& query,
    const std::vector<double>& qCell) const {
    if (usePseudoGrid_ && cluster.gridMean.size() == qCell.size() && !qCell.empty()) {
        return computeL2DistanceRaw(qCell.data(), cluster.gridMean.data(), qCell.size());
    }
    return computeDistance(query, cluster.mean);
}

bool MGrid::canPruneCluster(
    const Cluster& cluster,
    const std::vector<double>& queryPivotDists,
    double radius) const noexcept {
    if (cluster.flatCount == 0) {
        return true;
    }
    if (!std::isfinite(radius)) {
        return false;
    }

    const std::size_t k = std::min<std::size_t>(
        queryPivotDists.size(), static_cast<std::size_t>(numberOfPivots));
    const double scale =
        (epsScale_ > 0.0 ? epsScale_ : computePruningEpsForDim(dim_, 1.0, 1.0));

    for (std::size_t p = 0; p < k; ++p) {
        const double d_pq = queryPivotDists[p];
        const double eps = scale * std::max({1.0, std::abs(d_pq), std::abs(radius)});
        const double qLow = (d_pq - radius) - eps;
        const double qHigh = (d_pq + radius) + eps;

        // 1. Exact continuous pivot-distance interval pruning (tight subset of ring span)
        if (p < cluster.distBoundsFlat.size()) {
            const auto [cMinDist, cMaxDist] = cluster.distBoundsFlat[p];
            if (qHigh < cMinDist || qLow > cMaxDist) {
                return true;
            }
        }

        // 2. ICDE 2005 Level-2 ring-span overlap pruning
        if (p < ringsFlat_.size() && p < cluster.ringBoundsFlat.size()) {
            const auto& rVec = ringsFlat_[p];
            if (!rVec.empty()) {
                int qRingStart = -1;
                int qRingEnd = -1;
                for (std::size_t r = 0; r < rVec.size(); ++r) {
                    if (rVec[r].minDist <= qHigh && rVec[r].maxDist >= qLow) {
                        if (qRingStart == -1) {
                            qRingStart = static_cast<int>(r + 1);
                        }
                        qRingEnd = static_cast<int>(r + 1);
                    }
                }
                if (qRingStart == -1) {
                    return true;
                }
                const auto [cRingStart, cRingEnd] = cluster.ringBoundsFlat[p];
                if (qRingEnd < cRingStart || qRingStart > cRingEnd) {
                    return true;
                }
            }
        }
    }

    return false;
}

const std::vector<double>& MGrid::getFeaturesByFlatIndex(std::size_t flatIdx) const {
    if (flatIdx >= activeCount_) {
        throw std::out_of_range("flatIdx out of range in getFeaturesByFlatIndex");
    }
    if (compactFloatMode_) {
        throw std::logic_error(
            "getFeaturesByFlatIndex reference is unavailable in compact float32/mmap mode; use getMetricObjectByFlatIndex");
    }
    const int slot = flatSlotIndices_[flatIdx];
    return objects_[static_cast<std::size_t>(slot)].features;
}

MetricObject MGrid::getMetricObjectByFlatIndex(std::size_t flatIdx, double dist) const {
    if (flatIdx >= activeCount_) {
        throw std::out_of_range("flatIdx out of range in getMetricObjectByFlatIndex");
    }
    if (compactFloatMode_) {
        std::vector<double> feats(dim_, 0.0);
        if (dim_ > 0) {
            if (pcaEnabled_) {
                // Recover exact original features via x = Q^T x'
                std::vector<double> rot(dim_, 0.0);
                if (pcaHeadDim_ > 0) {
                    const float* hPtr = flatHeadFloat_.data() + flatIdx * pcaHeadDim_;
                    for (std::size_t d = 0; d < pcaHeadDim_; ++d) {
                        rot[d] = static_cast<double>(hPtr[d]);
                    }
                }
                if (pcaTailDim_ > 0) {
                    const float* tPtr = flatTailFloatDataPtr() + flatIdx * pcaTailDim_;
                    for (std::size_t d = 0; d < pcaTailDim_; ++d) {
                        rot[pcaHeadDim_ + d] = static_cast<double>(tPtr[d]);
                    }
                }
                for (std::size_t r = 0; r < dim_; ++r) {
                    const double xr = rot[r];
                    const double* qRow = &pcaBasis_[r * dim_];
                    for (std::size_t c = 0; c < dim_; ++c) {
                        feats[c] += qRow[c] * xr;
                    }
                }
                if (pcaMean_.size() == dim_) {
                    for (std::size_t c = 0; c < dim_; ++c) {
                        feats[c] += pcaMean_[c];
                    }
                }
            } else {
                const float* src = flatFloatDataPtr() + flatIdx * dim_;
                for (std::size_t d = 0; d < dim_; ++d) {
                    feats[d] = static_cast<double>(src[d]);
                }
            }
        }
        return MetricObject(flatObjectIds_[flatIdx], std::move(feats), dist);
    }
    const int slot = flatSlotIndices_[flatIdx];
    const auto& obj = objects_[static_cast<std::size_t>(slot)];
    return MetricObject(obj.id, obj.features, dist);
}

MetricObject MGrid::getMetricObjectById(int id, double dist) const {
    if (compactFloatMode_) {
        if (id >= 0 && static_cast<std::size_t>(id) < idToFlatIdx_.size()) {
            const int flatIdx = idToFlatIdx_[static_cast<std::size_t>(id)];
            if (flatIdx >= 0) {
                return getMetricObjectByFlatIndex(static_cast<std::size_t>(flatIdx), dist);
            }
        }
        throw std::out_of_range("Object id not found in MGrid::getMetricObjectById");
    }
    const auto it = idToSlot_.find(id);
    if (it == idToSlot_.end()) {
        throw std::out_of_range("Object id not found in MGrid::getMetricObjectById");
    }
    const auto& obj = objects_[static_cast<std::size_t>(it->second)];
    return MetricObject(obj.id, obj.features, dist);
}

bool MGrid::hasObjectId(int id) const noexcept {
    if (compactFloatMode_) {
        return id >= 0 && static_cast<std::size_t>(id) < idToFlatIdx_.size() &&
               idToFlatIdx_[static_cast<std::size_t>(id)] >= 0;
    }
    return idToSlot_.find(id) != idToSlot_.end();
}

std::vector<MetricObject> MGrid::getActiveObjects() const {
    std::vector<MetricObject> result;
    result.reserve(activeCount_);
    for (std::size_t f = 0; f < activeCount_; ++f) {
        if (compactFloatMode_) {
            result.push_back(getMetricObjectByFlatIndex(f, 0.0));
        } else {
            const int slot = flatSlotIndices_[f];
            result.push_back(objects_[static_cast<std::size_t>(slot)]);
        }
    }
    return result;
}

int MGrid::insert(const MetricObject& metricObject) {
    if (compactFloatMode_) {
        throw std::logic_error(
            "Dynamic insert is not supported on compact float32/mmap MGrid indexes");
    }
    if (metricObject.features.empty()) {
        return -1;
    }

    // Handle insertion into an initially empty MGrid
    if (pivots.empty()) {
        metricObjects = {metricObject.features};
        buildIndex(1, std::max(1, numberOfRings), std::max(1, requestedClusters_));
        if (metricObject.id >= 0 && metricObject.id != 0) {
            idToSlot_.clear();
            objects_[0].id = metricObject.id;
            idToSlot_[metricObject.id] = 0;
            flatObjectIds_[0] = metricObject.id;
            pivotDatasetIds_[0] = metricObject.id;
            nextAutoId_ = std::max(nextAutoId_, metricObject.id + 1);
            syncPivotObjects();
        }
        return objects_[0].id;
    }

    if (metricType_ != MetricType::CUSTOM && uniformDim_ && metricObject.features.size() != dim_) {
        throw std::invalid_argument("Inserted MetricObject dimension does not match MGrid dimension");
    }
    if (metricObject.features.size() != dim_) {
        uniformDim_ = false;
    }

    int assignedId = metricObject.id;
    if (assignedId < 0 || idToSlot_.find(assignedId) != idToSlot_.end()) {
        while (idToSlot_.find(nextAutoId_) != idToSlot_.end()) {
            ++nextAutoId_;
        }
        assignedId = nextAutoId_++;
    } else {
        nextAutoId_ = std::max(nextAutoId_, assignedId + 1);
    }

    // Step 1: Compute distances from O_insert to all pivots (ICDE 2005 Fig. 7)
    std::vector<double> pivDists(static_cast<std::size_t>(numberOfPivots), 0.0);
    std::vector<int> ringIds(static_cast<std::size_t>(numberOfPivots), 1);
    std::vector<double> cellCoords(static_cast<std::size_t>(numberOfPivots), 1.0);
    bool ringBoundsExpanded = false;

    for (int p = 0; p < numberOfPivots; ++p) {
        const double d =
            computeDistance(metricObject.features, pivots[static_cast<std::size_t>(p)]);
        pivDists[static_cast<std::size_t>(p)] = d;

        // Maintain global Covering Invariant if inserted object exceeds outermost ring's maxDist
        auto& rVec = ringsFlat_[static_cast<std::size_t>(p)];
        if (!rVec.empty() && d > rVec.back().maxDist) {
            rVec.back().maxDist = d;
            mapOfPivotsToIndexRings[p].back().maxDist = d;
            mapOfPivotToListOfMinMaxDistancesToRings[p][static_cast<int>(rVec.size())].second = d;
            ringBoundsExpanded = true;
        }

        const int rId = determineRingForDistance(p, d);
        ringIds[static_cast<std::size_t>(p)] = rId;
        cellCoords[static_cast<std::size_t>(p)] = static_cast<double>(rId);
    }

    if (ringBoundsExpanded) {
        syncPivotObjects();
    }

    // Step 2: Find closest cluster to Cell(O_insert) (or raw mean if !usePseudoGrid_)
    if (clusters.empty()) {
        clusters.resize(1);
    }

    std::size_t bestCluster = 0;
    double minClusterDist = std::numeric_limits<double>::max();
    bool foundNonEmpty = false;

    for (std::size_t c = 0; c < clusters.size(); ++c) {
        if (clusters[c].listOfIndexes.empty()) {
            continue;
        }
        foundNonEmpty = true;
        const double dist = computeClusterOrderDistance(
            clusters[c], metricObject.features, cellCoords);
        if (dist < minClusterDist) {
            minClusterDist = dist;
            bestCluster = c;
        }
    }
    if (!foundNonEmpty) {
        bestCluster = 0;
    }

    // Step 3: Append new slot & update target cluster's mean, metadata, and flat Level-3 layout
    const int newSlot = static_cast<int>(objects_.size());
    objects_.emplace_back(assignedId, metricObject.features, 0.0);
    metricObjects.push_back(metricObject.features);
    slotActive_.push_back(1);
    slotRingIds_.push_back(ringIds);
    slotGridCoords_.push_back(cellCoords);
    slotPivotDists_.insert(slotPivotDists_.end(), pivDists.begin(), pivDists.end());
    slotClusterIdx_.push_back(static_cast<int>(bestCluster));
    idToSlot_[assignedId] = newSlot;

    for (int p = 0; p < numberOfPivots; ++p) {
        mapOfPivotIndexToMapOfRingsToDataIndexes[p][ringIds[static_cast<std::size_t>(p)]].push_back(
            newSlot);
    }

    clusters[bestCluster].listOfIndexes.push_back(newSlot);
    ++activeCount_;

    recomputeSingleClusterState(bestCluster);
    rebuildFlatLayout();

    return assignedId;
}

bool MGrid::deleteObject(const MetricObject& metricObject) {
    if (compactFloatMode_) {
        throw std::logic_error(
            "Dynamic deleteObject is not supported on compact float32/mmap MGrid indexes");
    }
    if (activeCount_ == 0) {
        return false;
    }

    int targetSlot = -1;

    if (metricObject.id >= 0) {
        const auto it = idToSlot_.find(metricObject.id);
        if (it != idToSlot_.end()) {
            targetSlot = it->second;
        }
    } else if (!metricObject.features.empty()) {
        // ICDE 2005 Sec. 2.3: exact-match search with initial radius = 0 using M-Grid pruning
        if (metricType_ != MetricType::CUSTOM && uniformDim_ &&
            metricObject.features.size() != dim_) {
            return false;
        }
        const std::vector<double> qPivDists = computeQueryPivotDistances(metricObject.features);
        int bestMatchingId = std::numeric_limits<int>::max();

        for (const auto& cluster : clusters) {
            if (canPruneCluster(cluster, qPivDists, 0.0)) {
                continue;
            }
            for (int slot : cluster.listOfIndexes) {
                if (!slotActive_[static_cast<std::size_t>(slot)]) {
                    continue;
                }
                const auto& cand = objects_[static_cast<std::size_t>(slot)];
                if (cand.features == metricObject.features) {
                    if (cand.id < bestMatchingId) {
                        bestMatchingId = cand.id;
                        targetSlot = slot;
                    }
                }
            }
        }
    }

    if (targetSlot < 0 || !slotActive_[static_cast<std::size_t>(targetSlot)]) {
        return false;
    }

    const int deletedId = objects_[static_cast<std::size_t>(targetSlot)].id;
    slotActive_[static_cast<std::size_t>(targetSlot)] = 0;
    idToSlot_.erase(deletedId);

    // If deleted object was a pivot witness, invalidate its active dataset ID while keeping pivot coords
    for (int& pivId : pivotDatasetIds_) {
        if (pivId == deletedId) {
            pivId = -1;
        }
    }
    syncPivotObjects();

    const int cIdx = slotClusterIdx_[static_cast<std::size_t>(targetSlot)];
    if (cIdx >= 0 && static_cast<std::size_t>(cIdx) < clusters.size()) {
        auto& idxList = clusters[static_cast<std::size_t>(cIdx)].listOfIndexes;
        for (std::size_t i = 0; i < idxList.size(); ++i) {
            if (idxList[i] == targetSlot) {
                // Swap last object into deleted slot (ICDE 2005 Sec. 2.3 sequential compaction)
                idxList[i] = idxList.back();
                idxList.pop_back();
                break;
            }
        }
        recomputeSingleClusterState(static_cast<std::size_t>(cIdx));
    }

    if (activeCount_ > 0) {
        --activeCount_;
    }
    rebuildFlatLayout();
    return true;
}

int MGrid::nnSearch(const std::vector<double>& queryObject,
                    std::size_t* distanceEvaluations,
                    std::size_t* clustersVisited) const {
    const MetricObject res = nnSearchObject(queryObject, distanceEvaluations, clustersVisited);
    if (res.id < 0) {
        return -1;
    }
    const auto it = idToSlot_.find(res.id);
    return (it != idToSlot_.end()) ? it->second : -1;
}

MetricObject MGrid::nnSearchObject(const std::vector<double>& queryObject,
                                   std::size_t* distanceEvaluations,
                                   std::size_t* clustersVisited) const {
    if (distanceEvaluations != nullptr) {
        *distanceEvaluations = 0;
    }
    if (clustersVisited != nullptr) {
        *clustersVisited = 0;
    }

    if (activeCount_ == 0 || clusters.empty()) {
        return MetricObject(-1, {}, std::numeric_limits<double>::max());
    }

    const std::vector<double> qPivDists = computeQueryPivotDistances(queryObject);
    if (distanceEvaluations != nullptr) {
        *distanceEvaluations += qPivDists.size();
    }
    const std::vector<double> qCell = computeGridCell(qPivDists);

    std::vector<std::pair<std::size_t, double>> cda;
    cda.reserve(clusters.size());
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        if (clusters[c].flatCount == 0) {
            continue;
        }
        cda.emplace_back(c, computeClusterOrderDistance(clusters[c], queryObject, qCell));
    }

    if (cda.empty()) {
        return MetricObject(-1, {}, std::numeric_limits<double>::max());
    }

    std::sort(cda.begin(), cda.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second < b.second;
        }
        return a.first < b.first;
    });

    double bestDist = std::numeric_limits<double>::max();
    int bestId = -1;
    const std::size_t k = static_cast<std::size_t>(numberOfPivots);

    // Seed initial witness from active dataset pivots at zero extra distance evaluations
    for (std::size_t p = 0; p < k && p < pivotDatasetIds_.size(); ++p) {
        const int pivId = pivotDatasetIds_[p];
        if (pivId >= 0 && hasObjectId(pivId)) {
            const double d = qPivDists[p];
            if (d < bestDist || (d == bestDist && (bestId == -1 || pivId < bestId))) {
                bestDist = d;
                bestId = pivId;
            }
        }
    }

    for (std::size_t orderIdx = 0; orderIdx < cda.size(); ++orderIdx) {
        const Cluster& cluster = clusters[cda[orderIdx].first];
        if (canPruneCluster(cluster, qPivDists, bestDist)) {
            continue;
        }

        if (clustersVisited != nullptr) {
            ++(*clustersVisited);
        }

        const std::size_t endFlat = cluster.flatOffset + cluster.flatCount;
        for (std::size_t f = cluster.flatOffset; f < endFlat; ++f) {
            // Sound object-level pivot lower-bound filter (retaining ties for smallest-ID tie-break)
            if (std::isfinite(bestDist) && k > 0) {
                bool prunedObj = false;
                const double* objPiv = &flatPivotDists_[f * k];
                for (std::size_t p = 0; p < k; ++p) {
                    const double eps = computePruningEpsForDim(dim_, qPivDists[p], bestDist);
                    if (std::abs(objPiv[p] - qPivDists[p]) > bestDist + eps) {
                        prunedObj = true;
                        break;
                    }
                }
                if (prunedObj) {
                    continue;
                }
            }

            const double d = computeDistanceToFlatObject(queryObject, f);
            if (distanceEvaluations != nullptr) {
                ++(*distanceEvaluations);
            }
            const int candId = flatObjectIds_[f];
            if (d < bestDist || (d == bestDist && (bestId == -1 || candId < bestId))) {
                bestDist = d;
                bestId = candId;
            }
        }
    }

    if (bestId == -1) {
        return MetricObject(-1, {}, std::numeric_limits<double>::max());
    }
    return getMetricObjectById(bestId, bestDist);
}

std::vector<Cluster> MGrid::getCluster() const {
    return clusters;
}

std::map<int, std::vector<Ring>> MGrid::getRingsForPivot() const {
    return mapOfPivotsToIndexRings;
}

std::vector<std::vector<double>> MGrid::getPivots() const {
    return pivots;
}

std::map<int, std::map<int, std::vector<int>>> MGrid::creatRings(
    const std::vector<std::vector<double>>& metrics,
    const std::vector<std::vector<double>>& pivotVecs,
    int requestedRings,
    const MetricDistanceFn& distFn) {
    std::map<int, std::map<int, std::vector<int>>> result;
    if (metrics.empty() || pivotVecs.empty()) {
        return result;
    }

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    const std::size_t n = metrics.size();
    const int effRings = std::clamp<int>(requestedRings, 1, static_cast<int>(n));

    for (std::size_t p = 0; p < pivotVecs.size(); ++p) {
        std::vector<std::pair<int, double>> distList(n);
        for (std::size_t m = 0; m < n; ++m) {
            distList[m] = {static_cast<int>(m), evalDist(metrics[m], pivotVecs[p])};
        }

        std::sort(distList.begin(), distList.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second < b.second;
            }
            return a.first < b.first;
        });

        const std::size_t baseCount = n / static_cast<std::size_t>(effRings);
        const std::size_t remainder = n % static_cast<std::size_t>(effRings);

        std::map<int, std::vector<int>> ringMap;
        std::size_t cursor = 0;
        for (int r = 1; r <= effRings; ++r) {
            const std::size_t count =
                baseCount + (static_cast<std::size_t>(r) <= remainder ? 1u : 0u);
            std::vector<int> pts;
            pts.reserve(count);
            for (std::size_t t = 0; t < count; ++t) {
                pts.push_back(distList[cursor + t].first);
            }
            cursor += count;
            ringMap[r] = std::move(pts);
        }

        result[static_cast<int>(p)] = std::move(ringMap);
    }

    return result;
}

std::map<int, std::map<int, std::pair<double, double>>>
MGrid::getMapOfPivotToListOfMinMaxDistancesToRings(
    const std::map<int, std::map<int, std::vector<int>>>&
        mapOfPivotIndexToMapOfRingsToDataIndexes,
    const std::vector<std::vector<double>>& data,
    const std::vector<std::vector<double>>& pivotVecs,
    const MetricDistanceFn& distFn) {
    std::map<int, std::map<int, std::pair<double, double>>> result;

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    for (const auto& pivotToRingsMap : mapOfPivotIndexToMapOfRingsToDataIndexes) {
        const int pivotIndex = pivotToRingsMap.first;
        if (pivotIndex < 0 || static_cast<std::size_t>(pivotIndex) >= pivotVecs.size()) {
            continue;
        }
        const auto& ringsToListOfIndexes = pivotToRingsMap.second;
        std::map<int, std::pair<double, double>> ringToMinMaxDistance;

        bool isFirst = true;
        double minDistance = 0.0;

        for (const auto& ringsToIndex : ringsToListOfIndexes) {
            const int ringIndex = ringsToIndex.first;
            const auto& listOfObjectsInRing = ringsToIndex.second;

            if (isFirst) {
                minDistance = 0.0;
                isFirst = false;
            }

            double maxDistance = minDistance;
            if (!listOfObjectsInRing.empty()) {
                const int lastObjIdx = listOfObjectsInRing.back();
                maxDistance = evalDist(
                    pivotVecs[static_cast<std::size_t>(pivotIndex)],
                    data[static_cast<std::size_t>(lastObjIdx)]);
            }

            ringToMinMaxDistance[ringIndex] = {minDistance, maxDistance};
            minDistance = maxDistance;
        }

        result[pivotIndex] = std::move(ringToMinMaxDistance);
    }

    return result;
}

void MGrid::getMetaDataCluster(
    const std::vector<std::vector<double>>& data,
    std::vector<Cluster>* clusterList,
    const std::map<int, std::map<int, std::pair<double, double>>>*
        pivotRingDistancesMap,
    const std::vector<std::vector<double>>& pivotVecs,
    const std::map<int, std::map<int, std::vector<int>>>*
        pivotToRingsToDataIndexes,
    const MetricDistanceFn& distFn) {
    if (clusterList == nullptr || pivotRingDistancesMap == nullptr) {
        return;
    }

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    for (Cluster& cluster : *clusterList) {
        cluster.pivotToRingResidingOfCluster.clear();
        cluster.pivotDistanceBounds.clear();
        cluster.ringBoundsFlat.assign(pivotVecs.size(), {1, 1});
        cluster.distBoundsFlat.assign(pivotVecs.size(), {0.0, 0.0});
    }

    const std::size_t dim = data.empty() ? 1 : data[0].size();

    for (const auto& pivotEntry : *pivotRingDistancesMap) {
        const int pivotIndex = pivotEntry.first;
        if (pivotIndex < 0 || static_cast<std::size_t>(pivotIndex) >= pivotVecs.size()) {
            continue;
        }
        const auto& ringDistances = pivotEntry.second;
        if (ringDistances.empty()) {
            continue;
        }

        // Optional precomputed object -> ringId lookup when available (ICDE 2005 Sec. 2.1 p. 5)
        std::vector<int> objectToRing;
        if (pivotToRingsToDataIndexes != nullptr) {
            const auto itPiv = pivotToRingsToDataIndexes->find(pivotIndex);
            if (itPiv != pivotToRingsToDataIndexes->end()) {
                objectToRing.assign(data.size(), -1);
                for (const auto& rEntry : itPiv->second) {
                    for (int objIdx : rEntry.second) {
                        if (objIdx >= 0 && static_cast<std::size_t>(objIdx) < data.size()) {
                            objectToRing[static_cast<std::size_t>(objIdx)] = rEntry.first;
                        }
                    }
                }
            }
        }

        const auto& pivot = pivotVecs[static_cast<std::size_t>(pivotIndex)];

        for (Cluster& cluster : *clusterList) {
            if (cluster.listOfIndexes.empty()) {
                continue;
            }

            double minDistance = std::numeric_limits<double>::max();
            double maxDistance = 0.0;
            int minObjRing = std::numeric_limits<int>::max();
            int maxObjRing = std::numeric_limits<int>::min();
            bool haveAllObjRings = !objectToRing.empty();

            for (std::size_t i = 0; i < cluster.listOfIndexes.size(); ++i) {
                const int objIdx = cluster.listOfIndexes[i];
                const double dist = evalDist(data[static_cast<std::size_t>(objIdx)], pivot);
                if (i == 0 || dist < minDistance) {
                    minDistance = dist;
                }
                if (i == 0 || dist > maxDistance) {
                    maxDistance = dist;
                }

                if (haveAllObjRings) {
                    const int rId = objectToRing[static_cast<std::size_t>(objIdx)];
                    if (rId > 0) {
                        minObjRing = std::min(minObjRing, rId);
                        maxObjRing = std::max(maxObjRing, rId);
                    } else {
                        haveAllObjRings = false;
                    }
                }
            }

            int ringStartId = -1;
            int ringEndId = -1;

            if (haveAllObjRings && minObjRing <= maxObjRing) {
                ringStartId = minObjRing;
                ringEndId = maxObjRing;
            } else {
                const double eps = computePruningEpsForDim(dim, maxDistance, 0.0);
                for (const auto& ring : ringDistances) {
                    const int ringId = ring.first;
                    const double rStart = ring.second.first;
                    const double rEnd = ring.second.second;
                    if (rStart <= maxDistance + eps && rEnd >= minDistance - eps) {
                        if (ringStartId == -1) {
                            ringStartId = ringId;
                        }
                        ringEndId = ringId;
                    }
                }
                if (ringStartId == -1) {
                    const int clamped = mapDistToRingInMap(ringDistances, minDistance);
                    ringStartId = clamped;
                    ringEndId = std::max(clamped, mapDistToRingInMap(ringDistances, maxDistance));
                }
            }

            cluster.pivotToRingResidingOfCluster[pivotIndex] = {ringStartId, ringEndId};
            cluster.pivotDistanceBounds[pivotIndex] = {minDistance, maxDistance};
            if (static_cast<std::size_t>(pivotIndex) < cluster.ringBoundsFlat.size()) {
                cluster.ringBoundsFlat[static_cast<std::size_t>(pivotIndex)] = {
                    ringStartId, ringEndId};
                cluster.distBoundsFlat[static_cast<std::size_t>(pivotIndex)] = {
                    minDistance, maxDistance};
            }
        }
    }
}

void MGrid::pruneClusters(
    const std::vector<double>& queryObject,
    double radius,
    std::vector<Cluster>* activeClusters,
    const std::map<int, std::map<int, std::pair<double, double>>>&
        pivotRingDistancesMap,
    const std::vector<std::vector<double>>& pivotVecs,
    const MetricDistanceFn& distFn) {
    if (activeClusters == nullptr || !std::isfinite(radius)) {
        return;
    }

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    const std::size_t dim = queryObject.size();

    for (const auto& outerIt : pivotRingDistancesMap) {
        const int pivotId = outerIt.first;
        if (pivotId < 0 || static_cast<std::size_t>(pivotId) >= pivotVecs.size()) {
            continue;
        }
        const auto& ringMap = outerIt.second;
        if (ringMap.empty()) {
            continue;
        }

        const double d_pq = evalDist(pivotVecs[static_cast<std::size_t>(pivotId)], queryObject);
        const double eps = computePruningEpsForDim(dim, d_pq, radius);
        const double qLow = (d_pq - radius) - eps;
        const double qHigh = (d_pq + radius) + eps;

        int querySpaceRingStartIndex = -1;
        int querySpaceRingEndIndex = -1;

        for (const auto& ringPair : ringMap) {
            const int ringId = ringPair.first;
            const double ringStart = ringPair.second.first;
            const double ringEnd = ringPair.second.second;

            if (ringStart <= qHigh && ringEnd >= qLow) {
                if (querySpaceRingStartIndex == -1) {
                    querySpaceRingStartIndex = ringId;
                }
                querySpaceRingEndIndex = ringId;
            }
        }

        for (Cluster& cluster : *activeClusters) {
            if (cluster.isPruned) {
                continue;
            }

            // Continuous pivot-distance interval pruning when available
            const auto distBoundsIt = cluster.pivotDistanceBounds.find(pivotId);
            if (distBoundsIt != cluster.pivotDistanceBounds.end()) {
                if (qHigh < distBoundsIt->second.first || qLow > distBoundsIt->second.second) {
                    cluster.isPruned = true;
                    continue;
                }
            }

            const auto ringMetaIt = cluster.pivotToRingResidingOfCluster.find(pivotId);
            if (ringMetaIt == cluster.pivotToRingResidingOfCluster.end()) {
                continue;
            }

            // If [qLow, qHigh] overlaps zero rings (e.g. d(p,q) - r > D_max), prune 100% of clusters
            if (querySpaceRingStartIndex == -1 || querySpaceRingEndIndex == -1) {
                cluster.isPruned = true;
                continue;
            }

            const int clusterStartRingId = ringMetaIt->second.first;
            const int clusterEndRingId = ringMetaIt->second.second;

            if (querySpaceRingEndIndex < clusterStartRingId ||
                querySpaceRingStartIndex > clusterEndRingId) {
                cluster.isPruned = true;
            }
        }
    }
}

int MGrid::nnSearchAlgorithm(
    const std::vector<std::vector<double>>& pivotVecs,
    const std::map<int, std::map<int, std::pair<double, double>>>*
        pivotRingDistancesMap,
    const std::vector<double>& queryObject,
    const std::vector<std::vector<double>>& data,
    const std::vector<Cluster>& clusterList,
    const MetricDistanceFn& distFn) {
    if (data.empty() || clusterList.empty() || pivotRingDistancesMap == nullptr) {
        return -1;
    }

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    // Compute q_cell once (ICDE 2005 Fig. 5)
    std::vector<double> qCell(pivotVecs.size(), 1.0);
    for (std::size_t p = 0; p < pivotVecs.size(); ++p) {
        const double d_pq = evalDist(queryObject, pivotVecs[p]);
        const auto itRing = pivotRingDistancesMap->find(static_cast<int>(p));
        if (itRing != pivotRingDistancesMap->end()) {
            qCell[p] = static_cast<double>(mapDistToRingInMap(itRing->second, d_pq));
        }
    }

    std::vector<std::pair<Cluster, double>> clusterDistanceArray;
    clusterDistanceArray.reserve(clusterList.size());

    for (Cluster c : clusterList) {
        if (c.listOfIndexes.empty()) {
            continue;
        }
        c.isPruned = false;
        double orderDist = 0.0;
        if (c.isPseudoGridClustered && c.gridMean.size() == qCell.size() && !qCell.empty()) {
            orderDist = computeL2Distance(qCell, c.gridMean);
        } else {
            orderDist = evalDist(c.mean, queryObject);
        }
        clusterDistanceArray.emplace_back(std::move(c), orderDist);
    }

    if (clusterDistanceArray.empty()) {
        return -1;
    }

    std::sort(clusterDistanceArray.begin(), clusterDistanceArray.end(),
              [](const auto& p1, const auto& p2) {
                  return p1.second < p2.second;
              });

    std::vector<Cluster> activeClusters;
    activeClusters.reserve(clusterDistanceArray.size());
    for (auto& cPair : clusterDistanceArray) {
        // Keep ALL non-empty clusters including cPair.second == 0.0!
        if (cPair.second >= 0.0) {
            activeClusters.push_back(std::move(cPair.first));
        }
    }

    double nearestNeighbourDistance = std::numeric_limits<double>::max();
    double currentNearestNeighbourDistance = std::numeric_limits<double>::max();

    int nearestNeighbourIndex = visitCluster(
        data, queryObject, activeClusters[0], &currentNearestNeighbourDistance, evalDist);
    nearestNeighbourDistance = currentNearestNeighbourDistance;

    pruneClusters(queryObject, nearestNeighbourDistance, &activeClusters,
                  *pivotRingDistancesMap, pivotVecs, evalDist);

    for (std::size_t i = 1; i < activeClusters.size(); ++i) {
        if (!activeClusters[i].isPruned) {
            const int candidateIdx = visitCluster(
                data, queryObject, activeClusters[i], &currentNearestNeighbourDistance, evalDist);

            if (candidateIdx != -1 && currentNearestNeighbourDistance <= nearestNeighbourDistance) {
                if (currentNearestNeighbourDistance < nearestNeighbourDistance) {
                    nearestNeighbourDistance = currentNearestNeighbourDistance;
                    nearestNeighbourIndex = candidateIdx;
                    pruneClusters(queryObject, nearestNeighbourDistance, &activeClusters,
                                  *pivotRingDistancesMap, pivotVecs, evalDist);
                }
            }
        }
    }

    return nearestNeighbourIndex;
}

int MGrid::visitCluster(
    const std::vector<std::vector<double>>& data,
    const std::vector<double>& queryObject,
    const Cluster& cluster,
    double* currentNearestNeighbourDistance,
    const MetricDistanceFn& distFn) {
    if (currentNearestNeighbourDistance == nullptr) {
        return -1;
    }

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    int nearestNeighborObject = -1;
    for (int index : cluster.listOfIndexes) {
        const double distance = evalDist(queryObject, data[static_cast<std::size_t>(index)]);
        if (distance < *currentNearestNeighbourDistance ||
            (distance == *currentNearestNeighbourDistance &&
             nearestNeighborObject != -1 && index < nearestNeighborObject)) {
            nearestNeighborObject = index;
            *currentNearestNeighbourDistance = distance;
        }
    }

    return nearestNeighborObject;
}

std::size_t MGrid::estimatedMemoryBytes() const noexcept {
    std::size_t bytes = sizeof(*this);

    for (const auto& row : metricObjects) {
        bytes += sizeof(row) + row.capacity() * sizeof(double);
    }
    for (const auto& obj : objects_) {
        bytes += sizeof(obj) + obj.features.capacity() * sizeof(double);
    }
    bytes += slotActive_.capacity() * sizeof(std::uint8_t);
    for (const auto& r : slotRingIds_) {
        bytes += sizeof(r) + r.capacity() * sizeof(int);
    }
    for (const auto& g : slotGridCoords_) {
        bytes += sizeof(g) + g.capacity() * sizeof(double);
    }
    bytes += slotPivotDists_.capacity() * sizeof(double);
    bytes += slotClusterIdx_.capacity() * sizeof(int);
    bytes += idToSlot_.size() * (sizeof(int) * 2 + sizeof(void*) * 2);

    bytes += flatFeatures_.capacity() * sizeof(double);
    bytes += flatFeaturesFloat_.capacity() * sizeof(float);
    bytes += pcaMean_.capacity() * sizeof(double);
    bytes += pcaBasis_.capacity() * sizeof(double);
    bytes += pcaBasisFloat_.capacity() * sizeof(float);
    bytes += flatHeadFloat_.capacity() * sizeof(float);
    bytes += flatTailFloat_.capacity() * sizeof(float);
    bytes += flatCenterDistFloat_.capacity() * sizeof(float);
    bytes += flatHeadCenterDistFloat_.capacity() * sizeof(float);
    bytes += idToFlatIdx_.capacity() * sizeof(int);
    bytes += flatPivotDists_.capacity() * sizeof(double);
    bytes += flatPivotDistsFloat_.capacity() * sizeof(float);
    bytes += flatObjectIds_.capacity() * sizeof(int);
    bytes += flatSlotIndices_.capacity() * sizeof(int);

    for (const auto& p : pivots) {
        bytes += sizeof(p) + p.capacity() * sizeof(double);
    }
    bytes += pivotDatasetIds_.capacity() * sizeof(int);
    for (const auto& rVec : ringsFlat_) {
        bytes += sizeof(rVec) + rVec.capacity() * sizeof(Ring);
    }
    for (const auto& c : clusters) {
        bytes += sizeof(c);
        bytes += c.listOfIndexes.capacity() * sizeof(int);
        bytes += c.mean.capacity() * sizeof(double);
        bytes += c.meanFloat.capacity() * sizeof(float);
        bytes += c.gridMean.capacity() * sizeof(double);
        bytes += c.centroid.capacity() * sizeof(double);
        bytes += c.ringBoundsFlat.capacity() * sizeof(std::pair<int, int>);
        bytes += c.distBoundsFlat.capacity() * sizeof(std::pair<double, double>);
    }

    return bytes;
}

void MGrid::compactToFloat32(const std::string& mmapLevel3Path) {
    if (metricType_ == MetricType::CUSTOM) {
        throw std::logic_error("compactToFloat32 only supports L2 and L1 metrics");
    }
    if (!uniformDim_) {
        throw std::logic_error("compactToFloat32 requires uniform vector dimension");
    }

    const std::size_t n = activeCount_;
    const std::size_t totalFloats = n * dim_;

    if (!compactFloatMode_) {
        int maxId = -1;
        for (int id : flatObjectIds_) {
            if (id > maxId) {
                maxId = id;
            }
        }
        idToFlatIdx_.assign(maxId >= 0 ? static_cast<std::size_t>(maxId + 1) : 0u, -1);
        for (std::size_t f = 0; f < n; ++f) {
            const int id = flatObjectIds_[f];
            if (id >= 0) {
                idToFlatIdx_[static_cast<std::size_t>(id)] = static_cast<int>(f);
            }
        }

        if (mmapLevel3Path.empty()) {
            flatFeaturesFloat_.resize(totalFloats);
            for (std::size_t i = 0; i < totalFloats; ++i) {
                flatFeaturesFloat_[i] = static_cast<float>(flatFeatures_[i]);
            }
            mmapRegion_.reset();
        } else {
            std::ofstream out(mmapLevel3Path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Failed to create mmap Level-3 file: " + mmapLevel3Path);
            }
            constexpr std::size_t kChunkFloats = 1u << 20;
            std::vector<float> chunk(std::min(totalFloats, kChunkFloats));
            std::size_t offset = 0;
            while (offset < totalFloats) {
                const std::size_t take = std::min(chunk.size(), totalFloats - offset);
                for (std::size_t i = 0; i < take; ++i) {
                    chunk[i] = static_cast<float>(flatFeatures_[offset + i]);
                }
                out.write(reinterpret_cast<const char*>(chunk.data()),
                          static_cast<std::streamsize>(take * sizeof(float)));
                offset += take;
            }
            out.close();
            if (!out) {
                throw std::runtime_error("Failed while writing mmap Level-3 file: " + mmapLevel3Path);
            }
            flatFeaturesFloat_.clear();
            flatFeaturesFloat_.shrink_to_fit();
            mmapRegion_ = mapFloatFileReadOnly(mmapLevel3Path, totalFloats);
        }

        // Convert pivot distances to compact float32 for half memory bandwidth during queries
        flatPivotDistsFloat_.resize(flatPivotDists_.size());
        for (std::size_t i = 0; i < flatPivotDists_.size(); ++i) {
            flatPivotDistsFloat_[i] = static_cast<float>(flatPivotDists_[i]);
        }

        // Release duplicate double-precision and construction-only buffers
        std::vector<std::vector<double>>().swap(metricObjects);
        std::vector<MetricObject>().swap(objects_);
        std::vector<std::uint8_t>().swap(slotActive_);
        std::vector<std::vector<int>>().swap(slotRingIds_);
        std::vector<std::vector<double>>().swap(slotGridCoords_);
        std::vector<double>().swap(slotPivotDists_);
        std::vector<int>().swap(slotClusterIdx_);
        idToSlot_.clear();
        mapOfPivotIndexToMapOfRingsToDataIndexes.clear();
        std::vector<double>().swap(flatFeatures_);
        std::vector<double>().swap(flatPivotDists_);
        std::vector<int>().swap(flatSlotIndices_);
        for (auto& c : clusters) {
            std::vector<int>().swap(c.listOfIndexes);
            std::vector<std::vector<double>>().swap(c.points);
        }

        compactFloatMode_ = true;
        epsScale_ =
            (16.0 + 4.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(1, dim_)))) *
            static_cast<double>(std::numeric_limits<float>::epsilon());
    } else if (!mmapLevel3Path.empty() && mmapRegion_ == nullptr) {
        std::ofstream out(mmapLevel3Path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to create mmap Level-3 file: " + mmapLevel3Path);
        }
        if (totalFloats > 0) {
            out.write(reinterpret_cast<const char*>(flatFeaturesFloat_.data()),
                      static_cast<std::streamsize>(totalFloats * sizeof(float)));
        }
        out.close();
        if (!out) {
            throw std::runtime_error("Failed while writing mmap Level-3 file: " + mmapLevel3Path);
        }
        std::vector<float>().swap(flatFeaturesFloat_);
        mmapRegion_ = mapFloatFileReadOnly(mmapLevel3Path, totalFloats);
    }
}

MGrid MGrid::buildFromFlatFloat(
    const float* data,
    std::size_t count,
    std::size_t dim,
    int requestedPivots,
    int requestedRings,
    int requestedClusters,
    MetricType metricType,
    bool usePseudoGrid,
    const std::string& mmapLevel3Path,
    int kMeansMaxIters,
    std::uint64_t seed,
    bool enablePcaEarlyExit,
    bool enableBallPruning,
    std::size_t pcaHeadDim) {
    if (metricType == MetricType::CUSTOM) {
        throw std::invalid_argument("buildFromFlatFloat only supports MetricType::L2 or MetricType::L1");
    }

    MGrid grid;
    grid.metricType_ = metricType;
    grid.usePseudoGrid_ = usePseudoGrid;
    grid.requestedClusters_ = std::max(1, requestedClusters);
    grid.uniformDim_ = true;
    grid.compactFloatMode_ = true;

    if (count == 0 || data == nullptr) {
        grid.dim_ = dim;
        grid.activeCount_ = 0;
        return grid;
    }

    grid.dim_ = dim;
    grid.epsScale_ =
        (16.0 + 4.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(1, dim)))) *
        static_cast<double>(std::numeric_limits<float>::epsilon());
    grid.activeCount_ = count;
    grid.nextAutoId_ = static_cast<int>(count);

    const int effPivots = std::clamp<int>(requestedPivots, 1, static_cast<int>(count));
    const int effRings = std::clamp<int>(requestedRings, 1, static_cast<int>(count));
    const int effClusters = std::clamp<int>(requestedClusters, 1, static_cast<int>(count));
    grid.numberOfPivots = effPivots;
    grid.numberOfRings = effRings;

    const std::size_t buildThreads =
        std::max<std::size_t>(1u, std::thread::hardware_concurrency());

    // Step 0: Optional exact centered orthogonal PCA basis Q (Q^T Q = I) for L2 Split-Head early exit
    const bool ballMode = (enableBallPruning && metricType == MetricType::L2 && dim > 0);
    if (enablePcaEarlyExit && metricType == MetricType::L2 && dim >= 16u && count >= 2u) {
        if (computePcaOrthogonalBasis(data, count, dim, seed, grid.pcaMean_, grid.pcaBasis_)) {
            grid.pcaEnabled_ = true;
            grid.pcaBasisFloat_.resize(dim * dim);
            for (std::size_t i = 0; i < dim * dim; ++i) {
                grid.pcaBasisFloat_[i] = static_cast<float>(grid.pcaBasis_[i]);
            }
            std::size_t clampedHead = std::clamp<std::size_t>(pcaHeadDim, 8u, dim);
            clampedHead = std::max<std::size_t>(8u, (clampedHead / 8u) * 8u);
            if (clampedHead > dim) {
                clampedHead = dim;
            }
            grid.pcaHeadDim_ = clampedHead;
            grid.pcaTailDim_ = dim - clampedHead;
        }
    }
    if (grid.pcaEnabled_ || ballMode) {
        grid.epsScale_ =
            (32.0 + 8.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(1, dim)))) *
            static_cast<double>(std::numeric_limits<float>::epsilon());
    }
    auto fastFloatDist = [dim, metricType](const float* a, const float* b) noexcept -> float {
        if (metricType == MetricType::L1) {
            return computeL1FloatRaw(a, b, dim);
        }
        return std::sqrt(computeL2SquaredFloatRaw(a, b, dim));
    };

    std::mt19937_64 rng(seed);

    // Step 1: Fast Bustos et al. [9] incremental pivot selection with precomputed pair-diff matrix
    const std::size_t candPoolSize = std::min<std::size_t>(count, 2048u);
    std::vector<std::size_t> candIndices;
    candIndices.reserve(candPoolSize);
    if (candPoolSize == count) {
        candIndices.resize(count);
        std::iota(candIndices.begin(), candIndices.end(), static_cast<std::size_t>(0));
    } else {
        std::unordered_map<std::size_t, std::size_t> swapped;
        swapped.reserve(candPoolSize * 2);
        for (std::size_t i = 0; i < candPoolSize; ++i) {
            std::uniform_int_distribution<std::size_t> dist(i, count - 1);
            const std::size_t j = dist(rng);
            const std::size_t valI = swapped.count(i) ? swapped[i] : i;
            const std::size_t valJ = swapped.count(j) ? swapped[j] : j;
            candIndices.push_back(valJ);
            swapped[j] = valI;
        }
    }

    const std::size_t pairCount =
        std::clamp<std::size_t>(candPoolSize / 4 + 32, 32u, 256u);
    std::vector<std::pair<std::size_t, std::size_t>> pairs(pairCount);
    std::uniform_int_distribution<std::size_t> pairDist(0, candPoolSize - 1);
    for (std::size_t r = 0; r < pairCount; ++r) {
        const std::size_t a = candIndices[pairDist(rng)];
        std::size_t b = candIndices[pairDist(rng)];
        if (count > 1 && b == a) {
            b = candIndices[(pairDist(rng) + 1) % candPoolSize];
        }
        pairs[r] = {a, b};
    }

    // Precompute |d(A_r, cand) - d(B_r, cand)| ONCE across threads (invariant across p=0..k-1)
    std::vector<float> candPairDiff(candPoolSize * pairCount, 0.0f);
    {
        const std::size_t nThreads = std::min(buildThreads, candPoolSize);
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (std::size_t t = 0; t < nThreads; ++t) {
            const std::size_t begin = (candPoolSize * t) / nThreads;
            const std::size_t end = (candPoolSize * (t + 1)) / nThreads;
            workers.emplace_back([&, begin, end]() {
                for (std::size_t cPos = begin; cPos < end; ++cPos) {
                    const float* candVec = data + candIndices[cPos] * dim;
                    float* dstRow = &candPairDiff[cPos * pairCount];
                    for (std::size_t r = 0; r < pairCount; ++r) {
                        const float dA = fastFloatDist(data + pairs[r].first * dim, candVec);
                        const float dB = fastFloatDist(data + pairs[r].second * dim, candVec);
                        dstRow[r] = std::abs(dA - dB);
                    }
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
    }

    std::vector<float> currentLowerBound(pairCount, 0.0f);
    std::vector<std::uint8_t> candUsed(candPoolSize, 0);
    std::vector<std::size_t> selectedPivotIdx;
    selectedPivotIdx.reserve(static_cast<std::size_t>(effPivots));

    for (int p = 0; p < effPivots; ++p) {
        std::size_t bestCandPos = candPoolSize;
        double bestScore = -1.0;

        for (std::size_t cPos = 0; cPos < candPoolSize; ++cPos) {
            if (candUsed[cPos]) {
                continue;
            }
            const float* diffRow = &candPairDiff[cPos * pairCount];
            double score = 0.0;
            for (std::size_t r = 0; r < pairCount; ++r) {
                score += static_cast<double>(std::max(currentLowerBound[r], diffRow[r]));
            }
            if (bestCandPos == candPoolSize || score > bestScore) {
                bestScore = score;
                bestCandPos = cPos;
            }
        }

        if (bestCandPos == candPoolSize) {
            break;
        }

        candUsed[bestCandPos] = 1;
        selectedPivotIdx.push_back(candIndices[bestCandPos]);
        const float* chosenDiffRow = &candPairDiff[bestCandPos * pairCount];
        for (std::size_t r = 0; r < pairCount; ++r) {
            currentLowerBound[r] = std::max(currentLowerBound[r], chosenDiffRow[r]);
        }
    }
    std::vector<float>().swap(candPairDiff);

    const int k = static_cast<int>(selectedPivotIdx.size());
    grid.numberOfPivots = k;
    grid.pivots.assign(static_cast<std::size_t>(k), std::vector<double>(dim, 0.0));
    grid.pivotDatasetIds_.resize(static_cast<std::size_t>(k));
    for (int p = 0; p < k; ++p) {
        const std::size_t idx = selectedPivotIdx[static_cast<std::size_t>(p)];
        grid.pivotDatasetIds_[static_cast<std::size_t>(p)] = static_cast<int>(idx);
        const float* src = data + idx * dim;
        for (std::size_t d = 0; d < dim; ++d) {
            grid.pivots[static_cast<std::size_t>(p)][d] = static_cast<double>(src[d]);
        }
    }

    // Step 2: Parallel object-to-pivot distances (N * k in float32) and balanced rings
    std::vector<float> rawPivotDists(count * static_cast<std::size_t>(k), 0.0f);
    std::vector<int> rawRingIds(count * static_cast<std::size_t>(k), 1);
    grid.ringsFlat_.assign(static_cast<std::size_t>(k),
                           std::vector<Ring>(static_cast<std::size_t>(effRings)));

    {
        const std::size_t nThreads = (count >= 4096u) ? std::min(buildThreads, count) : 1u;
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (std::size_t t = 0; t < nThreads; ++t) {
            const std::size_t begin = (count * t) / nThreads;
            const std::size_t end = (count * (t + 1)) / nThreads;
            workers.emplace_back([&, begin, end]() {
                for (std::size_t i = begin; i < end; ++i) {
                    const float* objPtr = data + i * dim;
                    float* dstRow = &rawPivotDists[i * static_cast<std::size_t>(k)];
                    for (int p = 0; p < k; ++p) {
                        const float* pivPtr = data + selectedPivotIdx[static_cast<std::size_t>(p)] * dim;
                        dstRow[static_cast<std::size_t>(p)] = fastFloatDist(objPtr, pivPtr);
                    }
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
    }

    std::vector<std::pair<int, float>> distList(count);
    for (int p = 0; p < k; ++p) {
        const std::size_t pu = static_cast<std::size_t>(p);
        for (std::size_t i = 0; i < count; ++i) {
            distList[i] = {static_cast<int>(i), rawPivotDists[i * static_cast<std::size_t>(k) + pu]};
        }

        std::sort(distList.begin(), distList.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second < b.second;
            }
            return a.first < b.first;
        });

        const std::size_t baseCount = count / static_cast<std::size_t>(effRings);
        const std::size_t remainder = count % static_cast<std::size_t>(effRings);

        std::map<int, std::pair<double, double>> ringToMinMax;
        std::vector<Ring> ringVec(static_cast<std::size_t>(effRings));
        std::size_t cursor = 0;
        double currentMin = 0.0;

        for (int r = 1; r <= effRings; ++r) {
            const std::size_t ringSize =
                baseCount + (static_cast<std::size_t>(r) <= remainder ? 1u : 0u);
            for (std::size_t t = 0; t < ringSize; ++t) {
                const std::size_t objIdx = static_cast<std::size_t>(distList[cursor + t].first);
                rawRingIds[objIdx * static_cast<std::size_t>(k) + pu] = r;
            }
            const double currentMax = static_cast<double>(distList[cursor + ringSize - 1].second);
            cursor += ringSize;
            ringToMinMax[r] = {currentMin, currentMax};
            ringVec[static_cast<std::size_t>(r - 1)] = Ring{currentMin, currentMax};
            currentMin = currentMax;
        }

        grid.mapOfPivotToListOfMinMaxDistancesToRings[p] = std::move(ringToMinMax);
        grid.ringsFlat_[pu] = ringVec;
        grid.mapOfPivotsToIndexRings[p] = std::move(ringVec);
    }
    std::vector<std::pair<int, float>>().swap(distList);
    grid.syncPivotObjects();

    // Step 3: Parallel flat float32 K-means
    // - When ballMode && pcaEnabled_: cluster in tight top-headDim PCA space (fast sampled train + full assign)
    // - When ballMode && !pcaEnabled_: cluster in raw D-D Euclidean space
    // - Otherwise: cluster in k-D pseudo-grid space (default) or raw D-D space
    std::size_t clusterDim = 0;
    std::vector<float> gridCoordsFloat;
    std::vector<float> rotatedHeadForKm;
    const float* clusterDataPtr = nullptr;

    if (ballMode && grid.pcaEnabled_) {
        clusterDim = grid.pcaHeadDim_;
        rotatedHeadForKm.resize(count * clusterDim);
        const std::size_t nThreads = (count >= 4096u) ? std::min(buildThreads, count) : 1u;
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (std::size_t t = 0; t < nThreads; ++t) {
            const std::size_t begin = (count * t) / nThreads;
            const std::size_t end = (count * (t + 1)) / nThreads;
            workers.emplace_back([&, begin, end]() {
                std::vector<double> scratch;
                std::vector<const float*> ptrs(16);
                for (std::size_t i = begin; i < end; i += 16u) {
                    const std::size_t take = std::min<std::size_t>(16u, end - i);
                    for (std::size_t b = 0; b < take; ++b) {
                        ptrs[b] = data + (i + b) * dim;
                    }
                    rotateBatchCenteredDoubleToFloat(
                        ptrs.data(),
                        take,
                        grid.pcaMean_.data(),
                        grid.pcaBasis_.data(),
                        dim,
                        clusterDim,
                        scratch,
                        &rotatedHeadForKm[i * clusterDim],
                        clusterDim);
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        clusterDataPtr = rotatedHeadForKm.data();
    } else if (ballMode) {
        clusterDim = dim;
        clusterDataPtr = data;
    } else if (usePseudoGrid) {
        clusterDim = static_cast<std::size_t>(k);
        gridCoordsFloat.resize(count * clusterDim);
        for (std::size_t i = 0; i < count * clusterDim; ++i) {
            gridCoordsFloat[i] = static_cast<float>(rawRingIds[i]);
        }
        clusterDataPtr = gridCoordsFloat.data();
    } else {
        clusterDim = dim;
        clusterDataPtr = data;
    }

    // For large datasets in ballMode, train centroids on a uniform sample (like FAISS IVF) then assign all N
    const std::size_t trainLimit =
        std::max<std::size_t>(65536u, static_cast<std::size_t>(effClusters) * 256u);
    const bool useSampledTrain = (ballMode && count > trainLimit);
    std::vector<float> trainBuf;
    std::size_t trainCount = count;
    const float* trainPtr = clusterDataPtr;
    if (useSampledTrain) {
        trainCount = trainLimit;
        trainBuf.resize(trainCount * clusterDim);
        std::unordered_map<std::size_t, std::size_t> swapped;
        swapped.reserve(trainCount * 2);
        for (std::size_t i = 0; i < trainCount; ++i) {
            std::uniform_int_distribution<std::size_t> dist(i, count - 1);
            const std::size_t j = dist(rng);
            const std::size_t valI = swapped.count(i) ? swapped[i] : i;
            const std::size_t valJ = swapped.count(j) ? swapped[j] : j;
            swapped[j] = valI;
            const float* src = clusterDataPtr + valJ * clusterDim;
            std::copy(src, src + clusterDim, &trainBuf[i * clusterDim]);
        }
        trainPtr = trainBuf.data();
    }

    std::vector<float> centroids(static_cast<std::size_t>(effClusters) * clusterDim, 0.0f);
    if (ballMode && effClusters > 1) {
        // Fast K-means++ seeding on a bounded subset of trainPtr for tight covering radii
        const std::size_t seedPool = std::min<std::size_t>(
            trainCount, std::max<std::size_t>(4096u, static_cast<std::size_t>(effClusters) * 16u));
        std::vector<float> minDistSq(seedPool, std::numeric_limits<float>::max());
        std::uniform_int_distribution<std::size_t> firstDist(0, seedPool - 1);
        std::size_t chosen = firstDist(rng);
        std::copy(trainPtr + chosen * clusterDim,
                  trainPtr + (chosen + 1) * clusterDim,
                  centroids.data());
        for (int c = 1; c < effClusters; ++c) {
            const float* prevCent = &centroids[static_cast<std::size_t>(c - 1) * clusterDim];
            double totalWeight = 0.0;
            for (std::size_t i = 0; i < seedPool; ++i) {
                const float dSq = computeL2SquaredFloatRaw(
                    trainPtr + i * clusterDim, prevCent, clusterDim);
                if (dSq < minDistSq[i]) {
                    minDistSq[i] = dSq;
                }
                totalWeight += static_cast<double>(minDistSq[i]);
            }
            if (totalWeight <= 0.0 || !std::isfinite(totalWeight)) {
                chosen = static_cast<std::size_t>(c) % seedPool;
            } else {
                std::uniform_real_distribution<double> pickDist(0.0, totalWeight);
                const double target = pickDist(rng);
                double acc = 0.0;
                chosen = seedPool - 1;
                for (std::size_t i = 0; i < seedPool; ++i) {
                    acc += static_cast<double>(minDistSq[i]);
                    if (acc >= target) {
                        chosen = i;
                        break;
                    }
                }
            }
            std::copy(trainPtr + chosen * clusterDim,
                      trainPtr + (chosen + 1) * clusterDim,
                      &centroids[static_cast<std::size_t>(c) * clusterDim]);
        }
    } else {
        // Without-replacement initial centroid sampling
        std::unordered_map<std::size_t, std::size_t> swapped;
        swapped.reserve(static_cast<std::size_t>(effClusters) * 2);
        for (int c = 0; c < effClusters; ++c) {
            std::uniform_int_distribution<std::size_t> dist(static_cast<std::size_t>(c), trainCount - 1);
            const std::size_t j = dist(rng);
            const std::size_t idxC = static_cast<std::size_t>(c);
            const std::size_t valC = swapped.count(idxC) ? swapped[idxC] : idxC;
            const std::size_t valJ = swapped.count(j) ? swapped[j] : j;
            swapped[j] = valC;

            float* dst = &centroids[static_cast<std::size_t>(c) * clusterDim];
            const float* src = trainPtr + valJ * clusterDim;
            std::copy(src, src + clusterDim, dst);
        }
    }

    std::vector<int> trainAssignments(trainCount, -1);
    const std::size_t kmThreads = (trainCount >= 4096u) ? std::min(buildThreads, trainCount) : 1u;
    std::vector<std::vector<double>> threadSums(
        kmThreads, std::vector<double>(static_cast<std::size_t>(effClusters) * clusterDim, 0.0));
    std::vector<std::vector<std::size_t>> threadCounts(
        kmThreads, std::vector<std::size_t>(static_cast<std::size_t>(effClusters), 0u));
    std::vector<std::size_t> threadChanged(kmThreads, 0u);
    std::vector<std::size_t> threadFarthestObj(kmThreads, 0u);
    std::vector<float> threadFarthestDistSq(kmThreads, -1.0f);

    std::vector<double> sums(static_cast<std::size_t>(effClusters) * clusterDim, 0.0);
    std::vector<std::size_t> counts(static_cast<std::size_t>(effClusters), 0u);
    const int maxIters = ballMode ? std::min(std::max(1, kMeansMaxIters), 20) : std::max(1, kMeansMaxIters);

    for (int iter = 0; iter < maxIters; ++iter) {
        std::vector<std::thread> workers;
        workers.reserve(kmThreads);
        for (std::size_t t = 0; t < kmThreads; ++t) {
            const std::size_t begin = (trainCount * t) / kmThreads;
            const std::size_t end = (trainCount * (t + 1)) / kmThreads;
            workers.emplace_back([&, t, begin, end]() {
                auto& lSums = threadSums[t];
                auto& lCounts = threadCounts[t];
                std::fill(lSums.begin(), lSums.end(), 0.0);
                std::fill(lCounts.begin(), lCounts.end(), 0u);
                std::size_t lChanged = 0;
                std::size_t lFarObj = begin;
                float lFarDistSq = -1.0f;

                for (std::size_t i = begin; i < end; ++i) {
                    const float* objVec = trainPtr + i * clusterDim;
                    int bestC = 0;
                    float bestDistSq = std::numeric_limits<float>::max();
                    for (int c = 0; c < effClusters; ++c) {
                        const float dSq = computeL2SquaredFloatRaw(
                            objVec, &centroids[static_cast<std::size_t>(c) * clusterDim], clusterDim);
                        if (dSq < bestDistSq) {
                            bestDistSq = dSq;
                            bestC = c;
                        }
                    }

                    double* acc = &lSums[static_cast<std::size_t>(bestC) * clusterDim];
                    for (std::size_t d = 0; d < clusterDim; ++d) {
                        acc[d] += static_cast<double>(objVec[d]);
                    }
                    if (bestDistSq > lFarDistSq) {
                        lFarDistSq = bestDistSq;
                        lFarObj = i;
                    }
                    if (trainAssignments[i] != bestC) {
                        trainAssignments[i] = bestC;
                        ++lChanged;
                    }
                    ++lCounts[static_cast<std::size_t>(bestC)];
                }

                threadChanged[t] = lChanged;
                threadFarthestObj[t] = lFarObj;
                threadFarthestDistSq[t] = lFarDistSq;
            });
        }
        for (auto& w : workers) {
            w.join();
        }

        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0u);
        std::size_t changed = 0;
        std::size_t farthestObj = 0;
        float farthestDistSq = -1.0f;
        for (std::size_t t = 0; t < kmThreads; ++t) {
            changed += threadChanged[t];
            if (threadFarthestDistSq[t] > farthestDistSq) {
                farthestDistSq = threadFarthestDistSq[t];
                farthestObj = threadFarthestObj[t];
            }
            for (std::size_t idx = 0; idx < sums.size(); ++idx) {
                sums[idx] += threadSums[t][idx];
            }
            for (int c = 0; c < effClusters; ++c) {
                counts[static_cast<std::size_t>(c)] += threadCounts[t][static_cast<std::size_t>(c)];
            }
        }

        for (int c = 0; c < effClusters; ++c) {
            float* cent = &centroids[static_cast<std::size_t>(c) * clusterDim];
            const std::size_t cnt = counts[static_cast<std::size_t>(c)];
            if (cnt > 0) {
                const double inv = 1.0 / static_cast<double>(cnt);
                const double* acc = &sums[static_cast<std::size_t>(c) * clusterDim];
                for (std::size_t d = 0; d < clusterDim; ++d) {
                    cent[d] = static_cast<float>(acc[d] * inv);
                }
            } else {
                const float* src = trainPtr + farthestObj * clusterDim;
                std::copy(src, src + clusterDim, cent);
                farthestObj = (farthestObj + 1) % trainCount;
            }
        }

        if (changed == 0 || (iter >= 5 && changed * 10000u < trainCount)) {
            break;
        }
    }

    std::vector<int> assignments;
    if (useSampledTrain) {
        std::vector<float>().swap(trainBuf);
        std::vector<int>().swap(trainAssignments);
        assignments.resize(count, 0);
        const std::size_t assignThreads = (count >= 4096u) ? std::min(buildThreads, count) : 1u;
        std::vector<std::thread> workers;
        workers.reserve(assignThreads);
        for (std::size_t t = 0; t < assignThreads; ++t) {
            const std::size_t begin = (count * t) / assignThreads;
            const std::size_t end = (count * (t + 1)) / assignThreads;
            workers.emplace_back([&, begin, end]() {
                for (std::size_t i = begin; i < end; ++i) {
                    const float* objVec = clusterDataPtr + i * clusterDim;
                    int bestC = 0;
                    float bestDistSq = std::numeric_limits<float>::max();
                    for (int c = 0; c < effClusters; ++c) {
                        const float dSq = computeL2SquaredFloatRaw(
                            objVec, &centroids[static_cast<std::size_t>(c) * clusterDim], clusterDim);
                        if (dSq < bestDistSq) {
                            bestDistSq = dSq;
                            bestC = c;
                        }
                    }
                    assignments[i] = bestC;
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
    } else {
        assignments = std::move(trainAssignments);
    }
    std::vector<float>().swap(gridCoordsFloat);
    std::vector<float>().swap(rotatedHeadForKm);

    // Step 4: Counting-sort objects into cluster-contiguous flat order
    std::vector<std::size_t> clusterOffsets(static_cast<std::size_t>(effClusters + 1), 0u);
    for (std::size_t i = 0; i < count; ++i) {
        ++clusterOffsets[static_cast<std::size_t>(assignments[i]) + 1u];
    }
    for (int c = 0; c < effClusters; ++c) {
        clusterOffsets[static_cast<std::size_t>(c + 1)] +=
            clusterOffsets[static_cast<std::size_t>(c)];
    }

    std::vector<std::size_t> writeCursor(clusterOffsets.begin(), clusterOffsets.end() - 1);
    grid.flatObjectIds_.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t c = static_cast<std::size_t>(assignments[i]);
        const std::size_t flatPos = writeCursor[c]++;
        grid.flatObjectIds_[flatPos] = static_cast<int>(i);
    }
    std::vector<int>().swap(assignments);

    struct ClusterSpan {
        std::size_t begin = 0;
        std::size_t end = 0;
    };
    std::vector<ClusterSpan> spans;
    spans.reserve(static_cast<std::size_t>(effClusters));
    for (int c = 0; c < effClusters; ++c) {
        const std::size_t begin = clusterOffsets[static_cast<std::size_t>(c)];
        const std::size_t end = clusterOffsets[static_cast<std::size_t>(c + 1)];
        if (begin < end) {
            spans.push_back(ClusterSpan{begin, end});
        }
    }

    // Step 5 & Step 6: Cluster-parallel PCA rotation, exact ball/annulus sorting,
    // Level-2 metadata, and compact float32 (RAM or POSIX mmap) Level-3 packing.
    const std::size_t numClustersBuilt = spans.size();
    grid.clusters.resize(numClustersBuilt);
    grid.flatPivotDists_.clear();
    grid.flatPivotDistsFloat_.resize(count * static_cast<std::size_t>(k));
    grid.useBallPruning_ = ballMode;
    if (grid.useBallPruning_) {
        grid.flatCenterDistFloat_.resize(count, 0.0f);
        if (grid.pcaEnabled_) {
            grid.flatHeadCenterDistFloat_.resize(count, 0.0f);
        }
    }

    const bool writeMMapFile =
        !mmapLevel3Path.empty() && (!grid.pcaEnabled_ || grid.pcaTailDim_ > 0u);
    if (grid.pcaEnabled_) {
        grid.flatHeadFloat_.resize(count * grid.pcaHeadDim_);
        if (!writeMMapFile && grid.pcaTailDim_ > 0u) {
            grid.flatTailFloat_.resize(count * grid.pcaTailDim_);
        }
    } else if (!writeMMapFile) {
        grid.flatFeaturesFloat_.resize(count * dim);
    }

    auto processCluster = [&](std::size_t ci, std::vector<float>* diskOutBuf) {
        const std::size_t begin = spans[ci].begin;
        const std::size_t end = spans[ci].end;
        const std::size_t cnt = end - begin;

        std::vector<int> origIds(cnt);
        for (std::size_t j = 0; j < cnt; ++j) {
            origIds[j] = grid.flatObjectIds_[begin + j];
        }

        std::vector<float> rotBuf;
        if (grid.pcaEnabled_) {
            rotBuf.resize(cnt * dim);
            std::vector<double> scratch;
            std::vector<const float*> ptrs(cnt);
            for (std::size_t j = 0; j < cnt; ++j) {
                ptrs[j] = data + static_cast<std::size_t>(origIds[j]) * dim;
            }
            rotateBatchCenteredDoubleToFloat(
                ptrs.data(),
                cnt,
                grid.pcaMean_.data(),
                grid.pcaBasis_.data(),
                dim,
                dim,
                scratch,
                rotBuf.data(),
                dim);
        }
        auto rowPtr = [&](std::size_t j) noexcept -> const float* {
            return grid.pcaEnabled_
                ? (&rotBuf[j * dim])
                : (data + static_cast<std::size_t>(origIds[j]) * dim);
        };

        Cluster cluster;
        cluster.flatOffset = begin;
        cluster.flatCount = cnt;
        cluster.isPseudoGridClustered = (usePseudoGrid && !grid.useBallPruning_);
        cluster.isPruned = false;
        cluster.gridMean.assign(static_cast<std::size_t>(k), 0.0);
        cluster.ringBoundsFlat.assign(static_cast<std::size_t>(k), {effRings, 1});
        cluster.distBoundsFlat.assign(
            static_cast<std::size_t>(k),
            {std::numeric_limits<double>::max(), -std::numeric_limits<double>::max()});

        const double invCnt = 1.0 / static_cast<double>(cnt);
        if (grid.useBallPruning_ || !usePseudoGrid) {
            cluster.mean.assign(dim, 0.0);
            for (std::size_t j = 0; j < cnt; ++j) {
                const float* r = rowPtr(j);
                for (std::size_t d = 0; d < dim; ++d) {
                    cluster.mean[d] += static_cast<double>(r[d]);
                }
            }
            for (std::size_t d = 0; d < dim; ++d) {
                cluster.mean[d] *= invCnt;
            }
            if (grid.useBallPruning_) {
                cluster.meanFloat.resize(dim);
                for (std::size_t d = 0; d < dim; ++d) {
                    cluster.meanFloat[d] = static_cast<float>(cluster.mean[d]);
                }
            }
        }

        std::vector<std::size_t> perm(cnt);
        std::iota(perm.begin(), perm.end(), static_cast<std::size_t>(0));
        if (grid.useBallPruning_) {
            std::vector<double> centerDists(cnt, 0.0);
            std::vector<double> headDists;
            if (grid.pcaEnabled_) {
                headDists.resize(cnt, 0.0);
                for (std::size_t j = 0; j < cnt; ++j) {
                    const float* rPtr = rowPtr(j);
                    const double headSq = [&]() noexcept {
                        double s = 0.0;
                        const float* mPtr = cluster.meanFloat.data();
                        for (std::size_t d = 0; d < grid.pcaHeadDim_; ++d) {
                            const double diff = static_cast<double>(rPtr[d]) - static_cast<double>(mPtr[d]);
                            s += diff * diff;
                        }
                        return s;
                    }();
                    double tailSq = 0.0;
                    const float* mPtr = cluster.meanFloat.data();
                    for (std::size_t d = grid.pcaHeadDim_; d < dim; ++d) {
                        const double diff = static_cast<double>(rPtr[d]) - static_cast<double>(mPtr[d]);
                        tailSq += diff * diff;
                    }
                    headDists[j] = std::sqrt(headSq);
                    centerDists[j] = std::sqrt(headSq + tailSq);
                }
                std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
                    if (headDists[a] != headDists[b]) {
                        return headDists[a] < headDists[b];
                    }
                    if (centerDists[a] != centerDists[b]) {
                        return centerDists[a] < centerDists[b];
                    }
                    return origIds[a] < origIds[b];
                });
                cluster.minHeadCenterDist = headDists[perm.front()];
                cluster.headCoveringRadius = headDists[perm.back()];
                double minFull = centerDists[0];
                double maxFull = centerDists[0];
                for (std::size_t j = 1; j < cnt; ++j) {
                    if (centerDists[j] < minFull) {
                        minFull = centerDists[j];
                    }
                    if (centerDists[j] > maxFull) {
                        maxFull = centerDists[j];
                    }
                }
                cluster.minCenterDist = minFull;
                cluster.coveringRadius = maxFull;
                for (std::size_t pos = 0; pos < cnt; ++pos) {
                    grid.flatHeadCenterDistFloat_[begin + pos] = static_cast<float>(headDists[perm[pos]]);
                    grid.flatCenterDistFloat_[begin + pos] = static_cast<float>(centerDists[perm[pos]]);
                }
            } else {
                for (std::size_t j = 0; j < cnt; ++j) {
                    centerDists[j] = computeL2DistanceFloatRaw(rowPtr(j), cluster.meanFloat.data(), dim);
                }
                std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
                    if (centerDists[a] != centerDists[b]) {
                        return centerDists[a] < centerDists[b];
                    }
                    return origIds[a] < origIds[b];
                });
                cluster.minCenterDist = centerDists[perm.front()];
                cluster.coveringRadius = centerDists[perm.back()];
                for (std::size_t pos = 0; pos < cnt; ++pos) {
                    grid.flatCenterDistFloat_[begin + pos] = static_cast<float>(centerDists[perm[pos]]);
                }
            }
        }

        for (std::size_t pos = 0; pos < cnt; ++pos) {
            const std::size_t localIdx = perm[pos];
            const std::size_t flatPos = begin + pos;
            const std::size_t origId = static_cast<std::size_t>(origIds[localIdx]);
            grid.flatObjectIds_[flatPos] = static_cast<int>(origId);

            const float* srcPiv = &rawPivotDists[origId * static_cast<std::size_t>(k)];
            const int* srcRings = &rawRingIds[origId * static_cast<std::size_t>(k)];
            float* dstPiv = &grid.flatPivotDistsFloat_[flatPos * static_cast<std::size_t>(k)];
            for (int p = 0; p < k; ++p) {
                const std::size_t pu = static_cast<std::size_t>(p);
                const float fVal = srcPiv[pu];
                const double dVal = static_cast<double>(fVal);
                const int rVal = srcRings[pu];
                dstPiv[pu] = fVal;
                cluster.gridMean[pu] += static_cast<double>(rVal);

                if (rVal < cluster.ringBoundsFlat[pu].first) {
                    cluster.ringBoundsFlat[pu].first = rVal;
                }
                if (rVal > cluster.ringBoundsFlat[pu].second) {
                    cluster.ringBoundsFlat[pu].second = rVal;
                }
                if (dVal < cluster.distBoundsFlat[pu].first) {
                    cluster.distBoundsFlat[pu].first = dVal;
                }
                if (dVal > cluster.distBoundsFlat[pu].second) {
                    cluster.distBoundsFlat[pu].second = dVal;
                }
            }

            const float* srcRow = rowPtr(localIdx);
            if (grid.pcaEnabled_) {
                std::copy(srcRow,
                          srcRow + grid.pcaHeadDim_,
                          &grid.flatHeadFloat_[flatPos * grid.pcaHeadDim_]);
                if (grid.pcaTailDim_ > 0u) {
                    if (diskOutBuf == nullptr) {
                        std::copy(srcRow + grid.pcaHeadDim_,
                                  srcRow + dim,
                                  &grid.flatTailFloat_[flatPos * grid.pcaTailDim_]);
                    } else {
                        std::copy(srcRow + grid.pcaHeadDim_,
                                  srcRow + dim,
                                  &(*diskOutBuf)[pos * grid.pcaTailDim_]);
                    }
                }
            } else {
                if (diskOutBuf == nullptr) {
                    std::copy(srcRow, srcRow + dim, &grid.flatFeaturesFloat_[flatPos * dim]);
                } else {
                    std::copy(srcRow, srcRow + dim, &(*diskOutBuf)[pos * dim]);
                }
            }
        }

        for (int p = 0; p < k; ++p) {
            const std::size_t pu = static_cast<std::size_t>(p);
            cluster.gridMean[pu] *= invCnt;
            cluster.pivotToRingResidingOfCluster[p] = cluster.ringBoundsFlat[pu];
            cluster.pivotDistanceBounds[p] = cluster.distBoundsFlat[pu];
        }
        if (grid.useBallPruning_ || !usePseudoGrid) {
            cluster.centroid = cluster.mean;
        } else {
            cluster.centroid = cluster.gridMean;
        }

        grid.clusters[ci] = std::move(cluster);
    };

    if (!writeMMapFile) {
        const std::size_t nThreads =
            (count >= 2048u && numClustersBuilt > 1u)
                ? std::min(buildThreads, numClustersBuilt)
                : 1u;
        if (nThreads <= 1u) {
            for (std::size_t ci = 0; ci < numClustersBuilt; ++ci) {
                processCluster(ci, nullptr);
            }
        } else {
            std::atomic<std::size_t> nextCi{0};
            std::vector<std::thread> workers;
            workers.reserve(nThreads);
            for (std::size_t t = 0; t < nThreads; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        const std::size_t ci = nextCi.fetch_add(1, std::memory_order_relaxed);
                        if (ci >= numClustersBuilt) {
                            break;
                        }
                        processCluster(ci, nullptr);
                    }
                });
            }
            for (auto& w : workers) {
                w.join();
            }
        }
    } else {
        std::ofstream out(mmapLevel3Path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to create mmap Level-3 file: " + mmapLevel3Path);
        }
        const std::size_t diskStride = grid.pcaEnabled_ ? grid.pcaTailDim_ : dim;
        std::size_t ciStart = 0;
        while (ciStart < numClustersBuilt) {
            std::size_t ciEnd = ciStart;
            std::size_t batchRows = 0;
            while (ciEnd < numClustersBuilt) {
                const std::size_t cRows = spans[ciEnd].end - spans[ciEnd].begin;
                if (ciEnd > ciStart && batchRows + cRows > 32768u) {
                    break;
                }
                batchRows += cRows;
                ++ciEnd;
                if (batchRows >= 32768u) {
                    break;
                }
            }
            const std::size_t batchCount = ciEnd - ciStart;
            std::vector<std::vector<float>> batchDiskBufs(batchCount);
            for (std::size_t b = 0; b < batchCount; ++b) {
                const std::size_t cRows = spans[ciStart + b].end - spans[ciStart + b].begin;
                batchDiskBufs[b].resize(cRows * diskStride);
            }

            const std::size_t nThreads = std::min(buildThreads, batchCount);
            if (nThreads <= 1u) {
                for (std::size_t b = 0; b < batchCount; ++b) {
                    processCluster(ciStart + b, &batchDiskBufs[b]);
                }
            } else {
                std::atomic<std::size_t> nextB{0};
                std::vector<std::thread> workers;
                workers.reserve(nThreads);
                for (std::size_t t = 0; t < nThreads; ++t) {
                    workers.emplace_back([&]() {
                        while (true) {
                            const std::size_t b = nextB.fetch_add(1, std::memory_order_relaxed);
                            if (b >= batchCount) {
                                break;
                            }
                            processCluster(ciStart + b, &batchDiskBufs[b]);
                        }
                    });
                }
                for (auto& w : workers) {
                    w.join();
                }
            }

            for (std::size_t b = 0; b < batchCount; ++b) {
                if (!batchDiskBufs[b].empty()) {
                    out.write(reinterpret_cast<const char*>(batchDiskBufs[b].data()),
                              static_cast<std::streamsize>(batchDiskBufs[b].size() * sizeof(float)));
                }
            }
            ciStart = ciEnd;
        }
        out.close();
        if (!out) {
            throw std::runtime_error("Failed while writing mmap Level-3 file: " + mmapLevel3Path);
        }

        const std::size_t totalDiskFloats = count * diskStride;
        if (grid.pcaEnabled_) {
            grid.mmapTailRegion_ = mapFloatFileReadOnly(mmapLevel3Path, totalDiskFloats);
        } else {
            grid.mmapRegion_ = mapFloatFileReadOnly(mmapLevel3Path, totalDiskFloats);
        }
    }

    // Release temporary raw pivot & ring arrays and populate O(1) id -> flatIdx lookup
    std::vector<float>().swap(rawPivotDists);
    std::vector<int>().swap(rawRingIds);

    grid.idToFlatIdx_.assign(count, -1);
    for (std::size_t f = 0; f < count; ++f) {
        const int id = grid.flatObjectIds_[f];
        if (id >= 0 && static_cast<std::size_t>(id) < count) {
            grid.idToFlatIdx_[static_cast<std::size_t>(id)] = static_cast<int>(f);
        }
    }

    return grid;
}
