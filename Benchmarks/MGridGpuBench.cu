#include "../MGrid/MGrid/MGrid.h"
#include "../MetricStructs/MetricObject.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#define CUDA_CHECK(expr)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (expr);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +        \
                                     std::to_string(__LINE__) + ": " +                       \
                                     cudaGetErrorString(err__));                             \
        }                                                                                    \
    } while (0)

namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / 32;
constexpr int kMaxSeeds = 4;
constexpr int kMaxPivots = 64;
constexpr int kMaxTopK = 32;
constexpr int kBatchChunk = 16;

struct GpuCandidate {
    double dist;
    int id;
};

struct FloatMatrix {
    std::vector<float> data;
    std::size_t rows = 0;
    std::size_t dim = 0;
};

struct IntMatrix {
    std::vector<int32_t> data;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

double getPeakRssMB() {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
    }
#endif
    return 0.0;
}

bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

FloatMatrix loadFvecs(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open fvecs file: " + path);
    }
    int32_t d = 0;
    if (!in.read(reinterpret_cast<char*>(&d), sizeof(int32_t)) || d <= 0) {
        throw std::runtime_error("Invalid fvecs header in: " + path);
    }
    in.seekg(0, std::ios::end);
    const std::size_t fileBytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    const std::size_t rowBytes = sizeof(int32_t) + static_cast<std::size_t>(d) * sizeof(float);
    std::size_t totalRows = fileBytes / rowBytes;
    if (maxRows > 0 && maxRows < totalRows) {
        totalRows = maxRows;
    }
    FloatMatrix mat;
    mat.rows = totalRows;
    mat.dim = static_cast<std::size_t>(d);
    mat.data.resize(totalRows * mat.dim);
    for (std::size_t i = 0; i < totalRows; ++i) {
        int32_t rowDim = 0;
        in.read(reinterpret_cast<char*>(&rowDim), sizeof(int32_t));
        if (!in || rowDim != d) {
            throw std::runtime_error("Corrupt fvecs row " + std::to_string(i));
        }
        in.read(reinterpret_cast<char*>(&mat.data[i * mat.dim]),
                static_cast<std::streamsize>(mat.dim * sizeof(float)));
    }
    return mat;
}

FloatMatrix loadBinFloat(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open binary float matrix: " + path);
    }
    uint32_t n = 0;
    uint32_t d = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    if (!in || d == 0) {
        throw std::runtime_error("Invalid .bin header in: " + path);
    }
    std::size_t rows = static_cast<std::size_t>(n);
    if (maxRows > 0 && maxRows < rows) {
        rows = maxRows;
    }
    FloatMatrix mat;
    mat.rows = rows;
    mat.dim = static_cast<std::size_t>(d);
    mat.data.resize(rows * mat.dim);
    if (rows > 0) {
        in.read(reinterpret_cast<char*>(mat.data.data()),
                static_cast<std::streamsize>(rows * mat.dim * sizeof(float)));
    }
    return mat;
}

FloatMatrix loadFloatMatrix(const std::string& path, std::size_t maxRows) {
    return endsWith(path, ".fvecs") ? loadFvecs(path, maxRows) : loadBinFloat(path, maxRows);
}

IntMatrix loadBinInt(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open .ibin file: " + path);
    }
    uint32_t n = 0;
    uint32_t cols = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(uint32_t));
    if (!in || cols == 0) {
        throw std::runtime_error("Invalid .ibin header in: " + path);
    }
    std::size_t rows = static_cast<std::size_t>(n);
    if (maxRows > 0 && maxRows < rows) {
        rows = maxRows;
    }
    IntMatrix mat;
    mat.rows = rows;
    mat.cols = static_cast<std::size_t>(cols);
    mat.data.resize(rows * mat.cols);
    if (rows > 0) {
        in.read(reinterpret_cast<char*>(mat.data.data()),
                static_cast<std::streamsize>(rows * mat.cols * sizeof(int32_t)));
    }
    return mat;
}

IntMatrix loadIvecs(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open ivecs file: " + path);
    }
    int32_t cols = 0;
    if (!in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t)) || cols <= 0) {
        throw std::runtime_error("Invalid ivecs header in: " + path);
    }
    in.seekg(0, std::ios::end);
    const std::size_t fileBytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    const std::size_t rowBytes = sizeof(int32_t) + static_cast<std::size_t>(cols) * sizeof(int32_t);
    std::size_t totalRows = fileBytes / rowBytes;
    if (maxRows > 0 && maxRows < totalRows) {
        totalRows = maxRows;
    }
    IntMatrix mat;
    mat.rows = totalRows;
    mat.cols = static_cast<std::size_t>(cols);
    mat.data.resize(totalRows * mat.cols);
    for (std::size_t i = 0; i < totalRows; ++i) {
        int32_t rowCols = 0;
        in.read(reinterpret_cast<char*>(&rowCols), sizeof(int32_t));
        in.read(reinterpret_cast<char*>(&mat.data[i * mat.cols]),
                static_cast<std::streamsize>(mat.cols * sizeof(int32_t)));
    }
    return mat;
}

IntMatrix loadGroundTruth(const std::string& path, std::size_t maxRows) {
    return endsWith(path, ".ivecs") ? loadIvecs(path, maxRows) : loadBinInt(path, maxRows);
}

void generateSyntheticClustered(std::size_t n,
                                std::size_t nq,
                                std::size_t dim,
                                FloatMatrix& base,
                                FloatMatrix& queries,
                                IntMatrix& gt,
                                int k) {
    const std::size_t modes = 32;
    uint64_t s = 20250101ULL;
    auto nextUniform = [&]() -> float {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>(static_cast<double>(s & 0xFFFFFFu) / static_cast<double>(0x1000000u));
    };
    auto nextNormal = [&]() -> float {
        const float u1 = std::max(1e-7f, nextUniform());
        const float u2 = nextUniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    };

    std::vector<float> centers(modes * dim);
    for (float& v : centers) {
        v = -5.0f + 10.0f * nextUniform();
    }
    base.rows = n;
    base.dim = dim;
    base.data.resize(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t m = static_cast<std::size_t>(nextUniform() * static_cast<float>(modes)) % modes;
        for (std::size_t d = 0; d < dim; ++d) {
            base.data[i * dim + d] = centers[m * dim + d] + 0.35f * nextNormal();
        }
    }
    queries.rows = nq;
    queries.dim = dim;
    queries.data.resize(nq * dim);
    for (std::size_t i = 0; i < nq; ++i) {
        const std::size_t m = static_cast<std::size_t>(nextUniform() * static_cast<float>(modes)) % modes;
        for (std::size_t d = 0; d < dim; ++d) {
            queries.data[i * dim + d] = centers[m * dim + d] + 0.35f * nextNormal();
        }
    }
    if (n <= 50000) {
        gt.rows = nq;
        gt.cols = static_cast<std::size_t>(std::min<std::size_t>(static_cast<std::size_t>(k), n));
        gt.data.resize(gt.rows * gt.cols, -1);
        std::vector<std::pair<double, int32_t>> dists(n);
        for (std::size_t q = 0; q < nq; ++q) {
            const float* qp = &queries.data[q * dim];
            for (std::size_t i = 0; i < n; ++i) {
                dists[i] = {computeL2DistanceFloatRaw(qp, &base.data[i * dim], dim), static_cast<int32_t>(i)};
            }
            std::partial_sort(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(gt.cols), dists.end());
            for (std::size_t j = 0; j < gt.cols; ++j) {
                gt.data[q * gt.cols + j] = dists[j].second;
            }
        }
    }
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double idx = (p / 100.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(values.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

double computeBatchRecall(const std::vector<int32_t>& predIds, const IntMatrix& gt, std::size_t nq, int k) {
    if (gt.rows < nq || gt.cols == 0 || k <= 0) {
        return -1.0;
    }
    const std::size_t effK = std::min(static_cast<std::size_t>(k), gt.cols);
    std::size_t hits = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        std::unordered_set<int32_t> gtSet;
        gtSet.reserve(effK * 2);
        for (std::size_t j = 0; j < effK; ++j) {
            gtSet.insert(gt.data[q * gt.cols + j]);
        }
        for (std::size_t j = 0; j < effK; ++j) {
            if (gtSet.count(predIds[q * static_cast<std::size_t>(k) + j]) > 0) {
                ++hits;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(nq * effK);
}

// ============================================================================
// Device Helpers
// ============================================================================

__device__ __forceinline__ float warpReduceSumFloat(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

__device__ __forceinline__ double warpReduceSumDouble(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

__device__ __forceinline__ bool candBetter(double dA, int idA, double dB, int idB) {
    if (dA != dB) {
        return dA < dB;
    }
    return idA < idB;
}

__device__ __forceinline__ void insertSortedTopK(double* dists, int* ids, int& count, int k, double d, int id) {
    // Reject duplicates already present
    for (int i = 0; i < count; ++i) {
        if (ids[i] == id) {
            return;
        }
    }
    if (count == k && !candBetter(d, id, dists[k - 1], ids[k - 1])) {
        return;
    }
    int pos = (count < k) ? count++ : (k - 1);
    while (pos > 0 && candBetter(d, id, dists[pos - 1], ids[pos - 1])) {
        dists[pos] = dists[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    dists[pos] = d;
    ids[pos] = id;
}

__device__ __forceinline__ int deviceLowerBound(const float* arr, int n, float val) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ int deviceUpperBound(const float* arr, int n, float val) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= val) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ double deviceBallEps(double epsScale, double dc, double bound) {
    const double mag = fmax(1.0, fmax(fabs(dc), fabs(bound)));
    return epsScale * mag;
}

__device__ __forceinline__ float deviceBoundSqMargin(double bound, double floatRelMargin) {
    if (!isfinite(bound)) {
        return INFINITY;
    }
    const double sq = bound * bound * floatRelMargin + 1e-4;
    return (sq >= static_cast<double>(FLT_MAX)) ? INFINITY : static_cast<float>(sq);
}

// ============================================================================
// Kernel 1: Query Rotation (double + float), Pivot Dists, Dual Cluster Dists, Seed Selection
// ============================================================================
__global__ void queryPrepKernel(
    const float* __restrict__ queries, // batchQ * dim
    int dim,
    int headDim,
    int numPivots,
    int numClusters,
    int numSeeds,
    const double* __restrict__ pcaMean,      // dim
    const double* __restrict__ pcaBasisT,    // dim * dim col-major (pcaBasisT[c * dim + r] = Q[r, c])
    const double* __restrict__ pivots,       // numPivots * dim
    const float* __restrict__ clMean,        // numClusters * dim
    const uint32_t* __restrict__ clCount,    // numClusters
    double* __restrict__ outQRotD,           // batchQ * dim
    float* __restrict__ outQRotF,            // batchQ * dim
    double* __restrict__ outQPiv,            // batchQ * numPivots
    double* __restrict__ outMaxQPiv,         // batchQ
    double* __restrict__ outDcHead,          // batchQ * numClusters
    double* __restrict__ outDcFull,          // batchQ * numClusters
    int* __restrict__ outSeeds,              // batchQ * numSeeds
    int* __restrict__ outCandCount,          // batchQ
    int* __restrict__ outOverflow            // batchQ
) {
    const int qb = blockIdx.x;
    const int tid = threadIdx.x;
    const float* q = queries + static_cast<std::size_t>(qb) * dim;

    extern __shared__ double s_centered[]; // dim doubles

    for (int d = tid; d < dim; d += blockDim.x) {
        s_centered[d] = static_cast<double>(q[d]) - pcaMean[d];
    }
    __syncthreads();

    double* qRotD = outQRotD + static_cast<std::size_t>(qb) * dim;
    float* qRotF = outQRotF + static_cast<std::size_t>(qb) * dim;
    for (int r = tid; r < dim; r += blockDim.x) {
        double sum = 0.0;
        for (int c = 0; c < dim; ++c) {
            sum += pcaBasisT[static_cast<std::size_t>(c) * dim + r] * s_centered[c];
        }
        qRotD[r] = sum;
        qRotF[r] = static_cast<float>(sum);
    }
    __syncthreads();

    // Compute exact double query-to-pivot distances
    double* qPiv = outQPiv + static_cast<std::size_t>(qb) * numPivots;
    for (int p = tid; p < numPivots; p += blockDim.x) {
        const double* piv = pivots + static_cast<std::size_t>(p) * dim;
        double sumSq = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double diff = static_cast<double>(q[d]) - piv[d];
            sumSq += diff * diff;
        }
        qPiv[p] = sqrt(sumSq);
    }

    // Compute exact dual (headDim & full dim) query-to-cluster-centroid distances in one pass
    double* dcHead = outDcHead + static_cast<std::size_t>(qb) * numClusters;
    double* dcFull = outDcFull + static_cast<std::size_t>(qb) * numClusters;
    for (int c = tid; c < numClusters; c += blockDim.x) {
        if (clCount[c] == 0u) {
            dcHead[c] = INFINITY;
            dcFull[c] = INFINITY;
            continue;
        }
        const float* m = clMean + static_cast<std::size_t>(c) * dim;
        double hSq = 0.0;
        for (int d = 0; d < headDim; ++d) {
            const double diff = qRotD[d] - static_cast<double>(m[d]);
            hSq += diff * diff;
        }
        double tSq = 0.0;
        for (int d = headDim; d < dim; ++d) {
            const double diff = qRotD[d] - static_cast<double>(m[d]);
            tSq += diff * diff;
        }
        dcHead[c] = sqrt(hSq);
        dcFull[c] = sqrt(hSq + tSq);
    }
    __syncthreads();

    if (tid == 0) {
        double maxP = 1.0;
        for (int p = 0; p < numPivots; ++p) {
            maxP = fmax(maxP, fabs(qPiv[p]));
        }
        outMaxQPiv[qb] = maxP;
        outCandCount[qb] = 0;
        outOverflow[qb] = 0;

        int* seeds = outSeeds + static_cast<std::size_t>(qb) * numSeeds;
        double seedDists[kMaxSeeds];
        int seedCnt = 0;
        for (int c = 0; c < numClusters; ++c) {
            if (clCount[c] == 0u) {
                continue;
            }
            const double dc = dcFull[c];
            if (seedCnt == numSeeds && dc >= seedDists[numSeeds - 1]) {
                continue;
            }
            int pos = (seedCnt < numSeeds) ? seedCnt++ : (numSeeds - 1);
            while (pos > 0 && dc < seedDists[pos - 1]) {
                seedDists[pos] = seedDists[pos - 1];
                seeds[pos] = seeds[pos - 1];
                --pos;
            }
            seedDists[pos] = dc;
            seeds[pos] = c;
        }
        for (int s = seedCnt; s < numSeeds; ++s) {
            seeds[s] = -1;
        }
    }
}

// ============================================================================
// Kernel 2: Phase 1 Seed Scan (numSeeds blocks x batchQ) -> Exact Per-Block Top-K
// ============================================================================
__global__ void phase1SeedKernel(
    const float* __restrict__ flatHead,
    const float* __restrict__ flatTail,
    const int* __restrict__ flatObjIds,
    const uint32_t* __restrict__ clOffset,
    const uint32_t* __restrict__ clCount,
    const float* __restrict__ qRotFAll,
    const double* __restrict__ qRotDAll,
    const int* __restrict__ seedsAll,
    int dim,
    int headDim,
    int tailDim,
    int numSeeds,
    int k,
    double floatRelMargin,
    GpuCandidate* __restrict__ outSeedBlockTopK // batchQ * numSeeds * k
) {
    const int sIdx = blockIdx.x;
    const int qb = blockIdx.y;
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    const int c = seedsAll[static_cast<std::size_t>(qb) * numSeeds + sIdx];
    GpuCandidate* blockOut =
        outSeedBlockTopK + (static_cast<std::size_t>(qb) * numSeeds + sIdx) * k;

    if (c < 0 || clCount[c] == 0u) {
        for (int i = tid; i < k; i += blockDim.x) {
            blockOut[i] = GpuCandidate{INFINITY, -1};
        }
        return;
    }

    extern __shared__ unsigned char smemRaw[];
    float* s_qRotF = reinterpret_cast<float*>(smemRaw);
    double* s_qRotD = reinterpret_cast<double*>(s_qRotF + ((dim + 1) & ~1));
    float* s_warpDist = reinterpret_cast<float*>(s_qRotD + dim); // unused placeholder
    (void)s_warpDist;

    const float* qRotF = qRotFAll + static_cast<std::size_t>(qb) * dim;
    const double* qRotD = qRotDAll + static_cast<std::size_t>(qb) * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        s_qRotF[d] = qRotF[d];
        s_qRotD[d] = qRotD[d];
    }

    __shared__ double s_blockBound;
    __shared__ float s_blockBoundSq;
    __shared__ double s_warpTopD[kWarpsPerBlock * kMaxTopK];
    __shared__ int s_warpTopId[kWarpsPerBlock * kMaxTopK];

    if (tid == 0) {
        s_blockBound = INFINITY;
        s_blockBoundSq = INFINITY;
    }
    __syncthreads();

    double topD[kMaxTopK];
    int topId[kMaxTopK];
    int topCnt = 0;

    const int offset = static_cast<int>(clOffset[c]);
    const int count = static_cast<int>(clCount[c]);
    const int endFlat = offset + count;

    // Each warp scans assigned objects cooperatively for 100% coalesced 128B head/tail loads
    for (int f = offset + warpId; f < endFlat; f += kWarpsPerBlock) {
        const float bSq = s_blockBoundSq;
        const float* hPtr = flatHead + static_cast<std::size_t>(f) * headDim;
        float hSum = 0.0f;
        for (int d = lane; d < headDim; d += 32) {
            const float diff = s_qRotF[d] - hPtr[d];
            hSum += diff * diff;
        }
        float dSq = warpReduceSumFloat(hSum);
        if (dSq > bSq) {
            continue;
        }

        const float* tPtr = flatTail + static_cast<std::size_t>(f) * tailDim;
        const float* qTailF = s_qRotF + headDim;
        bool pruned = false;
        for (int base = 0; base < tailDim; base += 32) {
            const int d = base + lane;
            float part = 0.0f;
            if (d < tailDim) {
                const float diff = qTailF[d] - tPtr[d];
                part = diff * diff;
            }
            dSq += warpReduceSumFloat(part);
            if (dSq > bSq) {
                pruned = true;
                break;
            }
        }
        if (pruned) {
            continue;
        }

        // Exact double confirmation across head + tail
        double sumSqD = 0.0;
        for (int d = lane; d < headDim; d += 32) {
            const double diff = s_qRotD[d] - static_cast<double>(hPtr[d]);
            sumSqD += diff * diff;
        }
        for (int d = lane; d < tailDim; d += 32) {
            const double diff = s_qRotD[headDim + d] - static_cast<double>(tPtr[d]);
            sumSqD += diff * diff;
        }
        const double totalSqD = warpReduceSumDouble(sumSqD);
        if (lane == 0) {
            const double exactD = sqrt(totalSqD);
            const int objId = flatObjIds[f];
            insertSortedTopK(topD, topId, topCnt, k, exactD, objId);
            if (topCnt == k && topD[k - 1] < s_blockBound) {
                // Monotonic relaxed tightening inside block (no lock needed since exact margin added)
                const float newBoundSq = deviceBoundSqMargin(topD[k - 1], floatRelMargin);
                s_blockBound = topD[k - 1];
                s_blockBoundSq = newBoundSq;
            }
        }
    }

    if (lane == 0) {
        double* wD = s_warpTopD + warpId * kMaxTopK;
        int* wId = s_warpTopId + warpId * kMaxTopK;
        for (int i = 0; i < k; ++i) {
            if (i < topCnt) {
                wD[i] = topD[i];
                wId[i] = topId[i];
            } else {
                wD[i] = INFINITY;
                wId[i] = -1;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        double mD[kMaxTopK];
        int mId[kMaxTopK];
        int mCnt = 0;
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            for (int i = 0; i < k; ++i) {
                const int id = s_warpTopId[w * kMaxTopK + i];
                if (id >= 0) {
                    insertSortedTopK(mD, mId, mCnt, k, s_warpTopD[w * kMaxTopK + i], id);
                }
            }
        }
        for (int i = 0; i < k; ++i) {
            blockOut[i] = (i < mCnt) ? GpuCandidate{mD[i], mId[i]} : GpuCandidate{INFINITY, -1};
        }
    }
}

// ============================================================================
// Kernel 3: Phase 1 Merge -> Tight Global K-th Witness Bound per Query
// ============================================================================
__global__ void phase1MergeKernel(
    const GpuCandidate* __restrict__ seedBlockTopK,
    int numSeeds,
    int k,
    double floatRelMargin,
    GpuCandidate* __restrict__ outSeedTopK, // batchQ * k
    double* __restrict__ outBound,          // batchQ
    float* __restrict__ outBoundSq          // batchQ
) {
    const int qb = blockIdx.x;
    if (threadIdx.x != 0) {
        return;
    }
    double mD[kMaxTopK];
    int mId[kMaxTopK];
    int mCnt = 0;
    const GpuCandidate* base = seedBlockTopK + static_cast<std::size_t>(qb) * numSeeds * k;
    for (int i = 0; i < numSeeds * k; ++i) {
        if (base[i].id >= 0) {
            insertSortedTopK(mD, mId, mCnt, k, base[i].dist, base[i].id);
        }
    }
    GpuCandidate* dst = outSeedTopK + static_cast<std::size_t>(qb) * k;
    for (int i = 0; i < k; ++i) {
        dst[i] = (i < mCnt) ? GpuCandidate{mD[i], mId[i]} : GpuCandidate{INFINITY, -1};
    }
    const double bound = (mCnt == k) ? mD[k - 1] : INFINITY;
    outBound[qb] = bound;
    outBoundSq[qb] = deviceBoundSqMargin(bound, floatRelMargin);
}

// ============================================================================
// Kernel 4: Phase 2 Warp-Ballot Coalesced Dual-Annulus + Pivot + PCA Split-Head/Tail
// ============================================================================
__global__ void phase2ExactSearchKernel(
    const float* __restrict__ flatHead,
    const float* __restrict__ flatTail,
    const float* __restrict__ flatPiv,
    const float* __restrict__ flatHeadCenterDist,
    const float* __restrict__ flatCenterDist,
    const int* __restrict__ flatObjIds,
    const uint32_t* __restrict__ clOffset,
    const uint32_t* __restrict__ clCount,
    const double* __restrict__ clMinR,
    const double* __restrict__ clMaxR,
    const double* __restrict__ clMinHeadR,
    const double* __restrict__ clMaxHeadR,
    const double* __restrict__ clPivBounds, // C * numPivots * 2 (min, max)
    const float* __restrict__ qRotFAll,
    const double* __restrict__ qRotDAll,
    const double* __restrict__ qPivAll,
    const double* __restrict__ maxQPivAll,
    const double* __restrict__ dcHeadAll,
    const double* __restrict__ dcFullAll,
    const int* __restrict__ seedsAll,
    const double* __restrict__ boundAll,
    const float* __restrict__ boundSqAll,
    int dim,
    int headDim,
    int tailDim,
    int numPivots,
    int numClusters,
    int numSeeds,
    double epsScale,
    int candCap,
    GpuCandidate* __restrict__ outContenders, // batchQ * candCap
    int* __restrict__ outCandCount,           // batchQ
    int* __restrict__ outOverflow             // batchQ
) {
    const int c = blockIdx.x;
    const int qb = blockIdx.y;
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    __shared__ int s_skip;
    __shared__ int s_sliceBegin;
    __shared__ int s_sliceEnd;
    __shared__ float s_boundSq;
    __shared__ double s_dcFull;
    __shared__ double s_fullThresh;
    __shared__ double s_pivThresh;
    __shared__ double s_qPiv[kMaxPivots];

    const double* qPiv = qPivAll + static_cast<std::size_t>(qb) * numPivots;
    if (tid < numPivots) {
        s_qPiv[tid] = qPiv[tid];
    }

    if (tid == 0) {
        s_skip = 0;
        const int* seeds = seedsAll + static_cast<std::size_t>(qb) * numSeeds;
        for (int s = 0; s < numSeeds; ++s) {
            if (seeds[s] == c) {
                s_skip = 1;
                break;
            }
        }
        const int cnt = static_cast<int>(clCount[c]);
        if (cnt == 0) {
            s_skip = 1;
        }
        if (!s_skip) {
            const double bound = boundAll[qb];
            s_boundSq = boundSqAll[qb];
            const double dcH = dcHeadAll[static_cast<std::size_t>(qb) * numClusters + c];
            const double dcF = dcFullAll[static_cast<std::size_t>(qb) * numClusters + c];
            s_dcFull = dcF;

            if (isfinite(bound)) {
                // 1. 32D PCA-head subspace ball/annulus prune
                const double epsH = deviceBallEps(epsScale, dcH, bound);
                if ((dcH - clMaxHeadR[c]) > bound + epsH || (clMinHeadR[c] - dcH) > bound + epsH) {
                    s_skip = 1;
                }
                // 2. 128D full ball/annulus prune
                const double epsF = deviceBallEps(epsScale, dcF, bound);
                s_fullThresh = bound + epsF;
                if (!s_skip &&
                    ((dcF - clMaxR[c]) > s_fullThresh || (clMinR[c] - dcF) > s_fullThresh)) {
                    s_skip = 1;
                }
                // 3. Level-2 continuous pivot-distance interval prune
                const double magP = fmax(maxQPivAll[qb], fabs(bound));
                s_pivThresh = bound + epsScale * magP;
                if (!s_skip) {
                    const double* pBounds =
                        clPivBounds + static_cast<std::size_t>(c) * numPivots * 2;
                    for (int p = 0; p < numPivots; ++p) {
                        const double dpq = qPiv[p];
                        const double epsP = deviceBallEps(epsScale, dpq, bound);
                        const double qLow = (dpq - bound) - epsP;
                        const double qHigh = (dpq + bound) + epsP;
                        if (qHigh < pBounds[p * 2] || qLow > pBounds[p * 2 + 1]) {
                            s_skip = 1;
                            break;
                        }
                    }
                }
                // 4. O(log |C|) binary search on sorted 32D PCA-head annulus distances
                if (!s_skip) {
                    const int off = static_cast<int>(clOffset[c]);
                    const float* hArr = flatHeadCenterDist + off;
                    const double lowH = dcH - bound - epsH;
                    const double highH = dcH + bound + epsH;
                    const int lo = (lowH > clMinHeadR[c] && lowH > 0.0)
                        ? deviceLowerBound(hArr, cnt, static_cast<float>(lowH))
                        : 0;
                    if (lo >= cnt) {
                        s_skip = 1;
                    } else {
                        const int hi = (highH < clMaxHeadR[c] && highH < static_cast<double>(FLT_MAX))
                            ? (lo + deviceUpperBound(hArr + lo, cnt - lo, static_cast<float>(highH)))
                            : cnt;
                        s_sliceBegin = off + lo;
                        s_sliceEnd = off + hi;
                        if (s_sliceBegin >= s_sliceEnd) {
                            s_skip = 1;
                        }
                    }
                }
            } else {
                const int off = static_cast<int>(clOffset[c]);
                s_fullThresh = INFINITY;
                s_pivThresh = INFINITY;
                s_sliceBegin = off;
                s_sliceEnd = off + cnt;
            }
        }
    }
    __syncthreads();

    if (s_skip) {
        return;
    }

    extern __shared__ unsigned char smemRaw[];
    float* s_qRotF = reinterpret_cast<float*>(smemRaw);
    double* s_qRotD = reinterpret_cast<double*>(s_qRotF + ((dim + 1) & ~1));

    const float* qRotF = qRotFAll + static_cast<std::size_t>(qb) * dim;
    const double* qRotD = qRotDAll + static_cast<std::size_t>(qb) * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        s_qRotF[d] = qRotF[d];
        s_qRotD[d] = qRotD[d];
    }
    __syncthreads();

    const int sliceBegin = s_sliceBegin;
    const int sliceEnd = s_sliceEnd;
    const float boundSq = s_boundSq;
    const double dcFull = s_dcFull;
    const double fullThresh = s_fullThresh;
    const double pivThresh = s_pivThresh;
    GpuCandidate* qContenders = outContenders + static_cast<std::size_t>(qb) * candCap;
    int* qCount = outCandCount + qb;
    int* qOverflow = outOverflow + qb;

    for (int f0 = sliceBegin + warpId * 32; f0 < sliceEnd; f0 += kWarpsPerBlock * 32) {
        const int f = f0 + lane;
        bool pass = (f < sliceEnd);

        // Coalesced 128B per-object 128D annulus filter
        if (pass && isfinite(fullThresh)) {
            const double rf = static_cast<double>(flatCenterDist[f]);
            if (fabs(rf - dcFull) > fullThresh) {
                pass = false;
            }
        }

        // Per-object pivot triangle-inequality filter
        if (pass && isfinite(pivThresh)) {
            const float* objPiv = flatPiv + static_cast<std::size_t>(f) * numPivots;
            for (int p = 0; p < numPivots; ++p) {
                if (fabs(static_cast<double>(objPiv[p]) - s_qPiv[p]) > pivThresh) {
                    pass = false;
                    break;
                }
            }
        }

        unsigned mask = __ballot_sync(0xffffffffu, pass);
        while (mask != 0u) {
            const int bit = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const int candF = f0 + bit;

            // 100% coalesced 128B PCA head evaluation (early exit every 32 floats for H=32/64+)
            const float* hPtr = flatHead + static_cast<std::size_t>(candF) * headDim;
            float dSq = 0.0f;
            bool headRejected = false;
            for (int base = 0; base < headDim; base += 32) {
                const int d = base + lane;
                float part = 0.0f;
                if (d < headDim) {
                    const float diff = s_qRotF[d] - hPtr[d];
                    part = diff * diff;
                }
                dSq += warpReduceSumFloat(part);
                if (dSq > boundSq) {
                    headRejected = true;
                    break;
                }
            }
            if (headRejected) {
                continue; // Zero tail memory touched!
            }

            // Early-exit tail scan in 32-float coalesced chunks
            const float* tPtr = flatTail + static_cast<std::size_t>(candF) * tailDim;
            const float* qTailF = s_qRotF + headDim;
            bool rejected = false;
            for (int base = 0; base < tailDim; base += 32) {
                const int d = base + lane;
                float part = 0.0f;
                if (d < tailDim) {
                    const float diff = qTailF[d] - tPtr[d];
                    part = diff * diff;
                }
                dSq += warpReduceSumFloat(part);
                if (dSq > boundSq) {
                    rejected = true;
                    break;
                }
            }
            if (rejected) {
                continue;
            }

            // Exact double confirmation
            double sumSqD = 0.0;
            for (int d = lane; d < headDim; d += 32) {
                const double diff = s_qRotD[d] - static_cast<double>(hPtr[d]);
                sumSqD += diff * diff;
            }
            for (int d = lane; d < tailDim; d += 32) {
                const double diff = s_qRotD[headDim + d] - static_cast<double>(tPtr[d]);
                sumSqD += diff * diff;
            }
            const double totalSqD = warpReduceSumDouble(sumSqD);
            if (lane == 0) {
                const int slot = atomicAdd(qCount, 1);
                if (slot < candCap) {
                    qContenders[slot] = GpuCandidate{sqrt(totalSqD), flatObjIds[candF]};
                } else {
                    *qOverflow = 1;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 5: Final Exact Top-K Merge (batchQ blocks x 256 threads, <4 KB shared mem)
// ============================================================================
__global__ void finalMergeKernel(
    const GpuCandidate* __restrict__ seedTopK,
    const GpuCandidate* __restrict__ contenders,
    const int* __restrict__ candCount,
    int candCap,
    int k,
    int32_t* __restrict__ outIds,
    double* __restrict__ outDists
) {
    const int qb = blockIdx.x;
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_warpD[kWarpsPerBlock * kMaxTopK];
    __shared__ int s_warpId[kWarpsPerBlock * kMaxTopK];
    __shared__ double s_laneScratchD[kWarpsPerBlock * 32];
    __shared__ int s_laneScratchId[kWarpsPerBlock * 32];

    double localD[kMaxTopK];
    int localId[kMaxTopK];
    int localCnt = 0;

    if (tid == 0) {
        const GpuCandidate* seedBase = seedTopK + static_cast<std::size_t>(qb) * k;
        for (int i = 0; i < k; ++i) {
            if (seedBase[i].id >= 0) {
                insertSortedTopK(localD, localId, localCnt, k, seedBase[i].dist, seedBase[i].id);
            }
        }
    }

    int cnt = candCount[qb];
    if (cnt > candCap) {
        cnt = candCap;
    }
    const GpuCandidate* cBase = contenders + static_cast<std::size_t>(qb) * candCap;
    for (int i = tid; i < cnt; i += blockDim.x) {
        const GpuCandidate c = cBase[i];
        if (c.id >= 0) {
            insertSortedTopK(localD, localId, localCnt, k, c.dist, c.id);
        }
    }

    // Merge 32 lanes inside each warp into lane 0 using only 1 slot/lane/iter (~3 KB smem total)
    double wD[kMaxTopK];
    int wId[kMaxTopK];
    int wCnt = 0;
    for (int rank = 0; rank < k; ++rank) {
        const double myD = (rank < localCnt) ? localD[rank] : INFINITY;
        const int myId = (rank < localCnt) ? localId[rank] : -1;
        s_laneScratchD[warpId * 32 + lane] = myD;
        s_laneScratchId[warpId * 32 + lane] = myId;
        __syncwarp();
        if (lane == 0) {
            for (int l = 0; l < 32; ++l) {
                const int id = s_laneScratchId[warpId * 32 + l];
                if (id >= 0) {
                    insertSortedTopK(wD, wId, wCnt, k, s_laneScratchD[warpId * 32 + l], id);
                }
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        for (int i = 0; i < k; ++i) {
            s_warpD[warpId * kMaxTopK + i] = (i < wCnt) ? wD[i] : INFINITY;
            s_warpId[warpId * kMaxTopK + i] = (i < wCnt) ? wId[i] : -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        double mD[kMaxTopK];
        int mId[kMaxTopK];
        int mCnt = 0;
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            for (int i = 0; i < k; ++i) {
                const int id = s_warpId[w * kMaxTopK + i];
                if (id < 0) {
                    break;
                }
                insertSortedTopK(mD, mId, mCnt, k, s_warpD[w * kMaxTopK + i], id);
            }
        }
        for (int i = 0; i < k; ++i) {
            if (i < mCnt) {
                outIds[static_cast<std::size_t>(qb) * k + i] = mId[i];
                outDists[static_cast<std::size_t>(qb) * k + i] = mD[i];
            } else {
                outIds[static_cast<std::size_t>(qb) * k + i] = -1;
                outDists[static_cast<std::size_t>(qb) * k + i] = INFINITY;
            }
        }
    }
}

void printUsage() {
    std::cout
        << "Usage: MGridGpuBench [options]\n"
        << "  --dataset <path.fvecs|path.bin|synthetic>\n"
        << "  --queries <path.fvecs|path.bin>\n"
        << "  --gt <path.ivecs|path.ibin>\n"
        << "  --n <N> --dim <D> --nq <NQ>\n"
        << "  --max-base <limit> --max-queries <limit>\n"
        << "  --k <K> (default: 10, max 32)\n"
        << "  --pivots <P> (default: 6, max 64)\n"
        << "  --rings <R> (default: 12)\n"
        << "  --clusters <C> (default: 400)\n"
        << "  --pca-head-dim <H> (default: 32)\n"
        << "  --warmup <W> (default: 20)\n"
        << "  --out-json <path>\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string datasetPath = "synthetic";
        std::string queriesPath;
        std::string gtPath;
        std::string outJsonPath;

        std::size_t synN = 20000;
        std::size_t synDim = 128;
        std::size_t synNq = 200;
        std::size_t maxBase = 0;
        std::size_t maxQueries = 0;
        int k = 10;
        int numPivots = 6;
        int numRings = 12;
        int numClusters = 400;
        std::size_t pcaHeadDim = 32;
        std::size_t warmupCount = 20;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto req = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Missing value for " + flag);
                }
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") {
                printUsage();
                return 0;
            } else if (arg == "--dataset") {
                datasetPath = req(arg);
            } else if (arg == "--queries") {
                queriesPath = req(arg);
            } else if (arg == "--gt") {
                gtPath = req(arg);
            } else if (arg == "--n") {
                synN = std::stoull(req(arg));
            } else if (arg == "--dim") {
                synDim = std::stoull(req(arg));
            } else if (arg == "--nq") {
                synNq = std::stoull(req(arg));
            } else if (arg == "--max-base") {
                maxBase = std::stoull(req(arg));
            } else if (arg == "--max-queries") {
                maxQueries = std::stoull(req(arg));
            } else if (arg == "--k") {
                k = std::stoi(req(arg));
            } else if (arg == "--pivots") {
                numPivots = std::stoi(req(arg));
            } else if (arg == "--rings") {
                numRings = std::stoi(req(arg));
            } else if (arg == "--clusters") {
                numClusters = std::stoi(req(arg));
            } else if (arg == "--pca-head-dim") {
                pcaHeadDim = std::stoull(req(arg));
            } else if (arg == "--warmup") {
                warmupCount = std::stoull(req(arg));
            } else if (arg == "--out-json") {
                outJsonPath = req(arg);
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        if (k <= 0 || k > kMaxTopK) {
            throw std::invalid_argument("MGridGpuBench requires 1 <= k <= 32");
        }
        if (numPivots <= 0 || numPivots > kMaxPivots) {
            throw std::invalid_argument("MGridGpuBench requires 1 <= pivots <= 64");
        }

        int devCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&devCount));
        if (devCount <= 0) {
            throw std::runtime_error("No CUDA device detected");
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::cout << "[GPU] Using CUDA device 0: " << prop.name
                  << " (SM " << prop.major << "." << prop.minor
                  << ", " << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB VRAM)\n";

        FloatMatrix base, queries;
        IntMatrix gt;
        if (datasetPath == "synthetic") {
            const std::size_t n = (maxBase > 0) ? maxBase : synN;
            const std::size_t nq = (maxQueries > 0) ? maxQueries : synNq;
            generateSyntheticClustered(n, nq, synDim, base, queries, gt, k);
        } else {
            base = loadFloatMatrix(datasetPath, maxBase);
            queries = loadFloatMatrix(queriesPath, maxQueries);
            if (!gtPath.empty()) {
                gt = loadGroundTruth(gtPath, queries.rows);
            }
        }

        const std::size_t n = base.rows;
        const std::size_t dim = base.dim;
        const std::size_t nq = queries.rows;

        // Build exact centered PCA + Dual-Annulus M-Grid index on CPU
        const auto tBuild0 = std::chrono::steady_clock::now();
        MGrid grid = MGrid::buildFromFlatFloat(
            base.data.data(), n, dim, numPivots, numRings, numClusters,
            MetricType::L2, true, "", 25, 42,
            /*enablePcaEarlyExit=*/true, /*enableBallPruning=*/true, pcaHeadDim);
        if (!grid.hasPcaEarlyExit() || !grid.usesBallPruning()) {
            throw std::runtime_error("MGridGpuBench requires PCA early-exit + ball pruning enabled");
        }
        const int headDim = static_cast<int>(grid.getPcaHeadDim());
        const int tailDim = static_cast<int>(grid.getPcaTailDim());
        const int actualPivots = grid.getNumberOfPivots();
        const auto& clusters = grid.getClustersRef();
        const int actualClusters = static_cast<int>(clusters.size());
        const int numSeeds = std::min(kMaxSeeds, actualClusters);
        const double epsScale = grid.getPruningEpsScale();
        const double floatRelMargin =
            1.0 + static_cast<double>(dim + 64u) * 8.0 *
                      static_cast<double>(std::numeric_limits<float>::epsilon());

        std::vector<float>().swap(base.data);

        // Pack cluster SoA metadata on host
        std::vector<uint32_t> h_clOffset(actualClusters), h_clCount(actualClusters);
        std::vector<float> h_clMean(static_cast<std::size_t>(actualClusters) * dim, 0.0f);
        std::vector<double> h_clMinR(actualClusters), h_clMaxR(actualClusters);
        std::vector<double> h_clMinHeadR(actualClusters), h_clMaxHeadR(actualClusters);
        std::vector<double> h_clPivBounds(static_cast<std::size_t>(actualClusters) * actualPivots * 2, 0.0);
        for (int c = 0; c < actualClusters; ++c) {
            const auto& cl = clusters[c];
            h_clOffset[c] = static_cast<uint32_t>(cl.flatOffset);
            h_clCount[c] = static_cast<uint32_t>(cl.flatCount);
            std::copy(cl.meanFloat.begin(), cl.meanFloat.end(), &h_clMean[static_cast<std::size_t>(c) * dim]);
            h_clMinR[c] = cl.minCenterDist;
            h_clMaxR[c] = cl.coveringRadius;
            h_clMinHeadR[c] = cl.minHeadCenterDist;
            h_clMaxHeadR[c] = cl.headCoveringRadius;
            for (int p = 0; p < actualPivots; ++p) {
                const auto [lo, hi] = cl.distBoundsFlat[p];
                h_clPivBounds[(static_cast<std::size_t>(c) * actualPivots + p) * 2] = lo;
                h_clPivBounds[(static_cast<std::size_t>(c) * actualPivots + p) * 2 + 1] = hi;
            }
        }
        std::vector<double> h_pivots(static_cast<std::size_t>(actualPivots) * dim, 0.0);
        const auto& pivRef = grid.getPivotsRef();
        for (int p = 0; p < actualPivots; ++p) {
            std::copy(pivRef[p].begin(), pivRef[p].end(), &h_pivots[static_cast<std::size_t>(p) * dim]);
        }

        // Upload index arrays to GPU VRAM
        float *d_flatHead = nullptr, *d_flatTail = nullptr, *d_flatPiv = nullptr;
        float *d_flatHeadR = nullptr, *d_flatFullR = nullptr, *d_clMean = nullptr;
        int *d_flatObjIds = nullptr;
        uint32_t *d_clOffset = nullptr, *d_clCount = nullptr;
        double *d_pcaMean = nullptr, *d_pcaBasis = nullptr, *d_pivots = nullptr;
        double *d_clMinR = nullptr, *d_clMaxR = nullptr, *d_clMinHeadR = nullptr, *d_clMaxHeadR = nullptr;
        double *d_clPivBounds = nullptr;

        auto upload = [](auto** dPtr, const void* src, std::size_t bytes) {
            if (bytes == 0) {
                *dPtr = nullptr;
                return;
            }
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(dPtr), bytes));
            CUDA_CHECK(cudaMemcpy(*dPtr, src, bytes, cudaMemcpyHostToDevice));
        };

        upload(&d_flatHead, grid.getFlatHeadFloatPtr(), n * headDim * sizeof(float));
        if (tailDim > 0) {
            upload(&d_flatTail, grid.getFlatTailFloatPtr(), n * tailDim * sizeof(float));
        }
        upload(&d_flatPiv, grid.getFlatPivotDistancesFloat().data(), n * actualPivots * sizeof(float));
        upload(&d_flatHeadR, grid.getFlatHeadCenterDistancesFloat().data(), n * sizeof(float));
        upload(&d_flatFullR, grid.getFlatCenterDistancesFloat().data(), n * sizeof(float));
        upload(&d_flatObjIds, grid.getFlatObjectIds().data(), n * sizeof(int));
        std::vector<double> h_pcaBasisT(dim * dim, 0.0);
        const auto& basisRef = grid.getPcaBasisDouble();
        for (std::size_t r = 0; r < dim; ++r) {
            for (std::size_t c = 0; c < dim; ++c) {
                h_pcaBasisT[c * dim + r] = basisRef[r * dim + c];
            }
        }
        upload(&d_pcaMean, grid.getPcaMean().data(), dim * sizeof(double));
        upload(&d_pcaBasis, h_pcaBasisT.data(), dim * dim * sizeof(double));
        upload(&d_pivots, h_pivots.data(), h_pivots.size() * sizeof(double));
        upload(&d_clOffset, h_clOffset.data(), h_clOffset.size() * sizeof(uint32_t));
        upload(&d_clCount, h_clCount.data(), h_clCount.size() * sizeof(uint32_t));
        upload(&d_clMean, h_clMean.data(), h_clMean.size() * sizeof(float));
        upload(&d_clMinR, h_clMinR.data(), h_clMinR.size() * sizeof(double));
        upload(&d_clMaxR, h_clMaxR.data(), h_clMaxR.size() * sizeof(double));
        upload(&d_clMinHeadR, h_clMinHeadR.data(), h_clMinHeadR.size() * sizeof(double));
        upload(&d_clMaxHeadR, h_clMaxHeadR.data(), h_clMaxHeadR.size() * sizeof(double));
        upload(&d_clPivBounds, h_clPivBounds.data(), h_clPivBounds.size() * sizeof(double));
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto tBuild1 = std::chrono::steady_clock::now();
        const double buildMs = std::chrono::duration<double, std::milli>(tBuild1 - tBuild0).count();

        // Allocate reusable per-batch query workspace (handles up to kBatchChunk queries at once)
        const int maxB = static_cast<int>(std::min<std::size_t>(kBatchChunk, std::max<std::size_t>(1, nq)));
        int candCap = 131072;

        float *d_queries = nullptr, *d_qRotF = nullptr, *d_boundSq = nullptr;
        double *d_qRotD = nullptr, *d_qPiv = nullptr, *d_maxQPiv = nullptr;
        double *d_dcHead = nullptr, *d_dcFull = nullptr, *d_bound = nullptr, *d_outDists = nullptr;
        int *d_seeds = nullptr, *d_candCount = nullptr, *d_overflow = nullptr, *d_outIds = nullptr;
        GpuCandidate *d_seedBlockTopK = nullptr, *d_seedTopK = nullptr, *d_contenders = nullptr;

        CUDA_CHECK(cudaMalloc(&d_queries, static_cast<std::size_t>(maxB) * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qRotF, static_cast<std::size_t>(maxB) * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qRotD, static_cast<std::size_t>(maxB) * dim * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_qPiv, static_cast<std::size_t>(maxB) * actualPivots * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_maxQPiv, static_cast<std::size_t>(maxB) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_dcHead, static_cast<std::size_t>(maxB) * actualClusters * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_dcFull, static_cast<std::size_t>(maxB) * actualClusters * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<std::size_t>(maxB) * numSeeds * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bound, static_cast<std::size_t>(maxB) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_boundSq, static_cast<std::size_t>(maxB) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_seedBlockTopK, static_cast<std::size_t>(maxB) * numSeeds * k * sizeof(GpuCandidate)));
        CUDA_CHECK(cudaMalloc(&d_seedTopK, static_cast<std::size_t>(maxB) * k * sizeof(GpuCandidate)));
        CUDA_CHECK(cudaMalloc(&d_candCount, static_cast<std::size_t>(maxB) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_overflow, static_cast<std::size_t>(maxB) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_outIds, static_cast<std::size_t>(maxB) * k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_outDists, static_cast<std::size_t>(maxB) * k * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_contenders, static_cast<std::size_t>(maxB) * candCap * sizeof(GpuCandidate)));

        const std::size_t prepSmem = dim * sizeof(double);
        const std::size_t scanSmem = ((dim + 1) & ~1) * sizeof(float) + dim * sizeof(double);

        auto executeGpuChunk = [&](const float* qHostPtr, int batchQ, int32_t* outIdsHost, bool syncEach) {
            std::vector<int> h_overflow(batchQ, 0);
            while (true) {
                CUDA_CHECK(cudaMemcpy(d_queries, qHostPtr, static_cast<std::size_t>(batchQ) * dim * sizeof(float),
                                      cudaMemcpyHostToDevice));
                queryPrepKernel<<<batchQ, kBlockThreads, prepSmem>>>(
                    d_queries, static_cast<int>(dim), headDim, actualPivots, actualClusters, numSeeds,
                    d_pcaMean, d_pcaBasis, d_pivots, d_clMean, d_clCount,
                    d_qRotD, d_qRotF, d_qPiv, d_maxQPiv, d_dcHead, d_dcFull,
                    d_seeds, d_candCount, d_overflow);
                phase1SeedKernel<<<dim3(numSeeds, batchQ), kBlockThreads, scanSmem>>>(
                    d_flatHead, d_flatTail, d_flatObjIds, d_clOffset, d_clCount,
                    d_qRotF, d_qRotD, d_seeds, static_cast<int>(dim), headDim, tailDim,
                    numSeeds, k, floatRelMargin, d_seedBlockTopK);
                phase1MergeKernel<<<batchQ, 32>>>(
                    d_seedBlockTopK, numSeeds, k, floatRelMargin, d_seedTopK, d_bound, d_boundSq);
                phase2ExactSearchKernel<<<dim3(actualClusters, batchQ), kBlockThreads, scanSmem>>>(
                    d_flatHead, d_flatTail, d_flatPiv, d_flatHeadR, d_flatFullR, d_flatObjIds,
                    d_clOffset, d_clCount, d_clMinR, d_clMaxR, d_clMinHeadR, d_clMaxHeadR, d_clPivBounds,
                    d_qRotF, d_qRotD, d_qPiv, d_maxQPiv, d_dcHead, d_dcFull, d_seeds,
                    d_bound, d_boundSq, static_cast<int>(dim), headDim, tailDim,
                    actualPivots, actualClusters, numSeeds, epsScale, candCap,
                    d_contenders, d_candCount, d_overflow);
                CUDA_CHECK(cudaMemcpy(h_overflow.data(), d_overflow, static_cast<std::size_t>(batchQ) * sizeof(int),
                                      cudaMemcpyDeviceToHost));
                bool anyOverflow = false;
                for (int ov : h_overflow) {
                    if (ov != 0) {
                        anyOverflow = true;
                        break;
                    }
                }
                if (!anyOverflow) {
                    break;
                }
                // Guarantee 100% exactness by expanding contender buffer and retrying
                candCap *= 2;
                CUDA_CHECK(cudaFree(d_contenders));
                CUDA_CHECK(cudaMalloc(&d_contenders, static_cast<std::size_t>(maxB) * candCap * sizeof(GpuCandidate)));
            }
            finalMergeKernel<<<batchQ, kBlockThreads>>>(
                d_seedTopK, d_contenders, d_candCount, candCap, k, d_outIds, d_outDists);
            CUDA_CHECK(cudaMemcpy(outIdsHost, d_outIds, static_cast<std::size_t>(batchQ) * k * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
            if (syncEach) {
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        };

        // Warmup
        std::vector<int32_t> tmpIds(static_cast<std::size_t>(maxB) * k, -1);
        for (std::size_t i = 0; i < std::min(warmupCount, nq); ++i) {
            executeGpuChunk(&queries.data[i * dim], 1, tmpIds.data(), true);
        }

        // Mode 1: Single-query latency & QPS (fair 1-query-at-a-time vs HNSW)
        std::vector<double> singleLatsUs(nq, 0.0);
        std::vector<int32_t> singlePred(nq * static_cast<std::size_t>(k), -1);
        const auto tSingle0 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < nq; ++q) {
            const auto ts = std::chrono::steady_clock::now();
            executeGpuChunk(&queries.data[q * dim], 1, &singlePred[q * static_cast<std::size_t>(k)], true);
            const auto te = std::chrono::steady_clock::now();
            singleLatsUs[q] = std::chrono::duration<double, std::micro>(te - ts).count();
        }
        const double singleTotalSec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tSingle0).count();
        const double singleRecall = computeBatchRecall(singlePred, gt, nq, k);
        const double singleQps = (singleTotalSec > 0.0) ? (static_cast<double>(nq) / singleTotalSec) : 0.0;
        const double singleMean = std::accumulate(singleLatsUs.begin(), singleLatsUs.end(), 0.0) /
                                  static_cast<double>(std::max<std::size_t>(1, nq));
        const double singleP50 = percentile(singleLatsUs, 50.0);
        const double singleP95 = percentile(singleLatsUs, 95.0);
        const double singleP99 = percentile(singleLatsUs, 99.0);

        // Mode 2: Batched GPU throughput (chunks of kBatchChunk queries)
        std::vector<int32_t> batchPred(nq * static_cast<std::size_t>(k), -1);
        const auto tBatch0 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < nq; q += static_cast<std::size_t>(maxB)) {
            const int take = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(maxB), nq - q));
            executeGpuChunk(&queries.data[q * dim], take, &batchPred[q * static_cast<std::size_t>(k)], false);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const double batchTotalSec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tBatch0).count();
        const double batchRecall = computeBatchRecall(batchPred, gt, nq, k);
        const double batchQps = (batchTotalSec > 0.0) ? (static_cast<double>(nq) / batchTotalSec) : 0.0;
        const double batchAvgUs = (batchTotalSec * 1e6) / static_cast<double>(std::max<std::size_t>(1, nq));

        const double peakRssMB = getPeakRssMB();
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "=== M-Grid GPU Benchmark Summary ===\n";
        std::cout << "Dataset: " << datasetPath << " | N=" << n << " D=" << dim
                  << " NQ=" << nq << " K=" << k << " | P=" << actualPivots
                  << " R=" << numRings << " C=" << actualClusters << " H=" << headDim << "\n";
        std::cout << "Build+Upload: " << buildMs << " ms | Peak Host RSS: " << peakRssMB << " MB\n";
        std::cout << "[mgrid_gpu_single] QPS=" << singleQps << " | p50=" << singleP50
                  << " us | p99=" << singleP99 << " us | Recall@" << k << "="
                  << std::setprecision(4) << singleRecall << std::setprecision(2) << "\n";
        std::cout << "[mgrid_gpu_batch]  QPS=" << batchQps << " | avg=" << batchAvgUs
                  << " us | Recall@" << k << "=" << std::setprecision(4) << batchRecall << "\n";

        if (!outJsonPath.empty()) {
            std::ofstream out(outJsonPath, std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Failed to open JSON output: " + outJsonPath);
            }
            out << std::fixed << std::setprecision(6);
            out << "{\n";
            out << "  \"engine\": \"MGrid-GPU\",\n";
            out << "  \"device\": \"" << prop.name << "\",\n";
            out << "  \"n\": " << n << ",\n";
            out << "  \"dim\": " << dim << ",\n";
            out << "  \"nq\": " << nq << ",\n";
            out << "  \"k\": " << k << ",\n";
            out << "  \"metric\": \"l2\",\n";
            out << "  \"pivots\": " << actualPivots << ",\n";
            out << "  \"rings\": " << numRings << ",\n";
            out << "  \"clusters\": " << actualClusters << ",\n";
            out << "  \"pca_head_dim\": " << headDim << ",\n";
            out << "  \"build_ms\": " << buildMs << ",\n";
            out << "  \"peak_rss_mb\": " << peakRssMB << ",\n";
            out << "  \"runs\": [\n";
            out << "    {\n";
            out << "      \"name\": \"mgrid_gpu_single\",\n";
            out << "      \"mean_us\": " << singleMean << ",\n";
            out << "      \"p50_us\": " << singleP50 << ",\n";
            out << "      \"p95_us\": " << singleP95 << ",\n";
            out << "      \"p99_us\": " << singleP99 << ",\n";
            out << "      \"qps\": " << singleQps << ",\n";
            out << "      \"recall_at_k\": " << singleRecall << "\n";
            out << "    },\n";
            out << "    {\n";
            out << "      \"name\": \"mgrid_gpu_batch\",\n";
            out << "      \"mean_us\": " << batchAvgUs << ",\n";
            out << "      \"p50_us\": " << batchAvgUs << ",\n";
            out << "      \"p95_us\": " << batchAvgUs << ",\n";
            out << "      \"p99_us\": " << batchAvgUs << ",\n";
            out << "      \"qps\": " << batchQps << ",\n";
            out << "      \"recall_at_k\": " << batchRecall << "\n";
            out << "    }\n";
            out << "  ]\n";
            out << "}\n";
        }

        // Clean up GPU allocations
        cudaFree(d_flatHead); cudaFree(d_flatTail); cudaFree(d_flatPiv);
        cudaFree(d_flatHeadR); cudaFree(d_flatFullR); cudaFree(d_flatObjIds);
        cudaFree(d_pcaMean); cudaFree(d_pcaBasis); cudaFree(d_pivots);
        cudaFree(d_clOffset); cudaFree(d_clCount); cudaFree(d_clMean);
        cudaFree(d_clMinR); cudaFree(d_clMaxR); cudaFree(d_clMinHeadR); cudaFree(d_clMaxHeadR);
        cudaFree(d_clPivBounds);
        cudaFree(d_queries); cudaFree(d_qRotF); cudaFree(d_qRotD); cudaFree(d_qPiv);
        cudaFree(d_maxQPiv); cudaFree(d_dcHead); cudaFree(d_dcFull); cudaFree(d_seeds);
        cudaFree(d_bound); cudaFree(d_boundSq); cudaFree(d_seedBlockTopK); cudaFree(d_seedTopK);
        cudaFree(d_candCount); cudaFree(d_overflow); cudaFree(d_outIds); cudaFree(d_outDists);
        cudaFree(d_contenders);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[MGridGpuBench ERROR] " << ex.what() << "\n";
        return 1;
    }
}
