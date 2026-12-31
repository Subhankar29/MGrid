#include "MGridQuery.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <utility>

namespace {

struct Candidate {
    double dist = std::numeric_limits<double>::max();
    int id = -1;

    bool operator<(const Candidate& other) const noexcept {
        if (dist != other.dist) {
            return dist < other.dist;
        }
        return id < other.id;
    }
};

struct alignas(128) NNWorkerSlot {
    double bestDist = std::numeric_limits<double>::max();
    int bestId = -1;
    std::size_t distEvals = 0;
};

struct alignas(128) KNNWorkerSlot {
    std::vector<Candidate> heap;
    std::size_t distEvals = 0;
};

struct alignas(128) RangeWorkerSlot {
    std::vector<Candidate> matches;
    std::size_t distEvals = 0;
};

struct ClusterTile {
    std::size_t clusterIdx = 0;
    std::size_t surviveIdx = 0;
    std::size_t beginFlat = 0;
    std::size_t endFlat = 0;
};

inline void atomicTightenMin(std::atomic<double>& sharedBound, double candidateVal) noexcept {
    double cur = sharedBound.load(std::memory_order_relaxed);
    while (candidateVal < cur &&
           !sharedBound.compare_exchange_weak(
               cur, candidateVal, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
}

inline void pushTopKHeap(std::vector<Candidate>& heap,
                         std::size_t targetK,
                         const Candidate& cand) {
    if (heap.size() < targetK) {
        heap.push_back(cand);
        std::push_heap(heap.begin(), heap.end());
    } else if (cand < heap.front()) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = cand;
        std::push_heap(heap.begin(), heap.end());
    }
}

struct FastQueryContext {
    const MGrid& mGrid;
    const std::vector<double>& query;
    const std::vector<double>& qPivDists;
    std::size_t dim = 0;
    std::size_t kPiv = 0;

    bool usePcaEarlyExit = false;
    bool useBallPruning = false;
    bool useHeadSubspaceBall = false;
    bool useFastFloatL2 = false;
    bool useFastFloatL1 = false;
    bool useFastDoubleL2 = false;

    std::size_t pcaHeadDim = 0;
    std::size_t pcaTailDim = 0;
    const float* flatFloatPtr = nullptr;
    const float* flatHeadPtr = nullptr;
    const float* flatTailPtr = nullptr;
    const float* flatCenterDistPtr = nullptr;
    const float* flatHeadCenterDistPtr = nullptr;
    const double* flatDoublePtr = nullptr;
    const float* flatPivFloatPtr = nullptr;
    const double* flatPivDoublePtr = nullptr;

    std::vector<double> qRotDouble;
    std::vector<float> qRotFloat;
    std::vector<float> queryFloat;
    std::vector<float> qPivFloat;
    std::vector<double> clusterCenterDist;
    std::vector<double> clusterHeadCenterDist;
    std::size_t ballCentroidEvals = 0;
    double epsScale = 0.0;
    double maxQPiv = 1.0;
    double floatRelMargin = 1.0;

    FastQueryContext(const MGrid& grid,
                     const std::vector<double>& q,
                     const std::vector<double>& qPiv)
        : mGrid(grid),
          query(q),
          qPivDists(qPiv),
          dim(grid.getDimension()),
          kPiv(static_cast<std::size_t>(grid.getNumberOfPivots())),
          epsScale(grid.getPruningEpsScale()) {
        if (epsScale <= 0.0) {
            epsScale = grid.computePruningEpsilon(1.0, 1.0);
        }
        for (double d : qPivDists) {
            const double ad = std::abs(d);
            if (ad > maxQPiv) {
                maxQPiv = ad;
            }
        }

        const auto& pivFloatVec = grid.getFlatPivotDistancesFloat();
        const auto& pivDoubleVec = grid.getFlatPivotDistances();
        if (!pivFloatVec.empty()) {
            flatPivFloatPtr = pivFloatVec.data();
            qPivFloat.resize(qPivDists.size());
            for (std::size_t p = 0; p < qPivDists.size(); ++p) {
                qPivFloat[p] = static_cast<float>(qPivDists[p]);
            }
        } else if (!pivDoubleVec.empty()) {
            flatPivDoublePtr = pivDoubleVec.data();
        }

        if (grid.hasPcaEarlyExit() && dim > 0 && q.size() == dim &&
            grid.getMetricType() == MetricType::L2) {
            pcaHeadDim = grid.getPcaHeadDim();
            pcaTailDim = grid.getPcaTailDim();
            flatHeadPtr = grid.getFlatHeadFloatPtr();
            flatTailPtr = grid.getFlatTailFloatPtr();
            if (flatHeadPtr != nullptr) {
                qRotDouble = grid.rotateQueryDouble(q);
                qRotFloat.resize(dim);
                for (std::size_t d = 0; d < dim; ++d) {
                    qRotFloat[d] = static_cast<float>(qRotDouble[d]);
                }
                floatRelMargin =
                    1.0 + static_cast<double>(dim + 64u) * 8.0 *
                              static_cast<double>(std::numeric_limits<float>::epsilon());
                usePcaEarlyExit = true;
            }
        } else if (grid.isCompactFloatMode() && dim > 0 && q.size() == dim) {
            flatFloatPtr = grid.getFlatFeaturesFloatPtr();
            if (flatFloatPtr != nullptr) {
                queryFloat.resize(dim);
                for (std::size_t d = 0; d < dim; ++d) {
                    queryFloat[d] = static_cast<float>(q[d]);
                }
                floatRelMargin =
                    1.0 + static_cast<double>(dim + 32u) * 4.0 *
                              static_cast<double>(std::numeric_limits<float>::epsilon());
                if (grid.getMetricType() == MetricType::L2) {
                    useFastFloatL2 = true;
                } else if (grid.getMetricType() == MetricType::L1) {
                    useFastFloatL1 = true;
                }
            }
        } else if (!grid.isCompactFloatMode() && grid.hasUniformDimension() && dim > 0 &&
                   q.size() == dim && grid.getMetricType() == MetricType::L2) {
            const auto& flatD = grid.getFlatFeatures();
            if (!flatD.empty()) {
                flatDoublePtr = flatD.data();
                useFastDoubleL2 = true;
            }
        }

        if (grid.usesBallPruning() && dim > 0 && q.size() == dim &&
            grid.getMetricType() == MetricType::L2) {
            const auto& clusters = grid.getClustersRef();
            const auto& centerVec = grid.getFlatCenterDistancesFloat();
            if (!centerVec.empty()) {
                flatCenterDistPtr = centerVec.data();
            }
            clusterCenterDist.assign(clusters.size(), std::numeric_limits<double>::infinity());
            if (usePcaEarlyExit) {
                const auto& headCenterVec = grid.getFlatHeadCenterDistancesFloat();
                if (!headCenterVec.empty()) {
                    flatHeadCenterDistPtr = headCenterVec.data();
                    useHeadSubspaceBall = true;
                }
                clusterHeadCenterDist.assign(clusters.size(), std::numeric_limits<double>::infinity());
                const double* qCenterPtr = qRotDouble.data();
                for (std::size_t c = 0; c < clusters.size(); ++c) {
                    const auto& cl = clusters[c];
                    if (cl.flatCount > 0 && cl.meanFloat.size() == dim) {
                        const float* mPtr = cl.meanFloat.data();
                        double headSq = 0.0;
                        for (std::size_t d = 0; d < pcaHeadDim; ++d) {
                            const double diff = qCenterPtr[d] - static_cast<double>(mPtr[d]);
                            headSq += diff * diff;
                        }
                        double tailSq = 0.0;
                        for (std::size_t d = pcaHeadDim; d < dim; ++d) {
                            const double diff = qCenterPtr[d] - static_cast<double>(mPtr[d]);
                            tailSq += diff * diff;
                        }
                        clusterHeadCenterDist[c] = std::sqrt(headSq);
                        clusterCenterDist[c] = std::sqrt(headSq + tailSq);
                        ++ballCentroidEvals;
                    }
                }
            } else {
                const double* qCenterPtr = q.data();
                for (std::size_t c = 0; c < clusters.size(); ++c) {
                    const auto& cl = clusters[c];
                    if (cl.flatCount > 0 && cl.meanFloat.size() == dim) {
                        clusterCenterDist[c] =
                            computeL2DistanceDoubleFloatRaw(qCenterPtr, cl.meanFloat.data(), dim);
                        ++ballCentroidEvals;
                    }
                }
            }
            useBallPruning = (ballCentroidEvals > 0);
        }
    }

    inline double ballEps(double centerDist, double bound) const noexcept {
        const double mag = std::max({1.0, std::abs(centerDist), std::abs(bound)});
        return epsScale * mag;
    }

    inline double fullAnnulusThreshold(std::size_t clusterIdx, double bound) const noexcept {
        if (!useHeadSubspaceBall || !std::isfinite(bound) ||
            clusterIdx >= clusterCenterDist.size()) {
            return std::numeric_limits<double>::infinity();
        }
        const double dcFull = clusterCenterDist[clusterIdx];
        return bound + ballEps(dcFull, bound);
    }

    inline bool isPrunedByFullAnnulus(std::size_t flatIdx,
                                      double dcFull,
                                      double fullThresh) const noexcept {
        if (!useHeadSubspaceBall || flatCenterDistPtr == nullptr || !std::isfinite(fullThresh)) {
            return false;
        }
        return std::abs(static_cast<double>(flatCenterDistPtr[flatIdx]) - dcFull) > fullThresh;
    }

    inline bool isClusterPruned(std::size_t clusterIdx,
                                const Cluster& cluster,
                                double bound) const noexcept {
        if (cluster.flatCount == 0) {
            return true;
        }
        if (std::isfinite(bound) && useBallPruning) {
            if (useHeadSubspaceBall && clusterIdx < clusterHeadCenterDist.size() &&
                cluster.headCoveringRadius >= 0.0) {
                const double dcH = clusterHeadCenterDist[clusterIdx];
                const double epsH = ballEps(dcH, bound);
                if ((dcH - cluster.headCoveringRadius) > bound + epsH ||
                    (cluster.minHeadCenterDist - dcH) > bound + epsH) {
                    return true;
                }
            }
            if (clusterIdx < clusterCenterDist.size() && cluster.coveringRadius >= 0.0) {
                const double dc = clusterCenterDist[clusterIdx];
                const double eps = ballEps(dc, bound);
                if ((dc - cluster.coveringRadius) > bound + eps ||
                    (cluster.minCenterDist - dc) > bound + eps) {
                    return true;
                }
            }
        }
        return mGrid.canPruneCluster(cluster, qPivDists, bound);
    }

    inline std::pair<std::size_t, std::size_t> activeClusterSlice(
        std::size_t clusterIdx,
        const Cluster& cluster,
        double bound) const noexcept {
        const std::size_t begin = cluster.flatOffset;
        const std::size_t end = begin + cluster.flatCount;
        if (!useBallPruning || !std::isfinite(bound) || cluster.flatCount == 0) {
            return {begin, end};
        }
        const float* arrPtr = nullptr;
        double dc = 0.0;
        double minR = 0.0;
        double maxR = 0.0;
        if (useHeadSubspaceBall && flatHeadCenterDistPtr != nullptr &&
            clusterIdx < clusterHeadCenterDist.size() && cluster.headCoveringRadius >= 0.0) {
            arrPtr = flatHeadCenterDistPtr;
            dc = clusterHeadCenterDist[clusterIdx];
            minR = cluster.minHeadCenterDist;
            maxR = cluster.headCoveringRadius;
        } else if (flatCenterDistPtr != nullptr && clusterIdx < clusterCenterDist.size() &&
                   cluster.coveringRadius >= 0.0) {
            arrPtr = flatCenterDistPtr;
            dc = clusterCenterDist[clusterIdx];
            minR = cluster.minCenterDist;
            maxR = cluster.coveringRadius;
        } else {
            return {begin, end};
        }
        const double eps = ballEps(dc, bound);
        const double lowD = dc - bound - eps;
        const double highD = dc + bound + eps;
        const float* basePtr = arrPtr + begin;
        const float* endPtr = arrPtr + end;

        const float* loPtr = (lowD > minR && lowD > 0.0)
            ? std::lower_bound(basePtr, endPtr, static_cast<float>(lowD))
            : basePtr;
        if (loPtr == endPtr) {
            return {end, end};
        }
        const float* hiPtr =
            (highD < maxR && highD < static_cast<double>(std::numeric_limits<float>::max()))
                ? std::upper_bound(loPtr, endPtr, static_cast<float>(highD))
                : endPtr;
        return {
            begin + static_cast<std::size_t>(loPtr - basePtr),
            begin + static_cast<std::size_t>(hiPtr - basePtr)
        };
    }

    inline std::pair<std::size_t, std::size_t> tightenTileSlice(
        std::size_t clusterIdx,
        std::size_t tileBegin,
        std::size_t tileEnd,
        double bound) const noexcept {
        if (tileBegin >= tileEnd || !useBallPruning || !std::isfinite(bound)) {
            return {tileBegin, tileEnd};
        }
        const float* arrPtr = nullptr;
        double dc = 0.0;
        if (useHeadSubspaceBall && flatHeadCenterDistPtr != nullptr &&
            clusterIdx < clusterHeadCenterDist.size()) {
            arrPtr = flatHeadCenterDistPtr;
            dc = clusterHeadCenterDist[clusterIdx];
        } else if (flatCenterDistPtr != nullptr && clusterIdx < clusterCenterDist.size()) {
            arrPtr = flatCenterDistPtr;
            dc = clusterCenterDist[clusterIdx];
        } else {
            return {tileBegin, tileEnd};
        }
        const double eps = ballEps(dc, bound);
        const double lowD = dc - bound - eps;
        const double highD = dc + bound + eps;
        const double tileMinR = static_cast<double>(arrPtr[tileBegin]);
        const double tileMaxR = static_cast<double>(arrPtr[tileEnd - 1]);
        if (tileMaxR < lowD || tileMinR > highD) {
            return {tileEnd, tileEnd};
        }
        const float* basePtr = arrPtr + tileBegin;
        const float* endPtr = arrPtr + tileEnd;
        const float* loPtr = (lowD > tileMinR && lowD > 0.0)
            ? std::lower_bound(basePtr, endPtr, static_cast<float>(lowD))
            : basePtr;
        if (loPtr == endPtr) {
            return {tileEnd, tileEnd};
        }
        const float* hiPtr =
            (highD < tileMaxR && highD < static_cast<double>(std::numeric_limits<float>::max()))
                ? std::upper_bound(loPtr, endPtr, static_cast<float>(highD))
                : endPtr;
        return {
            tileBegin + static_cast<std::size_t>(loPtr - basePtr),
            tileBegin + static_cast<std::size_t>(hiPtr - basePtr)
        };
    }

    inline float floatPivThreshold(double bound) const noexcept {
        if (!std::isfinite(bound)) {
            return std::numeric_limits<float>::infinity();
        }
        const double mag = std::max({1.0, maxQPiv, std::abs(bound)});
        const double t = bound + epsScale * mag;
        return (t >= static_cast<double>(std::numeric_limits<float>::max()))
            ? std::numeric_limits<float>::infinity()
            : static_cast<float>(t);
    }

    inline double doublePivThreshold(double bound) const noexcept {
        if (!std::isfinite(bound)) {
            return std::numeric_limits<double>::infinity();
        }
        const double mag = std::max({1.0, maxQPiv, std::abs(bound)});
        return bound + epsScale * mag;
    }

    inline float floatL2SqThreshold(double bound) const noexcept {
        if (!std::isfinite(bound)) {
            return std::numeric_limits<float>::infinity();
        }
        const double sq = bound * bound * floatRelMargin + 1e-5;
        return (sq >= static_cast<double>(std::numeric_limits<float>::max()))
            ? std::numeric_limits<float>::infinity()
            : static_cast<float>(sq);
    }

    inline bool isPrunedByPivots(std::size_t flatIdx,
                                 float fThresh,
                                 double dThresh) const noexcept {
        if (kPiv == 0) {
            return false;
        }
        if (flatPivFloatPtr != nullptr) {
            if (!std::isfinite(fThresh)) {
                return false;
            }
            const float* objPiv = flatPivFloatPtr + flatIdx * kPiv;
            const float* qPiv = qPivFloat.data();
            for (std::size_t p = 0; p < kPiv; ++p) {
                if (std::abs(objPiv[p] - qPiv[p]) > fThresh) {
                    return true;
                }
            }
            return false;
        }
        if (flatPivDoublePtr != nullptr) {
            if (!std::isfinite(dThresh)) {
                return false;
            }
            const double* objPiv = flatPivDoublePtr + flatIdx * kPiv;
            const double* qPiv = qPivDists.data();
            for (std::size_t p = 0; p < kPiv; ++p) {
                if (std::abs(objPiv[p] - qPiv[p]) > dThresh) {
                    return true;
                }
            }
        }
        return false;
    }

    // Fast exact-safe evaluation:
    // - With PCA Split-Head/Tail: progressive early-exit (16 -> headDim -> +32 chunks in tail),
    //   rejecting 90%+ of candidates without ever touching tail memory / mmap pages.
    // - Otherwise: pure float32 squared-L2 (no sqrt!) to reject non-contenders.
    // Only true contenders within bound invoke exact double distance confirmation.
    inline bool evalIfContender(std::size_t flatIdx,
                                double bound,
                                float boundSqFloat,
                                double& outDist) const {
        if (usePcaEarlyExit) {
            const float* qPtr = qRotFloat.data();
            const float* hPtr = flatHeadPtr + flatIdx * pcaHeadDim;
            float dSq = 0.0f;
            if (pcaHeadDim >= 32u) {
                dSq = computeL2SquaredFloatRaw(qPtr, hPtr, 16u);
                if (dSq > boundSqFloat) {
                    return false;
                }
                dSq += computeL2SquaredFloatRaw(qPtr + 16u, hPtr + 16u, 16u);
                if (dSq > boundSqFloat) {
                    return false;
                }
                std::size_t hOff = 32u;
                while (hOff + 32u <= pcaHeadDim) {
                    dSq += computeL2SquaredFloatRaw(qPtr + hOff, hPtr + hOff, 32u);
                    if (dSq > boundSqFloat) {
                        return false;
                    }
                    hOff += 32u;
                }
                if (hOff < pcaHeadDim) {
                    dSq += computeL2SquaredFloatRaw(qPtr + hOff, hPtr + hOff, pcaHeadDim - hOff);
                    if (dSq > boundSqFloat) {
                        return false;
                    }
                }
            } else {
                dSq = computeL2SquaredFloatRaw(qPtr, hPtr, pcaHeadDim);
                if (dSq > boundSqFloat) {
                    return false;
                }
            }
            if (pcaTailDim > 0u) {
                const float* tPtr = flatTailPtr + flatIdx * pcaTailDim;
                const float* qTail = qPtr + pcaHeadDim;
                std::size_t off = 0u;
                while (off + 32u <= pcaTailDim) {
                    dSq += computeL2SquaredFloatRaw(qTail + off, tPtr + off, 32u);
                    if (dSq > boundSqFloat) {
                        return false;
                    }
                    off += 32u;
                }
                if (off < pcaTailDim) {
                    dSq += computeL2SquaredFloatRaw(qTail + off, tPtr + off, pcaTailDim - off);
                    if (dSq > boundSqFloat) {
                        return false;
                    }
                }
            }
            outDist = mGrid.computeExactDistanceRotatedDouble(qRotDouble, flatIdx);
            return true;
        }
        if (useFastFloatL2) {
            const float dSq = computeL2SquaredFloatRaw(
                queryFloat.data(), flatFloatPtr + flatIdx * dim, dim);
            if (dSq > boundSqFloat) {
                return false;
            }
            outDist = mGrid.computeDistanceToFlatObject(query, flatIdx);
            return true;
        }
        if (useFastFloatL1) {
            const float dApprox = computeL1FloatRaw(
                queryFloat.data(), flatFloatPtr + flatIdx * dim, dim);
            if (std::isfinite(bound) &&
                static_cast<double>(dApprox) > bound * floatRelMargin + 1e-5) {
                return false;
            }
            outDist = mGrid.computeDistanceToFlatObject(query, flatIdx);
            return true;
        }
        if (useFastDoubleL2) {
            const double dSq = computeL2SquaredDoubleRaw(
                query.data(), flatDoublePtr + flatIdx * dim, dim);
            if (std::isfinite(bound) && dSq > bound * bound * (1.0 + 1e-12) + 1e-15) {
                return false;
            }
            outDist = std::sqrt(dSq);
            return true;
        }
        outDist = mGrid.computeDistanceToFlatObject(query, flatIdx);
        return true;
    }
};

inline std::size_t choosePhase2TileSize(std::size_t survivingObjects,
                                        std::size_t numWorkers,
                                        bool forceParallel) noexcept {
    if (survivingObjects >= numWorkers * 512u) {
        return 256u;
    }
    if (survivingObjects >= numWorkers * 128u) {
        return 128u;
    }
    if (forceParallel) {
        return std::max<std::size_t>(16u, survivingObjects / (numWorkers * 4u + 1u));
    }
    return 128u;
}

} // namespace

MGridQuery::MGridQuery(MGrid mGrid, std::size_t numThreads)
    : mGrid_(std::move(mGrid)),
      pool_(numThreads == 0 ? ThreadPool::defaultThreadCount() : numThreads) {}

std::vector<MetricObject> MGridQuery::search(const QueryParameter& queryParameters) const {
    return searchWithStats(queryParameters, nullptr);
}

std::vector<MetricObject> MGridQuery::searchWithStats(const QueryParameter& queryParameters,
                                                      QueryStats* stats) const {
    const auto tStart = std::chrono::steady_clock::now();
    QueryStats localStats{};

    std::vector<MetricObject> results;
    {
        std::shared_lock<std::shared_mutex> readLock(indexMutex_);
        localStats.clustersTotal = mGrid_.getClustersRef().size();

        if (mGrid_.getActiveObjectCount() == 0) {
            localStats.clustersPruned = localStats.clustersTotal;
        } else {
            switch (queryParameters.mode) {
                case QueryMode::NN:
                    results = executeNNSearch(queryParameters, localStats);
                    break;
                case QueryMode::KNN:
                    results = executeKNNSearch(queryParameters, localStats);
                    break;
                case QueryMode::RANGE:
                    results = executeRangeSearch(queryParameters, localStats);
                    break;
            }
        }
    }

    const auto tEnd = std::chrono::steady_clock::now();
    localStats.elapsedMicros =
        std::chrono::duration<double, std::micro>(tEnd - tStart).count();

    if (stats != nullptr) {
        *stats = localStats;
    }
    return results;
}

void MGridQuery::insert(const MetricObject& metricObject) {
    (void)insertWithId(metricObject);
}

int MGridQuery::insertWithId(const MetricObject& metricObject) {
    std::unique_lock<std::shared_mutex> writeLock(indexMutex_);
    return mGrid_.insert(metricObject);
}

void MGridQuery::deleteObject(const MetricObject& metricObject) {
    (void)removeObject(metricObject);
}

bool MGridQuery::removeObject(const MetricObject& metricObject) {
    std::unique_lock<std::shared_mutex> writeLock(indexMutex_);
    return mGrid_.deleteObject(metricObject);
}

std::size_t MGridQuery::activeObjectCount() const {
    std::shared_lock<std::shared_mutex> readLock(indexMutex_);
    return mGrid_.getActiveObjectCount();
}

MGrid MGridQuery::getMGridSnapshot() const {
    std::shared_lock<std::shared_mutex> readLock(indexMutex_);
    return mGrid_;
}

std::size_t MGridQuery::resolveWorkerCount(const QueryParameter& params) const noexcept {
    if (params.numThreads > 0) {
        return params.numThreads;
    }
    if (params.forceParallel) {
        return std::max<std::size_t>(2, pool_.size());
    }
    return pool_.size();
}

bool MGridQuery::shouldUseParallel(const QueryParameter& params,
                                   std::size_t candidateObjects) const noexcept {
    if (!params.parallel) {
        return false;
    }
    if (params.forceParallel) {
        return true;
    }
    const std::size_t workers = resolveWorkerCount(params);
    if (workers < 2 || candidateObjects < 32) {
        return false;
    }
    if (mGrid_.getMetricType() == MetricType::CUSTOM) {
        return candidateObjects >= 64;
    }
    const std::size_t dim = std::max<std::size_t>(1, mGrid_.getDimension());
    return (candidateObjects * dim) >= 65536u;
}

std::vector<MetricObject> MGridQuery::executeNNSearch(const QueryParameter& params,
                                                      QueryStats& outStats) const {
    const auto& query = params.queryObject.features;
    const auto& clusters = mGrid_.getClustersRef();
    const std::size_t activeCount = mGrid_.getActiveObjectCount();
    const std::size_t k = static_cast<std::size_t>(mGrid_.getNumberOfPivots());

    // Step 0: Compute d(q, p_j) once, build query context (PCA rotation + ball center dists), and sort Acl by CDA.
    const std::vector<double> qPivDists = mGrid_.computeQueryPivotDistances(query);
    outStats.distanceEvaluations += qPivDists.size();
    const FastQueryContext ctx(mGrid_, query, qPivDists);
    outStats.distanceEvaluations += ctx.ballCentroidEvals;
    const std::vector<double> qCell = ctx.useBallPruning
        ? std::vector<double>{}
        : mGrid_.computeGridCell(qPivDists);

    std::vector<std::pair<std::size_t, double>> cda;
    cda.reserve(clusters.size());
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        if (clusters[c].flatCount == 0) {
            continue;
        }
        const double orderDist = ctx.useBallPruning
            ? ctx.clusterCenterDist[c]
            : mGrid_.computeClusterOrderDistance(clusters[c], query, qCell);
        cda.emplace_back(c, orderDist);
    }

    if (cda.empty()) {
        outStats.clustersPruned = outStats.clustersTotal;
        return {};
    }

    std::sort(cda.begin(), cda.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second < b.second;
        }
        return a.first < b.first;
    });

    double bestDist = std::numeric_limits<double>::max();
    int bestId = -1;
    const auto& pivIds = mGrid_.getPivotDatasetIds();
    for (std::size_t p = 0; p < k && p < pivIds.size(); ++p) {
        const int pivId = pivIds[p];
        if (pivId >= 0 && mGrid_.hasObjectId(pivId)) {
            const double d = qPivDists[p];
            if (d < bestDist || (d == bestDist && (bestId == -1 || pivId < bestId))) {
                bestDist = d;
                bestId = pivId;
            }
        }
    }

    const int* flatIds = mGrid_.getFlatObjectIds().data();
    const bool useParallel = shouldUseParallel(params, activeCount);
    outStats.usedParallel = useParallel;

    if (!useParallel) {
        float fPivThresh = ctx.floatPivThreshold(bestDist);
        double dPivThresh = ctx.doublePivThreshold(bestDist);
        float boundSqFloat = ctx.floatL2SqThreshold(bestDist);

        for (std::size_t orderIdx = 0; orderIdx < cda.size(); ++orderIdx) {
            const std::size_t cIdx = cda[orderIdx].first;
            const Cluster& cluster = clusters[cIdx];
            if (ctx.isClusterPruned(cIdx, cluster, bestDist)) {
                continue;
            }
            const auto [sliceBegin, sliceEnd] = ctx.activeClusterSlice(cIdx, cluster, bestDist);
            if (sliceBegin >= sliceEnd) {
                continue;
            }

            ++outStats.clustersVisited;
            const double dcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[cIdx] : 0.0;
            double fullThresh = ctx.fullAnnulusThreshold(cIdx, bestDist);
            for (std::size_t f = sliceBegin; f < sliceEnd; ++f) {
                if (ctx.isPrunedByFullAnnulus(f, dcFull, fullThresh)) {
                    continue;
                }
                if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                    continue;
                }
                ++outStats.distanceEvaluations;
                double d = 0.0;
                if (!ctx.evalIfContender(f, bestDist, boundSqFloat, d)) {
                    continue;
                }
                const int candId = flatIds[f];
                if (d < bestDist || (d == bestDist && (bestId == -1 || candId < bestId))) {
                    bestDist = d;
                    bestId = candId;
                    fPivThresh = ctx.floatPivThreshold(bestDist);
                    dPivThresh = ctx.doublePivThreshold(bestDist);
                    boundSqFloat = ctx.floatL2SqThreshold(bestDist);
                    fullThresh = ctx.fullAnnulusThreshold(cIdx, bestDist);
                }
            }
        }

        outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;
        if (bestId < 0) {
            return {};
        }
        return {mGrid_.getMetricObjectById(bestId, bestDist)};
    }

    // Two-Phase Seeded + Lock-Free Atomic Bound Parallel 1-NN
    const std::size_t numWorkers = resolveWorkerCount(params);

    std::size_t seedOrderIdx = cda.size();
    std::pair<std::size_t, std::size_t> seedSlice{0u, 0u};
    for (std::size_t i = 0; i < cda.size(); ++i) {
        const std::size_t cIdx = cda[i].first;
        if (!ctx.isClusterPruned(cIdx, clusters[cIdx], bestDist)) {
            const auto sl = ctx.activeClusterSlice(cIdx, clusters[cIdx], bestDist);
            if (sl.first < sl.second) {
                seedOrderIdx = i;
                seedSlice = sl;
                break;
            }
        }
    }

    if (seedOrderIdx == cda.size()) {
        outStats.clustersPruned = outStats.clustersTotal;
        if (bestId < 0) {
            return {};
        }
        return {mGrid_.getMetricObjectById(bestId, bestDist)};
    }

    // Phase 1: Parallel tile scan across Acl[seedOrderIdx] to establish tight bound r_1 ~ r*
    {
        ++outStats.clustersVisited;
        const std::size_t seedClusterIdx = cda[seedOrderIdx].first;
        const double seedDcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[seedClusterIdx] : 0.0;
        const std::size_t seedCount = seedSlice.second - seedSlice.first;
        const std::size_t phase1TileSize =
            std::max<std::size_t>(1, (seedCount + numWorkers - 1) / numWorkers);

        std::vector<NNWorkerSlot> slots(numWorkers);
        for (auto& s : slots) {
            s.bestDist = bestDist;
            s.bestId = bestId;
        }
        std::atomic<double> sharedBest{bestDist};

        pool_.parallelFor(
            seedSlice.first,
            seedSlice.second,
            phase1TileSize,
            numWorkers,
            [&](std::size_t wIdx, std::size_t b, std::size_t e) {
                double localDist = slots[wIdx].bestDist;
                int localId = slots[wIdx].bestId;
                std::size_t localEvals = 0;
                double bound = std::min(localDist, sharedBest.load(std::memory_order_relaxed));
                float fPivThresh = ctx.floatPivThreshold(bound);
                double dPivThresh = ctx.doublePivThreshold(bound);
                float boundSqFloat = ctx.floatL2SqThreshold(bound);
                double fullThresh = ctx.fullAnnulusThreshold(seedClusterIdx, bound);

                for (std::size_t f = b; f < e; ++f) {
                    if (((f - b) & 31u) == 0u) {
                        const double newBound =
                            std::min(localDist, sharedBest.load(std::memory_order_relaxed));
                        if (newBound < bound) {
                            bound = newBound;
                            fPivThresh = ctx.floatPivThreshold(bound);
                            dPivThresh = ctx.doublePivThreshold(bound);
                            boundSqFloat = ctx.floatL2SqThreshold(bound);
                            fullThresh = ctx.fullAnnulusThreshold(seedClusterIdx, bound);
                        }
                    }
                    if (ctx.isPrunedByFullAnnulus(f, seedDcFull, fullThresh)) {
                        continue;
                    }
                    if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                        continue;
                    }
                    ++localEvals;
                    double d = 0.0;
                    if (!ctx.evalIfContender(f, bound, boundSqFloat, d)) {
                        continue;
                    }
                    const int candId = flatIds[f];
                    if (d < localDist || (d == localDist && (localId == -1 || candId < localId))) {
                        localDist = d;
                        localId = candId;
                        if (d < bound) {
                            bound = d;
                            fPivThresh = ctx.floatPivThreshold(bound);
                            dPivThresh = ctx.doublePivThreshold(bound);
                            boundSqFloat = ctx.floatL2SqThreshold(bound);
                            fullThresh = ctx.fullAnnulusThreshold(seedClusterIdx, bound);
                            atomicTightenMin(sharedBest, d);
                        }
                    }
                }

                slots[wIdx].bestDist = localDist;
                slots[wIdx].bestId = localId;
                slots[wIdx].distEvals += localEvals;
            });

        for (const auto& s : slots) {
            outStats.distanceEvaluations += s.distEvals;
            if (s.bestId >= 0 &&
                (s.bestDist < bestDist ||
                 (s.bestDist == bestDist && (bestId == -1 || s.bestId < bestId)))) {
                bestDist = s.bestDist;
                bestId = s.bestId;
            }
        }
    }

    // Level-2 Metadata + Ball/Annulus Prune Pass on Acl[seedOrderIdx + 1 .. end)
    std::vector<std::size_t> survivingClusters;
    std::vector<std::pair<std::size_t, std::size_t>> survivingSlices;
    survivingClusters.reserve(cda.size() - seedOrderIdx - 1);
    survivingSlices.reserve(cda.size() - seedOrderIdx - 1);
    std::size_t survivingObjects = 0;
    for (std::size_t orderIdx = seedOrderIdx + 1; orderIdx < cda.size(); ++orderIdx) {
        const std::size_t cIdx = cda[orderIdx].first;
        if (!ctx.isClusterPruned(cIdx, clusters[cIdx], bestDist)) {
            const auto sl = ctx.activeClusterSlice(cIdx, clusters[cIdx], bestDist);
            if (sl.first < sl.second) {
                survivingClusters.push_back(cIdx);
                survivingSlices.push_back(sl);
                survivingObjects += (sl.second - sl.first);
            }
        }
    }

    if (survivingClusters.empty()) {
        outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;
        if (bestId < 0) {
            return {};
        }
        return {mGrid_.getMetricObjectById(bestId, bestDist)};
    }

    // Phase 2: Ordered tile queue over surviving annulus slices with dynamic cluster/tile/object re-pruning
    const std::size_t phase2TileSize =
        choosePhase2TileSize(survivingObjects, numWorkers, params.forceParallel);
    std::vector<ClusterTile> tiles;
    tiles.reserve(survivingClusters.size() * 2);
    for (std::size_t sIdx = 0; sIdx < survivingClusters.size(); ++sIdx) {
        const std::size_t cIdx = survivingClusters[sIdx];
        const std::size_t sliceBegin = survivingSlices[sIdx].first;
        const std::size_t sliceEnd = survivingSlices[sIdx].second;
        for (std::size_t off = sliceBegin; off < sliceEnd; off += phase2TileSize) {
            tiles.push_back(ClusterTile{
                cIdx, sIdx, off, std::min<std::size_t>(sliceEnd, off + phase2TileSize)});
        }
    }

    std::vector<std::atomic<std::uint8_t>> clusterTouched(survivingClusters.size());
    for (auto& flag : clusterTouched) {
        flag.store(0, std::memory_order_relaxed);
    }

    const std::size_t phase2Workers =
        std::min<std::size_t>(numWorkers, std::max<std::size_t>(1, tiles.size()));
    std::vector<NNWorkerSlot> slots(phase2Workers);
    for (auto& s : slots) {
        s.bestDist = bestDist;
        s.bestId = bestId;
    }
    std::atomic<double> sharedBest{bestDist};
    std::atomic<std::size_t> nextTile{0};

    pool_.run(phase2Workers, [&](std::size_t wIdx, std::size_t /*total*/) {
        double localDist = slots[wIdx].bestDist;
        int localId = slots[wIdx].bestId;
        std::size_t localEvals = 0;
        double bound = std::min(localDist, sharedBest.load(std::memory_order_relaxed));
        float fPivThresh = ctx.floatPivThreshold(bound);
        double dPivThresh = ctx.doublePivThreshold(bound);
        float boundSqFloat = ctx.floatL2SqThreshold(bound);

        while (true) {
            const std::size_t tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
            if (tIdx >= tiles.size()) {
                break;
            }
            const ClusterTile& tile = tiles[tIdx];
            const double latestBound =
                std::min(localDist, sharedBest.load(std::memory_order_relaxed));
            if (latestBound < bound) {
                bound = latestBound;
                fPivThresh = ctx.floatPivThreshold(bound);
                dPivThresh = ctx.doublePivThreshold(bound);
                boundSqFloat = ctx.floatL2SqThreshold(bound);
            }

            if (ctx.isClusterPruned(tile.clusterIdx, clusters[tile.clusterIdx], bound)) {
                continue;
            }
            const auto [scanBegin, scanEnd] =
                ctx.tightenTileSlice(tile.clusterIdx, tile.beginFlat, tile.endFlat, bound);
            if (scanBegin >= scanEnd) {
                continue;
            }

            if (clusterTouched[tile.surviveIdx].load(std::memory_order_relaxed) == 0) {
                clusterTouched[tile.surviveIdx].store(1, std::memory_order_relaxed);
            }

            const double tileDcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[tile.clusterIdx] : 0.0;
            double fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, bound);
            for (std::size_t f = scanBegin; f < scanEnd; ++f) {
                if (((f - scanBegin) & 31u) == 0u) {
                    const double refreshed =
                        std::min(localDist, sharedBest.load(std::memory_order_relaxed));
                    if (refreshed < bound) {
                        bound = refreshed;
                        fPivThresh = ctx.floatPivThreshold(bound);
                        dPivThresh = ctx.doublePivThreshold(bound);
                        boundSqFloat = ctx.floatL2SqThreshold(bound);
                        fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, bound);
                    }
                }
                if (ctx.isPrunedByFullAnnulus(f, tileDcFull, fullThresh)) {
                    continue;
                }
                if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                    continue;
                }
                ++localEvals;
                double d = 0.0;
                if (!ctx.evalIfContender(f, bound, boundSqFloat, d)) {
                    continue;
                }
                const int candId = flatIds[f];
                if (d < localDist || (d == localDist && (localId == -1 || candId < localId))) {
                    localDist = d;
                    localId = candId;
                    if (d < bound) {
                        bound = d;
                        fPivThresh = ctx.floatPivThreshold(bound);
                        dPivThresh = ctx.doublePivThreshold(bound);
                        boundSqFloat = ctx.floatL2SqThreshold(bound);
                        fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, bound);
                        atomicTightenMin(sharedBest, d);
                    }
                }
            }
        }

        slots[wIdx].bestDist = localDist;
        slots[wIdx].bestId = localId;
        slots[wIdx].distEvals = localEvals;
    });

    for (const auto& flag : clusterTouched) {
        if (flag.load(std::memory_order_relaxed) != 0) {
            ++outStats.clustersVisited;
        }
    }
    for (const auto& s : slots) {
        outStats.distanceEvaluations += s.distEvals;
        if (s.bestId >= 0 &&
            (s.bestDist < bestDist ||
             (s.bestDist == bestDist && (bestId == -1 || s.bestId < bestId)))) {
            bestDist = s.bestDist;
            bestId = s.bestId;
        }
    }

    outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;
    if (bestId < 0) {
        return {};
    }
    return {mGrid_.getMetricObjectById(bestId, bestDist)};
}

std::vector<MetricObject> MGridQuery::executeKNNSearch(const QueryParameter& params,
                                                       QueryStats& outStats) const {
    if (params.k <= 0) {
        outStats.clustersPruned = outStats.clustersTotal;
        return {};
    }
    if (params.k == 1) {
        return executeNNSearch(params, outStats);
    }

    const auto& query = params.queryObject.features;
    const auto& clusters = mGrid_.getClustersRef();
    const std::size_t activeCount = mGrid_.getActiveObjectCount();
    const std::size_t targetK =
        std::min<std::size_t>(static_cast<std::size_t>(params.k), activeCount);
    const std::size_t kPiv = static_cast<std::size_t>(mGrid_.getNumberOfPivots());

    const std::vector<double> qPivDists = mGrid_.computeQueryPivotDistances(query);
    outStats.distanceEvaluations += qPivDists.size();
    const FastQueryContext ctx(mGrid_, query, qPivDists);
    outStats.distanceEvaluations += ctx.ballCentroidEvals;
    const std::vector<double> qCell = ctx.useBallPruning
        ? std::vector<double>{}
        : mGrid_.computeGridCell(qPivDists);

    std::vector<std::pair<std::size_t, double>> cda;
    cda.reserve(clusters.size());
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        if (clusters[c].flatCount == 0) {
            continue;
        }
        const double orderDist = ctx.useBallPruning
            ? ctx.clusterCenterDist[c]
            : mGrid_.computeClusterOrderDistance(clusters[c], query, qCell);
        cda.emplace_back(c, orderDist);
    }

    if (cda.empty()) {
        outStats.clustersPruned = outStats.clustersTotal;
        return {};
    }

    std::sort(cda.begin(), cda.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second < b.second;
        }
        return a.first < b.first;
    });

    double initialBound = std::numeric_limits<double>::max();
    {
        std::vector<double> activePivDists;
        const auto& pivIds = mGrid_.getPivotDatasetIds();
        activePivDists.reserve(kPiv);
        for (std::size_t p = 0; p < kPiv && p < pivIds.size(); ++p) {
            if (pivIds[p] >= 0 && mGrid_.hasObjectId(pivIds[p])) {
                activePivDists.push_back(qPivDists[p]);
            }
        }
        if (activePivDists.size() >= targetK) {
            std::nth_element(activePivDists.begin(),
                             activePivDists.begin() + static_cast<std::ptrdiff_t>(targetK - 1),
                             activePivDists.end());
            initialBound = activePivDists[targetK - 1];
        }
    }

    const int* flatIds = mGrid_.getFlatObjectIds().data();
    const bool useParallel = shouldUseParallel(params, activeCount);
    outStats.usedParallel = useParallel;

    if (!useParallel) {
        std::vector<Candidate> heap;
        heap.reserve(targetK);
        double bound = initialBound;
        float fPivThresh = ctx.floatPivThreshold(bound);
        double dPivThresh = ctx.doublePivThreshold(bound);
        float boundSqFloat = ctx.floatL2SqThreshold(bound);

        for (std::size_t orderIdx = 0; orderIdx < cda.size(); ++orderIdx) {
            const std::size_t cIdx = cda[orderIdx].first;
            const Cluster& cluster = clusters[cIdx];
            if (ctx.isClusterPruned(cIdx, cluster, bound)) {
                continue;
            }
            const auto [sliceBegin, sliceEnd] = ctx.activeClusterSlice(cIdx, cluster, bound);
            if (sliceBegin >= sliceEnd) {
                continue;
            }

            ++outStats.clustersVisited;
            const double dcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[cIdx] : 0.0;
            double fullThresh = ctx.fullAnnulusThreshold(cIdx, bound);
            for (std::size_t f = sliceBegin; f < sliceEnd; ++f) {
                if (ctx.isPrunedByFullAnnulus(f, dcFull, fullThresh)) {
                    continue;
                }
                if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                    continue;
                }
                ++outStats.distanceEvaluations;
                double d = 0.0;
                if (!ctx.evalIfContender(f, bound, boundSqFloat, d)) {
                    continue;
                }
                pushTopKHeap(heap, targetK, Candidate{d, flatIds[f]});
                if (heap.size() == targetK && heap.front().dist < bound) {
                    bound = heap.front().dist;
                    fPivThresh = ctx.floatPivThreshold(bound);
                    dPivThresh = ctx.doublePivThreshold(bound);
                    boundSqFloat = ctx.floatL2SqThreshold(bound);
                    fullThresh = ctx.fullAnnulusThreshold(cIdx, bound);
                }
            }
        }

        outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;
        std::sort_heap(heap.begin(), heap.end());
        std::vector<MetricObject> result;
        result.reserve(heap.size());
        for (const auto& cand : heap) {
            result.push_back(mGrid_.getMetricObjectById(cand.id, cand.dist));
        }
        return result;
    }

    // Two-Phase Seeded + Lock-Free Atomic K-th Bound Parallel K-NN
    const std::size_t numWorkers = resolveWorkerCount(params);
    std::vector<Candidate> globalHeap;
    globalHeap.reserve(targetK);
    double kthBound = initialBound;
    std::size_t seedCursor = 0;

    while (seedCursor < cda.size() && globalHeap.size() < targetK) {
        const std::size_t cIdx = cda[seedCursor].first;
        const Cluster& seedCluster = clusters[cIdx];
        ++seedCursor;
        if (ctx.isClusterPruned(cIdx, seedCluster, kthBound)) {
            continue;
        }
        const auto [seedBegin, seedEnd] = ctx.activeClusterSlice(cIdx, seedCluster, kthBound);
        if (seedBegin >= seedEnd) {
            continue;
        }

        ++outStats.clustersVisited;
        const std::size_t seedCount = seedEnd - seedBegin;
        const std::size_t phase1TileSize =
            std::max<std::size_t>(1, (seedCount + numWorkers - 1) / numWorkers);

        std::vector<KNNWorkerSlot> slots(numWorkers);
        for (auto& s : slots) {
            s.heap.reserve(targetK);
        }
        std::atomic<double> sharedPhase1Bound{kthBound};

        pool_.parallelFor(
            seedBegin,
            seedEnd,
            phase1TileSize,
            numWorkers,
            [&](std::size_t wIdx, std::size_t b, std::size_t e) {
                auto& localHeap = slots[wIdx].heap;
                std::size_t localEvals = 0;
                double bound = sharedPhase1Bound.load(std::memory_order_relaxed);
                if (localHeap.size() == targetK) {
                    bound = std::min(bound, localHeap.front().dist);
                }
                float fPivThresh = ctx.floatPivThreshold(bound);
                double dPivThresh = ctx.doublePivThreshold(bound);
                float boundSqFloat = ctx.floatL2SqThreshold(bound);
                const double seedDcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[cIdx] : 0.0;
                double fullThresh = ctx.fullAnnulusThreshold(cIdx, bound);

                for (std::size_t f = b; f < e; ++f) {
                    if (((f - b) & 31u) == 0u) {
                        double newBound = sharedPhase1Bound.load(std::memory_order_relaxed);
                        if (localHeap.size() == targetK) {
                            newBound = std::min(newBound, localHeap.front().dist);
                        }
                        if (newBound < bound) {
                            bound = newBound;
                            fPivThresh = ctx.floatPivThreshold(bound);
                            dPivThresh = ctx.doublePivThreshold(bound);
                            boundSqFloat = ctx.floatL2SqThreshold(bound);
                            fullThresh = ctx.fullAnnulusThreshold(cIdx, bound);
                        }
                    }
                    if (ctx.isPrunedByFullAnnulus(f, seedDcFull, fullThresh)) {
                        continue;
                    }
                    if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                        continue;
                    }
                    ++localEvals;
                    double d = 0.0;
                    if (!ctx.evalIfContender(f, bound, boundSqFloat, d)) {
                        continue;
                    }
                    pushTopKHeap(localHeap, targetK, Candidate{d, flatIds[f]});
                    if (localHeap.size() == targetK && localHeap.front().dist < bound) {
                        bound = localHeap.front().dist;
                        fPivThresh = ctx.floatPivThreshold(bound);
                        dPivThresh = ctx.doublePivThreshold(bound);
                        boundSqFloat = ctx.floatL2SqThreshold(bound);
                        fullThresh = ctx.fullAnnulusThreshold(cIdx, bound);
                        atomicTightenMin(sharedPhase1Bound, bound);
                    }
                }

                slots[wIdx].distEvals += localEvals;
            });

        for (const auto& s : slots) {
            outStats.distanceEvaluations += s.distEvals;
            for (const auto& cand : s.heap) {
                pushTopKHeap(globalHeap, targetK, cand);
            }
        }
        if (globalHeap.size() == targetK && globalHeap.front().dist < kthBound) {
            kthBound = globalHeap.front().dist;
        }
    }

    // Level-2 Metadata + Ball/Annulus Prune on remaining clusters using tight K-th witness bound kthBound
    std::vector<std::size_t> survivingClusters;
    std::vector<std::pair<std::size_t, std::size_t>> survivingSlices;
    std::size_t survivingObjects = 0;
    if (seedCursor < cda.size()) {
        survivingClusters.reserve(cda.size() - seedCursor);
        survivingSlices.reserve(cda.size() - seedCursor);
        for (std::size_t orderIdx = seedCursor; orderIdx < cda.size(); ++orderIdx) {
            const std::size_t cIdx = cda[orderIdx].first;
            if (!ctx.isClusterPruned(cIdx, clusters[cIdx], kthBound)) {
                const auto sl = ctx.activeClusterSlice(cIdx, clusters[cIdx], kthBound);
                if (sl.first < sl.second) {
                    survivingClusters.push_back(cIdx);
                    survivingSlices.push_back(sl);
                    survivingObjects += (sl.second - sl.first);
                }
            }
        }
    }

    if (!survivingClusters.empty()) {
        const std::size_t phase2TileSize =
            choosePhase2TileSize(survivingObjects, numWorkers, params.forceParallel);
        std::vector<ClusterTile> tiles;
        tiles.reserve(survivingClusters.size() * 2);
        for (std::size_t sIdx = 0; sIdx < survivingClusters.size(); ++sIdx) {
            const std::size_t cIdx = survivingClusters[sIdx];
            const std::size_t sliceBegin = survivingSlices[sIdx].first;
            const std::size_t sliceEnd = survivingSlices[sIdx].second;
            for (std::size_t off = sliceBegin; off < sliceEnd; off += phase2TileSize) {
                tiles.push_back(ClusterTile{
                    cIdx, sIdx, off, std::min<std::size_t>(sliceEnd, off + phase2TileSize)});
            }
        }

        std::vector<std::atomic<std::uint8_t>> clusterTouched(survivingClusters.size());
        for (auto& flag : clusterTouched) {
            flag.store(0, std::memory_order_relaxed);
        }

        const std::size_t phase2Workers =
            std::min<std::size_t>(numWorkers, std::max<std::size_t>(1, tiles.size()));
        std::vector<KNNWorkerSlot> slots(phase2Workers);
        for (auto& s : slots) {
            s.heap = globalHeap;
        }

        std::atomic<double> sharedKthDist{kthBound};
        std::atomic<std::size_t> nextTile{0};

        pool_.run(phase2Workers, [&](std::size_t wIdx, std::size_t /*total*/) {
            auto& localHeap = slots[wIdx].heap;
            std::size_t localEvals = 0;
            double bound = sharedKthDist.load(std::memory_order_relaxed);
            if (localHeap.size() == targetK) {
                bound = std::min(bound, localHeap.front().dist);
            }
            float fPivThresh = ctx.floatPivThreshold(bound);
            double dPivThresh = ctx.doublePivThreshold(bound);
            float boundSqFloat = ctx.floatL2SqThreshold(bound);

            while (true) {
                const std::size_t tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
                if (tIdx >= tiles.size()) {
                    break;
                }
                const ClusterTile& tile = tiles[tIdx];
                double latestBound = sharedKthDist.load(std::memory_order_relaxed);
                if (localHeap.size() == targetK) {
                    latestBound = std::min(latestBound, localHeap.front().dist);
                }
                if (latestBound < bound) {
                    bound = latestBound;
                    fPivThresh = ctx.floatPivThreshold(bound);
                    dPivThresh = ctx.doublePivThreshold(bound);
                    boundSqFloat = ctx.floatL2SqThreshold(bound);
                }

                if (ctx.isClusterPruned(tile.clusterIdx, clusters[tile.clusterIdx], bound)) {
                    continue;
                }
                const auto [scanBegin, scanEnd] =
                    ctx.tightenTileSlice(tile.clusterIdx, tile.beginFlat, tile.endFlat, bound);
                if (scanBegin >= scanEnd) {
                    continue;
                }

                if (clusterTouched[tile.surviveIdx].load(std::memory_order_relaxed) == 0) {
                    clusterTouched[tile.surviveIdx].store(1, std::memory_order_relaxed);
                }

                const double tileDcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[tile.clusterIdx] : 0.0;
                double fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, bound);
                for (std::size_t f = scanBegin; f < scanEnd; ++f) {
                    if (((f - scanBegin) & 31u) == 0u) {
                        double refreshed = sharedKthDist.load(std::memory_order_relaxed);
                        if (localHeap.size() == targetK) {
                            refreshed = std::min(refreshed, localHeap.front().dist);
                        }
                        if (refreshed < bound) {
                            bound = refreshed;
                            fPivThresh = ctx.floatPivThreshold(bound);
                            dPivThresh = ctx.doublePivThreshold(bound);
                            boundSqFloat = ctx.floatL2SqThreshold(bound);
                            fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, bound);
                        }
                    }
                    if (ctx.isPrunedByFullAnnulus(f, tileDcFull, fullThresh)) {
                        continue;
                    }
                    if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                        continue;
                    }
                    ++localEvals;
                    double d = 0.0;
                    if (!ctx.evalIfContender(f, bound, boundSqFloat, d)) {
                        continue;
                    }
                    pushTopKHeap(localHeap, targetK, Candidate{d, flatIds[f]});
                    if (localHeap.size() == targetK && localHeap.front().dist < bound) {
                        bound = localHeap.front().dist;
                        fPivThresh = ctx.floatPivThreshold(bound);
                        dPivThresh = ctx.doublePivThreshold(bound);
                        boundSqFloat = ctx.floatL2SqThreshold(bound);
                        fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, bound);
                        atomicTightenMin(sharedKthDist, bound);
                    }
                }
            }

            slots[wIdx].distEvals = localEvals;
        });

        for (const auto& flag : clusterTouched) {
            if (flag.load(std::memory_order_relaxed) != 0) {
                ++outStats.clustersVisited;
            }
        }

        std::vector<Candidate> merged = std::move(globalHeap);
        merged.reserve(targetK * (phase2Workers + 1));
        for (auto& s : slots) {
            outStats.distanceEvaluations += s.distEvals;
            merged.insert(merged.end(), s.heap.begin(), s.heap.end());
        }
        std::sort(merged.begin(), merged.end());
        merged.erase(
            std::unique(merged.begin(), merged.end(), [](const Candidate& a, const Candidate& b) {
                return a.id == b.id;
            }),
            merged.end());
        if (merged.size() > targetK) {
            merged.resize(targetK);
        }

        outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;
        std::vector<MetricObject> result;
        result.reserve(merged.size());
        for (const auto& cand : merged) {
            result.push_back(mGrid_.getMetricObjectById(cand.id, cand.dist));
        }
        return result;
    }

    outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;
    std::sort_heap(globalHeap.begin(), globalHeap.end());
    std::vector<MetricObject> result;
    result.reserve(globalHeap.size());
    for (const auto& cand : globalHeap) {
        result.push_back(mGrid_.getMetricObjectById(cand.id, cand.dist));
    }
    return result;
}

std::vector<MetricObject> MGridQuery::executeRangeSearch(const QueryParameter& params,
                                                         QueryStats& outStats) const {
    const double radius = params.radius;
    if (std::isnan(radius) || radius < 0.0) {
        outStats.clustersPruned = outStats.clustersTotal;
        return {};
    }

    const auto& query = params.queryObject.features;
    const auto& clusters = mGrid_.getClustersRef();

    const std::vector<double> qPivDists = mGrid_.computeQueryPivotDistances(query);
    outStats.distanceEvaluations += qPivDists.size();
    const FastQueryContext ctx(mGrid_, query, qPivDists);
    outStats.distanceEvaluations += ctx.ballCentroidEvals;

    std::vector<std::size_t> survivingClusters;
    std::vector<std::pair<std::size_t, std::size_t>> survivingSlices;
    survivingClusters.reserve(clusters.size());
    survivingSlices.reserve(clusters.size());
    std::size_t survivingObjects = 0;
    for (std::size_t c = 0; c < clusters.size(); ++c) {
        if (!ctx.isClusterPruned(c, clusters[c], radius)) {
            const auto sl = ctx.activeClusterSlice(c, clusters[c], radius);
            if (sl.first < sl.second) {
                survivingClusters.push_back(c);
                survivingSlices.push_back(sl);
                survivingObjects += (sl.second - sl.first);
            }
        }
    }

    outStats.clustersVisited = survivingClusters.size();
    outStats.clustersPruned = outStats.clustersTotal - outStats.clustersVisited;

    const bool useParallel = shouldUseParallel(params, survivingObjects);
    outStats.usedParallel = useParallel;

    if (survivingClusters.empty()) {
        return {};
    }

    const float fPivThresh = ctx.floatPivThreshold(radius);
    const double dPivThresh = ctx.doublePivThreshold(radius);
    const float boundSqFloat = ctx.floatL2SqThreshold(radius);
    const int* flatIds = mGrid_.getFlatObjectIds().data();

    if (!useParallel) {
        std::vector<Candidate> matches;
        for (std::size_t sIdx = 0; sIdx < survivingClusters.size(); ++sIdx) {
            const std::size_t cIdx = survivingClusters[sIdx];
            const double dcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[cIdx] : 0.0;
            const double fullThresh = ctx.fullAnnulusThreshold(cIdx, radius);
            const std::size_t sliceBegin = survivingSlices[sIdx].first;
            const std::size_t sliceEnd = survivingSlices[sIdx].second;
            for (std::size_t f = sliceBegin; f < sliceEnd; ++f) {
                if (ctx.isPrunedByFullAnnulus(f, dcFull, fullThresh)) {
                    continue;
                }
                if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                    continue;
                }
                ++outStats.distanceEvaluations;
                double d = 0.0;
                if (!ctx.evalIfContender(f, radius, boundSqFloat, d)) {
                    continue;
                }
                if (d <= radius) {
                    matches.push_back(Candidate{d, flatIds[f]});
                }
            }
        }

        std::sort(matches.begin(), matches.end());
        std::vector<MetricObject> result;
        result.reserve(matches.size());
        for (const auto& m : matches) {
            result.push_back(mGrid_.getMetricObjectById(m.id, m.dist));
        }
        return result;
    }

    const std::size_t numWorkers = resolveWorkerCount(params);
    const std::size_t tileSize =
        choosePhase2TileSize(survivingObjects, numWorkers, params.forceParallel);

    std::vector<ClusterTile> tiles;
    tiles.reserve(survivingClusters.size() * 2);
    for (std::size_t sIdx = 0; sIdx < survivingClusters.size(); ++sIdx) {
        const std::size_t cIdx = survivingClusters[sIdx];
        const std::size_t sliceBegin = survivingSlices[sIdx].first;
        const std::size_t sliceEnd = survivingSlices[sIdx].second;
        for (std::size_t off = sliceBegin; off < sliceEnd; off += tileSize) {
            tiles.push_back(
                ClusterTile{cIdx, sIdx, off, std::min<std::size_t>(sliceEnd, off + tileSize)});
        }
    }

    const std::size_t activeWorkers =
        std::min<std::size_t>(numWorkers, std::max<std::size_t>(1, tiles.size()));
    std::vector<RangeWorkerSlot> slots(activeWorkers);
    std::atomic<std::size_t> nextTile{0};

    pool_.run(activeWorkers, [&](std::size_t wIdx, std::size_t /*total*/) {
        auto& localMatches = slots[wIdx].matches;
        std::size_t localEvals = 0;

        while (true) {
            const std::size_t tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
            if (tIdx >= tiles.size()) {
                break;
            }
            const ClusterTile& tile = tiles[tIdx];
            const double tileDcFull = ctx.useHeadSubspaceBall ? ctx.clusterCenterDist[tile.clusterIdx] : 0.0;
            const double fullThresh = ctx.fullAnnulusThreshold(tile.clusterIdx, radius);
            for (std::size_t f = tile.beginFlat; f < tile.endFlat; ++f) {
                if (ctx.isPrunedByFullAnnulus(f, tileDcFull, fullThresh)) {
                    continue;
                }
                if (ctx.isPrunedByPivots(f, fPivThresh, dPivThresh)) {
                    continue;
                }
                ++localEvals;
                double d = 0.0;
                if (!ctx.evalIfContender(f, radius, boundSqFloat, d)) {
                    continue;
                }
                if (d <= radius) {
                    localMatches.push_back(Candidate{d, flatIds[f]});
                }
            }
        }

        slots[wIdx].distEvals = localEvals;
    });

    std::size_t totalMatches = 0;
    for (const auto& s : slots) {
        outStats.distanceEvaluations += s.distEvals;
        totalMatches += s.matches.size();
    }

    std::vector<Candidate> merged;
    merged.reserve(totalMatches);
    for (auto& s : slots) {
        merged.insert(merged.end(), s.matches.begin(), s.matches.end());
    }
    std::sort(merged.begin(), merged.end());

    std::vector<MetricObject> result;
    result.reserve(merged.size());
    for (const auto& m : merged) {
        result.push_back(mGrid_.getMetricObjectById(m.id, m.dist));
    }
    return result;
}
