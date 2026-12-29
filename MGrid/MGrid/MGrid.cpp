#include "MGrid.h"
#include "../Pivot/PivotIncrementalSelection.h"
#include <algorithm>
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

double MGrid::computeDistanceToFlatObject(const std::vector<double>& query,
                                          std::size_t flatIdx) const {
    if (flatIdx >= activeCount_) {
        throw std::out_of_range("flatIdx out of range in computeDistanceToFlatObject");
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
            const float* src = flatFloatDataPtr() + flatIdx * dim_;
            for (std::size_t d = 0; d < dim_; ++d) {
                feats[d] = static_cast<double>(src[d]);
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
    std::uint64_t seed) {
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

    // Step 3: Parallel flat float32 K-means in k-D pseudo-grid space (default) or raw D-D float space
    const std::size_t clusterDim = usePseudoGrid ? static_cast<std::size_t>(k) : dim;
    std::vector<float> gridCoordsFloat;
    if (usePseudoGrid) {
        gridCoordsFloat.resize(count * clusterDim);
        for (std::size_t i = 0; i < count * clusterDim; ++i) {
            gridCoordsFloat[i] = static_cast<float>(rawRingIds[i]);
        }
    }
    const float* clusterDataPtr = usePseudoGrid ? gridCoordsFloat.data() : data;

    std::vector<float> centroids(static_cast<std::size_t>(effClusters) * clusterDim, 0.0f);
    // Without-replacement initial centroid sampling
    {
        std::unordered_map<std::size_t, std::size_t> swapped;
        swapped.reserve(static_cast<std::size_t>(effClusters) * 2);
        for (int c = 0; c < effClusters; ++c) {
            std::uniform_int_distribution<std::size_t> dist(static_cast<std::size_t>(c), count - 1);
            const std::size_t j = dist(rng);
            const std::size_t idxC = static_cast<std::size_t>(c);
            const std::size_t valC = swapped.count(idxC) ? swapped[idxC] : idxC;
            const std::size_t valJ = swapped.count(j) ? swapped[j] : j;
            swapped[j] = valC;

            float* dst = &centroids[static_cast<std::size_t>(c) * clusterDim];
            const float* src = clusterDataPtr + valJ * clusterDim;
            std::copy(src, src + clusterDim, dst);
        }
    }

    std::vector<int> assignments(count, -1);
    const std::size_t kmThreads = (count >= 4096u) ? std::min(buildThreads, count) : 1u;
    std::vector<std::vector<double>> threadSums(
        kmThreads, std::vector<double>(static_cast<std::size_t>(effClusters) * clusterDim, 0.0));
    std::vector<std::vector<std::size_t>> threadCounts(
        kmThreads, std::vector<std::size_t>(static_cast<std::size_t>(effClusters), 0u));
    std::vector<std::size_t> threadChanged(kmThreads, 0u);
    std::vector<std::size_t> threadFarthestObj(kmThreads, 0u);
    std::vector<float> threadFarthestDistSq(kmThreads, -1.0f);

    std::vector<double> sums(static_cast<std::size_t>(effClusters) * clusterDim, 0.0);
    std::vector<std::size_t> counts(static_cast<std::size_t>(effClusters), 0u);
    const int maxIters = std::max(1, kMeansMaxIters);

    for (int iter = 0; iter < maxIters; ++iter) {
        std::vector<std::thread> workers;
        workers.reserve(kmThreads);
        for (std::size_t t = 0; t < kmThreads; ++t) {
            const std::size_t begin = (count * t) / kmThreads;
            const std::size_t end = (count * (t + 1)) / kmThreads;
            workers.emplace_back([&, t, begin, end]() {
                auto& lSums = threadSums[t];
                auto& lCounts = threadCounts[t];
                std::fill(lSums.begin(), lSums.end(), 0.0);
                std::fill(lCounts.begin(), lCounts.end(), 0u);
                std::size_t lChanged = 0;
                std::size_t lFarObj = begin;
                float lFarDistSq = -1.0f;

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

                    double* acc = &lSums[static_cast<std::size_t>(bestC) * clusterDim];
                    for (std::size_t d = 0; d < clusterDim; ++d) {
                        acc[d] += static_cast<double>(objVec[d]);
                    }
                    if (bestDistSq > lFarDistSq) {
                        lFarDistSq = bestDistSq;
                        lFarObj = i;
                    }
                    if (assignments[i] != bestC) {
                        assignments[i] = bestC;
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
                const float* src = clusterDataPtr + farthestObj * clusterDim;
                std::copy(src, src + clusterDim, cent);
                farthestObj = (farthestObj + 1) % count;
            }
        }

        if (changed == 0 || (iter >= 5 && changed * 10000u < count)) {
            break;
        }
    }
    std::vector<float>().swap(gridCoordsFloat);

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
    grid.idToFlatIdx_.resize(count, -1);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t c = static_cast<std::size_t>(assignments[i]);
        const std::size_t flatPos = writeCursor[c]++;
        grid.flatObjectIds_[flatPos] = static_cast<int>(i);
        grid.idToFlatIdx_[i] = static_cast<int>(flatPos);
    }
    std::vector<int>().swap(assignments);

    // Step 5: Populate Level-2 cluster metadata + compact float32 flatPivotDistsFloat_
    grid.clusters.clear();
    grid.clusters.reserve(static_cast<std::size_t>(effClusters));
    grid.flatPivotDists_.clear();
    grid.flatPivotDistsFloat_.resize(count * static_cast<std::size_t>(k));

    for (int c = 0; c < effClusters; ++c) {
        const std::size_t begin = clusterOffsets[static_cast<std::size_t>(c)];
        const std::size_t end = clusterOffsets[static_cast<std::size_t>(c + 1)];
        if (begin == end) {
            continue;
        }

        Cluster cluster;
        cluster.flatOffset = begin;
        cluster.flatCount = end - begin;
        cluster.isPseudoGridClustered = usePseudoGrid;
        cluster.isPruned = false;
        cluster.gridMean.assign(static_cast<std::size_t>(k), 0.0);
        if (!usePseudoGrid) {
            cluster.mean.assign(dim, 0.0);
        }
        cluster.ringBoundsFlat.assign(static_cast<std::size_t>(k), {effRings, 1});
        cluster.distBoundsFlat.assign(
            static_cast<std::size_t>(k),
            {std::numeric_limits<double>::max(), -std::numeric_limits<double>::max()});

        for (std::size_t flatPos = begin; flatPos < end; ++flatPos) {
            const std::size_t origId = static_cast<std::size_t>(grid.flatObjectIds_[flatPos]);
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

            if (!usePseudoGrid) {
                const float* srcFeat = data + origId * dim;
                for (std::size_t d = 0; d < dim; ++d) {
                    cluster.mean[d] += static_cast<double>(srcFeat[d]);
                }
            }
        }

        const double invCnt = 1.0 / static_cast<double>(cluster.flatCount);
        for (int p = 0; p < k; ++p) {
            const std::size_t pu = static_cast<std::size_t>(p);
            cluster.gridMean[pu] *= invCnt;
            cluster.pivotToRingResidingOfCluster[p] = cluster.ringBoundsFlat[pu];
            cluster.pivotDistanceBounds[p] = cluster.distBoundsFlat[pu];
        }
        if (!usePseudoGrid) {
            for (std::size_t d = 0; d < dim; ++d) {
                cluster.mean[d] *= invCnt;
            }
            cluster.centroid = cluster.mean;
        } else {
            cluster.centroid = cluster.gridMean;
        }

        grid.clusters.push_back(std::move(cluster));
    }

    // Release temporary raw pivot & ring arrays before packing Level-3 features
    std::vector<float>().swap(rawPivotDists);
    std::vector<int>().swap(rawRingIds);

    // Step 6: Pack Level-3 cluster-contiguous float32 storage (RAM or POSIX mmap on disk)
    const std::size_t totalFloats = count * dim;
    if (mmapLevel3Path.empty()) {
        grid.flatFeaturesFloat_.resize(totalFloats);
        for (std::size_t flatPos = 0; flatPos < count; ++flatPos) {
            const std::size_t origId = static_cast<std::size_t>(grid.flatObjectIds_[flatPos]);
            const float* src = data + origId * dim;
            float* dst = &grid.flatFeaturesFloat_[flatPos * dim];
            std::copy(src, src + dim, dst);
        }
    } else {
        std::ofstream out(mmapLevel3Path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to create mmap Level-3 file: " + mmapLevel3Path);
        }
        constexpr std::size_t kRowsPerFlush = 4096u;
        std::vector<float> buf(std::min(count, kRowsPerFlush) * dim);
        std::size_t bufferedRows = 0;
        for (std::size_t flatPos = 0; flatPos < count; ++flatPos) {
            const std::size_t origId = static_cast<std::size_t>(grid.flatObjectIds_[flatPos]);
            const float* src = data + origId * dim;
            std::copy(src, src + dim, &buf[bufferedRows * dim]);
            ++bufferedRows;
            if (bufferedRows == kRowsPerFlush || flatPos + 1 == count) {
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(bufferedRows * dim * sizeof(float)));
                bufferedRows = 0;
            }
        }
        out.close();
        if (!out) {
            throw std::runtime_error("Failed while writing mmap Level-3 file: " + mmapLevel3Path);
        }
        grid.mmapRegion_ = mapFloatFileReadOnly(mmapLevel3Path, totalFloats);
    }

    return grid;
}
