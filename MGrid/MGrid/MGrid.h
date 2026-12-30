#ifndef MGRID_MGRID_H
#define MGRID_MGRID_H

#include "../../MetricStructs/MetricObject.h"
#include "../Cluster/Cluster.h"
#include "../Pivot/Pivot.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct Ring {
    double minDist = 0.0;
    double maxDist = 0.0;
};

struct MGridMMapRegion;

class MGrid {
private:
    std::vector<std::vector<double>> metricObjects;
    std::vector<Cluster> clusters;
    std::map<int, std::vector<Ring>> mapOfPivotsToIndexRings;
    std::map<int, std::map<int, std::pair<double, double>>> mapOfPivotToListOfMinMaxDistancesToRings;
    std::vector<std::vector<Ring>> ringsFlat_;

    std::vector<std::vector<double>> pivots;
    std::vector<Pivot> pivotObjects_;
    std::vector<int> pivotDatasetIds_;
    std::map<int, std::map<int, std::vector<int>>> mapOfPivotIndexToMapOfRingsToDataIndexes;

    // Active object & slot tracking for O(1) lookup and ICDE 2005 Sec. 2.3 dynamic updates
    std::vector<MetricObject> objects_;
    std::vector<std::uint8_t> slotActive_;
    std::vector<std::vector<int>> slotRingIds_;
    std::vector<std::vector<double>> slotGridCoords_;
    std::vector<double> slotPivotDists_;
    std::vector<int> slotClusterIdx_;
    std::unordered_map<int, int> idToSlot_;

    // Contiguous Level-3 cluster-ordered arrays for SIMD / multi-threaded query execution
    std::vector<double> flatFeatures_;
    std::vector<float> flatFeaturesFloat_;
    std::shared_ptr<MGridMMapRegion> mmapRegion_;
    std::vector<int> idToFlatIdx_;
    std::vector<double> flatPivotDists_;
    std::vector<float> flatPivotDistsFloat_;
    std::vector<int> flatObjectIds_;
    std::vector<int> flatSlotIndices_;
    bool compactFloatMode_ = false;
    double epsScale_ = 0.0;

    // Exact orthogonal PCA rotation & cache-optimal Split-Head/Tail early-exit layout (L2)
    bool pcaEnabled_ = false;
    bool useBallPruning_ = false;
    std::size_t pcaHeadDim_ = 0;
    std::size_t pcaTailDim_ = 0;
    std::vector<double> pcaMean_;      // dim_ sample mean for centered orthogonal rotation Q(x - mu)
    std::vector<double> pcaBasis_;     // dim_ x dim_ row-major orthogonal matrix Q (Q^T Q = I)
    std::vector<float> pcaBasisFloat_; // float32 copy of Q
    std::vector<float> flatHeadFloat_; // activeCount_ x pcaHeadDim_ contiguous head coords
    std::vector<float> flatTailFloat_; // activeCount_ x pcaTailDim_ (RAM mode)
    std::vector<float> flatCenterDistFloat_; // activeCount_ d(x, cluster.meanFloat) in full D dims
    std::vector<float> flatHeadCenterDistFloat_; // activeCount_ sorted-per-cluster d_H(x'_H, cluster.meanFloat_H)
    std::shared_ptr<MGridMMapRegion> mmapTailRegion_; // optional POSIX mmap for tail coords

    const float* flatFloatDataPtr() const noexcept;
    const float* flatTailFloatDataPtr() const noexcept;

    int numberOfPivots = 0;
    int numberOfRings = 0;
    int requestedClusters_ = 0;
    std::size_t dim_ = 0;
    bool uniformDim_ = true;
    std::size_t activeCount_ = 0;
    int nextAutoId_ = 0;

    MetricType metricType_ = MetricType::L2;
    MetricDistanceFn customDist_ = nullptr;
    bool usePseudoGrid_ = true;

    void buildIndex(int requestedPivots, int requestedRings, int requestedClusters);
    void syncPivotObjects();
    void recomputeSingleClusterState(std::size_t clusterIdx);
    void rebuildFlatLayout();
    int determineRingForDistance(int pivotIdx, double dist) const noexcept;

public:
    MGrid() = default;

    // Primary ICDE 2005 constructor (no query executed inside constructor)
    MGrid(const std::vector<std::vector<double>>& metricObjects,
          int numberOfPivots,
          int numberOfRings,
          int numberOfClusters,
          MetricType metricType = MetricType::L2,
          MetricDistanceFn customDist = nullptr,
          bool usePseudoGrid = true);

    // Legacy 5-argument constructor preserved with bounds check on queryIndex
    explicit MGrid(const std::vector<std::vector<double>>& metricObject,
                   int numberOfPivots,
                   int numberOfRings,
                   int queryIndex,
                   int numberOfClusters);

    // Memory-compact float32 / optional POSIX mmap Level-3 builder for large datasets (100k-10M+ vectors)
    static MGrid buildFromFlatFloat(
        const float* data,
        std::size_t count,
        std::size_t dim,
        int numberOfPivots,
        int numberOfRings,
        int numberOfClusters,
        MetricType metricType = MetricType::L2,
        bool usePseudoGrid = true,
        const std::string& mmapLevel3Path = "",
        int kMeansMaxIters = 25,
        std::uint64_t seed = 42,
        bool enablePcaEarlyExit = false,
        bool enableBallPruning = false,
        std::size_t pcaHeadDim = 32);

    // Release redundant construction/double buffers and switch Level-3 to float32 (or disk mmap)
    void compactToFloat32(const std::string& mmapLevel3Path = "");

    bool isCompactFloatMode() const noexcept { return compactFloatMode_; }
    bool isMMapBacked() const noexcept { return mmapRegion_ != nullptr || mmapTailRegion_ != nullptr; }
    bool hasPcaEarlyExit() const noexcept { return pcaEnabled_; }
    bool usesBallPruning() const noexcept { return useBallPruning_; }
    std::size_t getPcaHeadDim() const noexcept { return pcaHeadDim_; }
    std::size_t getPcaTailDim() const noexcept { return pcaTailDim_; }
    std::size_t estimatedMemoryBytes() const noexcept;

    virtual ~MGrid() = default;

    // Legacy & copy getters (const-qualified so both const and non-const callers work)
    virtual std::vector<Cluster> getCluster() const;
    std::map<int, std::vector<Ring>> getRingsForPivot() const;
    virtual std::vector<std::vector<double>> getPivots() const;

    // Zero-copy const reference getters for MGridQuery & tests
    const std::vector<Cluster>& getClustersRef() const noexcept { return clusters; }
    const std::vector<std::vector<double>>& getPivotsRef() const noexcept { return pivots; }
    const std::vector<Pivot>& getPivotObjects() const noexcept { return pivotObjects_; }
    const std::vector<int>& getPivotDatasetIds() const noexcept { return pivotDatasetIds_; }
    const std::vector<std::vector<double>>& getDataRef() const noexcept { return metricObjects; }
    const std::map<int, std::vector<Ring>>& getRingsForPivotRef() const noexcept {
        return mapOfPivotsToIndexRings;
    }
    const std::map<int, std::map<int, std::pair<double, double>>>&
    getPivotRingDistanceMap() const noexcept {
        return mapOfPivotToListOfMinMaxDistancesToRings;
    }
    const std::vector<std::vector<Ring>>& getRingsFlat() const noexcept { return ringsFlat_; }

    // Contiguous Level-3 data & precomputed object-to-pivot distances (activeCount * k)
    const std::vector<double>& getFlatFeatures() const noexcept { return flatFeatures_; }
    const float* getFlatFeaturesFloatPtr() const noexcept { return flatFloatDataPtr(); }
    const float* getFlatHeadFloatPtr() const noexcept { return flatHeadFloat_.data(); }
    const float* getFlatTailFloatPtr() const noexcept { return flatTailFloatDataPtr(); }
    const std::vector<double>& getFlatPivotDistances() const noexcept { return flatPivotDists_; }
    const std::vector<float>& getFlatPivotDistancesFloat() const noexcept { return flatPivotDistsFloat_; }
    const std::vector<float>& getFlatCenterDistancesFloat() const noexcept { return flatCenterDistFloat_; }
    const std::vector<float>& getFlatHeadCenterDistancesFloat() const noexcept { return flatHeadCenterDistFloat_; }
    const std::vector<double>& getPcaMean() const noexcept { return pcaMean_; }
    const std::vector<double>& getPcaBasisDouble() const noexcept { return pcaBasis_; }
    const std::vector<float>& getPcaBasisFloat() const noexcept { return pcaBasisFloat_; }
    const std::vector<int>& getFlatObjectIds() const noexcept { return flatObjectIds_; }
    const std::vector<int>& getFlatSlotIndices() const noexcept { return flatSlotIndices_; }
    double getPruningEpsScale() const noexcept { return epsScale_; }

    // Exact orthogonal PCA query rotation & exact rotated-space distance evaluation
    std::vector<double> rotateQueryDouble(const std::vector<double>& query) const;
    std::vector<float> rotateQueryFloat(const std::vector<double>& query) const;
    double computeExactDistanceRotatedDouble(const std::vector<double>& rotatedQuery,
                                             std::size_t flatIdx) const;

    const std::vector<double>& getFeaturesByFlatIndex(std::size_t flatIdx) const;
    MetricObject getMetricObjectByFlatIndex(std::size_t flatIdx, double dist = 0.0) const;
    MetricObject getMetricObjectById(int id, double dist = 0.0) const;
    bool hasObjectId(int id) const noexcept;
    std::vector<MetricObject> getActiveObjects() const;

    int getNumberOfPivots() const noexcept { return numberOfPivots; }
    int getNumberOfRings() const noexcept { return numberOfRings; }
    std::size_t getDimension() const noexcept { return dim_; }
    bool hasUniformDimension() const noexcept { return uniformDim_; }
    std::size_t getActiveObjectCount() const noexcept { return activeCount_; }
    MetricType getMetricType() const noexcept { return metricType_; }
    const MetricDistanceFn& getCustomDistanceFn() const noexcept { return customDist_; }
    bool usesPseudoGrid() const noexcept { return usePseudoGrid_; }

    // Distance, pseudo-grid cell & lock-free O(k) pruning helpers for sequential/parallel search
    double computeDistance(const std::vector<double>& a, const std::vector<double>& b) const;
    double computeDistanceToFlatObject(const std::vector<double>& query, std::size_t flatIdx) const;
    double computePruningEpsilon(double d_pq, double radius) const noexcept;
    std::vector<double> computeQueryPivotDistances(const std::vector<double>& query) const;
    std::vector<double> computeGridCell(const std::vector<double>& pivotDistances) const;
    double computeClusterOrderDistance(
        const Cluster& cluster,
        const std::vector<double>& query,
        const std::vector<double>& qCell) const;
    bool canPruneCluster(
        const Cluster& cluster,
        const std::vector<double>& queryPivotDists,
        double radius) const noexcept;

    // Dynamic updates per ICDE 2005 Sec. 2.3 & Fig. 7
    int insert(const MetricObject& metricObject);
    bool deleteObject(const MetricObject& metricObject);

    // Instance NN search convenience methods
    int nnSearch(const std::vector<double>& queryObject,
                 std::size_t* distanceEvaluations = nullptr,
                 std::size_t* clustersVisited = nullptr) const;
    MetricObject nnSearchObject(const std::vector<double>& queryObject,
                                std::size_t* distanceEvaluations = nullptr,
                                std::size_t* clustersVisited = nullptr) const;

    // Static / Step-1 construction & search algorithms (fixed & const-ref optimized)
    static std::map<int, std::map<int, std::vector<int>>> creatRings(
        const std::vector<std::vector<double>>& metricObjects,
        const std::vector<std::vector<double>>& pivots,
        int numberOfRings,
        const MetricDistanceFn& distFn = nullptr);

    static std::map<int, std::map<int, std::pair<double, double>>>
    getMapOfPivotToListOfMinMaxDistancesToRings(
        const std::map<int, std::map<int, std::vector<int>>>&
            mapOfPivotIndexToMapOfRingsToDataIndexes,
        const std::vector<std::vector<double>>& data,
        const std::vector<std::vector<double>>& pivots,
        const MetricDistanceFn& distFn = nullptr);

    static void getMetaDataCluster(
        const std::vector<std::vector<double>>& data,
        std::vector<Cluster>* clusters,
        const std::map<int, std::map<int, std::pair<double, double>>>*
            mapOfPivotToListOfMinMaxDistancesToRings,
        const std::vector<std::vector<double>>& pivots,
        const std::map<int, std::map<int, std::vector<int>>>*
            mapOfPivotIndexToMapOfRingsToDataIndexes = nullptr,
        const MetricDistanceFn& distFn = nullptr);

    static int visitCluster(
        const std::vector<std::vector<double>>& data,
        const std::vector<double>& queryObject,
        const Cluster& cluster,
        double* currentNearestNeighbourDistance,
        const MetricDistanceFn& distFn = nullptr);

    static int nnSearchAlgorithm(
        const std::vector<std::vector<double>>& pivots,
        const std::map<int, std::map<int, std::pair<double, double>>>*
            mapOfPivotToListOfMinMaxDistancesToRings,
        const std::vector<double>& queryObject,
        const std::vector<std::vector<double>>& data,
        const std::vector<Cluster>& clusters,
        const MetricDistanceFn& distFn = nullptr);

    static void pruneClusters(
        const std::vector<double>& queryObject,
        double radius,
        std::vector<Cluster>* activeClusters,
        const std::map<int, std::map<int, std::pair<double, double>>>&
            mapOfPivotToListOfMinMaxDistancesToRings,
        const std::vector<std::vector<double>>& pivots,
        const MetricDistanceFn& distFn = nullptr);
};

#endif // MGRID_MGRID_H
