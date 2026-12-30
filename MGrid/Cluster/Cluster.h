#ifndef MGRID_CLUSTER_H
#define MGRID_CLUSTER_H

#include "../../MetricStructs/MetricObject.h"
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

class Cluster {
public:
    std::vector<int> listOfIndexes;
    std::vector<double> mean;
    std::vector<float> meanFloat;
    std::vector<double> gridMean;
    std::vector<double> centroid;
    std::vector<std::vector<double>> points;

    // Level-2 metadata maps (pivotIndex -> [startRingId, endRingId] and [minPivotDist, maxPivotDist])
    std::map<int, std::pair<int, int>> pivotToRingResidingOfCluster;
    std::map<int, std::pair<double, double>> pivotDistanceBounds;

    // Contiguous cache-friendly Level-2 arrays indexed by [0 .. numberOfPivots - 1]
    std::vector<std::pair<int, int>> ringBoundsFlat;
    std::vector<std::pair<double, double>> distBoundsFlat;

    // Contiguous Level-3 slice [flatOffset, flatOffset + flatCount) inside MGrid's flat arrays
    std::size_t flatOffset = 0;
    std::size_t flatCount = 0;

    // Exact metric annulus bounds [minCenterDist, coveringRadius] = [min, max]_{s in C} d(s, meanFloat)
    double minCenterDist = 0.0;
    double coveringRadius = -1.0;

    // Exact PCA-head subspace annulus bounds [minHeadCenterDist, headCoveringRadius]
    double minHeadCenterDist = 0.0;
    double headCoveringRadius = -1.0;

    bool isPseudoGridClustered = false;
    bool isPruned = false;

public:
    std::map<int, std::vector<int>> getMetaData() const;
    const std::vector<double>& getMean() const noexcept;
    const std::vector<double>& getGridMean() const noexcept;

    static std::vector<Cluster> clusterData(
        const std::vector<std::vector<double>>& data,
        int k,
        int maxIterations);

    static std::vector<Cluster> clusterDataOnGrid(
        const std::vector<std::vector<double>>& rawData,
        const std::vector<std::vector<double>>& gridCoords,
        int k,
        int maxIterations);

    static std::vector<std::vector<double>> getCentroids(
        const std::vector<std::vector<double>>& data,
        int k,
        int maxIterations);
};

#endif // MGRID_CLUSTER_H
