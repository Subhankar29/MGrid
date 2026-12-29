#include "Cluster.h"
#include "../Pivot/PivotIncrementalSelection.h"
#include <algorithm>
#include <cfloat>
#include <limits>
#include <numeric>
#include <random>

namespace {

double squaredEuclidean(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    const std::size_t dim = std::min(a.size(), b.size());
    const double* pa = a.data();
    const double* pb = b.data();
    double sum = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        const double diff = pa[d] - pb[d];
        sum += diff * diff;
    }
    return sum;
}

std::vector<double> computeSubsetMean(
    const std::vector<std::vector<double>>& data,
    const std::vector<int>& indices,
    const std::vector<double>& fallback) {
    if (indices.empty()) {
        return fallback;
    }

    const std::size_t dim = data[static_cast<std::size_t>(indices[0])].size();
    for (int idx : indices) {
        if (data[static_cast<std::size_t>(idx)].size() != dim) {
            return data[static_cast<std::size_t>(indices[0])];
        }
    }

    std::vector<double> meanVec(dim, 0.0);
    for (int idx : indices) {
        const auto& pt = data[static_cast<std::size_t>(idx)];
        for (std::size_t d = 0; d < dim; ++d) {
            meanVec[d] += pt[d];
        }
    }

    const double invCount = 1.0 / static_cast<double>(indices.size());
    for (std::size_t d = 0; d < dim; ++d) {
        meanVec[d] *= invCount;
    }
    return meanVec;
}

} // namespace

std::map<int, std::vector<int>> Cluster::getMetaData() const {
    std::map<int, std::vector<int>> result;
    for (const auto& kv : pivotToRingResidingOfCluster) {
        result[kv.first] = {kv.second.first, kv.second.second};
    }
    return result;
}

const std::vector<double>& Cluster::getMean() const noexcept {
    return mean;
}

const std::vector<double>& Cluster::getGridMean() const noexcept {
    return gridMean;
}

std::vector<Cluster> Cluster::clusterData(
    const std::vector<std::vector<double>>& data,
    int k,
    int maxIterations) {
    if (data.empty() || k <= 0) {
        return {};
    }

    const std::vector<std::vector<double>> centroids = getCentroids(data, k, maxIterations);
    if (centroids.empty()) {
        return {};
    }

    std::vector<Cluster> clusters(centroids.size());

    for (std::size_t i = 0; i < data.size(); ++i) {
        double minSqDist = std::numeric_limits<double>::max();
        std::size_t assignedClusterIndex = 0;
        for (std::size_t c = 0; c < centroids.size(); ++c) {
            const double sqDist = squaredEuclidean(data[i], centroids[c]);
            if (sqDist < minSqDist) {
                minSqDist = sqDist;
                assignedClusterIndex = c;
            }
        }
        clusters[assignedClusterIndex].listOfIndexes.push_back(static_cast<int>(i));
    }

    for (std::size_t c = 0; c < clusters.size(); ++c) {
        clusters[c].mean = computeSubsetMean(data, clusters[c].listOfIndexes, centroids[c]);
        clusters[c].centroid = clusters[c].mean;
        clusters[c].isPseudoGridClustered = false;
        clusters[c].isPruned = false;
    }

    return clusters;
}

std::vector<Cluster> Cluster::clusterDataOnGrid(
    const std::vector<std::vector<double>>& rawData,
    const std::vector<std::vector<double>>& gridCoords,
    int k,
    int maxIterations) {
    if (rawData.empty() || gridCoords.size() != rawData.size() || k <= 0) {
        return {};
    }

    const std::vector<std::vector<double>> gridCentroids = getCentroids(gridCoords, k, maxIterations);
    if (gridCentroids.empty()) {
        return {};
    }

    std::vector<Cluster> clusters(gridCentroids.size());

    for (std::size_t i = 0; i < gridCoords.size(); ++i) {
        double minSqDist = std::numeric_limits<double>::max();
        std::size_t assignedClusterIndex = 0;
        for (std::size_t c = 0; c < gridCentroids.size(); ++c) {
            const double sqDist = squaredEuclidean(gridCoords[i], gridCentroids[c]);
            if (sqDist < minSqDist) {
                minSqDist = sqDist;
                assignedClusterIndex = c;
            }
        }
        clusters[assignedClusterIndex].listOfIndexes.push_back(static_cast<int>(i));
    }

    for (std::size_t c = 0; c < clusters.size(); ++c) {
        clusters[c].gridMean =
            computeSubsetMean(gridCoords, clusters[c].listOfIndexes, gridCentroids[c]);
        clusters[c].centroid = clusters[c].gridMean;
        clusters[c].mean = computeSubsetMean(
            rawData,
            clusters[c].listOfIndexes,
            rawData[0]);
        clusters[c].isPseudoGridClustered = true;
        clusters[c].isPruned = false;
    }

    return clusters;
}

std::vector<std::vector<double>> Cluster::getCentroids(
    const std::vector<std::vector<double>>& data,
    int k,
    int maxIterations) {
    if (data.empty() || k <= 0) {
        return {};
    }

    const std::size_t n = data.size();
    const std::size_t dim = data[0].size();
    const std::size_t effK = std::min<std::size_t>(static_cast<std::size_t>(k), n);
    const int effIters = std::max(1, maxIterations);

    std::random_device rd;
    std::mt19937_64 gen((static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()));

    // Sample initial centroids WITHOUT replacement, prioritizing unique coordinate vectors first.
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), gen);

    std::vector<std::vector<double>> centroids;
    centroids.reserve(effK);
    std::vector<bool> pickedIndex(n, false);

    for (std::size_t idx : perm) {
        bool duplicateCoords = false;
        for (const auto& existing : centroids) {
            if (data[idx] == existing) {
                duplicateCoords = true;
                break;
            }
        }
        if (!duplicateCoords) {
            centroids.push_back(data[idx]);
            pickedIndex[idx] = true;
            if (centroids.size() == effK) {
                break;
            }
        }
    }

    // If dataset has fewer than effK unique vectors, fill remaining slots with distinct indices.
    if (centroids.size() < effK) {
        for (std::size_t idx : perm) {
            if (!pickedIndex[idx]) {
                centroids.push_back(data[idx]);
                pickedIndex[idx] = true;
                if (centroids.size() == effK) {
                    break;
                }
            }
        }
    }

    bool stable = false;
    std::vector<std::size_t> assignment(n, effK);
    std::vector<double> pointSqError(n, 0.0);
    int iterations = 0;

    while (!stable && iterations < effIters) {
        stable = true;
        ++iterations;

        for (std::size_t i = 0; i < n; ++i) {
            double minDist = std::numeric_limits<double>::max();
            std::size_t minIndex = 0;

            for (std::size_t j = 0; j < effK; ++j) {
                const double dist = squaredEuclidean(data[i], centroids[j]);
                if (dist < minDist) {
                    minDist = dist;
                    minIndex = j;
                }
            }

            pointSqError[i] = minDist;
            if (assignment[i] != minIndex) {
                stable = false;
                assignment[i] = minIndex;
            }
        }

        std::vector<std::vector<double>> sums(effK, std::vector<double>(dim, 0.0));
        std::vector<std::size_t> counts(effK, 0);

        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t clusterIdx = assignment[i];
            ++counts[clusterIdx];
            for (std::size_t d = 0; d < dim; ++d) {
                sums[clusterIdx][d] += data[i][d];
            }
        }

        for (std::size_t j = 0; j < effK; ++j) {
            if (counts[j] > 0) {
                const double invCount = 1.0 / static_cast<double>(counts[j]);
                for (std::size_t d = 0; d < dim; ++d) {
                    centroids[j][d] = sums[j][d] * invCount;
                }
            } else {
                // Re-seed empty cluster to highest-error point instead of synthetic (0,...,0).
                auto maxIt = std::max_element(pointSqError.begin(), pointSqError.end());
                if (maxIt != pointSqError.end() && *maxIt > 0.0) {
                    const std::size_t farthestIdx =
                        static_cast<std::size_t>(std::distance(pointSqError.begin(), maxIt));
                    centroids[j] = data[farthestIdx];
                    *maxIt = 0.0;
                    stable = false;
                }
            }
        }
    }

    return centroids;
}
