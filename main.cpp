#include "GenerateData/DataSetGenerator.h"
#include "MGrid/MGrid/MGrid.h"
#include "Query/MGridQuery.h"
#include "Query/Query.h"
#include "Query/QueryParameter.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

int main() {
    const int numObjects = 2000;
    const int dimension = 32;
    const int numberOfPivots = 4;
    const int numberOfRings = 10;
    const int numberOfClusters = 40;

    DataSetGenerator dataSetGenerator(numObjects, dimension, 42u);
    std::vector<std::vector<double>> dataset =
        dataSetGenerator.generatePaperBenchmarkData(numberOfClusters, 0.15, 0.02);

    const auto buildStart = std::chrono::steady_clock::now();
    MGrid mGrid(dataset,
                numberOfPivots,
                numberOfRings,
                numberOfClusters,
                MetricType::L2,
                nullptr,
                true);
    const auto buildEnd = std::chrono::steady_clock::now();
    const double buildMs =
        std::chrono::duration<double, std::milli>(buildEnd - buildStart).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Built M-Grid index (" << mGrid.getActiveObjectCount() << " objects, dim="
              << mGrid.getDimension() << ", pivots=" << mGrid.getNumberOfPivots()
              << ", rings=" << mGrid.getNumberOfRings()
              << ", clusters=" << mGrid.getClustersRef().size() << ") in " << buildMs << " ms\n";

    std::unique_ptr<MGridQuery> mGridQuery = std::make_unique<MGridQuery>(mGrid);
    Query* queryEngine = mGridQuery.get();

    // Out-of-dataset query slightly perturbed from dataset[100]
    std::vector<double> qVec = dataset[100];
    for (double& v : qVec) {
        v += 0.005;
    }
    const MetricObject queryObj(-1, qVec);

    // 1. Sequential vs. Two-Phase Parallel 1-NN Search
    QueryStats seqStats{};
    const auto seqNN = mGridQuery->searchWithStats(
        QueryParameter::nn(queryObj, false, false), &seqStats);

    QueryStats parStats{};
    const auto parNN = mGridQuery->searchWithStats(
        QueryParameter::nn(queryObj, true, true), &parStats);

    if (!seqNN.empty() && !parNN.empty()) {
        std::cout << "[Sequential 1-NN] id=" << seqNN[0].id
                  << " dist=" << seqNN[0].distance
                  << " clustersVisited=" << seqStats.clustersVisited << "/"
                  << seqStats.clustersTotal
                  << " distEvals=" << seqStats.distanceEvaluations << "/" << numObjects
                  << " time=" << seqStats.elapsedMicros << " us\n";

        std::cout << "[Parallel   1-NN] id=" << parNN[0].id
                  << " dist=" << parNN[0].distance
                  << " clustersVisited=" << parStats.clustersVisited << "/"
                  << parStats.clustersTotal
                  << " distEvals=" << parStats.distanceEvaluations << "/" << numObjects
                  << " time=" << parStats.elapsedMicros << " us\n";
    }

    // 2. K-NN Search (K = 5)
    QueryStats knnStats{};
    const auto knnRes = mGridQuery->searchWithStats(
        QueryParameter::knn(queryObj, 5, true, true), &knnStats);
    std::cout << "[5-NN Search] returned " << knnRes.size()
              << " neighbors (closest id=" << (knnRes.empty() ? -1 : knnRes.front().id)
              << ", 5th dist=" << (knnRes.empty() ? 0.0 : knnRes.back().distance)
              << ", distEvals=" << knnStats.distanceEvaluations << ")\n";

    // 3. Range Search
    const double searchRadius = knnRes.empty() ? 0.25 : knnRes.back().distance;
    QueryStats rangeStats{};
    const auto rangeRes = mGridQuery->searchWithStats(
        QueryParameter::range(queryObj, searchRadius, true, true), &rangeStats);
    std::cout << "[Range Search r=" << searchRadius << "] matched " << rangeRes.size()
              << " objects (clustersPruned=" << rangeStats.clustersPruned << "/"
              << rangeStats.clustersTotal << ")\n";

    // 4. Dynamic Insert & Delete through polymorphic Query interface
    std::vector<double> closerVec = qVec;
    closerVec[0] += 1e-4;
    const MetricObject insertedObj(9999, closerVec);
    queryEngine->insert(insertedObj);

    const auto afterInsertNN = queryEngine->search(QueryParameter::nn(queryObj));
    std::cout << "[After Insert] 1-NN id="
              << (afterInsertNN.empty() ? -1 : afterInsertNN[0].id)
              << " dist=" << (afterInsertNN.empty() ? -1.0 : afterInsertNN[0].distance) << "\n";

    queryEngine->deleteObject(insertedObj);
    const auto afterDeleteNN = queryEngine->search(QueryParameter::nn(queryObj));
    std::cout << "[After Delete] 1-NN restored to id="
              << (afterDeleteNN.empty() ? -1 : afterDeleteNN[0].id) << "\n";

    return 0;
}
