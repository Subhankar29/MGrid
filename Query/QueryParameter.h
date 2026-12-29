#ifndef MGRID_QUERYPARAMETER_H
#define MGRID_QUERYPARAMETER_H

#include "../MGrid/Cluster/Cluster.h"
#include "../MGrid/Pivot/Pivot.h"
#include "../MetricStructs/MetricObject.h"
#include <cstddef>
#include <utility>
#include <vector>

enum class QueryMode {
    NN,
    KNN,
    RANGE
};

struct QueryParameter {
    MetricObject queryObject;
    std::vector<Pivot> pivots;
    std::vector<Cluster> clusters;
    double radius = 0.0;
    QueryMode mode = QueryMode::NN;
    int k = 1;
    bool parallel = true;
    bool forceParallel = false;
    std::size_t numThreads = 0;

    QueryParameter() = default;

    // Legacy 4-argument constructor: defaults to QueryMode::RANGE using the supplied radius.
    QueryParameter(MetricObject queryObj,
                   std::vector<Pivot> pivotList,
                   std::vector<Cluster> clusterList,
                   double searchRadius)
        : queryObject(std::move(queryObj)),
          pivots(std::move(pivotList)),
          clusters(std::move(clusterList)),
          radius(searchRadius),
          mode(QueryMode::RANGE),
          k(1),
          parallel(true),
          forceParallel(false),
          numThreads(0) {}

    static QueryParameter nn(MetricObject queryObj,
                             bool parallelExec = true,
                             bool forceParallelExec = false,
                             std::size_t threads = 0) {
        QueryParameter qp;
        qp.queryObject = std::move(queryObj);
        qp.mode = QueryMode::NN;
        qp.k = 1;
        qp.radius = 0.0;
        qp.parallel = parallelExec;
        qp.forceParallel = forceParallelExec;
        qp.numThreads = threads;
        return qp;
    }

    static QueryParameter knn(MetricObject queryObj,
                              int kNeighbors,
                              bool parallelExec = true,
                              bool forceParallelExec = false,
                              std::size_t threads = 0) {
        QueryParameter qp;
        qp.queryObject = std::move(queryObj);
        qp.mode = QueryMode::KNN;
        qp.k = kNeighbors;
        qp.radius = 0.0;
        qp.parallel = parallelExec;
        qp.forceParallel = forceParallelExec;
        qp.numThreads = threads;
        return qp;
    }

    static QueryParameter range(MetricObject queryObj,
                                double searchRadius,
                                bool parallelExec = true,
                                bool forceParallelExec = false,
                                std::size_t threads = 0) {
        QueryParameter qp;
        qp.queryObject = std::move(queryObj);
        qp.mode = QueryMode::RANGE;
        qp.radius = searchRadius;
        qp.k = 0;
        qp.parallel = parallelExec;
        qp.forceParallel = forceParallelExec;
        qp.numThreads = threads;
        return qp;
    }
};

#endif // MGRID_QUERYPARAMETER_H
