#ifndef MGRID_MGRIDQUERY_H
#define MGRID_MGRIDQUERY_H

#include "../MGrid/MGrid/MGrid.h"
#include "../MetricStructs/MetricObject.h"
#include "Query.h"
#include "ThreadPool.h"
#include <cstddef>
#include <shared_mutex>
#include <vector>

struct QueryStats {
    std::size_t clustersTotal = 0;
    std::size_t clustersVisited = 0;
    std::size_t clustersPruned = 0;
    std::size_t distanceEvaluations = 0;
    bool usedParallel = false;
    double elapsedMicros = 0.0;
};

class MGridQuery : public Query {
public:
    explicit MGridQuery(MGrid mGrid, std::size_t numThreads = 0);

    MGridQuery(const MGridQuery&) = delete;
    MGridQuery& operator=(const MGridQuery&) = delete;

    std::vector<MetricObject> search(const QueryParameter& queryParameters) const override;
    std::vector<MetricObject> searchWithStats(const QueryParameter& queryParameters,
                                              QueryStats* stats) const;

    void insert(const MetricObject& metricObject) override;
    int insertWithId(const MetricObject& metricObject);

    void deleteObject(const MetricObject& metricObject) override;
    bool removeObject(const MetricObject& metricObject);

    std::size_t activeObjectCount() const;
    std::size_t threadPoolSize() const noexcept { return pool_.size(); }
    MGrid getMGridSnapshot() const;

private:
    std::vector<MetricObject> executeNNSearch(const QueryParameter& params,
                                              QueryStats& outStats) const;
    std::vector<MetricObject> executeKNNSearch(const QueryParameter& params,
                                               QueryStats& outStats) const;
    std::vector<MetricObject> executeRangeSearch(const QueryParameter& params,
                                                 QueryStats& outStats) const;

    bool shouldUseParallel(const QueryParameter& params, std::size_t candidateObjects) const noexcept;
    std::size_t resolveWorkerCount(const QueryParameter& params) const noexcept;

    MGrid mGrid_;
    mutable std::shared_mutex indexMutex_;
    mutable ThreadPool pool_;
};

#endif // MGRID_MGRIDQUERY_H
