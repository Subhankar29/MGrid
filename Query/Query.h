#ifndef MGRID_QUERY_H
#define MGRID_QUERY_H

#include "QueryParameter.h"
#include "../MetricStructs/MetricObject.h"
#include <vector>

class Query {
public:
    virtual ~Query() = default;
    virtual std::vector<MetricObject> search(const QueryParameter& queryParameters) const = 0;
    virtual void insert(const MetricObject& metricObject) = 0;
    virtual void deleteObject(const MetricObject& metricObject) = 0;
};

#endif // MGRID_QUERY_H
