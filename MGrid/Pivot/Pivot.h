#ifndef MGRID_PIVOT_H
#define MGRID_PIVOT_H

#include "../../MetricStructs/MetricObject.h"
#include <string>
#include <vector>

class Pivot {
private:
    std::string id;
    MetricObject metricObject;
    std::vector<double> ringIndexes;
    double ringDistance = 0.0;

public:
    Pivot() = default;
    Pivot(std::string id,
          MetricObject metricObject,
          const std::vector<double>& ringIndexes,
          double ringDistance = 0.0);

    const std::string& getId() const noexcept;
    const MetricObject& getMetricObject() const noexcept;
    const std::vector<double>& getRingIndexes() const noexcept;
    double getRingDistance() const noexcept;

    void setRingIndexes(const std::vector<double>& updatedRings);
    void setRingDistance(double updatedRingDistance) noexcept;
};

#endif // MGRID_PIVOT_H
