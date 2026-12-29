#include "Pivot.h"
#include <utility>

Pivot::Pivot(std::string id,
             MetricObject metricObject,
             const std::vector<double>& ringIndexes,
             double ringDistance)
    : id(std::move(id)),
      metricObject(std::move(metricObject)),
      ringIndexes(ringIndexes),
      ringDistance(ringDistance) {}

const std::string& Pivot::getId() const noexcept {
    return id;
}

const MetricObject& Pivot::getMetricObject() const noexcept {
    return metricObject;
}

const std::vector<double>& Pivot::getRingIndexes() const noexcept {
    return ringIndexes;
}

double Pivot::getRingDistance() const noexcept {
    return ringDistance;
}

void Pivot::setRingIndexes(const std::vector<double>& updatedRings) {
    ringIndexes = updatedRings;
}

void Pivot::setRingDistance(double updatedRingDistance) noexcept {
    ringDistance = updatedRingDistance;
}
