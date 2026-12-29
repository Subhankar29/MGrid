#ifndef MGRID_PIVOTINCREMENTALSELECTION_H
#define MGRID_PIVOTINCREMENTALSELECTION_H

#include "../../MetricStructs/MetricObject.h"
#include "Pivot.h"
#include <cstdint>
#include <optional>
#include <vector>

struct PivotSelectionResult {
    std::vector<std::vector<double>> pivots;
    std::vector<int> indices;
};

class PivotIncrementalSelection {
public:
    static PivotSelectionResult selectPivotIndices(
        const std::vector<std::vector<double>>& metrics,
        int numberOfPivots,
        int numberOfRings,
        int sampleSize,
        const MetricDistanceFn& distFn = nullptr,
        std::optional<std::uint64_t> seed = std::nullopt);

    static std::vector<std::vector<double>> selectPivots(
        const std::vector<std::vector<double>>& metrics,
        int numberOfPivots,
        int numberOfRings,
        int sampleSize,
        const MetricDistanceFn& distFn = nullptr,
        std::optional<std::uint64_t> seed = std::nullopt);

    static double vectorDistance(const std::vector<double>& v1,
                                 const std::vector<double>& v2);
};

#endif // MGRID_PIVOTINCREMENTALSELECTION_H
