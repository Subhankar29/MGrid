#include "PivotIncrementalSelection.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <utility>

namespace {

bool isDuplicateOfExistingPivot(
    const std::vector<double>& candidate,
    const std::vector<std::vector<double>>& selectedPivots,
    const MetricDistanceFn& evalDist) {
    for (const auto& existing : selectedPivots) {
        if (candidate == existing || evalDist(candidate, existing) == 0.0) {
            return true;
        }
    }
    return false;
}

} // namespace

PivotSelectionResult PivotIncrementalSelection::selectPivotIndices(
    const std::vector<std::vector<double>>& metrics,
    int numberOfPivots,
    int /*numberOfRings*/,
    int sampleSize,
    const MetricDistanceFn& distFn,
    std::optional<std::uint64_t> seed) {
    PivotSelectionResult result;
    const int n = static_cast<int>(metrics.size());
    if (n <= 0 || numberOfPivots <= 0) {
        return result;
    }

    const int targetPivots = std::min(numberOfPivots, n);
    result.pivots.reserve(static_cast<std::size_t>(targetPivots));
    result.indices.reserve(static_cast<std::size_t>(targetPivots));

    if (n == 1) {
        result.pivots.push_back(metrics[0]);
        result.indices.push_back(0);
        return result;
    }

    const MetricDistanceFn evalDist = distFn
        ? distFn
        : MetricDistanceFn([](const std::vector<double>& a, const std::vector<double>& b) {
              return computeL2Distance(a, b);
          });

    std::mt19937_64 rng;
    if (seed.has_value()) {
        rng.seed(*seed);
    } else {
        std::random_device rd;
        rng.seed((static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()));
    }

    const int effSample = (sampleSize > 0) ? sampleSize : std::min(n, 64);
    const int numPairs = std::max(1, effSample);

    // Fix A random object pairs (A_r, A'_r) upfront per ICDE 2005 Sec. 2.1 / Bustos et al. [9].
    std::vector<std::pair<int, int>> samplePairs;
    samplePairs.reserve(static_cast<std::size_t>(numPairs));
    std::uniform_int_distribution<int> indexDist(0, n - 1);
    std::uniform_int_distribution<int> offsetDist(1, n - 1);

    for (int r = 0; r < numPairs; ++r) {
        const int idxA = indexDist(rng);
        const int idxB = (idxA + offsetDist(rng)) % n;
        samplePairs.emplace_back(idxA, idxB);
    }

    std::vector<double> currentMaxPairSeparation(static_cast<std::size_t>(numPairs), 0.0);
    std::vector<bool> isIndexSelected(static_cast<std::size_t>(n), false);

    // Maintain a shuffled pool of unselected indices for fast without-replacement candidate sampling.
    std::vector<int> allIndices(static_cast<std::size_t>(n));
    std::iota(allIndices.begin(), allIndices.end(), 0);

    for (int p = 0; p < targetPivots; ++p) {
        // Collect unselected indices and shuffle to sample candidates without replacement.
        std::vector<int> unselected;
        unselected.reserve(static_cast<std::size_t>(n - p));
        for (int idx : allIndices) {
            if (!isIndexSelected[static_cast<std::size_t>(idx)]) {
                unselected.push_back(idx);
            }
        }
        if (unselected.empty()) {
            break;
        }

        std::shuffle(unselected.begin(), unselected.end(), rng);

        const int candLimit = std::min<int>(static_cast<int>(unselected.size()), std::max(1, effSample));
        std::vector<int> candidates;
        candidates.reserve(static_cast<std::size_t>(candLimit));

        // Prefer candidates that are non-duplicate vectors relative to already-selected pivots.
        for (int idx : unselected) {
            if (!isDuplicateOfExistingPivot(metrics[static_cast<std::size_t>(idx)], result.pivots, evalDist)) {
                candidates.push_back(idx);
                if (static_cast<int>(candidates.size()) >= candLimit) {
                    break;
                }
            }
        }

        // Fallback when dataset has fewer than (p + 1) distinct vectors (e.g. identical zero vectors).
        if (candidates.empty()) {
            for (int c = 0; c < candLimit; ++c) {
                candidates.push_back(unselected[static_cast<std::size_t>(c)]);
            }
        }

        double bestObjective = -1.0;
        int bestIndex = candidates[0];

        for (int candIdx : candidates) {
            const auto& candVec = metrics[static_cast<std::size_t>(candIdx)];
            double objectiveSum = 0.0;

            for (int r = 0; r < numPairs; ++r) {
                const auto& objA = metrics[static_cast<std::size_t>(samplePairs[static_cast<std::size_t>(r)].first)];
                const auto& objB = metrics[static_cast<std::size_t>(samplePairs[static_cast<std::size_t>(r)].second)];
                const double sep = std::abs(evalDist(objA, candVec) - evalDist(objB, candVec));
                objectiveSum += std::max(currentMaxPairSeparation[static_cast<std::size_t>(r)], sep);
            }

            if (objectiveSum > bestObjective) {
                bestObjective = objectiveSum;
                bestIndex = candIdx;
            }
        }

        isIndexSelected[static_cast<std::size_t>(bestIndex)] = true;
        const auto& chosenPivot = metrics[static_cast<std::size_t>(bestIndex)];
        result.pivots.push_back(chosenPivot);
        result.indices.push_back(bestIndex);

        for (int r = 0; r < numPairs; ++r) {
            const auto& objA = metrics[static_cast<std::size_t>(samplePairs[static_cast<std::size_t>(r)].first)];
            const auto& objB = metrics[static_cast<std::size_t>(samplePairs[static_cast<std::size_t>(r)].second)];
            const double sep = std::abs(evalDist(objA, chosenPivot) - evalDist(objB, chosenPivot));
            if (sep > currentMaxPairSeparation[static_cast<std::size_t>(r)]) {
                currentMaxPairSeparation[static_cast<std::size_t>(r)] = sep;
            }
        }
    }

    return result;
}

std::vector<std::vector<double>> PivotIncrementalSelection::selectPivots(
    const std::vector<std::vector<double>>& metrics,
    int numberOfPivots,
    int numberOfRings,
    int sampleSize,
    const MetricDistanceFn& distFn,
    std::optional<std::uint64_t> seed) {
    return selectPivotIndices(metrics, numberOfPivots, numberOfRings, sampleSize, distFn, seed).pivots;
}

double PivotIncrementalSelection::vectorDistance(const std::vector<double>& v1,
                                                 const std::vector<double>& v2) {
    return computeL2Distance(v1, v2);
}
