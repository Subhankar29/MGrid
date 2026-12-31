#include "../GenerateData/DataSetGenerator.h"
#include "../MGrid/Cluster/Cluster.h"
#include "../MGrid/MGrid/MGrid.h"
#include "../MGrid/Pivot/Pivot.h"
#include "../MGrid/Pivot/PivotIncrementalSelection.h"
#include "../MetricStructs/MetricObject.h"
#include "../Query/MGridQuery.h"
#include "../Query/Query.h"
#include "../Query/QueryParameter.h"
#include "../Query/ThreadPool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int gTotalAssertions = 0;
int gFailedAssertions = 0;
int gTotalSuites = 0;
int gFailedSuites = 0;

void checkImpl(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
    ++gTotalAssertions;
    if (!cond) {
        ++gFailedAssertions;
        std::cerr << "  [FAIL] " << file << ":" << line << " assertion failed: (" << expr << ")";
        if (!msg.empty()) {
            std::cerr << " -- " << msg;
        }
        std::cerr << "\n";
    }
}

#define MG_CHECK(cond) checkImpl((cond), #cond, __FILE__, __LINE__)
#define MG_CHECK_MSG(cond, msg) checkImpl((cond), #cond, __FILE__, __LINE__, (msg))

bool approxEqual(double a, double b, double relTol = 1e-11, double absTol = 1e-12) {
    const double diff = std::abs(a - b);
    if (diff <= absTol) {
        return true;
    }
    return diff <= relTol * std::max(std::abs(a), std::abs(b));
}

struct OracleEntry {
    int id = -1;
    std::vector<double> features;
};

std::vector<MetricObject> bruteForceKNN(
    const std::vector<OracleEntry>& active,
    const std::vector<double>& query,
    std::size_t k,
    MetricType metricType,
    const MetricDistanceFn& customFn = nullptr) {
    if (k == 0 || active.empty()) {
        return {};
    }
    std::vector<MetricObject> scored;
    scored.reserve(active.size());
    for (const auto& item : active) {
        const double d = computeMetricDistance(query, item.features, metricType, customFn);
        scored.emplace_back(item.id, item.features, d);
    }
    std::sort(scored.begin(), scored.end(), [](const MetricObject& a, const MetricObject& b) {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    });
    if (scored.size() > k) {
        scored.resize(k);
    }
    return scored;
}

std::vector<MetricObject> bruteForceRange(
    const std::vector<OracleEntry>& active,
    const std::vector<double>& query,
    double radius,
    MetricType metricType,
    const MetricDistanceFn& customFn = nullptr) {
    if (std::isnan(radius) || radius < 0.0 || active.empty()) {
        return {};
    }
    std::vector<MetricObject> matches;
    for (const auto& item : active) {
        const double d = computeMetricDistance(query, item.features, metricType, customFn);
        if (d <= radius) {
            matches.emplace_back(item.id, item.features, d);
        }
    }
    std::sort(matches.begin(), matches.end(), [](const MetricObject& a, const MetricObject& b) {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    });
    return matches;
}

std::vector<OracleEntry> makeOracleFromData(const std::vector<std::vector<double>>& data) {
    std::vector<OracleEntry> oracle;
    oracle.reserve(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        oracle.push_back(OracleEntry{static_cast<int>(i), data[i]});
    }
    return oracle;
}

bool matchResultLists(const std::vector<MetricObject>& got,
                      const std::vector<MetricObject>& expected,
                      bool requireExactIdOnTie = true) {
    if (got.size() != expected.size()) {
        return false;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!approxEqual(got[i].distance, expected[i].distance)) {
            return false;
        }
        if (requireExactIdOnTie && got[i].id != expected[i].id) {
            return false;
        }
        if (got[i].features != expected[i].features && requireExactIdOnTie) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// SUITE 1: All 9 Step-1 Bug Regressions & Minimal Counterexamples (#7, #8, #9)
// ============================================================================
void testStep1BugRegressions() {
    // 1. Regression for BUG #1: visitCluster -1 clobber on multi-cluster visits
    //    & 500 random out-of-dataset queries (previously 1/500 = 0.2% pass rate).
    {
        DataSetGenerator gen(300, 8, 202501u);
        const auto data = gen.generateDataNonUniformDistribution();
        const auto oracle = makeOracleFromData(data);

        MGrid index(data, /*pivots=*/4, /*rings=*/10, /*clusters=*/25,
                    MetricType::L2, nullptr, /*usePseudoGrid=*/true);
        MGridQuery engine(index, 4);

        const auto pivots = index.getPivots();
        const auto ringMap = index.getPivotRingDistanceMap();
        const auto clusters = index.getCluster();

        std::mt19937_64 rng(99887766u);
        std::normal_distribution<double> qDist(0.0, 2.5);

        int staticPasses = 0;
        int enginePasses = 0;
        for (int q = 0; q < 500; ++q) {
            std::vector<double> qVec(8);
            for (double& v : qVec) {
                v = qDist(rng);
            }
            const auto bf = bruteForceKNN(oracle, qVec, 1, MetricType::L2);
            const int gotIdx = MGrid::nnSearchAlgorithm(pivots, &ringMap, qVec, data, clusters);
            if (gotIdx >= 0 && static_cast<std::size_t>(gotIdx) < data.size()) {
                const double gotDist = computeL2Distance(qVec, data[static_cast<std::size_t>(gotIdx)]);
                if (approxEqual(gotDist, bf[0].distance)) {
                    ++staticPasses;
                }
            }

            const auto res = engine.search(QueryParameter::nn(MetricObject(qVec), false));
            if (res.size() == 1 && res[0].id == bf[0].id && approxEqual(res[0].distance, bf[0].distance)) {
                ++enginePasses;
            }
        }
        MG_CHECK_MSG(staticPasses == 500,
                     "nnSearchAlgorithm 500 random OOD queries: got " + std::to_string(staticPasses) + "/500");
        MG_CHECK_MSG(enginePasses == 500,
                     "MGridQuery 500 random OOD queries: got " + std::to_string(enginePasses) + "/500");

        // Also test all 300 in-dataset self-queries (previously failed whenever >1 cluster visited)
        int selfPasses = 0;
        for (std::size_t i = 0; i < data.size(); ++i) {
            const int gotIdx = MGrid::nnSearchAlgorithm(pivots, &ringMap, data[i], data, clusters);
            if (gotIdx >= 0 && approxEqual(computeL2Distance(data[i], data[static_cast<std::size_t>(gotIdx)]), 0.0)) {
                ++selfPasses;
            }
        }
        MG_CHECK(selfPasses == 300);
    }

    // 2. Regression for BUG #2: getMetaDataCluster pivots[pivotIndex] vs data[pivotIndex]
    //    Minimal counterexample from #9:
    //    data={{0},{105},{100},{120},{180}}, pivots={{100}}, C0={1}, C1={3,4}, query={118} -> idx=3 ({120}, dist=2.0)
    {
        const std::vector<std::vector<double>> data = {{0.0}, {105.0}, {100.0}, {120.0}, {180.0}};
        const std::vector<std::vector<double>> pivots = {{100.0}};
        const auto ringsToIdx = MGrid::creatRings(data, pivots, 2);
        const auto ringDistMap = MGrid::getMapOfPivotToListOfMinMaxDistancesToRings(ringsToIdx, data, pivots);

        Cluster c0;
        c0.listOfIndexes = {1};
        c0.mean = {105.0};

        Cluster c1;
        c1.listOfIndexes = {3, 4};
        c1.mean = {150.0};

        std::vector<Cluster> clusters = {c0, c1};
        MGrid::getMetaDataCluster(data, &clusters, &ringDistMap, pivots, &ringsToIdx);

        // Verify C1 metadata is valid (not {-1, -1})
        MG_CHECK(clusters[1].pivotToRingResidingOfCluster.at(0).first >= 1);
        MG_CHECK(clusters[1].pivotToRingResidingOfCluster.at(0).second >=
                 clusters[1].pivotToRingResidingOfCluster.at(0).first);

        const int nnIdx = MGrid::nnSearchAlgorithm(pivots, &ringDistMap, {118.0}, data, clusters);
        MG_CHECK_MSG(nnIdx == 3, "Expected idx=3 ({120.0}, dist=2.0), got " + std::to_string(nnIdx));
    }

    // 3. Regression for BUG #3: d(cluster.mean, q) == 0 singleton/centroid query
    //    Minimal counterexample: data={{0},{10}}, C0={{0}}, C1={{10}}, query={10} -> idx=1 (dist=0.0)
    {
        const std::vector<std::vector<double>> data = {{0.0}, {10.0}};
        const std::vector<std::vector<double>> pivots = {{0.0}};
        const auto ringsToIdx = MGrid::creatRings(data, pivots, 2);
        const auto ringDistMap = MGrid::getMapOfPivotToListOfMinMaxDistancesToRings(ringsToIdx, data, pivots);

        Cluster c0;
        c0.listOfIndexes = {0};
        c0.mean = {0.0};
        Cluster c1;
        c1.listOfIndexes = {1};
        c1.mean = {10.0};
        std::vector<Cluster> clusters = {c0, c1};
        MGrid::getMetaDataCluster(data, &clusters, &ringDistMap, pivots, &ringsToIdx);

        const int nnIdx = MGrid::nnSearchAlgorithm(pivots, &ringDistMap, {10.0}, data, clusters);
        MG_CHECK_MSG(nnIdx == 1, "Singleton centroid query={10} must return idx=1 (dist=0.0)");

        MGrid idxGrid(data, 1, 2, 2, MetricType::L2, nullptr, false);
        MGridQuery qEngine(idxGrid, 2);
        const auto res = qEngine.search(QueryParameter::nn(MetricObject({10.0}), true, true));
        MG_CHECK(res.size() == 1 && res[0].id == 1 && approxEqual(res[0].distance, 0.0));
    }

    // 4. Regression for BUG #4: Multi-pivot Ring 1 minDistance == 0.0 invariant for pivotIndex >= 1
    {
        DataSetGenerator gen(80, 6, 4242u);
        const auto data = gen.generateDataNonUniformDistribution();
        MGrid index(data, /*pivots=*/5, /*rings=*/8, /*clusters=*/10);

        const auto& ringMap = index.getPivotRingDistanceMap();
        MG_CHECK(ringMap.size() == 5u);
        for (int p = 0; p < 5; ++p) {
            const auto& pRings = ringMap.at(p);
            MG_CHECK(pRings.at(1).first == 0.0);
            double prevEnd = 0.0;
            for (const auto& [rId, bounds] : pRings) {
                (void)rId;
                MG_CHECK(bounds.first == prevEnd);
                MG_CHECK(bounds.first <= bounds.second);
                prevEnd = bounds.second;
            }
        }
        const auto pubRings = index.getRingsForPivot();
        MG_CHECK(pubRings.size() == 5u);
        for (int p = 0; p < 5; ++p) {
            MG_CHECK(!pubRings.at(p).empty());
            MG_CHECK(pubRings.at(p).front().minDist == 0.0);
        }
    }

    // 5. Regression for BUG #5: pruneClusters when d(p, q) < radius AND when d(p, q) - radius > D_max
    {
        const std::vector<std::vector<double>> pivots = {{0.0}};
        std::map<int, std::map<int, std::pair<double, double>>> ringMap;
        ringMap[0][1] = {0.0, 2.0};
        ringMap[0][2] = {2.0, 5.0};
        ringMap[0][3] = {5.0, 100.0};

        Cluster nearCluster;
        nearCluster.listOfIndexes = {0};
        nearCluster.pivotToRingResidingOfCluster[0] = {1, 2};
        nearCluster.pivotDistanceBounds[0] = {0.5, 2.5};

        Cluster farCluster;
        farCluster.listOfIndexes = {1};
        farCluster.pivotToRingResidingOfCluster[0] = {3, 3};
        farCluster.pivotDistanceBounds[0] = {20.0, 80.0};

        // Case 5A: d(p, q) = 1.0 < radius = 2.0 -> qStart = -1.0 < 0, qEnd = 3.0.
        // Must NOT disable pruning: farCluster in Ring 3 [20, 80] MUST be pruned, nearCluster kept!
        std::vector<Cluster> activeA = {nearCluster, farCluster};
        MGrid::pruneClusters({1.0}, /*radius=*/2.0, &activeA, ringMap, pivots);
        MG_CHECK(!activeA[0].isPruned);
        MG_CHECK_MSG(activeA[1].isPruned, "farCluster must be pruned even when d(p,q) - radius < 0");

        // Case 5B: d(p, q) - radius = 500.0 - 10.0 = 490.0 > D_max = 100.0.
        // Zero rings overlap [490, 510] -> 100% of clusters MUST be pruned!
        std::vector<Cluster> activeB = {nearCluster, farCluster};
        MGrid::pruneClusters({500.0}, /*radius=*/10.0, &activeB, ringMap, pivots);
        MG_CHECK_MSG(activeB[0].isPruned && activeB[1].isPruned,
                     "100% of clusters must be pruned when [d(p,q)-r, d(p,q)+r] exceeds D_max");
    }

    // 6. Regression for BUG #6: IEEE-754 1-ULP collinear boundary witness
    //    p = 0.0, q = 0.2, x* = 0.9: in IEEE-754 double, d(p,q) + d(q,x*) < d(p,x*) by 1 ULP!
    {
        const double dpq = std::abs(0.2 - 0.0);
        const double dqx = std::abs(0.9 - 0.2);
        const double dpx = std::abs(0.9 - 0.0);
        MG_CHECK(dpq + dqx < dpx); // Confirm IEEE-754 1-ULP deficit on this platform

        const std::vector<std::vector<double>> data = {
            {0.0}, {0.9}, {2.5}, {4.0}, {6.0}, {8.0}
        };
        const std::vector<std::vector<double>> pivots = {{0.0}};
        const auto ringsToIdx = MGrid::creatRings(data, pivots, 3); // Ring 1 ends at {0.9}!
        const auto ringDistMap = MGrid::getMapOfPivotToListOfMinMaxDistancesToRings(ringsToIdx, data, pivots);

        Cluster cBoundary;
        cBoundary.listOfIndexes = {1}; // {0.9}
        cBoundary.mean = {0.9};

        Cluster cOther;
        cOther.listOfIndexes = {0, 2, 3, 4, 5};
        cOther.mean = {4.1};

        std::vector<Cluster> clusters = {cOther, cBoundary};
        MGrid::getMetaDataCluster(data, &clusters, &ringDistMap, pivots, &ringsToIdx);

        // Exact boundary radius = d(q, x*)
        MGrid::pruneClusters({0.2}, dqx, &clusters, ringDistMap, pivots);
        MG_CHECK_MSG(!clusters[1].isPruned,
                     "IEEE-754 1-ULP boundary cluster containing x*={0.9} must NOT be false-pruned");

        // Also verify end-to-end via MGridQuery exact boundary Range & NN search
        MGrid idx(data, /*pivots=*/2, /*rings=*/3, /*clusters=*/6);
        MGridQuery qEngine(idx, 2);
        const auto rangeHits = qEngine.search(QueryParameter::range(MetricObject({0.2}), dqx, true, true));
        bool foundTarget = false;
        for (const auto& m : rangeHits) {
            if (m.id == 1) {
                foundTarget = true;
            }
        }
        MG_CHECK_MSG(foundTarget, "Exact boundary Range search must retain x*={0.9} (id=1)");

        const auto nnHit = qEngine.search(QueryParameter::nn(MetricObject({0.2}), true, true));
        MG_CHECK(nnHit.size() == 1 && nnHit[0].id == 0 && approxEqual(nnHit[0].distance, 0.2));
    }

    // 7. Regression for BUG #7: creatRings(N=26, R=7) preserves 26/26 points, plus N < R, R <= 0, N == 0
    {
        DataSetGenerator gen(26, 4, 777u);
        const auto data26 = gen.generateDataUsingUniformDistribution();
        const std::vector<std::vector<double>> piv = {data26[0], data26[5]};

        const auto rings26 = MGrid::creatRings(data26, piv, 7);
        MG_CHECK(rings26.size() == 2u);
        for (int p = 0; p < 2; ++p) {
            std::set<int> uniqueIds;
            std::size_t totalPts = 0;
            MG_CHECK(rings26.at(p).size() == 7u);
            for (const auto& [rId, ids] : rings26.at(p)) {
                (void)rId;
                MG_CHECK(ids.size() == 3u || ids.size() == 4u);
                totalPts += ids.size();
                uniqueIds.insert(ids.begin(), ids.end());
            }
            MG_CHECK_MSG(totalPts == 26u && uniqueIds.size() == 26u,
                         "creatRings(N=26, R=7) must preserve all 26 unique points");
        }

        // N < R (N=4, R=6)
        const std::vector<std::vector<double>> data4(data26.begin(), data26.begin() + 4);
        const auto ringsNltR = MGrid::creatRings(data4, {data4[0]}, 6);
        std::size_t count4 = 0;
        for (const auto& [rId, ids] : ringsNltR.at(0)) {
            (void)rId;
            MG_CHECK(!ids.empty());
            count4 += ids.size();
        }
        MG_CHECK(count4 == 4u);

        // R <= 0 safety (no SIGFPE!) & N == 0 safety
        const auto ringsZeroR = MGrid::creatRings(data4, {data4[0]}, 0);
        MG_CHECK(ringsZeroR.at(0).at(1).size() == 4u);
        const auto ringsNegR = MGrid::creatRings(data4, {data4[0]}, -5);
        MG_CHECK(ringsNegR.at(0).at(1).size() == 4u);
        const auto ringsEmpty = MGrid::creatRings({}, piv, 5);
        MG_CHECK(ringsEmpty.empty());
    }

    // 8. Regression for BUG #8: PivotIncrementalSelection on identical zero vectors (ASan regression),
    //    distinct pivots without duplicates, edge guards, and Bustos et al. separation quality.
    {
        const std::vector<std::vector<double>> zeroVecs(5, std::vector<double>(4, 0.0));
        const auto selZero = PivotIncrementalSelection::selectPivotIndices(zeroVecs, 3, 2, 10, nullptr, 123u);
        MG_CHECK(selZero.pivots.size() == 3u && selZero.indices.size() == 3u);
        std::set<int> zeroIdxSet(selZero.indices.begin(), selZero.indices.end());
        MG_CHECK_MSG(zeroIdxSet.size() == 3u, "Selected pivot indices must be distinct even on identical vectors");
        for (int idx : selZero.indices) {
            MG_CHECK(idx >= 0 && idx < 5);
        }

        // Edge guards: N=0, k<=0, k>N, sampleSize<=0
        MG_CHECK(PivotIncrementalSelection::selectPivots({}, 3, 4, 10).empty());
        MG_CHECK(PivotIncrementalSelection::selectPivots(zeroVecs, 0, 4, 10).empty());
        MG_CHECK(PivotIncrementalSelection::selectPivots(zeroVecs, -2, 4, 10).empty());
        MG_CHECK(PivotIncrementalSelection::selectPivots(zeroVecs, 99, 4, 0).size() == 5u);

        // Bustos et al. separation quality: dataset with 50 tight noise points near origin + 2 distant outliers
        // Incremental selection must pick distant spread-out pivots achieving larger pair separation than random origin points.
        std::vector<std::vector<double>> spreadData;
        for (int i = 0; i < 40; ++i) {
            spreadData.push_back({0.001 * static_cast<double>(i), 0.0});
        }
        spreadData.push_back({100.0, 0.0});
        spreadData.push_back({0.0, 100.0});

        const auto incPivots = PivotIncrementalSelection::selectPivotIndices(
            spreadData, 2, 5, 42, nullptr, 7u);
        MG_CHECK(incPivots.indices.size() == 2u && incPivots.indices[0] != incPivots.indices[1]);

        // Evaluate Bustos criterion on fixed deterministic pairs vs picking the first two near-origin points
        auto evalBustos = [&](const std::vector<std::vector<double>>& pivs) {
            double sum = 0.0;
            for (std::size_t i = 0; i + 1 < spreadData.size(); ++i) {
                double best = 0.0;
                for (const auto& p : pivs) {
                    const double sep = std::abs(
                        computeL2Distance(spreadData[i], p) - computeL2Distance(spreadData[i + 1], p));
                    best = std::max(best, sep);
                }
                sum += best;
            }
            return sum;
        };
        const double incScore = evalBustos(incPivots.pivots);
        const double naiveOriginScore = evalBustos({spreadData[0], spreadData[1]});
        MG_CHECK_MSG(incScore >= naiveOriginScore,
                     "Incremental pivot selection must match or beat degenerate near-origin pivots");
    }

    // 9. Regression for BUG #9: K-means duplicate-free initialization, accurate mean/gridMean,
    //    initialized Cluster::isPruned & Pivot::ringDistance, polymorphic Query virtual dtor.
    {
        Cluster defaultCluster;
        MG_CHECK(!defaultCluster.isPruned);

        Pivot defaultPivot;
        MG_CHECK(defaultPivot.getRingDistance() == 0.0);
        Pivot p3("p0", MetricObject(0, {1.0, 2.0}), {1.0, 2.0});
        MG_CHECK(p3.getRingDistance() == 0.0);

        // Shifted dataset far from origin (all coords around +500): no cluster should have phantom (0,...,0) mean!
        std::vector<std::vector<double>> shiftedData;
        for (int i = 0; i < 30; ++i) {
            shiftedData.push_back({500.0 + static_cast<double>(i), 500.0 - static_cast<double>(i)});
        }
        MGrid shiftedGrid(shiftedData, /*pivots=*/3, /*rings=*/5, /*clusters=*/10,
                          MetricType::L2, nullptr, /*usePseudoGrid=*/true);

        std::size_t assignedTotal = 0;
        for (const auto& c : shiftedGrid.getClustersRef()) {
            if (c.listOfIndexes.empty()) {
                continue;
            }
            assignedTotal += c.listOfIndexes.size();

            // Verify raw mean == exact average of member vectors
            std::vector<double> expectedMean(2, 0.0);
            for (int idx : c.listOfIndexes) {
                expectedMean[0] += shiftedData[static_cast<std::size_t>(idx)][0];
                expectedMean[1] += shiftedData[static_cast<std::size_t>(idx)][1];
            }
            expectedMean[0] /= static_cast<double>(c.listOfIndexes.size());
            expectedMean[1] /= static_cast<double>(c.listOfIndexes.size());
            MG_CHECK(approxEqual(c.mean[0], expectedMean[0]) && approxEqual(c.mean[1], expectedMean[1]));
            MG_CHECK(c.mean[0] > 400.0); // Never reset to synthetic (0, 0)
            MG_CHECK(c.gridMean.size() == 3u);
        }
        MG_CHECK(assignedTotal == shiftedData.size());

        // Polymorphic Query* smart pointer destruction (no UB / leak)
        std::unique_ptr<Query> polyQuery = std::make_unique<MGridQuery>(shiftedGrid, 2);
        const auto polyRes = polyQuery->search(QueryParameter::nn(MetricObject(shiftedData[7]), false));
        MG_CHECK(polyRes.size() == 1 && polyRes[0].id == 7);
    }
}

// ============================================================================
// SUITE 2: 100% Exactness vs. Brute-Force Oracle (1-NN, K-NN, Range, Metrics, Grid/Raw)
// ============================================================================
void verifyConfigurationAgainstOracle(
    const std::string& label,
    const std::vector<std::vector<double>>& data,
    const std::vector<std::vector<double>>& queries,
    MetricType metricType,
    const MetricDistanceFn& customFn,
    bool usePseudoGrid) {
    const auto oracle = makeOracleFromData(data);
    MGrid index(data, /*pivots=*/4, /*rings=*/8, /*clusters=*/16, metricType, customFn, usePseudoGrid);
    MGridQuery engine(index, 4);

    // Precompute sample radii from actual query-to-data distances (0, tight, medium, full, out-of-hull)
    const auto sampleSorted = bruteForceKNN(oracle, queries[0], data.size(), metricType, customFn);
    const double rTight = sampleSorted[std::min<std::size_t>(2, sampleSorted.size() - 1)].distance;
    const double rMed = sampleSorted[sampleSorted.size() / 4].distance;
    const double rFull = sampleSorted.back().distance + 1.0;

    for (std::size_t qi = 0; qi < queries.size(); ++qi) {
        const auto& q = queries[qi];
        const MetricObject qObj(q);

        // 1-NN: sequential, auto-parallel, and forceParallel
        const auto bf1 = bruteForceKNN(oracle, q, 1, metricType, customFn);
        QueryStats stSeq{}, stPar{};
        const auto nnSeq = engine.searchWithStats(QueryParameter::nn(qObj, false, false), &stSeq);
        const auto nnPar = engine.searchWithStats(QueryParameter::nn(qObj, true, true), &stPar);
        const auto nnAuto = engine.search(QueryParameter::nn(qObj, true, false));

        MG_CHECK_MSG(matchResultLists(nnSeq, bf1), label + " seq 1-NN mismatch");
        MG_CHECK_MSG(matchResultLists(nnPar, bf1), label + " par 1-NN mismatch");
        MG_CHECK_MSG(matchResultLists(nnAuto, bf1), label + " auto 1-NN mismatch");
        MG_CHECK(!stSeq.usedParallel && stPar.usedParallel);
        MG_CHECK(stSeq.clustersVisited + stSeq.clustersPruned == stSeq.clustersTotal);
        MG_CHECK(stPar.clustersVisited + stPar.clustersPruned == stPar.clustersTotal);

        // K-NN: K = 1, 5, 10, 25 (on subset of queries to keep runtime snappy under sanitizers)
        if (qi < 20) {
            for (int kVal : {1, 5, 10, 25}) {
                const auto bfk = bruteForceKNN(
                    oracle, q, static_cast<std::size_t>(kVal), metricType, customFn);
                QueryStats kStSeq{}, kStPar{};
                const auto knnSeq = engine.searchWithStats(
                    QueryParameter::knn(qObj, kVal, false, false), &kStSeq);
                const auto knnPar = engine.searchWithStats(
                    QueryParameter::knn(qObj, kVal, true, true), &kStPar);

                MG_CHECK_MSG(matchResultLists(knnSeq, bfk),
                             label + " seq KNN(K=" + std::to_string(kVal) + ") mismatch");
                MG_CHECK_MSG(matchResultLists(knnPar, bfk),
                             label + " par KNN(K=" + std::to_string(kVal) + ") mismatch");
                MG_CHECK(kStPar.usedParallel || kVal == 1);
                MG_CHECK(kStPar.clustersVisited + kStPar.clustersPruned == kStPar.clustersTotal);
            }
        }

        // Range Search: r = 0, tight, medium, full-space
        if (qi < 15) {
            for (double rad : {0.0, rTight, rMed, rFull}) {
                const auto bfRange = bruteForceRange(oracle, q, rad, metricType, customFn);
                QueryStats rStSeq{}, rStPar{};
                const auto rngSeq = engine.searchWithStats(
                    QueryParameter::range(qObj, rad, false, false), &rStSeq);
                const auto rngPar = engine.searchWithStats(
                    QueryParameter::range(qObj, rad, true, true), &rStPar);

                MG_CHECK_MSG(matchResultLists(rngSeq, bfRange), label + " seq Range mismatch");
                MG_CHECK_MSG(matchResultLists(rngPar, bfRange), label + " par Range mismatch");
                MG_CHECK(rStSeq.clustersVisited + rStSeq.clustersPruned == rStSeq.clustersTotal);
                MG_CHECK(rStPar.clustersVisited + rStPar.clustersPruned == rStPar.clustersTotal);
            }
        }
    }

    // Exact self-query r = 0.0 and legacy 4-arg QueryParameter constructor
    {
        const MetricObject selfQ(data[3]);
        const auto bfZero = bruteForceRange(oracle, data[3], 0.0, metricType, customFn);
        const auto gotZero = engine.search(QueryParameter::range(selfQ, 0.0, true, true));
        MG_CHECK_MSG(matchResultLists(gotZero, bfZero), label + " r=0 self-query Range mismatch");

        QueryParameter legacyQp(selfQ, index.getPivotObjects(), index.getCluster(), rTight);
        const auto bfLegacy = bruteForceRange(oracle, data[3], rTight, metricType, customFn);
        const auto gotLegacy = engine.search(legacyQp);
        MG_CHECK_MSG(matchResultLists(gotLegacy, bfLegacy), label + " legacy 4-arg QueryParameter mismatch");
    }

    // Out-of-hull empty Range query (must prune 100% of clusters and return 0 matches!)
    {
        std::vector<double> farQ(data[0].size(), 1e6);
        QueryStats farStats{};
        const auto emptyRes = engine.searchWithStats(
            QueryParameter::range(MetricObject(farQ), 1.0, true, true), &farStats);
        MG_CHECK(emptyRes.empty());
        MG_CHECK(farStats.clustersVisited == 0u && farStats.clustersPruned == farStats.clustersTotal);
    }

    // Edge cases: K <= 0, K > N, negative radius
    MG_CHECK(engine.search(QueryParameter::knn(MetricObject(queries[0]), 0)).empty());
    MG_CHECK(engine.search(QueryParameter::knn(MetricObject(queries[0]), -3)).empty());
    MG_CHECK(engine.search(QueryParameter::knn(MetricObject(queries[0]), 999999)).size() == data.size());
    MG_CHECK(engine.search(QueryParameter::range(MetricObject(queries[0]), -0.1)).empty());
}

void testExactnessMatrixAndTies() {
    DataSetGenerator gen(180, 12, 314159u);
    auto data = gen.generateDataNonUniformDistribution();

    // Inject deliberate duplicates & equidistant points to stress exact tie-breaking!
    data.push_back(data[10]);
    data.push_back(data[10]);
    data.push_back(data[25]);

    DataSetGenerator qGen(40, 12, 271828u);
    auto queries = qGen.generateDataNonUniformDistribution();
    queries[0] = data[10]; // Exact duplicate self-query with 3 tied matches at dist=0

    // Custom true metric: weighted L_infinity + 0.25 * L_1
    const MetricDistanceFn customMetric = [](const std::vector<double>& a,
                                             const std::vector<double>& b) -> double {
        if (a.size() != b.size()) {
            throw std::invalid_argument("Custom metric dimension mismatch");
        }
        double maxAbs = 0.0;
        double sumAbs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double diff = std::abs(a[i] - b[i]);
            if (diff > maxAbs) {
                maxAbs = diff;
            }
            sumAbs += diff;
        }
        return maxAbs + 0.25 * sumAbs;
    };

    // Matrix of {PseudoGrid, RawSpace} x {L2, L1, CUSTOM}
    verifyConfigurationAgainstOracle("L2-PseudoGrid", data, queries, MetricType::L2, nullptr, true);
    verifyConfigurationAgainstOracle("L2-RawSpace", data, queries, MetricType::L2, nullptr, false);
    verifyConfigurationAgainstOracle("L1-PseudoGrid", data, queries, MetricType::L1, nullptr, true);
    verifyConfigurationAgainstOracle("L1-RawSpace", data, queries, MetricType::L1, nullptr, false);
    verifyConfigurationAgainstOracle("Custom-PseudoGrid", data, queries, MetricType::CUSTOM, customMetric, true);
    verifyConfigurationAgainstOracle("Custom-RawSpace", data, queries, MetricType::CUSTOM, customMetric, false);
}

// ============================================================================
// SUITE 3: Dynamic Insert & Delete (ICDE 2005 Sec. 2.3, Fig. 7) vs Live Oracle
// ============================================================================
void testDynamicInsertAndDelete() {
    // Part A: Insert into initially empty MGrid, then delete back to empty
    {
        MGrid emptyGrid({}, 4, 5, 4);
        MGridQuery emptyEngine(emptyGrid, 2);
        MG_CHECK(emptyEngine.activeObjectCount() == 0u);
        MG_CHECK(emptyEngine.search(QueryParameter::nn(MetricObject({1.0, 2.0}))).empty());

        const int idA = emptyEngine.insertWithId(MetricObject(42, {1.0, 2.0}));
        MG_CHECK(idA == 42 && emptyEngine.activeObjectCount() == 1u);
        const auto hitA = emptyEngine.search(QueryParameter::nn(MetricObject({1.5, 2.0}), true, true));
        MG_CHECK(hitA.size() == 1 && hitA[0].id == 42);

        MG_CHECK(emptyEngine.removeObject(MetricObject(42, {})));
        MG_CHECK(emptyEngine.activeObjectCount() == 0u);
        MG_CHECK(!emptyEngine.removeObject(MetricObject(42, {})));
    }

    // Part B: Interleaved 70+ dynamic inserts & deletes (by ID and by features, including pivot deletion
    // and far outliers expanding outermost ring bounds) verified against live brute-force oracle!
    DataSetGenerator gen(120, 10, 555666u);
    const auto initData = gen.generateDataNonUniformDistribution();
    auto oracle = makeOracleFromData(initData);

    MGrid grid(initData, /*pivots=*/4, /*rings=*/8, /*clusters=*/12, MetricType::L1, nullptr, true);
    const auto initialPivotIds = grid.getPivotDatasetIds();
    MGridQuery engine(std::move(grid), 4);

    // Delete one of the actual pivot witness objects first to verify pivot-witness invalidation soundness!
    if (!initialPivotIds.empty() && initialPivotIds[0] >= 0) {
        const int pivId = initialPivotIds[0];
        MG_CHECK(engine.removeObject(MetricObject(pivId, {})));
        oracle.erase(std::remove_if(oracle.begin(), oracle.end(),
                                    [pivId](const OracleEntry& e) { return e.id == pivId; }),
                     oracle.end());
    }

    std::mt19937_64 rng(20251116u);
    std::normal_distribution<double> valDist(0.0, 3.0);

    for (int step = 0; step < 75; ++step) {
        if (step % 3 != 2 || oracle.size() <= 25) {
            // Insert (including extreme outliers every 10th step to expand outermost ring maxDist)
            std::vector<double> feat(10);
            const double scale = (step % 10 == 0) ? 50.0 : 1.0;
            for (double& x : feat) {
                x = scale * valDist(rng);
            }
            const int explicitId = (step % 2 == 0) ? (1000 + step) : -1;
            const int assignedId = engine.insertWithId(MetricObject(explicitId, feat));
            MG_CHECK(assignedId >= 0);
            oracle.push_back(OracleEntry{assignedId, feat});
        } else {
            // Delete either by ID or by exact feature vector (id = -1, ICDE 2005 Sec. 2.3 radius=0 lookup!)
            const std::size_t victimPos = rng() % oracle.size();
            const OracleEntry victim = oracle[victimPos];
            bool removed = false;
            if (step % 2 == 0) {
                removed = engine.removeObject(MetricObject(victim.id, {}));
                MG_CHECK(removed);
                oracle.erase(oracle.begin() + static_cast<std::ptrdiff_t>(victimPos));
            } else {
                // Feature-only delete picks smallest matching ID
                removed = engine.removeObject(MetricObject(-1, victim.features));
                MG_CHECK(removed);
                int bestId = std::numeric_limits<int>::max();
                std::size_t bestIdx = oracle.size();
                for (std::size_t i = 0; i < oracle.size(); ++i) {
                    if (oracle[i].features == victim.features && oracle[i].id < bestId) {
                        bestId = oracle[i].id;
                        bestIdx = i;
                    }
                }
                MG_CHECK(bestIdx < oracle.size());
                if (bestIdx < oracle.size()) {
                    oracle.erase(oracle.begin() + static_cast<std::ptrdiff_t>(bestIdx));
                }
            }
        }

        MG_CHECK(engine.activeObjectCount() == oracle.size());

        // Verify 1-NN, K-NN (K=7), and Range search against live oracle at every step!
        std::vector<double> q(10);
        for (double& x : q) {
            x = valDist(rng);
        }
        const MetricObject qObj(q);

        const auto bf1 = bruteForceKNN(oracle, q, 1, MetricType::L1);
        const auto got1 = engine.search(QueryParameter::nn(qObj, true, true));
        MG_CHECK_MSG(matchResultLists(got1, bf1), "Dynamic step " + std::to_string(step) + " 1-NN mismatch");

        const auto bf7 = bruteForceKNN(oracle, q, 7, MetricType::L1);
        const auto got7 = engine.search(QueryParameter::knn(qObj, 7, true, true));
        MG_CHECK_MSG(matchResultLists(got7, bf7), "Dynamic step " + std::to_string(step) + " 7-NN mismatch");

        const double rad = bf7.back().distance;
        const auto bfR = bruteForceRange(oracle, q, rad, MetricType::L1);
        const auto gotR = engine.search(QueryParameter::range(qObj, rad, true, true));
        MG_CHECK_MSG(matchResultLists(gotR, bfR), "Dynamic step " + std::to_string(step) + " Range mismatch");
    }
}

// ============================================================================
// SUITE 4: Parallel Pruning Efficiency, Determinism, Concurrency Stress & Benchmark
// ============================================================================
void testParallelDeterminismPruningAndConcurrency() {
    // 1. Determinism (250 held-out queries from same ICDE 2005 clustered distribution)
    //    & Pruning Preservation vs Brute Force N
    {
        const std::size_t N = 2500;
        const std::size_t Q = 250;
        const std::size_t D = 32;
        DataSetGenerator gen(static_cast<int>(N + Q), static_cast<int>(D), 808080u);
        auto allSamples = gen.generatePaperBenchmarkData(/*numClusters=*/40, /*noiseRatio=*/0.10, /*spread=*/0.02);

        std::vector<std::vector<double>> data(allSamples.begin(),
                                              allSamples.begin() + static_cast<std::ptrdiff_t>(N));
        std::vector<std::vector<double>> queries(allSamples.begin() + static_cast<std::ptrdiff_t>(N),
                                                 allSamples.end());
        // Note: generatePaperBenchmarkData places noise points at the tail [clusteredCount..N+Q),
        // so shuffle before splitting to sample held-out queries proportionally across clusters + noise!
        {
            std::mt19937_64 shufRng(424242u);
            std::shuffle(allSamples.begin(), allSamples.end(), shufRng);
            data.assign(allSamples.begin(), allSamples.begin() + static_cast<std::ptrdiff_t>(N));
            queries.assign(allSamples.begin() + static_cast<std::ptrdiff_t>(N), allSamples.end());
        }

        // Inject tied duplicates to test deterministic smallest-ID tie-breaking under multithreading
        data[50] = data[10];
        data[150] = data[10];
        queries[0] = data[10];

        const auto oracle = makeOracleFromData(data);
        MGrid grid(data, /*pivots=*/5, /*rings=*/12, /*clusters=*/40, MetricType::L2, nullptr, true);
        MGridQuery engine(std::move(grid), 4);

        std::size_t totalSeqEvals = 0;
        std::size_t totalParEvals = 0;
        int exactMatches = 0;

        for (std::size_t i = 0; i < queries.size(); ++i) {
            QueryStats stSeq{}, stPar{};
            const auto seqRes = engine.searchWithStats(
                QueryParameter::nn(MetricObject(queries[i]), false, false), &stSeq);
            const auto parRes = engine.searchWithStats(
                QueryParameter::nn(MetricObject(queries[i]), true, true, 4), &stPar);
            const auto bfRes = bruteForceKNN(oracle, queries[i], 1, MetricType::L2);

            if (matchResultLists(seqRes, bfRes) && matchResultLists(parRes, seqRes)) {
                ++exactMatches;
            }
            totalSeqEvals += stSeq.distanceEvaluations;
            totalParEvals += stPar.distanceEvaluations;
        }

        const double avgSeqEvals = static_cast<double>(totalSeqEvals) / static_cast<double>(queries.size());
        const double avgParEvals = static_cast<double>(totalParEvals) / static_cast<double>(queries.size());

        MG_CHECK_MSG(exactMatches == static_cast<int>(Q),
                     "Parallel vs Sequential deterministic (dist, id) match: " + std::to_string(exactMatches) + "/250");
        MG_CHECK_MSG(avgSeqEvals < 0.30 * static_cast<double>(N),
                     "Sequential M-Grid must prune majority of N: avgSeqEvals=" + std::to_string(avgSeqEvals));
        MG_CHECK_MSG(avgParEvals < 0.35 * static_cast<double>(N),
                     "Two-Phase Parallel M-Grid must preserve pruning (<0.35*N): avgParEvals=" +
                         std::to_string(avgParEvals));
        MG_CHECK_MSG(avgParEvals <= 1.25 * avgSeqEvals + 16.0,
                     "Two-Phase Parallel M-Grid must track Sequential M-Grid evals without work explosion");
    }

    // 2. Multi-threaded Reader/Writer Concurrency Stress Test (TSan-verified!)
    {
        DataSetGenerator gen(300, 16, 13579u);
        const auto initData = gen.generateDataNonUniformDistribution();
        MGrid grid(initData, 4, 8, 16, MetricType::L2, nullptr, true);
        MGridQuery sharedEngine(std::move(grid), 4);

        std::atomic<bool> failed{false};
        std::vector<std::thread> workers;

        // 4 concurrent reader threads running parallel & sequential 1-NN, K-NN, and Range queries
        for (int r = 0; r < 4; ++r) {
            workers.emplace_back([&, r]() {
                std::mt19937_64 localRng(1000u + static_cast<std::uint64_t>(r));
                std::normal_distribution<double> nd(0.0, 2.0);
                for (int iter = 0; iter < 60; ++iter) {
                    std::vector<double> q(16);
                    for (double& x : q) {
                        x = nd(localRng);
                    }
                    const bool forcePar = (iter % 2 == 0);
                    const auto nn = sharedEngine.search(QueryParameter::nn(MetricObject(q), true, forcePar, 2));
                    const auto knn = sharedEngine.search(QueryParameter::knn(MetricObject(q), 5, true, forcePar, 2));
                    const auto rng = sharedEngine.search(QueryParameter::range(MetricObject(q), 4.0, true, forcePar, 2));
                    if (nn.empty() || knn.empty()) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                    for (std::size_t i = 1; i < knn.size(); ++i) {
                        if (knn[i].distance < knn[i - 1].distance) {
                            failed.store(true, std::memory_order_relaxed);
                        }
                    }
                    for (const auto& m : rng) {
                        if (m.distance > 4.0) {
                            failed.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }

        // 2 concurrent writer threads inserting and deleting objects (never draining baseline 300 objects)
        for (int w = 0; w < 2; ++w) {
            workers.emplace_back([&, w]() {
                std::mt19937_64 localRng(5000u + static_cast<std::uint64_t>(w));
                std::normal_distribution<double> nd(0.0, 2.0);
                for (int iter = 0; iter < 35; ++iter) {
                    std::vector<double> feat(16);
                    for (double& x : feat) {
                        x = nd(localRng);
                    }
                    const int id = 10000 + w * 1000 + iter;
                    const int assigned = sharedEngine.insertWithId(MetricObject(id, feat));
                    if (assigned < 0) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                    if (iter % 2 == 1) {
                        (void)sharedEngine.removeObject(MetricObject(assigned, {}));
                    }
                }
            });
        }

        for (auto& t : workers) {
            t.join();
        }
        MG_CHECK_MSG(!failed.load(), "Concurrent reader/writer stress test encountered invariant violation");

        // Post-stress consistency check: snapshot active objects vs MGridQuery search
        const MGrid snap = sharedEngine.getMGridSnapshot();
        std::vector<OracleEntry> postOracle;
        for (const auto& obj : snap.getActiveObjects()) {
            postOracle.push_back(OracleEntry{obj.id, obj.features});
        }
        MG_CHECK(postOracle.size() == sharedEngine.activeObjectCount());

        for (int q = 0; q < 20; ++q) {
            const auto& qv = initData[static_cast<std::size_t>(q)];
            const auto bf = bruteForceKNN(postOracle, qv, 5, MetricType::L2);
            const auto got = sharedEngine.search(QueryParameter::knn(MetricObject(qv), 5, true, true));
            MG_CHECK_MSG(matchResultLists(got, bf), "Post-concurrency stress KNN mismatch vs active snapshot");
        }
    }

    // 3. Concise Benchmark Table: Brute Force vs Sequential M-Grid vs Two-Phase Parallel M-Grid
    {
        const std::size_t N = 5000;
        const std::size_t D = 128;
        const std::size_t Q = 50;
        const std::size_t hwWorkers = std::max<std::size_t>(2, ThreadPool::defaultThreadCount());

        DataSetGenerator gen(static_cast<int>(N + Q), static_cast<int>(D), 202505u);
        auto allPts = gen.generatePaperBenchmarkData(/*numClusters=*/50, /*noiseRatio=*/0.20, /*spread=*/0.02);
        {
            std::mt19937_64 benchShuf(777888u);
            std::shuffle(allPts.begin(), allPts.end(), benchShuf);
        }
        const std::vector<std::vector<double>> benchData(
            allPts.begin(), allPts.begin() + static_cast<std::ptrdiff_t>(N));
        const std::vector<std::vector<double>> benchQueries(
            allPts.begin() + static_cast<std::ptrdiff_t>(N), allPts.end());
        const auto oracle = makeOracleFromData(benchData);

        // Heavy metric (fractional L_1.5 Minkowski norm — metric for p >= 1, realistic expensive d(x,y))
        const MetricDistanceFn heavyMetric = [](const std::vector<double>& a,
                                                const std::vector<double>& b) -> double {
            double acc = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double d = std::abs(a[i] - b[i]);
                acc += d * std::sqrt(d);
            }
            return std::pow(acc, 2.0 / 3.0);
        };

        MGrid grid(benchData, /*pivots=*/6, /*rings=*/12, /*clusters=*/50,
                   MetricType::CUSTOM, heavyMetric, /*usePseudoGrid=*/true);
        MGridQuery engine(std::move(grid), hwWorkers);

        // Brute-force baseline timing
        const auto tBf0 = std::chrono::steady_clock::now();
        std::vector<int> bfIds(Q, -1);
        for (std::size_t i = 0; i < Q; ++i) {
            bfIds[i] = bruteForceKNN(oracle, benchQueries[i], 1, MetricType::CUSTOM, heavyMetric)[0].id;
        }
        const auto tBf1 = std::chrono::steady_clock::now();
        const double bfMs = std::chrono::duration<double, std::milli>(tBf1 - tBf0).count();

        // Sequential M-Grid timing
        std::size_t seqEvals = 0;
        std::size_t seqClusters = 0;
        const auto tSeq0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < Q; ++i) {
            QueryStats st{};
            const auto r = engine.searchWithStats(
                QueryParameter::nn(MetricObject(benchQueries[i]), false, false), &st);
            MG_CHECK(r.size() == 1 && r[0].id == bfIds[i]);
            seqEvals += st.distanceEvaluations;
            seqClusters += st.clustersVisited;
        }
        const auto tSeq1 = std::chrono::steady_clock::now();
        const double seqMs = std::chrono::duration<double, std::milli>(tSeq1 - tSeq0).count();

        // Two-Phase Parallel M-Grid timing
        std::size_t parEvals = 0;
        std::size_t parClusters = 0;
        const auto tPar0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < Q; ++i) {
            QueryStats st{};
            const auto r = engine.searchWithStats(
                QueryParameter::nn(MetricObject(benchQueries[i]), true, true, hwWorkers), &st);
            MG_CHECK(r.size() == 1 && r[0].id == bfIds[i]);
            parEvals += st.distanceEvaluations;
            parClusters += st.clustersVisited;
        }
        const auto tPar1 = std::chrono::steady_clock::now();
        const double parMs = std::chrono::duration<double, std::milli>(tPar1 - tPar0).count();

        std::cout << "\n  +--------------------------------------------------------------------------------+\n"
                  << "  | M-Grid 1-NN Benchmark (N=" << N << ", D=" << D << ", C=50, P=6, R=12, Q=" << Q
                  << ", W=" << hwWorkers << ")      |\n"
                  << "  +---------------------------+-------------+----------------+---------------------+\n"
                  << "  | Engine                    | Total (ms)  | Avg Clusters   | Avg Dist Evals      |\n"
                  << "  +---------------------------+-------------+----------------+---------------------+\n"
                  << "  | Brute-Force Scan          | " << std::setw(11) << std::fixed << std::setprecision(2) << bfMs
                  << " | " << std::setw(14) << "50.00 / 50"
                  << " | " << std::setw(19) << static_cast<double>(N) << " |\n"
                  << "  | Sequential M-Grid         | " << std::setw(11) << seqMs
                  << " | " << std::setw(8) << (static_cast<double>(seqClusters) / Q) << " / 50"
                  << " | " << std::setw(19) << (static_cast<double>(seqEvals) / Q) << " |\n"
                  << "  | Two-Phase Parallel M-Grid | " << std::setw(11) << parMs
                  << " | " << std::setw(8) << (static_cast<double>(parClusters) / Q) << " / 50"
                  << " | " << std::setw(19) << (static_cast<double>(parEvals) / Q) << " |\n"
                  << "  +---------------------------+-------------+----------------+---------------------+\n";
    }
}

// ============================================================================
// SUITE 5: Exact Orthogonal PCA Split-Head Early Exit & Ball/Annulus Pruning
// ============================================================================
void testPcaEarlyExitAndBallPruningExactness() {
    const std::size_t N = 1600;
    const std::size_t D = 128;
    const std::size_t Q = 40;
    const std::size_t modes = 24;

    // Generate SIFT-like non-zero-mean integer-valued 128D vectors (including close neighbors & ties)
    std::mt19937_64 rng(20261229ULL);
    std::uniform_int_distribution<int> centerDist(20, 220);
    std::normal_distribution<double> noiseDist(0.0, 12.0);
    std::uniform_int_distribution<std::size_t> modeDist(0, modes - 1);

    std::vector<std::vector<float>> centers(modes, std::vector<float>(D, 0.0f));
    for (std::size_t m = 0; m < modes; ++m) {
        for (std::size_t d = 0; d < D; ++d) {
            centers[m][d] = static_cast<float>(centerDist(rng));
        }
    }

    std::vector<float> flatBase(N * D, 0.0f);
    std::vector<OracleEntry> oracle;
    oracle.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        const std::size_t m = modeDist(rng);
        std::vector<double> rowD(D, 0.0);
        for (std::size_t d = 0; d < D; ++d) {
            const float v = std::clamp(std::round(centers[m][d] + static_cast<float>(noiseDist(rng))),
                                       0.0f, 255.0f);
            flatBase[i * D + d] = v;
            rowD[d] = static_cast<double>(v);
        }
        oracle.push_back(OracleEntry{static_cast<int>(i), std::move(rowD)});
    }

    // Inject near-neighbor differing by +1 in a single coordinate (min non-zero integer L2^2 gap = 1)
    for (std::size_t d = 0; d < D; ++d) {
        flatBase[1 * D + d] = flatBase[0 * D + d];
    }
    flatBase[1 * D + 127] = std::min(255.0f, flatBase[0 * D + 127] + 1.0f);
    for (std::size_t d = 0; d < D; ++d) {
        oracle[1].features[d] = static_cast<double>(flatBase[1 * D + d]);
    }

    std::vector<std::vector<double>> queries(Q, std::vector<double>(D, 0.0));
    queries[0] = oracle[0].features; // Exact self-query + +1 neighbor test
    for (std::size_t q = 1; q < Q; ++q) {
        const std::size_t m = modeDist(rng);
        for (std::size_t d = 0; d < D; ++d) {
            const float v = std::clamp(std::round(centers[m][d] + static_cast<float>(noiseDist(rng))),
                                       0.0f, 255.0f);
            queries[q][d] = static_cast<double>(v);
        }
    }

    auto verifyCompactEngine = [&](const std::string& label, MGrid&& grid) {
        MG_CHECK_MSG(grid.getActiveObjectCount() == N, label + ": active count");

        // Verify Q^T x' + mu exact feature recovery on sample IDs
        for (int testId : {0, 1, 17, 513, 1599}) {
            const MetricObject recovered = grid.getMetricObjectById(testId);
            MG_CHECK_MSG(recovered.id == testId && recovered.features.size() == D,
                         label + ": recovered id/dim");
            double maxFeatErr = 0.0;
            for (std::size_t d = 0; d < D; ++d) {
                maxFeatErr = std::max(maxFeatErr,
                                      std::abs(recovered.features[d] - oracle[static_cast<std::size_t>(testId)].features[d]));
            }
            MG_CHECK_MSG(maxFeatErr < 1e-3,
                         label + ": feature recovery error too large (" + std::to_string(maxFeatErr) + ")");
        }

        MGridQuery engine(std::move(grid), 4);
        std::size_t totalBallEvals = 0;

        for (std::size_t q = 0; q < Q; ++q) {
            const MetricObject qObj(queries[q]);
            const auto bf1 = bruteForceKNN(oracle, queries[q], 1, MetricType::L2);
            const auto bf10 = bruteForceKNN(oracle, queries[q], 10, MetricType::L2);
            const double rad = bf10[5].distance + 1e-3;
            const auto bfRange = bruteForceRange(oracle, queries[q], rad, MetricType::L2);

            auto checkDistanceSet = [&](const std::vector<MetricObject>& got,
                                        const std::vector<MetricObject>& expected,
                                        const std::string& modeTag) {
                MG_CHECK_MSG(got.size() == expected.size(),
                             label + " " + modeTag + " q=" + std::to_string(q) + " size mismatch");
                if (got.size() != expected.size()) {
                    return;
                }
                for (std::size_t i = 0; i < got.size(); ++i) {
                    MG_CHECK_MSG(approxEqual(got[i].distance, expected[i].distance, 1e-4, 1e-3),
                                 label + " " + modeTag + " q=" + std::to_string(q) +
                                     " dist mismatch at rank " + std::to_string(i));
                }
                // Verify returned IDs have exact oracle distance matching kth boundary
                std::set<int> gotIds;
                for (const auto& r : got) {
                    gotIds.insert(r.id);
                }
                MG_CHECK_MSG(gotIds.size() == got.size(), label + " " + modeTag + " duplicate IDs");
                if (!expected.empty()) {
                    const double kthExpected = expected.back().distance;
                    for (const auto& r : got) {
                        const double trueD = computeL2Distance(
                            queries[q], oracle[static_cast<std::size_t>(r.id)].features);
                        MG_CHECK_MSG(trueD <= kthExpected + 1e-3,
                                     label + " " + modeTag + " q=" + std::to_string(q) +
                                         " returned non-exact id=" + std::to_string(r.id));
                    }
                }
            };

            QueryStats stSeq{}, stPar{};
            const auto nnSeq = engine.searchWithStats(QueryParameter::nn(qObj, false, false), &stSeq);
            const auto nnPar = engine.searchWithStats(QueryParameter::nn(qObj, true, true, 4), &stPar);
            checkDistanceSet(nnSeq, bf1, "1-NN-seq");
            checkDistanceSet(nnPar, bf1, "1-NN-par");
            totalBallEvals += stPar.distanceEvaluations;

            const auto knnSeq = engine.search(QueryParameter::knn(qObj, 10, false, false));
            const auto knnPar = engine.search(QueryParameter::knn(qObj, 10, true, true, 4));
            checkDistanceSet(knnSeq, bf10, "10-NN-seq");
            checkDistanceSet(knnPar, bf10, "10-NN-par");

            const auto rngSeq = engine.search(QueryParameter::range(qObj, rad, false, false));
            const auto rngPar = engine.search(QueryParameter::range(qObj, rad, true, true, 4));
            checkDistanceSet(rngSeq, bfRange, "Range-seq");
            checkDistanceSet(rngPar, bfRange, "Range-par");
        }

        if (label.find("Ball") != std::string::npos) {
            const double avgEvals = static_cast<double>(totalBallEvals) / static_cast<double>(Q);
            MG_CHECK_MSG(avgEvals < 0.35 * static_cast<double>(N),
                         label + ": expected strong pruning (<35% of N), got avgEvals=" +
                             std::to_string(avgEvals));
        }
    };

    // 1. PCA Split-Head Early Exit only (RAM)
    {
        MGrid g = MGrid::buildFromFlatFloat(
            flatBase.data(), N, D, 6, 12, 24, MetricType::L2, true, "", 20, 42,
            /*enablePcaEarlyExit=*/true, /*enableBallPruning=*/false, /*pcaHeadDim=*/32);
        MG_CHECK(g.hasPcaEarlyExit() && !g.usesBallPruning() && g.getPcaHeadDim() == 32u);
        verifyCompactEngine("PCA-Only-RAM", std::move(g));
    }

    // 2. PCA Split-Head Early Exit + Exact Dual 32D/128D Ball/Annulus Pruning (RAM)
    {
        MGrid g = MGrid::buildFromFlatFloat(
            flatBase.data(), N, D, 6, 12, 24, MetricType::L2, true, "", 20, 42,
            /*enablePcaEarlyExit=*/true, /*enableBallPruning=*/true, /*pcaHeadDim=*/32);
        MG_CHECK(g.hasPcaEarlyExit() && g.usesBallPruning() && g.getPcaHeadDim() == 32u);
        const auto& headDists = g.getFlatHeadCenterDistancesFloat();
        MG_CHECK_MSG(headDists.size() == N, "PCA+Ball-RAM: flatHeadCenterDistFloat_ size == N");
        for (const auto& cl : g.getClustersRef()) {
            if (cl.flatCount == 0) {
                continue;
            }
            MG_CHECK_MSG(cl.minHeadCenterDist >= 0.0 &&
                             cl.minHeadCenterDist <= cl.headCoveringRadius + 1e-6 &&
                             cl.headCoveringRadius <= cl.coveringRadius + 1e-3,
                         "PCA+Ball-RAM: subspace covering radius <= full covering radius");
            for (std::size_t pos = 1; pos < cl.flatCount; ++pos) {
                MG_CHECK_MSG(headDists[cl.flatOffset + pos - 1] <= headDists[cl.flatOffset + pos],
                             "PCA+Ball-RAM: flatHeadCenterDistFloat_ non-decreasing within cluster");
            }
        }
        verifyCompactEngine("PCA+Ball-RAM", std::move(g));
    }

    // 3. PCA Split-Head Early Exit + Exact Dual 32D/128D Ball/Annulus Pruning (POSIX mmap tail)
    {
        const std::string mmapPath = "/tmp/mgrid_test_pca_ball_tail.mmap";
        MGrid g = MGrid::buildFromFlatFloat(
            flatBase.data(), N, D, 6, 12, 24, MetricType::L2, true, mmapPath, 20, 42,
            /*enablePcaEarlyExit=*/true, /*enableBallPruning=*/true, /*pcaHeadDim=*/32);
        MG_CHECK(g.hasPcaEarlyExit() && g.usesBallPruning() && g.isMMapBacked());
        MG_CHECK_MSG(g.getFlatHeadCenterDistancesFloat().size() == N,
                     "PCA+Ball-MMap: flatHeadCenterDistFloat_ size == N");
        verifyCompactEngine("PCA+Ball-MMap", std::move(g));
        std::remove(mmapPath.c_str());
    }

    // 4. Exact Ball/Annulus Pruning without PCA (RAM)
    {
        MGrid g = MGrid::buildFromFlatFloat(
            flatBase.data(), N, D, 6, 12, 24, MetricType::L2, true, "", 20, 42,
            /*enablePcaEarlyExit=*/false, /*enableBallPruning=*/true, /*pcaHeadDim=*/32);
        MG_CHECK(!g.hasPcaEarlyExit() && g.usesBallPruning());
        verifyCompactEngine("Ball-Only-RAM", std::move(g));
    }

    // 5. High-Dimensional (D=768, H=64) Householder PCA + Dual Annulus Exactness Verification
    {
        constexpr std::size_t hiN = 400;
        constexpr std::size_t hiD = 768;
        constexpr std::size_t hiQ = 10;
        std::mt19937_64 hiRng(20260768u);
        std::normal_distribution<float> hiNoise(0.0f, 0.3f);
        std::uniform_real_distribution<float> hiCenter(-1.0f, 1.0f);
        std::vector<float> hiModes(12 * hiD);
        for (float& v : hiModes) {
            v = hiCenter(hiRng);
        }
        std::vector<float> hiBase(hiN * hiD);
        std::vector<OracleEntry> hiOracle;
        hiOracle.reserve(hiN);
        for (std::size_t i = 0; i < hiN; ++i) {
            const std::size_t m = i % 12u;
            std::vector<double> row(hiD);
            double normSq = 0.0;
            for (std::size_t d = 0; d < hiD; ++d) {
                const float val = hiModes[m * hiD + d] + hiNoise(hiRng);
                hiBase[i * hiD + d] = val;
                normSq += static_cast<double>(val) * static_cast<double>(val);
            }
            const float inv = (normSq > 0.0) ? static_cast<float>(1.0 / std::sqrt(normSq)) : 1.0f;
            for (std::size_t d = 0; d < hiD; ++d) {
                hiBase[i * hiD + d] *= inv;
                row[d] = static_cast<double>(hiBase[i * hiD + d]);
            }
            hiOracle.push_back(OracleEntry{static_cast<int>(i), std::move(row)});
        }

        MGrid hiGrid = MGrid::buildFromFlatFloat(
            hiBase.data(), hiN, hiD, 6, 12, 16, MetricType::L2, true, "", 20, 42,
            /*enablePcaEarlyExit=*/true, /*enableBallPruning=*/true, /*pcaHeadDim=*/64);
        MG_CHECK(hiGrid.hasPcaEarlyExit() && hiGrid.usesBallPruning() && hiGrid.getPcaHeadDim() == 64u);
        MGridQuery hiEngine(std::move(hiGrid), 4);
        for (std::size_t q = 0; q < hiQ; ++q) {
            std::vector<double> qVec(hiD);
            const std::size_t m = q % 12u;
            double normSq = 0.0;
            for (std::size_t d = 0; d < hiD; ++d) {
                qVec[d] = static_cast<double>(hiModes[m * hiD + d] + hiNoise(hiRng));
                normSq += qVec[d] * qVec[d];
            }
            const double inv = (normSq > 0.0) ? (1.0 / std::sqrt(normSq)) : 1.0;
            for (double& v : qVec) {
                v *= inv;
            }
            const auto bf10 = bruteForceKNN(hiOracle, qVec, 10, MetricType::L2);
            const auto got10 = hiEngine.search(QueryParameter::knn(MetricObject(qVec), 10, true, true, 4));
            MG_CHECK(got10.size() == bf10.size());
            for (std::size_t r = 0; r < std::min(got10.size(), bf10.size()); ++r) {
                MG_CHECK_MSG(std::abs(got10[r].distance - bf10[r].distance) <= 1e-3,
                             "HighD-768 10-NN mismatch at q=" + std::to_string(q));
            }
        }
    }
}

template <typename Fn>
void runSuite(const std::string& name, Fn&& fn) {
    ++gTotalSuites;
    const int beforeFails = gFailedAssertions;
    const auto t0 = std::chrono::steady_clock::now();
    std::cout << "[RUN ] " << name << " ..." << std::flush;
    try {
        fn();
    } catch (const std::exception& ex) {
        ++gFailedAssertions;
        std::cerr << "\n  [EXCEPTION] Uncaught std::exception in " << name << ": " << ex.what() << "\n";
    } catch (...) {
        ++gFailedAssertions;
        std::cerr << "\n  [EXCEPTION] Uncaught unknown exception in " << name << "\n";
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (gFailedAssertions == beforeFails) {
        std::cout << " PASS (" << std::fixed << std::setprecision(1) << ms << " ms)\n";
    } else {
        ++gFailedSuites;
        std::cout << " FAIL (" << (gFailedAssertions - beforeFails) << " failed assertions)\n";
    }
}

} // namespace

int main() {
    std::cout << "====================================================================\n"
              << "  M-Grid ICDE 2005 Verification, Regression & Concurrency Test Suite\n"
              << "====================================================================\n";

    runSuite("Suite 1: Step-1 Bug Regressions & Minimal Counterexamples (9/9)", testStep1BugRegressions);
    runSuite("Suite 2: 100% Brute-Force Oracle Exactness (NN/KNN/Range x L2/L1/Custom x Grid/Raw)",
             testExactnessMatrixAndTies);
    runSuite("Suite 3: Dynamic Insert & Delete Invariants (ICDE 2005 Sec. 2.3)", testDynamicInsertAndDelete);
    runSuite("Suite 4: Parallel Determinism, Pruning Efficiency, R/W Stress & Benchmark",
             testParallelDeterminismPruningAndConcurrency);
    runSuite("Suite 5: Exact PCA Split-Head Early-Exit & Ball/Annulus Pruning (RAM + MMap)",
             testPcaEarlyExitAndBallPruningExactness);

    std::cout << "====================================================================\n"
              << "  Summary: " << (gTotalSuites - gFailedSuites) << "/" << gTotalSuites << " suites passed | "
              << (gTotalAssertions - gFailedAssertions) << "/" << gTotalAssertions << " assertions passed\n"
              << "====================================================================\n";

    return (gFailedAssertions == 0 && gFailedSuites == 0) ? 0 : 1;
}
