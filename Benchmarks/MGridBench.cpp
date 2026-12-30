#include "../MGrid/MGrid/MGrid.h"
#include "../MetricStructs/MetricObject.h"
#include "../Query/MGridQuery.h"
#include "../Query/QueryParameter.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {

double getPeakRssMB() {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
    }
#endif
    return 0.0;
}

bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

struct FloatMatrix {
    std::vector<float> data;
    std::size_t rows = 0;
    std::size_t dim = 0;
};

struct IntMatrix {
    std::vector<int32_t> data;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

FloatMatrix loadFvecs(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open fvecs file: " + path);
    }

    int32_t d = 0;
    if (!in.read(reinterpret_cast<char*>(&d), sizeof(int32_t)) || d <= 0) {
        throw std::runtime_error("Invalid fvecs header in: " + path);
    }

    in.seekg(0, std::ios::end);
    const std::size_t fileBytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);

    const std::size_t rowBytes = sizeof(int32_t) + static_cast<std::size_t>(d) * sizeof(float);
    std::size_t totalRows = fileBytes / rowBytes;
    if (maxRows > 0 && maxRows < totalRows) {
        totalRows = maxRows;
    }

    FloatMatrix mat;
    mat.rows = totalRows;
    mat.dim = static_cast<std::size_t>(d);
    mat.data.resize(totalRows * mat.dim);

    for (std::size_t i = 0; i < totalRows; ++i) {
        int32_t rowDim = 0;
        in.read(reinterpret_cast<char*>(&rowDim), sizeof(int32_t));
        if (!in || rowDim != d) {
            throw std::runtime_error("Corrupt fvecs row " + std::to_string(i) + " in: " + path);
        }
        in.read(reinterpret_cast<char*>(&mat.data[i * mat.dim]),
                static_cast<std::streamsize>(mat.dim * sizeof(float)));
        if (!in) {
            throw std::runtime_error("Unexpected EOF in fvecs file: " + path);
        }
    }
    return mat;
}

FloatMatrix loadBinFloat(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open binary float matrix: " + path);
    }
    uint32_t n = 0;
    uint32_t d = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    if (!in || d == 0) {
        throw std::runtime_error("Invalid .bin header in: " + path);
    }

    std::size_t rows = static_cast<std::size_t>(n);
    if (maxRows > 0 && maxRows < rows) {
        rows = maxRows;
    }

    FloatMatrix mat;
    mat.rows = rows;
    mat.dim = static_cast<std::size_t>(d);
    mat.data.resize(rows * mat.dim);
    if (rows > 0) {
        in.read(reinterpret_cast<char*>(mat.data.data()),
                static_cast<std::streamsize>(rows * mat.dim * sizeof(float)));
        if (!in) {
            throw std::runtime_error("Unexpected EOF reading .bin float matrix: " + path);
        }
    }
    return mat;
}

FloatMatrix loadFloatMatrix(const std::string& path, std::size_t maxRows) {
    if (endsWith(path, ".fvecs")) {
        return loadFvecs(path, maxRows);
    }
    return loadBinFloat(path, maxRows);
}

IntMatrix loadIvecs(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open ivecs file: " + path);
    }
    int32_t cols = 0;
    if (!in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t)) || cols <= 0) {
        throw std::runtime_error("Invalid ivecs header in: " + path);
    }
    in.seekg(0, std::ios::end);
    const std::size_t fileBytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);

    const std::size_t rowBytes = sizeof(int32_t) + static_cast<std::size_t>(cols) * sizeof(int32_t);
    std::size_t totalRows = fileBytes / rowBytes;
    if (maxRows > 0 && maxRows < totalRows) {
        totalRows = maxRows;
    }

    IntMatrix mat;
    mat.rows = totalRows;
    mat.cols = static_cast<std::size_t>(cols);
    mat.data.resize(totalRows * mat.cols);
    for (std::size_t i = 0; i < totalRows; ++i) {
        int32_t rowCols = 0;
        in.read(reinterpret_cast<char*>(&rowCols), sizeof(int32_t));
        if (!in || rowCols != cols) {
            throw std::runtime_error("Corrupt ivecs row " + std::to_string(i));
        }
        in.read(reinterpret_cast<char*>(&mat.data[i * mat.cols]),
                static_cast<std::streamsize>(mat.cols * sizeof(int32_t)));
    }
    return mat;
}

IntMatrix loadBinInt(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open ibin file: " + path);
    }
    uint32_t n = 0;
    uint32_t cols = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(uint32_t));
    if (!in || cols == 0) {
        throw std::runtime_error("Invalid .ibin header in: " + path);
    }
    std::size_t rows = static_cast<std::size_t>(n);
    if (maxRows > 0 && maxRows < rows) {
        rows = maxRows;
    }
    IntMatrix mat;
    mat.rows = rows;
    mat.cols = static_cast<std::size_t>(cols);
    mat.data.resize(rows * mat.cols);
    if (rows > 0) {
        in.read(reinterpret_cast<char*>(mat.data.data()),
                static_cast<std::streamsize>(rows * mat.cols * sizeof(int32_t)));
    }
    return mat;
}

IntMatrix loadGroundTruth(const std::string& path, std::size_t maxRows) {
    if (endsWith(path, ".ivecs")) {
        return loadIvecs(path, maxRows);
    }
    return loadBinInt(path, maxRows);
}

void generateSyntheticClustered(std::size_t n,
                                std::size_t nq,
                                std::size_t dim,
                                std::size_t numModes,
                                FloatMatrix& base,
                                FloatMatrix& queries) {
    std::mt19937_64 rng(20250101ULL);
    std::uniform_real_distribution<float> centerDist(-5.0f, 5.0f);
    std::normal_distribution<float> noiseDist(0.0f, 0.35f);
    std::uniform_int_distribution<std::size_t> modeDist(0, numModes - 1);

    std::vector<float> centers(numModes * dim);
    for (float& v : centers) {
        v = centerDist(rng);
    }

    base.rows = n;
    base.dim = dim;
    base.data.resize(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t m = modeDist(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            base.data[i * dim + d] = centers[m * dim + d] + noiseDist(rng);
        }
    }

    queries.rows = nq;
    queries.dim = dim;
    queries.data.resize(nq * dim);
    for (std::size_t i = 0; i < nq; ++i) {
        const std::size_t m = modeDist(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            queries.data[i * dim + d] = centers[m * dim + d] + noiseDist(rng);
        }
    }
}

IntMatrix computeBruteForceGT(const FloatMatrix& base,
                              const FloatMatrix& queries,
                              std::size_t k,
                              MetricType metricType) {
    IntMatrix gt;
    gt.rows = queries.rows;
    gt.cols = std::min(k, base.rows);
    gt.data.resize(gt.rows * gt.cols, -1);

    std::vector<std::pair<double, int32_t>> dists(base.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        const float* qPtr = &queries.data[q * queries.dim];
        for (std::size_t i = 0; i < base.rows; ++i) {
            const float* bPtr = &base.data[i * base.dim];
            const double d = (metricType == MetricType::L1)
                ? computeL1DistanceFloatRaw(qPtr, bPtr, base.dim)
                : computeL2DistanceFloatRaw(qPtr, bPtr, base.dim);
            dists[i] = {d, static_cast<int32_t>(i)};
        }
        std::partial_sort(dists.begin(),
                          dists.begin() + static_cast<std::ptrdiff_t>(gt.cols),
                          dists.end());
        for (std::size_t j = 0; j < gt.cols; ++j) {
            gt.data[q * gt.cols + j] = dists[j].second;
        }
    }
    return gt;
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double idx = (p / 100.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(values.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

struct ModeMetrics {
    std::string name;
    double meanUs = 0.0;
    double p50Us = 0.0;
    double p95Us = 0.0;
    double p99Us = 0.0;
    double qps = 0.0;
    double recallAtK = -1.0;
    double avgClustersVisited = 0.0;
    double avgClustersPruned = 0.0;
    double avgDistEvals = 0.0;
    double pruningRatio = 0.0;
};

double computeQueryRecall(const std::vector<MetricObject>& results,
                          const IntMatrix& gt,
                          std::size_t qIdx,
                          std::size_t k) {
    if (gt.rows <= qIdx || gt.cols == 0 || k == 0) {
        return -1.0;
    }
    const std::size_t effK = std::min(k, gt.cols);
    std::unordered_set<int> gtSet;
    gtSet.reserve(effK * 2);
    for (std::size_t j = 0; j < effK; ++j) {
        gtSet.insert(gt.data[qIdx * gt.cols + j]);
    }
    std::size_t hits = 0;
    for (std::size_t j = 0; j < std::min(effK, results.size()); ++j) {
        if (gtSet.count(results[j].id) > 0) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(effK);
}

void printUsage() {
    std::cout
        << "Usage: MGridBench [options]\n"
        << "  --dataset <path.fvecs|path.bin|synthetic>  Base dataset (default: synthetic)\n"
        << "  --queries <path.fvecs|path.bin>            Query vectors\n"
        << "  --gt <path.ivecs|path.ibin>                Optional precomputed ground-truth IDs\n"
        << "  --n <N>                                    Synthetic base size (default: 20000)\n"
        << "  --dim <D>                                  Synthetic dimension (default: 128)\n"
        << "  --nq <NQ>                                  Synthetic query count (default: 200)\n"
        << "  --max-base <limit>                         Slice first limit base vectors\n"
        << "  --max-queries <limit>                      Slice first limit query vectors\n"
        << "  --k <K>                                    Neighbors to retrieve (default: 10)\n"
        << "  --pivots <P>                               Number of pivots (default: 6)\n"
        << "  --rings <R>                                Number of rings per pivot (default: 12)\n"
        << "  --clusters <C>                             Number of clusters (default: 100)\n"
        << "  --metric <l2|l1>                           Distance metric (default: l2)\n"
        << "  --pseudo-grid <0|1>                        Use ICDE 2005 k-D pseudo-grid (default: 1)\n"
        << "  --pca-early-exit <0|1>                     Exact orthogonal PCA split-head/tail early exit (default: 0)\n"
        << "  --ball-pruning <0|1>                       Exact cluster ball & annulus binary-search pruning (default: 0)\n"
        << "  --pca-head-dim <H>                         Head dimensions kept hot in RAM for PCA early exit (default: 32)\n"
        << "  --mode <seq|par|batch|all>                 Execution mode (default: all)\n"
        << "  --threads <W>                              Worker threads (default: hardware_concurrency)\n"
        << "  --mmap-file <path>                         Disk-backed POSIX mmap Level-3 file\n"
        << "  --warmup <count>                           Warmup queries (default: 20)\n"
        << "  --out-json <path>                          Write structured JSON results\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string datasetPath = "synthetic";
    std::string queriesPath;
    std::string gtPath;
    std::string metricStr = "l2";
    std::string mode = "all";
    std::string mmapFile;
    std::string outJsonPath;

    std::size_t synN = 20000;
    std::size_t synDim = 128;
    std::size_t synNq = 200;
    std::size_t maxBase = 0;
    std::size_t maxQueries = 0;
    int k = 10;
    int numPivots = 6;
    int numRings = 12;
    int numClusters = 100;
    bool usePseudoGrid = true;
    bool enablePcaEarlyExit = false;
    bool enableBallPruning = false;
    std::size_t pcaHeadDim = 32;
    std::size_t numThreads = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    std::size_t warmupCount = 20;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto requireVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--dataset") {
            datasetPath = requireVal(arg);
        } else if (arg == "--queries") {
            queriesPath = requireVal(arg);
        } else if (arg == "--gt") {
            gtPath = requireVal(arg);
        } else if (arg == "--n") {
            synN = std::stoull(requireVal(arg));
        } else if (arg == "--dim") {
            synDim = std::stoull(requireVal(arg));
        } else if (arg == "--nq") {
            synNq = std::stoull(requireVal(arg));
        } else if (arg == "--max-base") {
            maxBase = std::stoull(requireVal(arg));
        } else if (arg == "--max-queries") {
            maxQueries = std::stoull(requireVal(arg));
        } else if (arg == "--k") {
            k = std::stoi(requireVal(arg));
        } else if (arg == "--pivots") {
            numPivots = std::stoi(requireVal(arg));
        } else if (arg == "--rings") {
            numRings = std::stoi(requireVal(arg));
        } else if (arg == "--clusters") {
            numClusters = std::stoi(requireVal(arg));
        } else if (arg == "--metric") {
            metricStr = requireVal(arg);
        } else if (arg == "--pseudo-grid") {
            usePseudoGrid = (std::stoi(requireVal(arg)) != 0);
        } else if (arg == "--pca-early-exit") {
            enablePcaEarlyExit = (std::stoi(requireVal(arg)) != 0);
        } else if (arg == "--ball-pruning") {
            enableBallPruning = (std::stoi(requireVal(arg)) != 0);
        } else if (arg == "--pca-head-dim") {
            pcaHeadDim = std::stoull(requireVal(arg));
        } else if (arg == "--mode") {
            mode = requireVal(arg);
        } else if (arg == "--threads") {
            numThreads = std::stoull(requireVal(arg));
        } else if (arg == "--mmap-file") {
            mmapFile = requireVal(arg);
        } else if (arg == "--warmup") {
            warmupCount = std::stoull(requireVal(arg));
        } else if (arg == "--out-json") {
            outJsonPath = requireVal(arg);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage();
            return 1;
        }
    }

    const MetricType metricType = (metricStr == "l1") ? MetricType::L1 : MetricType::L2;

    FloatMatrix base;
    FloatMatrix queries;
    IntMatrix gt;

    if (datasetPath == "synthetic") {
        const std::size_t n = (maxBase > 0) ? maxBase : synN;
        const std::size_t nq = (maxQueries > 0) ? maxQueries : synNq;
        generateSyntheticClustered(n, nq, synDim, 32, base, queries);
        if (n <= 50000) {
            gt = computeBruteForceGT(base, queries, static_cast<std::size_t>(k), metricType);
        }
    } else {
        base = loadFloatMatrix(datasetPath, maxBase);
        if (queriesPath.empty()) {
            throw std::invalid_argument("--queries is required when --dataset is a file");
        }
        queries = loadFloatMatrix(queriesPath, maxQueries);
        if (base.dim != queries.dim) {
            throw std::invalid_argument("Base and query dimensions do not match");
        }
        if (!gtPath.empty()) {
            gt = loadGroundTruth(gtPath, queries.rows);
        } else if (base.rows <= 50000) {
            gt = computeBruteForceGT(base, queries, static_cast<std::size_t>(k), metricType);
        }
    }

    // Build M-Grid directly from flat float32 array (zero double-vector duplication)
    const auto tBuildStart = std::chrono::steady_clock::now();
    MGrid grid = MGrid::buildFromFlatFloat(
        base.data.data(),
        base.rows,
        base.dim,
        numPivots,
        numRings,
        numClusters,
        metricType,
        usePseudoGrid,
        mmapFile,
        25,
        42,
        enablePcaEarlyExit,
        enableBallPruning,
        pcaHeadDim);
    const auto tBuildEnd = std::chrono::steady_clock::now();
    const double buildMs =
        std::chrono::duration<double, std::milli>(tBuildEnd - tBuildStart).count();

    const std::size_t baseRows = base.rows;
    const std::size_t dim = base.dim;
    const bool actualPca = grid.hasPcaEarlyExit();
    const bool actualBall = grid.usesBallPruning();
    const std::size_t actualHeadDim = grid.getPcaHeadDim();
    const double indexMB = static_cast<double>(grid.estimatedMemoryBytes()) / (1024.0 * 1024.0);

    // Free raw input base matrix immediately after build to keep Peak RSS minimal
    std::vector<float>().swap(base.data);

    // Convert query matrix to double vectors once outside timed query loop
    std::vector<MetricObject> queryObjects;
    queryObjects.reserve(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) {
        std::vector<double> qVec(dim);
        const float* src = &queries.data[q * dim];
        for (std::size_t d = 0; d < dim; ++d) {
            qVec[d] = static_cast<double>(src[d]);
        }
        queryObjects.emplace_back(static_cast<int>(q), std::move(qVec), 0.0);
    }
    std::vector<float>().swap(queries.data);

    MGridQuery engine(std::move(grid), numThreads);

    auto makeParam = [&](const MetricObject& qObj, bool parallel, bool forcePar) {
        if (k == 1) {
            return QueryParameter::nn(qObj, parallel, forcePar, numThreads);
        }
        return QueryParameter::knn(qObj, k, parallel, forcePar, numThreads);
    };

    auto runSingleQueryMode = [&](const std::string& label, bool parallel, bool forcePar) -> ModeMetrics {
        ModeMetrics m;
        m.name = label;

        const std::size_t wCount = std::min(warmupCount, queryObjects.size());
        for (std::size_t i = 0; i < wCount; ++i) {
            (void)engine.search(makeParam(queryObjects[i], parallel, forcePar));
        }

        std::vector<double> latenciesUs;
        latenciesUs.reserve(queryObjects.size());
        double totalVisited = 0.0;
        double totalPruned = 0.0;
        double totalEvals = 0.0;
        double totalRecall = 0.0;
        std::size_t recallCount = 0;

        const auto tAllStart = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < queryObjects.size(); ++i) {
            QueryStats st{};
            const auto res = engine.searchWithStats(makeParam(queryObjects[i], parallel, forcePar), &st);
            latenciesUs.push_back(st.elapsedMicros);
            totalVisited += static_cast<double>(st.clustersVisited);
            totalPruned += static_cast<double>(st.clustersPruned);
            totalEvals += static_cast<double>(st.distanceEvaluations);
            if (gt.rows > i) {
                totalRecall += computeQueryRecall(res, gt, i, static_cast<std::size_t>(k));
                ++recallCount;
            }
        }
        const auto tAllEnd = std::chrono::steady_clock::now();
        const double totalSec =
            std::chrono::duration<double>(tAllEnd - tAllStart).count();

        const double nq = static_cast<double>(std::max<std::size_t>(1, queryObjects.size()));
        m.meanUs = std::accumulate(latenciesUs.begin(), latenciesUs.end(), 0.0) / nq;
        m.p50Us = percentile(latenciesUs, 50.0);
        m.p95Us = percentile(latenciesUs, 95.0);
        m.p99Us = percentile(latenciesUs, 99.0);
        m.qps = (totalSec > 0.0) ? (nq / totalSec) : 0.0;
        m.avgClustersVisited = totalVisited / nq;
        m.avgClustersPruned = totalPruned / nq;
        m.avgDistEvals = totalEvals / nq;
        m.pruningRatio = (m.avgDistEvals > 0.0) ? (static_cast<double>(baseRows) / m.avgDistEvals) : 0.0;
        m.recallAtK = (recallCount > 0) ? (totalRecall / static_cast<double>(recallCount)) : -1.0;
        return m;
    };

    auto runBatchedThroughputMode = [&]() -> ModeMetrics {
        ModeMetrics m;
        m.name = "mgrid_batch_" + std::to_string(numThreads) + "t";

        const std::size_t nq = queryObjects.size();
        std::vector<double> latenciesUs(nq, 0.0);
        std::vector<double> recalls(nq, -1.0);
        std::vector<QueryStats> statsVec(nq);
        std::atomic<std::size_t> nextQ{0};

        const auto tStart = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        workers.reserve(numThreads);
        for (std::size_t w = 0; w < numThreads; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    const std::size_t qIdx = nextQ.fetch_add(1, std::memory_order_relaxed);
                    if (qIdx >= nq) {
                        break;
                    }
                    QueryStats st{};
                    const auto res = engine.searchWithStats(makeParam(queryObjects[qIdx], false, false), &st);
                    latenciesUs[qIdx] = st.elapsedMicros;
                    statsVec[qIdx] = st;
                    if (gt.rows > qIdx) {
                        recalls[qIdx] = computeQueryRecall(res, gt, qIdx, static_cast<std::size_t>(k));
                    }
                }
            });
        }
        for (auto& t : workers) {
            t.join();
        }
        const auto tEnd = std::chrono::steady_clock::now();
        const double totalSec = std::chrono::duration<double>(tEnd - tStart).count();

        double totalVisited = 0.0;
        double totalPruned = 0.0;
        double totalEvals = 0.0;
        double totalRecall = 0.0;
        std::size_t recallCount = 0;
        for (std::size_t i = 0; i < nq; ++i) {
            totalVisited += static_cast<double>(statsVec[i].clustersVisited);
            totalPruned += static_cast<double>(statsVec[i].clustersPruned);
            totalEvals += static_cast<double>(statsVec[i].distanceEvaluations);
            if (recalls[i] >= 0.0) {
                totalRecall += recalls[i];
                ++recallCount;
            }
        }

        const double denom = static_cast<double>(std::max<std::size_t>(1, nq));
        m.meanUs = std::accumulate(latenciesUs.begin(), latenciesUs.end(), 0.0) / denom;
        m.p50Us = percentile(latenciesUs, 50.0);
        m.p95Us = percentile(latenciesUs, 95.0);
        m.p99Us = percentile(latenciesUs, 99.0);
        m.qps = (totalSec > 0.0) ? (denom / totalSec) : 0.0;
        m.avgClustersVisited = totalVisited / denom;
        m.avgClustersPruned = totalPruned / denom;
        m.avgDistEvals = totalEvals / denom;
        m.pruningRatio = (m.avgDistEvals > 0.0) ? (static_cast<double>(baseRows) / m.avgDistEvals) : 0.0;
        m.recallAtK = (recallCount > 0) ? (totalRecall / static_cast<double>(recallCount)) : -1.0;
        return m;
    };

    std::vector<ModeMetrics> results;
    if (mode == "seq" || mode == "all") {
        results.push_back(runSingleQueryMode("mgrid_seq", false, false));
    }
    if (mode == "par" || mode == "all") {
        results.push_back(runSingleQueryMode("mgrid_par_" + std::to_string(numThreads) + "t", true, true));
    }
    if (mode == "batch" || mode == "all") {
        results.push_back(runBatchedThroughputMode());
    }

    const double peakRssMB = getPeakRssMB();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== M-Grid Benchmark Summary ===\n";
    std::cout << "Dataset: " << datasetPath << " | N=" << baseRows << " D=" << dim
              << " NQ=" << queryObjects.size() << " K=" << k
              << " | Metric=" << metricStr
              << " | Pivots=" << numPivots << " Rings=" << numRings << " Clusters=" << numClusters
              << " | PCA=" << (actualPca ? ("yes(H=" + std::to_string(actualHeadDim) + ")") : "no")
              << " | Ball=" << (actualBall ? "yes" : "no")
              << " | MMap=" << (!mmapFile.empty() ? "yes" : "no") << "\n";
    std::cout << "Build: " << buildMs << " ms | Index RAM: " << indexMB
              << " MB | Peak RSS: " << peakRssMB << " MB\n\n";

    for (const auto& r : results) {
        std::cout << "[" << r.name << "] "
                  << "QPS=" << r.qps
                  << " | p50=" << r.p50Us << " us"
                  << " | p95=" << r.p95Us << " us"
                  << " | p99=" << r.p99Us << " us"
                  << " | mean=" << r.meanUs << " us"
                  << " | avgEvals=" << r.avgDistEvals << "/" << baseRows
                  << " (" << r.pruningRatio << "x prune)"
                  << " | clustersVisited=" << r.avgClustersVisited;
        if (r.recallAtK >= 0.0) {
            std::cout << " | Recall@" << k << "=" << std::setprecision(4) << r.recallAtK
                      << std::setprecision(2);
        }
        std::cout << "\n";
    }

    if (!outJsonPath.empty()) {
        std::ofstream out(outJsonPath, std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to open JSON output file: " + outJsonPath);
        }
        out << std::fixed << std::setprecision(6);
        out << "{\n";
        out << "  \"engine\": \"MGrid\",\n";
        out << "  \"n\": " << baseRows << ",\n";
        out << "  \"dim\": " << dim << ",\n";
        out << "  \"nq\": " << queryObjects.size() << ",\n";
        out << "  \"k\": " << k << ",\n";
        out << "  \"metric\": \"" << metricStr << "\",\n";
        out << "  \"pivots\": " << numPivots << ",\n";
        out << "  \"rings\": " << numRings << ",\n";
        out << "  \"clusters\": " << numClusters << ",\n";
        out << "  \"pseudo_grid\": " << (usePseudoGrid ? "true" : "false") << ",\n";
        out << "  \"pca_early_exit\": " << (actualPca ? "true" : "false") << ",\n";
        out << "  \"ball_pruning\": " << (actualBall ? "true" : "false") << ",\n";
        out << "  \"pca_head_dim\": " << actualHeadDim << ",\n";
        out << "  \"mmap\": " << (!mmapFile.empty() ? "true" : "false") << ",\n";
        out << "  \"threads\": " << numThreads << ",\n";
        out << "  \"build_ms\": " << buildMs << ",\n";
        out << "  \"index_mb\": " << indexMB << ",\n";
        out << "  \"peak_rss_mb\": " << peakRssMB << ",\n";
        out << "  \"runs\": [\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            out << "    {\n";
            out << "      \"name\": \"" << r.name << "\",\n";
            out << "      \"mean_us\": " << r.meanUs << ",\n";
            out << "      \"p50_us\": " << r.p50Us << ",\n";
            out << "      \"p95_us\": " << r.p95Us << ",\n";
            out << "      \"p99_us\": " << r.p99Us << ",\n";
            out << "      \"qps\": " << r.qps << ",\n";
            out << "      \"recall_at_k\": " << r.recallAtK << ",\n";
            out << "      \"avg_clusters_visited\": " << r.avgClustersVisited << ",\n";
            out << "      \"avg_clusters_pruned\": " << r.avgClustersPruned << ",\n";
            out << "      \"avg_dist_evals\": " << r.avgDistEvals << ",\n";
            out << "      \"pruning_ratio\": " << r.pruningRatio << "\n";
            out << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        out << "  ]\n";
        out << "}\n";
    }

    return 0;
}
