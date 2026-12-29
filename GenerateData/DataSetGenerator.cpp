#include "DataSetGenerator.h"
#include <algorithm>
#include <random>

DataSetGenerator::DataSetGenerator(int n, int m)
    : numberOfRows(n), numberOfCols(m), seed_(std::nullopt) {}

DataSetGenerator::DataSetGenerator(int n, int m, std::uint64_t seed)
    : numberOfRows(n), numberOfCols(m), seed_(seed) {}

std::vector<std::vector<double>> DataSetGenerator::generateDataUsingUniformDistribution() const {
    if (numberOfRows <= 0 || numberOfCols <= 0) {
        return {};
    }

    std::vector<std::vector<double>> data(
        static_cast<std::size_t>(numberOfRows),
        std::vector<double>(static_cast<std::size_t>(numberOfCols), 0.0));

    std::mt19937_64 gen;
    if (seed_.has_value()) {
        gen.seed(*seed_);
    } else {
        std::random_device rd;
        gen.seed((static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()));
    }

    std::uniform_real_distribution<double> dis(0.0, 1.0);
    for (int i = 0; i < numberOfRows; ++i) {
        auto& row = data[static_cast<std::size_t>(i)];
        for (int j = 0; j < numberOfCols; ++j) {
            row[static_cast<std::size_t>(j)] = dis(gen);
        }
    }

    return data;
}

std::vector<std::vector<double>> DataSetGenerator::generateDataNonUniformDistribution() const {
    if (numberOfRows <= 0 || numberOfCols <= 0) {
        return {};
    }

    std::vector<std::vector<double>> data(
        static_cast<std::size_t>(numberOfRows),
        std::vector<double>(static_cast<std::size_t>(numberOfCols), 0.0));

    const std::vector<double> means = {-2.0, 2.0};
    const std::vector<double> stdevs = {1.0, 0.5};
    const std::vector<double> weights = {0.3, 0.7};

    std::mt19937_64 gen;
    if (seed_.has_value()) {
        gen.seed(*seed_);
    } else {
        std::random_device rd;
        gen.seed((static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()));
    }

    std::discrete_distribution<int> component(weights.begin(), weights.end());
    std::normal_distribution<double> normal(0.0, 1.0);

    for (int i = 0; i < numberOfRows; ++i) {
        const int k = component(gen);
        const double mean = means[static_cast<std::size_t>(k)];
        const double stddev = stdevs[static_cast<std::size_t>(k)];
        auto& row = data[static_cast<std::size_t>(i)];
        for (int j = 0; j < numberOfCols; ++j) {
            row[static_cast<std::size_t>(j)] = mean + normal(gen) * stddev;
        }
    }

    return data;
}

std::vector<std::vector<double>> DataSetGenerator::generatePaperBenchmarkData(
    int numClusters,
    double noiseRatio,
    double maxClusterSpread) const {
    if (numberOfRows <= 0 || numberOfCols <= 0) {
        return {};
    }

    const int effClusters = std::max(1, numClusters);
    const double clampedNoise = std::clamp(noiseRatio, 0.0, 1.0);
    const double spread = std::max(0.0, maxClusterSpread);

    std::vector<std::vector<double>> data(
        static_cast<std::size_t>(numberOfRows),
        std::vector<double>(static_cast<std::size_t>(numberOfCols), 0.0));

    std::mt19937_64 gen;
    if (seed_.has_value()) {
        gen.seed(*seed_);
    } else {
        std::random_device rd;
        gen.seed((static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()));
    }

    std::uniform_real_distribution<double> unitDist(0.0, 1.0);

    std::vector<std::vector<double>> seeds(
        static_cast<std::size_t>(effClusters),
        std::vector<double>(static_cast<std::size_t>(numberOfCols), 0.0));
    std::vector<double> clusterWeights(static_cast<std::size_t>(effClusters), 0.0);

    for (int c = 0; c < effClusters; ++c) {
        for (int j = 0; j < numberOfCols; ++j) {
            seeds[static_cast<std::size_t>(c)][static_cast<std::size_t>(j)] = unitDist(gen);
        }
        // Skewed weight distribution matching ICDE 2005 Fig. 8 (~1.8x down to ~0.6x)
        const double frac = (effClusters > 1)
            ? static_cast<double>(c) / static_cast<double>(effClusters - 1)
            : 0.0;
        clusterWeights[static_cast<std::size_t>(c)] = 1.8 - 1.2 * frac;
    }

    std::discrete_distribution<int> clusterPicker(clusterWeights.begin(), clusterWeights.end());
    std::uniform_real_distribution<double> offsetDist(-spread, spread);

    const int noiseCount = static_cast<int>(clampedNoise * static_cast<double>(numberOfRows));
    const int clusteredCount = numberOfRows - noiseCount;

    for (int i = 0; i < clusteredCount; ++i) {
        const int c = clusterPicker(gen);
        const double cScale = clusterWeights[static_cast<std::size_t>(c)] / 1.2;
        auto& row = data[static_cast<std::size_t>(i)];
        for (int j = 0; j < numberOfCols; ++j) {
            const double v = seeds[static_cast<std::size_t>(c)][static_cast<std::size_t>(j)] +
                             offsetDist(gen) * cScale;
            row[static_cast<std::size_t>(j)] = std::clamp(v, 0.0, 1.0);
        }
    }

    for (int i = clusteredCount; i < numberOfRows; ++i) {
        auto& row = data[static_cast<std::size_t>(i)];
        for (int j = 0; j < numberOfCols; ++j) {
            row[static_cast<std::size_t>(j)] = unitDist(gen);
        }
    }

    return data;
}
