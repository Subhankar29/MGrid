#ifndef DATASET_GENERATOR_H
#define DATASET_GENERATOR_H

#include <cstdint>
#include <optional>
#include <vector>

class DataSetGenerator {
public:
    DataSetGenerator(int n, int m);
    DataSetGenerator(int n, int m, std::uint64_t seed);

    std::vector<std::vector<double>> generateDataUsingUniformDistribution() const;
    std::vector<std::vector<double>> generateDataNonUniformDistribution() const;

    // ICDE 2005 Sec. 3 unit-hypercube clustered + uniform noise benchmark generator
    std::vector<std::vector<double>> generatePaperBenchmarkData(
        int numClusters = 100,
        double noiseRatio = 0.20,
        double maxClusterSpread = 0.01) const;

private:
    int numberOfRows;
    int numberOfCols;
    std::optional<std::uint64_t> seed_;
};

#endif // DATASET_GENERATOR_H
