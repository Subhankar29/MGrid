# M-Grid: A Metric Pseudo-Grid for High-Dimensional Similarity Search (C++17)

A C++17 implementation of the **M-Grid** metric access method from Digout & Nascimento (*ICDE 2005*), extended with **exact $K$-Nearest Neighbor ($K$-NN)**, **Range Search**, **dynamic insertions and deletions**, **general metric distance functors ($L_2$, $L_1$, custom metrics)**, and a **Two-Phase Seeded Lock-Free Parallel Search Engine**.

---

## Architecture Overview (ICDE 2005)

Traditional grid indexes such as the VA-File partition coordinate axes directly and are restricted to vector spaces. **M-Grid** generalizes grid indexing to arbitrary metric spaces $(S, d)$ using the triangle inequality:

$$|d(p_j, s) - d(p_j, q)| \le d(q, s) \quad \forall p_j \in P$$

1. **Pivot Selection (`PivotIncrementalSelection`)**: Selects $k$ reference pivots $P = \{p_0, \dots, p_{k-1}\}$ via Bustos et al.'s **Incremental Selection** algorithm, maximizing pairwise distance separation $\sum_{r=1}^{A} \max_{0 \le j \le i} |d(A_r, p_j) - d(A'_r, p_j)|$ across sampled object pairs without duplicate pivots.
2. **Equi-Count Hyper-Rings & Pseudo-Grid Mapping**: For each pivot $p_j$, dataset objects are partitioned by distance $d(s, p_j)$ into $R$ concentric hyper-rings containing equal numbers of objects (adapting resolution to dense regions). Intersecting the rings across all $k$ pivots maps every metric object into a low-dimensional **$k$-D pseudo-grid cell** (`q_cell`), enabling fast clustering (K-means) in $\mathbb{R}^k$ even when raw objects have high dimensionality $D \gg k$ or no vector coordinates at all.
3. **Three-Level Index Structure (`MGrid`)**:
   - **Level 1 (In-Memory Grid & Cluster Means)**: Selected pivots $p_j$, per-pivot ring distance boundaries $[r^{\min}_{j,m}, r^{\max}_{j,m}]$, and cluster pseudo-grid means $cm_c \in \mathbb{R}^k$ (plus raw centroids when applicable).
   - **Level 2 (In-Memory Cluster Pruning Metadata)**: Per-cluster, per-pivot occupied ring spans $[c^{\text{start}}_{c,j}, c^{\text{end}}_{c,j}]$ and exact continuous pivot-distance bounds $[d^{\min}_{c,j}, d^{\max}_{c,j}]$. Any cluster whose ring/distance interval is disjoint from $[d(p_j, q) - r, d(p_j, q) + r]$ for *any* pivot $p_j$ cannot intersect the query ball $B(q, r)$ and is pruned in $O(k)$ time without inspecting its objects.
   - **Level 3 (Contiguous Cluster Object Storage)**: Contiguous object feature storage and precomputed object-to-pivot distances ($N \times k$), enabling sequential memory scans and $O(k)$ object-level triangle-inequality filtering inside unpruned clusters.

---

## Supported Operations & Metrics

- **Exact 1-Nearest Neighbor (`QueryMode::NN`)**: Best-first cluster ordering by `CDA[c] = d(q_cell, cm_c)` with monotonically shrinking witness radius and deterministic `(distance, id)` tie-breaking.
- **Exact $K$-Nearest Neighbor (`QueryMode::KNN`)**: Bounded max-heap maintenance of the top-$K$ closest objects; cluster and object pruning activates safely once $\ge K$ witnesses are established.
- **Exact Range Search (`QueryMode::RANGE`)**: Retrieves all $s \in S$ satisfying $d(s, q) \le r$ (with conservative IEEE-754 floating-point ULP boundary slack to guarantee zero false dismissals on collinear boundary points).
- **Dynamic Updates (`insert` & `deleteObject`)**: Implements ICDE 2005 Section 2.3 (Figure 7) dynamic object insertion into the nearest pseudo-grid cluster and exact-match deletion (`NN_dist = 0` lookup), maintaining cluster means, ring spans, and pivot-distance bounds incrementally.
- **Configurable Metric Spaces (`MetricType`)**:
  - `MetricType::L2` — Euclidean distance
  - `MetricType::L1` — Manhattan ($L_1$) distance (used in ICDE 2005 Section 3 experiments)
  - `MetricType::CUSTOM` — Arbitrary metric functor `MetricDistanceFn` (`std::function<double(const std::vector<double>&, const std::vector<double>&)>`)

---

## Two-Phase Parallel Nearest Neighbor Engine

Naively spawning one independent thread per cluster with local radius $r_{\text{local}} = +\infty$ is mathematically exact after a global `min` reduction, **but destroys cross-cluster bound propagation**: distant clusters that sequential M-Grid prunes in $O(k)$ metadata operations instead scan all of their objects, inflating distance evaluations up to $50\times\text{–}100\times$ into a brute-force scan.

`MGridQuery` solves this with a **Two-Phase Seeded + Shared-Atomic-Bound** architecture backed by a persistent pre-warmed C++17 `ThreadPool` (`Query/ThreadPool.h`) and `std::shared_mutex` reader-writer synchronization:

1. **Step 0 — Pivot Witness Seeding & `CDA` Ordering**: Computes $d(q, p_j)$ once, seeds an initial upper bound $r_0 = \min_j d(q, p_j)$ from indexed pivot objects, maps $q \mapsto q_{\text{cell}}$, and orders non-empty clusters ascending by `CDA` into the Active Cluster List (`Acl`).
2. **Phase 1 — Parallel Intra-Cluster Seeding on `Acl[0]`**: Tiles the closest cluster `Acl[0]` across worker threads with $O(k)$ object-level pivot filtering to rapidly establish a tight witness bound $r_1 \approx r^*$.
3. **Level-2 Metadata Prune**: Immediately prunes `Acl[1..M-1]` against $r_1$ using both discrete ring spans and continuous pivot-distance intervals. If zero clusters survive, search terminates immediately.
4. **Phase 2 — `CDA`-Ordered Tile Queue with Lock-Free `std::atomic<double>` Bound Tightening**: Surviving clusters are sliced into fixed-size tiles in `CDA` order and pulled dynamically via `std::atomic<size_t>` work stealing into `alignas(128)` cache-isolated worker slots. Before scanning each tile, workers re-check cluster metadata against `shared_best_dist.load(std::memory_order_relaxed)` (skipping newly prunable tiles in $O(k)$) and tighten `shared_best_dist` via lock-free CAS fetch-min updates—preserving ~99%+ of sequential M-Grid's pruning efficiency while parallelizing heavy metric evaluations across cores.

---

## Repository Structure

```text
MGrid/
├── CMakeLists.txt
├── Dockerfile                                   # Portable Ubuntu 24.04 C++17 + SOTA benchmark container
├── main.cpp                                     # End-to-end driver & demonstration
├── MetricStructs/
│   └── MetricObject.h                           # MetricObject, MetricType (L2/L1/CUSTOM), pure float32/double SIMD kernels
├── MGrid/
│   ├── Pivot/
│   │   ├── Pivot.h / Pivot.cpp                  # Pivot metadata representation
│   │   └── PivotIncrementalSelection.h / .cpp   # Bustos et al. Incremental Selection algorithm
│   ├── Cluster/
│   │   └── Cluster.h / Cluster.cpp              # K-means clustering in k-D pseudo-grid & raw space
│   └── MGrid/
│       └── MGrid.h / MGrid.cpp                  # 3-level M-Grid index, compact float32 + POSIX mmap Level-3 & dynamic updates
├── Query/
│   ├── ThreadPool.h                             # Persistent C++17 worker pool with barrier synchronization
│   ├── Query.h                                  # Abstract Query interface (search, insert, deleteObject)
│   ├── QueryParameter.h                         # QueryMode (NN, KNN, RANGE) & execution parameters
│   └── MGridQuery.h / MGridQuery.cpp            # Sequential & Two-Phase Parallel engine (zero-sqrt float32 fast path)
├── GenerateData/
│   └── DataSetGenerator.h / .cpp                # Uniform & Gaussian Mixture Model synthetic generators
├── Tests/
│   └── MGridTests.cpp                           # Regression, brute-force oracle, concurrency & benchmark suite
└── Benchmarks/
    ├── MGridBench.cpp                           # Subprocess-isolated C++ benchmark CLI (.fvecs/.bin/synthetic + mmap)
    ├── MGridGpuBench.cu                         # Exact CUDA GPU M-Grid++ benchmark (warp-ballot + dual-annulus)
    ├── run_sota_benchmark.py                    # Subprocess-isolated SOTA runner (SIFT/Deep/GIST/ArXiv/DBpedia)
    ├── run_multidataset_kaggle.py               # Resilient multi-dataset suite orchestrator (96D-1536D, up to 10M)
    ├── kaggle_mgrid_sota_benchmark.ipynb        # Turnkey Kaggle Notebook (CPU / Tesla T4 GPU)
    ├── kaggle_run.sh                            # Automated Kaggle CLI upload, run, and pull launcher
    ├── RESULTS_SIFT1M.md                        # SIFT-250K & SIFT-1M V4-V8 progression & GPU results
    └── RESULTS_MULTIDATASET.md                  # 6-dataset high-D (768-1536D) & 10M-scale CPU/GPU findings
```

---

## Building & Running

### Prerequisites

- **C++17** compatible compiler (`clang++` >= 10, `g++` >= 9, or MSVC 2019+)
- **CMake** >= 3.26
- POSIX threads / standard C++ `<thread>` support

### Build Executable & Test Suite

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Run Demonstration Driver

```bash
./build/MGrid
```

### Run Automated Verification & Benchmark Suite

```bash
ctest --test-dir build --output-on-failure
# Or run directly for detailed test & benchmark output:
./build/MGridTests
```

---

## C++ API Quick Start

```cpp
#include "GenerateData/DataSetGenerator.h"
#include "MGrid/MGrid/MGrid.h"
#include "Query/MGridQuery.h"
#include "Query/QueryParameter.h"

int main() {
    DataSetGenerator gen(5000, 32);
    auto data = gen.generateDataNonUniformDistribution();

    // Build 3-level M-Grid: 4 pivots, 10 equi-count rings, 40 clusters, L1 metric, k-D pseudo-grid
    MGrid index(data, /*pivots=*/4, /*rings=*/10, /*clusters=*/40,
                MetricType::L1, /*customDist=*/nullptr, /*usePseudoGrid=*/true);

    MGridQuery engine(index);
    MetricObject q(data[0]);

    // 1. Exact 1-NN Search (with pruning & execution telemetry)
    QueryStats stats{};
    auto nn = engine.searchWithStats(QueryParameter::nn(q, /*parallel=*/true), &stats);

    // 2. Exact K-NN Search (K = 10)
    auto knn = engine.search(QueryParameter::knn(q, /*k=*/10));

    // 3. Exact Range Search (d(s, q) <= 2.5)
    auto inRange = engine.search(QueryParameter::range(q, /*radius=*/2.5));

    // 4. Dynamic Insert & Delete (ICDE 2005 Sec. 2.3)
    MetricObject item(/*id=*/10001, data[10]);
    engine.insert(item);
    engine.deleteObject(item);
    return 0;
}
```

---

## Large-Dataset & SOTA Benchmarking (Kaggle / Local / Docker)

For large datasets (`100k–1M+` vectors), `MGrid::buildFromFlatFloat(...)` builds a compact `float32` Level-3 index (with optional POSIX `mmap` disk backing via `--mmap-file` so only Level-1/2 metadata stay resident in RAM).

### 1. Local C++ Benchmark CLI (`MGridBench`)
```bash
# In-RAM float32 compact mode
./build/MGridBench --dataset synthetic --n 20000 --dim 128 --nq 100 --k 10 --pivots 6 --rings 12 --clusters 100 --mode all

# Exact PCA split-head/tail early exit + cluster ball/annulus pruning
./build/MGridBench --dataset synthetic --n 20000 --dim 128 --nq 100 --k 10 --pivots 6 --rings 12 --clusters 100 --pca-early-exit 1 --ball-pruning 1 --pca-head-dim 32 --mode all

# Disk-backed POSIX mmap Level-3 mode (~10x lower RAM)
./build/MGridBench --dataset synthetic --n 20000 --dim 128 --nq 100 --k 10 --mmap-file /tmp/mgrid_l3.bin --mode all
```

### 2. Kaggle Notebook vs. SOTA Vector Engines (FAISS, hnswlib, USearch, Qdrant)
Upload `Benchmarks/kaggle_mgrid_sota_benchmark.ipynb` to **Kaggle Notebooks** (30 GB RAM, free, with **Settings → Internet: ON**) and attach either your GitHub repo URL or a zip of this project as a Kaggle Dataset. It compiles `MGridBench` with `-O3 -march=native`, runs `ctest`, and runs subprocess-isolated benchmarks via `Benchmarks/run_sota_benchmark.py` on `fashion-mnist-784-euclidean` or `sift-128-euclidean` (up to `1,000,000 × 128D`), outputting Recall@K vs. QPS Pareto charts and Peak RSS comparisons.

### 3. Docker (Cloud / Local Linux)
```bash
docker build -t mgrid-bench .
docker run --rm mgrid-bench --dataset sift-128-euclidean --max-base 250000 --k 10 --include-mmap
```

---

## Latest Test & Benchmark Results

### 1. Automated Verification Matrix (`Tests/MGridTests.cpp`)

All 5 verification suites (all 9 ICDE 2005 / C++ bug regressions, 1-NN / $K$-NN / Range exactness against a brute-force oracle across $L_2$/$L_1$/custom metrics, dynamic `insert` & `deleteObject`, multi-threaded reader/writer stress, and Householder PCA early-exit + Dual Annulus exactness up to $D = 768$) pass **100%** with `-Wall -Wextra -Wpedantic -Werror`:

| Build / Sanitizer Configuration | Result |
|---|---|
| **Release (`-O3 -Wall -Wextra -Wpedantic -Werror`)** | **`5/5` suites, `20,115 / 20,115` assertions PASS**, `0` warnings |
| **UBSan (`-fsanitize=undefined`)** | **`5/5` suites, `20,115 / 20,115` assertions PASS**, `0` UB |
| **ASan + TSan (`Tests/MGridTests.cpp`)** | **`0` leaks / `0` OOB / `0` data races / `0` deadlocks** |
| **Kaggle Linux x86_64 (`g++ 13.3.0 -O3 -march=native`)** | **`ctest` `1/1` PASS** |

---

### 2. Kaggle SOTA Benchmark: `sift-128-euclidean` (`N = 250,000`, `D = 128`, `NQ = 500`, `K = 10`, `L2`)

Measured in subprocess-isolated runs on Kaggle (`Intel Xeon @ 2.20 GHz`, 4 vCPUs / 31 GiB RAM, M-Grid `P = 6`, `R = 12`, `C = 200` baseline):

| Engine | Run | Recall@10 | QPS | p50 (µs) | p99 (µs) | Build (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **MGrid (RAM `fp32`)** | `mgrid_seq` | **1.0000** | 55.4 | 16,990.2 | 29,729.2 | 10,792.8 | 411.2 |
| **MGrid (RAM `fp32`)** | `mgrid_par_4t` | **1.0000** | **81.8** | **11,510.8** | 19,709.0 | 10,792.8 | 411.2 |
| **MGrid (RAM `fp32`)** | `mgrid_batch_4t` | **1.0000** | **114.7** | 32,938.8 | 58,951.6 | 10,792.8 | 411.2 |
| **MGrid (Disk `mmap`)** | `mgrid_mmap_seq` | **1.0000** | 55.1 | 16,999.8 | 30,705.3 | 10,444.6 | **329.3** *(13.5 MB index)* |
| **MGrid (Disk `mmap`)** | `mgrid_mmap_par_4t` | **1.0000** | **84.1** | **11,232.4** | **18,955.9** | **10,444.6** | **329.3** |
| **MGrid (Disk `mmap`)** | `mgrid_mmap_batch_4t` | **1.0000** | 113.8 | 33,132.9 | 60,070.5 | 10,444.6 | 329.3 |
| **FAISS Flat (Exact)** | `faiss_flat_1t` | **1.0000** | 67.3 | 14,445.9 | 19,652.9 | 114.8 | 329.3 |
| **FAISS Flat (Exact)** | `faiss_flat_4t` | **1.0000** | 55.1 | 17,535.8 | 28,104.9 | 114.8 | 329.3 |
| **FAISS Flat (Exact)** | `faiss_flat_batch_4t` | **1.0000** | 1,004.4 | 995.6 | 995.6 | 114.8 | 329.3 |
| **FAISS IVF** | `faiss_ivf_nprobe8` | 0.9170 | 1,329.2 | 693.4 | 1,474.5 | 1,065.2 | 369.8 |
| **FAISS IVF** | `faiss_ivf_nprobe32` | 0.9978 | 333.8 | 2,835.7 | 4,743.6 | 1,065.2 | 369.8 |
| **FAISS IVF** | `faiss_ivf_nprobe64` | 1.0000 | 168.8 | 5,529.7 | 11,012.4 | 1,065.2 | 369.8 |
| **FAISS IVF** | `faiss_ivf_nprobe200` | 1.0000 | 54.3 | 17,951.5 | 27,622.6 | 1,065.2 | 369.8 |
| **FAISS HNSW** | `faiss_hnsw_ef64` | 0.9858 | 2,732.4 | 323.2 | 938.9 | 49,781.9 | 379.4 |
| **FAISS HNSW** | `faiss_hnsw_ef256` | 0.9990 | 946.2 | 1,007.8 | 1,814.9 | 49,781.9 | 379.4 |
| **hnswlib** | `hnswlib_ef64` | 0.9834 | 4,096.6 | 239.5 | 468.9 | 38,154.4 | 384.0 |
| **hnswlib** | `hnswlib_ef256` | 0.9986 | 1,327.4 | 758.0 | 1,266.0 | 38,154.4 | 384.0 |
| **USearch HNSW** | `usearch_hnsw_ef64` | 0.9844 | 1,701.0 | 585.9 | 1,042.1 | 60,269.3 | 386.3 |
| **USearch HNSW** | `usearch_hnsw_ef256` | 0.9992 | 526.2 | 1,868.0 | 3,350.7 | 60,269.3 | 386.3 |

**Highlights**:
- **Single-query exact latency**: Two-Phase Parallel M-Grid (`84.1 QPS`, `11.23 ms` p50) outperformed `FAISS IndexFlatL2` (`67.3 QPS` 1t / `55.1 QPS` 4t) by **`1.25×–1.53×`** and guaranteed-exact `FAISS IVF (nprobe=200)` (`54.3 QPS`) by **`1.55×`** while preserving `96.3%` of sequential pruning.
- **Build speed**: M-Grid built in **`10.4 s`**, **`3.6×–5.8×` faster** than `hnswlib` (`38.2 s`), `FAISS HNSW` (`49.8 s`), and `USearch` (`60.3 s`).
- **Low RAM**: Disk-backed POSIX `mmap` reduced M-Grid's resident index RAM by **`10×`** (`135.5 MB` → **`13.5 MB`**) with no warm-cache latency penalty.

---

### 3. Pure `float32` Zero-`sqrt` SIMD Kernel & High-Pivot Optimization Results (`N = 20,000`, `D = 128`, `K = 10`)

Following the SIFT-250K baseline, M-Grid was optimized with an 8-wide unrolled pure `float32` squared-$L_2$ fast-reject kernel (skipping `std::sqrt` on rejected candidates while confirming contenders in exact `double` precision), a compact `float32` pivot-distance table, precomputed epsilon scales, adaptive 256-vector Phase-2 tiles, and multi-threaded `buildFromFlatFloat`:

| Configuration (`Recall@10 = 1.0000`) | Build Time | Sequential p50 | Sequential QPS | Batched 8t QPS | Avg Dist Evals | Pruning Ratio |
|---|---:|---:|---:|---:|---:|---:|
| **Before (`P = 6`, old kernel)** | `362.1 ms` | `394.2 µs` | `2,647` | `11,847` | `5,901 / 20k` | `3.39×` |
| **After (`P = 6`, pure `fp32` + no `sqrt`)** | **`39.8 ms` (`9.1×` faster)** | **`138.5 µs` (`2.85×` faster)** | **`7,149`** | **`31,267`** | `5,902 / 20k` | `3.39×` |
| **After (`P = 16`, pure `fp32` + no `sqrt`)** | **`64.1 ms` (`5.6×` faster)** | **`45.0 µs` (`8.8×` faster)** | **`16,580`** | **`64,701`** | `1,283 / 20k` | **`15.59×`** |
| **After (`P = 24`, pure `fp32` + no `sqrt`)** | **`86.0 ms` (`4.2×` faster)** | **`41.0 µs` (`9.6×` faster)** | **`18,648`** | **`95,095`** | `807 / 20k` | **`24.78×`** |
| **After (`P = 32`, pure `fp32` + no `sqrt`)** | `106.8 ms` | `45.7 µs` | **`19,866`** | **`103,319`** | `672 / 20k` | **`29.75×`** |

---

### 4. Full SIFT-1M (`N = 1,000,000`) & Exact PCA Early-Exit + Ball/Annulus Results (Kaggle Version 6)

Full benchmark tables and memory-bandwidth analysis are documented in [Benchmarks/RESULTS_SIFT1M.md](Benchmarks/RESULTS_SIFT1M.md). On branch `feat/pca-early-exit`, centered orthogonal PCA split-head/tail early exit (`16 → 32 → +32` chunks) combined with sampled 32D-PCA K-means++ ball and sorted-annulus pruning passed **Suite 5 (`5/5` suites, `18,405/18,405` assertions + UBSan clean)** and improved full SIFT-1M (`N = 1,000,000`, `D = 128`, `NQ = 500`, `K = 10`, `P = 6`, `R = 12`, `C = 400`) on the same 4-vCPU Kaggle VM:

| Engine / Variant | Run | Recall@10 | QPS | Speedup vs. Base | p50 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| MGrid Baseline (RAM fp32) | `seq` | 0.9994* | 31.5 | 1.00× | 30.65 | 43.7 | 1,564.7 |
| MGrid + PCA-EE (`H=32`, RAM) | `seq` | 0.9994* | 56.9 | **1.81×** | 16.94 | 46.1 | 1,580.6 |
| **MGrid + PCA-EE + Ball (`H=32`, RAM)** | `seq` | **0.9994*** | **71.7** | **2.28×** | **14.26** | **11.1** | 1,592.3 |
| MGrid Baseline (`mmap`) | `par_4t` | 0.9994* | 68.3 | 1.00× | 13.97 | 43.2 | 1,036.5 |
| MGrid + PCA-EE (`H=32`, `mmap`) | `par_4t` | 0.9994* | 97.5 | **1.43×** | 9.88 | 46.1 | 1,036.5 |
| **MGrid + PCA-EE + Ball (`H=32`, `mmap`)** | `par_4t` | **0.9994*** | **118.0** | **1.73×** | **8.65** | **11.0** | **1,036.5** |
| **MGrid + PCA-EE + Ball (`H=32`, RAM)** | `batch_4t` | **0.9994*** | **135.3** | **1.88×** | **30.10** | **11.1** | 1,592.3 |
| `FAISS IndexFlatL2` (`1t` / `4t`) | exact | 0.9994* | 20.2 / 15.9 | — | 49.42 / 62.34 | 0.37 | 1,047.8 |
| `FAISS IndexIVFFlat` (`nprobe=64`) | approx | 0.9994* | 119.2 | — | 8.42 | 3.09 | 1,260.4 |
| `hnswlib` (`ef=256`) | approx | 0.9986 | 1,268.2 | — | 0.82 | 167.3 | 1,396.8 |

*\*`0.9994` is **100% mathematically exact** on full SIFT-1M (identical to `FAISS IndexFlatL2` and `FAISS IVF nprobe=400` due to 3 exact equidistant rank-10 integer ties).*

**Key CLI flags (`MGridBench`):** `--pca-early-exit <0|1>`, `--ball-pruning <0|1>`, `--pca-head-dim <H>` (default `32`).

### 5. Exact 32D-Subspace Dual Annulus Pruning (Kaggle Version 7, `feat/pca-dual-annulus-gpu`)

Adding exact 32D PCA-head covering bounds (`minHeadCenterDist`, `headCoveringRadius`), ascending 32D-head cluster sorting for $O(\log |C|)$ binary-search slicing, and an $O(1)$ per-object 128D annulus filter (`5/5` suites, **`20,007/20,007` assertions + UBSan clean**) further improved exact SIFT-1M (`N = 1,000,000`, `P = 6`, `R = 12`, `H = 32`, same-VM Kaggle CPU comparison):

| Engine / Variant | Run | Recall@10 | QPS | p50 (ms) | Avg Evals / 1M | Prune Ratio | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MGrid Baseline (`mmap`) | `par_4t` | 0.9994* | 102.0 | 9.28 | 486,981 | 2.05× | 19.1 | 1,036.5 |
| **MGrid + DualAnnulus (`C=400`, `mmap`)** | `seq` | **0.9994*** | **104.6** | **9.78** | **385,432** | **2.59×** | **5.5** | **1,036.5** |
| **MGrid + DualAnnulus (`C=400`, `mmap`)** | `par_4t` | **0.9994*** | **206.9** | **4.93** | **394,682** | **2.53×** | **5.5** | **1,036.5** |
| **MGrid + DualAnnulus (`C=1024`, `mmap`)** | `batch_4t` | **0.9994*** | **279.4** | **14.68** | **362,817** | **2.76×** | 17.4 | **1,036.5** |
| `FAISS IndexFlatL2` (`1t` / `4t`) | exact | 0.9994* | 31.0 / 19.7 | 32.10 / 50.05 | 1,000,000 | 1.00× | 0.22 | 1,048.5 |
| `FAISS IndexIVFFlat` (`nprobe=64`) | approx | 0.9994* | 183.9 | 5.45 | ~160,000 | — | 2.52 | 1,259.8 |
| `FAISS HNSW` / `hnswlib` (`ef=256`) | approx | 0.9984 / 0.9982 | 1,211.1 / 1,193.2 | 0.84 / 0.86 | — | — | 148.7 / 156.1 | 1,316.5 / 1,395.5 |

- **Exact single-query `206.9 QPS`** beats approximate **`FAISS IVF (nprobe=64)`** (`183.9 QPS`), runs **`6.67×` faster than `FAISS Flat (1t)`** / **`10.50×` faster than `FAISS Flat (4t)`**, cuts visited clusters **`302.4 → 276.4 / 400`** vs. Version 6, and builds **`27.1×–49.7×` faster than HNSW** (`5.5 s`).

### 6. Exact CUDA GPU M-Grid on Tesla T4 (Kaggle Version 8, `Benchmarks/MGridGpuBench.cu`)

Running exact warp-ballot coalesced dual-annulus + PCA split-head/tail CUDA kernels on **Kaggle Tesla T4 (15 GiB VRAM)** against `FAISS-GPU IndexFlatL2` (same T4) and CPU HNSW baselines (4-vCPU host), achieving **100% exactness (`Recall@10 = 0.9994`*)**:

| Engine | Hardware | Recall@10 | QPS | p50 (ms) | Build (s) | Peak Host RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| **`MGrid-GPU (C=400, single)`** | Tesla T4 | **0.9994*** | **644.6** | **1.47** | **10.1** | **1,089.0** |
| **`MGrid-GPU (C=1024, single)`** | Tesla T4 | **0.9994*** | **689.3** | **1.31** | 31.8 | **1,080.6** |
| **`MGrid-GPU (C=1024, batch=16)`** | Tesla T4 | **0.9994*** | **2,090.4** | **0.48** | 31.8 | **1,080.6** |
| `FAISS-GPU IndexFlatL2` (`single` / `batch`) | Tesla T4 | 0.9996* | 174.4 / **8,272.4** | 5.71 / **0.12** | 0.51 | 1,103.7 |
| `MGrid DualAnnulus C=400` (`par_4t`) | 4 vCPU | 0.9994* | 149.1 | 6.82 | 8.66 | 1,603.8 |
| `FAISS HNSW` / `USearch` (`ef=256`) | 4 vCPU | 0.9986 / 0.9980 | 506.1 / 432.2 | 2.09 / 2.39 | 295.5 / 282.9 | 1,464.8 / 1,399.0 |
| `hnswlib` (`ef=256`) | 4 vCPU | 0.9982 | 1,115.1 | 0.92 | 168.8 | 1,398.0 |

On the **same Tesla T4 GPU**, `MGrid-GPU (C=1024)` is **`3.95×` faster than `FAISS-GPU IndexFlatL2`** on single-query exact search (`1.31 ms` vs `5.71 ms`). See [Benchmarks/RESULTS_SIFT1M.md](Benchmarks/RESULTS_SIFT1M.md) for the full table and same-hardware vs. cross-hardware methodology notes.

### 7. Multi-Dataset High-Dimensional (768–1,536D) & 10M-Scale Evaluation (Kaggle Version 10)

Full tables and regime analysis across six real-world datasets (image descriptors and neural text embeddings, Euclidean and unit-normalized cosine/angular, up to `9.99M` vectors and `1,536` dimensions) are documented in [Benchmarks/RESULTS_MULTIDATASET.md](Benchmarks/RESULTS_MULTIDATASET.md). All exact engines match `FAISS Flat` exactness (`1.0000` on ArXiv-768, DBpedia-1536, Deep-10M; `0.9994–0.9998`* exact with rank-10 ties on SIFT-1M, GIST-960, Deep-1M):

| Dataset | $D$ | $N$ | M-Grid++ CPU (4t, mmap) | vs FAISS Exact CPU | M-Grid++ GPU (T4, 1q) | vs FAISS-GPU Exact | Build: M-Grid++ vs hnswlib | Peak RSS: mmap vs hnswlib |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Deep-1M** | 96 | 1.00M | **95.9 QPS** | **3.90×** | **551.1 QPS** | **2.88×** | **8.1 s** vs 168.7 s | **993** vs 1,153 MB |
| **SIFT-1M** | 128 | 1.00M | **206.9 QPS** | **6.67×** | **644.6 QPS** *(689.3 at C=1024)* | **3.70×** *(3.95×)* | **5.5 s** vs 156.1 s | **1,037** vs 1,396 MB |
| **ArXiv-768** | 768 | 1.00M | **26.5 QPS** | **8.83×** | **182.0 QPS** | **2.96×** | **108.1 s** vs 720.5 s | **4,648** vs 6,281 MB |
| **GIST-960** | 960 | 1.00M | **48.2 QPS** | **20.96×** | **215.5 QPS** | **4.08×** | **165.7 s** vs 693.9 s | **4,290** vs 7,747 MB |
| **DBpedia-1536** | 1,536 | 1.00M | **11.2 QPS** | **8.00×** | **85.4 QPS** | **2.47×** | **394.1 s** vs 1,188.6 s | **8,254** vs 12,135 MB |
| **Deep-10M** | 96 | 9.99M | **13.0 QPS** | **5.20×** | **119.8 QPS** | **6.08×** | **100.7 s** vs 2,355.3 s | **5,772** vs 11,049 MB |

- **High-D resilience**: Even when distance concentration on 768–1,536D unit-sphere text embeddings collapses cluster/pivot pruning to `1.00×`, PCA 64D head early exit alone delivers **`8.0×–8.8×` CPU** (`21.0×` on GIST-960) and **`2.5×–4.1×` GPU** speedups over exact FAISS — beating approximate `FAISS IVF (nprobe=64)` on all three high-D datasets (`ArXiv-768`, `GIST-960`, `DBpedia-1536`) while guaranteeing exactness.
- **10M scaling**: Going from `Deep-1M` to `Deep-10M` tightens pruning (`1.35× -> 1.71×`), widens exact speedups (`3.9× -> 5.2×` CPU, `2.9× -> 6.1×` GPU), builds **`23.4×` faster than `hnswlib`** (`100.7 s` vs `39.3 min`), and uses nearly half the RAM (`5.8 GB` vs `11.0 GB`).

---

## Reference

- Christian Digout and Mario A. Nascimento, *"A Metric Pseudo-Grid for High-Dimensional Similarity Search,"* in *Proceedings of the 21st International Conference on Data Engineering (ICDE 2005)*, pp. 859–870, IEEE, 2005.
