# M-Grid++ Multi-Dataset High-Dimensional & 10M-Scale Benchmark Results

This document records the full multi-dataset evaluation of **M-Grid++** (`feat/pca-dual-annulus-gpu`, Kaggle Kernel Version 10) across **six real-world datasets** spanning **96 to 1,536 dimensions**, **1 million to 9.99 million vectors**, Euclidean and unit-normalized angular/cosine spaces, and both image descriptors and neural text embeddings.

## Hardware, Methodology & High-D Upgrades

- **Platform**: Kaggle Notebooks GPU runtime — **NVIDIA Tesla T4 (15 GiB VRAM)** + **4 vCPU** (`Intel Xeon @ 2.20 GHz`, 31 GiB RAM)
- **Compiler**: Linux x86_64 `g++ 13.3.0 -O3 -march=native` + CUDA `nvcc` (`MGridGpuBench.cu`)
- **Subprocess Isolation**: Every engine (`M-Grid++` RAM/mmap/GPU, `FAISS Flat` CPU/GPU, `FAISS IVF`, `hnswlib`) runs in its own OS subprocess (`Benchmarks/run_multidataset_kaggle.py` -> `Benchmarks/run_sota_benchmark.py`) so Peak RSS is measured cleanly and 100% of host RAM and VRAM are reclaimed between runs.
- **Cosine / Angular Equivalence**: Unit L2-normalization (`x / ||x||_2`) is applied once to angular datasets (`Deep-1M`, `Deep-10M`, `ArXiv-768`, `DBpedia-1536`) so exact squared Euclidean distance satisfies $\|q - x\|_2^2 = 2 - 2\langle q, x \rangle$ and preserves exact cosine/angular nearest-neighbor ordering.
- **High-D Algorithmic Upgrades**:
  - Replaced $O(D^3)$ Cyclic Jacobi PCA with **parallel sample covariance + Householder tridiagonalization (`tred2`) + transposed contiguous Implicit QL (`tql2`)** and **16-vector cache-blocked double rotation** (`MGrid/MGrid/MGrid.cpp`), reducing `D=1536` PCA eigendecomposition from minutes to seconds while keeping orthogonality $\|Q Q^T - I\|_\infty < 10^{-12}$.
  - Adaptive PCA head width: **`H = 32`** for `D <= 128` (`Deep-1M`, `SIFT-1M`, `Deep-10M`) and **`H = 64`** for `D >= 512` (`ArXiv-768`, `GIST-960`, `DBpedia-1536`), with multi-chunk 32-float early-exit checks (`16 -> 32 -> 64 -> ...`) on both CPU and GPU, plus host-transposed `d_pcaBasisT` for coalesced CUDA query rotation.
  - Verified locally with **`5/5` test suites (`20,115 / 20,115` assertions)** under `-O3 -Wall -Wextra -Wpedantic -Werror` and **UBSan** (0 errors, 0 UB).

---

## 1. Master Comparison Across All 6 Datasets (`K = 10`, `P = 6`, `R = 12`)

Single-query throughput (`QPS`), exact speedup over `FAISS IndexFlatL2` on the **same hardware** (4-vCPU CPU or Tesla T4 GPU), index build time, and Peak RSS (`M-Grid++` disk `mmap` vs `FAISS Flat` / `hnswlib`). All exact engines match `FAISS Flat` exactness on every dataset.

| Dataset | $D$ | $N$ | Metric | $C$ / $H$ | M-Grid++ CPU (4t, mmap) | FAISS Flat CPU (1t) | **CPU Speedup** | M-Grid++ GPU (T4, 1q) | FAISS-GPU Flat (T4, 1q) | **GPU Speedup** | Build: M-Grid++ vs hnswlib | Peak RSS: mmap vs FAISS / hnswlib |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Deep-1M** | 96 | 1.00M | Cosine* | 400 / 32 | **95.9 QPS** (10.65 ms) | 24.6 QPS | **3.90×** | **551.1 QPS** (1.80 ms) | 191.4 QPS | **2.88×** | **8.1 s** vs 168.7 s (**20.8×**) | **993** vs 993 / 1,153 MB |
| **SIFT-1M** *(V7/V8)* | 128 | 1.00M | L2 | 400 / 32 | **206.9 QPS** (4.93 ms) | 31.0 QPS | **6.67×** | **644.6 QPS** (1.47 ms)† | 174.4 QPS | **3.70×**† | **5.5 s** vs 156.1 s (**28.4×**) | **1,037** vs 1,049 / 1,396 MB |
| **ArXiv-768** | 768 | 1.00M | Cosine* | 400 / 64 | **26.5 QPS** (34.99 ms) | 3.0 QPS | **8.83×** | **182.0 QPS** (5.38 ms) | 61.5 QPS | **2.96×** | **108.1 s** vs 720.5 s (**6.7×**) | **4,648** vs 6,085 / 6,281 MB |
| **GIST-960** | 960 | 1.00M | L2 | 400 / 64 | **48.2 QPS** (20.46 ms) | 2.3 QPS | **20.96×** | **215.5 QPS** (4.49 ms) | 52.8 QPS | **4.08×** | **165.7 s** vs 693.9 s (**4.2×**) | **4,290** vs 7,554 / 7,747 MB |
| **DBpedia-1536** | 1,536 | 1.00M | Cosine* | 400 / 64 | **11.2 QPS** (94.42 ms) | 1.4 QPS | **8.00×** | **85.4 QPS** (11.51 ms) | 34.6 QPS | **2.47×** | **394.1 s** vs 1,188.6 s (**3.0×**) | **8,254** vs 11,942 / 12,135 MB |
| **Deep-10M** | 96 | 9.99M | Cosine* | 1024 / 32 | **13.0 QPS** (83.97 ms) | 2.5 QPS | **5.20×** | **119.8 QPS** (8.96 ms) | 19.7 QPS | **6.08×** | **100.7 s** vs 2,355.3 s (**23.4×**) | **5,772** vs 7,574 / 11,049 MB |

*\*Unit L2-normalized angular/cosine embeddings searched with exact L2. †On SIFT-1M with `C=1024`, M-Grid++ GPU reaches `689.3 QPS` (`3.95×` over `FAISS-GPU`).*

---

## 2. Two Distinct Performance Regimes Across Dimensions & Scale

| Dataset | $D$ | $N$ | Level-2/Pivot Prune (seq / 4t) | Clusters Visited | Base M-Grid (4t, mmap) | M-Grid++ (4t, mmap) | M-Grid++ vs Base | Dominant Acceleration Mechanism |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Deep-1M** | 96 | 1.00M | 1.35× / 1.32× | 385 / 400 | 55.3 QPS | **95.9 QPS** | **1.73×** | Dual-annulus + pivot pruning + 32D head early exit |
| **Deep-10M** | 96 | 9.99M | **1.71× / 1.66×** | 942 / 1,024 | — | **13.0 QPS** | — | Tighter neighbor radius at 10M strengthens pruning (**GPU speedup jumps 2.88× → 6.08×!**) |
| **SIFT-1M** | 128 | 1.00M | **2.59× / 2.53×** | 276 / 400 | 102.0 QPS | **206.9 QPS** | **2.03×** | Strong geometric pruning (61% skipped) + 32D head early exit |
| **ArXiv-768** | 768 | 1.00M | 1.00× / 1.00× | 400 / 400 | 8.0 QPS | **26.5 QPS** | **3.31×** | **Pure spectral early exit**: distance concentration collapses cluster pruning, yet 64D PCA head skips the 704D tail |
| **GIST-960** | 960 | 1.00M | 1.38× / 1.37× | 349 / 400 | 8.5 QPS | **48.2 QPS** | **5.67×** | **Combined regime**: 27% geometric pruning + massive 64/960D PCA head early exit (**21.0× over FAISS exact!**) |
| **DBpedia-1536** | 1,536 | 1.00M | 1.00× / 1.00× | 400 / 400 | — | **11.2 QPS** | — | **Pure spectral early exit**: 64D PCA head rejects candidates after reading only 4.2% of each 1,536D vector |

### Key Takeaways

1. **Geometric pruning strengthens with dataset size ($N$)**: Scaling `Deep` by $10\times$ (`1M -> 9.99M`) tightens the true 10-NN radius in the denser manifold, lifting pruning from `1.35×` to **`1.71×`**, CPU exact speedup from `3.90×` to **`5.20×`**, and Tesla T4 GPU exact speedup from `2.88×` to **`6.08×`**. Meanwhile, `M-Grid++` builds the 10M index in **`100.7 s`** (`23.4×` faster than `hnswlib`'s **`39.3 minutes`**) using **`5,772 MB`** Peak RSS (nearly half of `hnswlib`'s `11,049 MB`).
2. **Spectral early exit rescues exact search in 768–1,536 dimensions**: On unit-sphere text embeddings (`ArXiv-768`, `DBpedia-1536`), severe high-dimensional distance concentration causes metric cluster and pivot pruning to drop to `1.00×` (all 400 clusters overlap the query ball). Yet **M-Grid++ still achieves `8.0×–8.8×` CPU speedup and `2.5×–3.0×` GPU speedup over exact FAISS** because PCA concentrates variance into the 64D head (`8.3%` of 768D, `4.2%` of 1,536D), rejecting almost every candidate without touching the cold memory-mapped tail.
3. **Exact M-Grid++ beats approximate `FAISS IVF (nprobe=64)` on all three high-D datasets**:
   - **ArXiv-768**: `M-Grid++` exact `26.5 QPS` (`1.0000` recall) vs `FAISS IVF-64` `17.4 QPS` (`0.9640` recall) — **`1.52×` faster AND exact**.
   - **GIST-960**: `M-Grid++` exact `48.2 QPS` (`0.9995`* exact) vs `FAISS IVF-64` `10.4 QPS` (`0.9930` recall) — **`4.63×` faster AND exact**. Even `M-Grid++` batched CPU (`58.0 QPS`) beats OpenBLAS SGEMM batched `FAISS Flat` (`26.3 QPS`) by **`2.21×`**. Furthermore, `hnswlib ef=256` drops to **`0.9700` recall** on GIST-960 while taking `693.9 s` to build and `7,747 MB` RAM.
   - **DBpedia-1536**: `M-Grid++` exact `11.2 QPS` (`1.0000` recall) vs `FAISS IVF-64` `8.6 QPS` (`0.9795` recall) — **`1.30×` faster AND exact**.
4. **Honest trade-offs**:
   - **High-D build time**: Full $N \times D^2$ CPU rotation increases M-Grid++ build time to `108 s` (768D), `166 s` (960D), and `394 s` (1,536D) — still **`3.0×–6.7×` faster than `hnswlib`** (`694–1,189 s`), though offloading the build rotation matrix multiply to the GPU is a clear future optimization.
   - **Approximate HNSW & large GPU batches**: `hnswlib` remains faster when approximate recall (`0.97–0.997`) is acceptable (`222–1,288 QPS`), and `FAISS-GPU` remains faster when 200–500 queries arrive simultaneously as one giant GEMM batch (`825–11,920 QPS`).

---

## 3. Detailed Per-Dataset Tables (Kaggle Version 10, Tesla T4 + 4 vCPU)

### 3.1 Deep-1M (`deep-image-96-angular`, `N = 1,000,000`, `D = 96`, `NQ = 500`, `C = 400`, `H = 32`)

| Engine | Run | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| M-Grid Baseline (`mmap`) | `seq` / `par_4t` | 0.9998* | 22.9 / 55.3 | 46.14 / 19.01 | 51.69 / 22.77 | 31.3 | 992.9 |
| **M-Grid++ (`mmap`)** | `seq` / **`par_4t`** | **0.9998*** | 40.5 / **95.9** | 25.62 / **10.65** | 47.34 / **20.42** | **8.1** | **992.9** |
| **M-Grid++ GPU (T4)** | **`single`** / `batch` | **0.9998*** | **551.1** / 1,099.9 | **1.80** / 0.91 | **3.05** / 0.91 | 9.9 | 992.9 |
| `FAISS Flat` CPU | `1t` / `4t` / `batch` | 0.9998* | 24.6 / 24.4 / 177.7 | 40.46 / 40.73 / 5.63 | 43.36 / 44.34 / 5.63 | 0.3 | 992.9 |
| `FAISS-GPU Flat` (T4) | `single` / `batch` | 1.0000 | 191.4 / 11,920.0 | 5.17 / 0.08 | 5.53 / 0.08 | 0.4 | 992.9 |
| `FAISS IVF` (`nprobe=64` / `400`) | approx / exact | 0.9986 / 0.9998 | 149.3 / 23.0 | 6.59 / 43.20 | 8.78 / 48.21 | 4.8 | 1,091.5 |
| `hnswlib` (`ef=64` / `256`) | approx | 0.9702 / 0.9968 | 4,002.9 / 1,288.0 | 0.25 / 0.78 | 0.36 / 1.16 | 168.7 | 1,153.4 |

### 3.2 ArXiv-768 (`Qdrant/arxiv-titles-instructorxl-embeddings`, `N = 1,000,000`, `D = 768`, `NQ = 200`, `C = 400`, `H = 64`)

| Engine | Run | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| M-Grid Baseline (`mmap`) | `seq` / `par_4t` | 1.0000 | 3.5 / 8.0 | 287.25 / 123.96 | 308.45 / 144.60 | 35.1 | 4,647.9 |
| **M-Grid++ (`mmap`)** | `seq` / **`par_4t`** / `batch` | **1.0000** | 10.7 / **26.5** / 31.1 | 83.96 / **34.99** / 116.06 | 193.44 / **76.45** / 254.75 | **108.1** | **4,647.9** |
| **M-Grid++ GPU (T4)** | **`single`** / `batch` | **1.0000** | **182.0** / 378.3 | **5.38** / 2.64 | **9.26** / 2.64 | 160.8 | 6,061.5 |
| `FAISS Flat` CPU | `1t` / `4t` / `batch` | 1.0000 | 3.0 / 3.0 / 32.3 | 333.79 / 337.72 / 30.96 | 349.05 / 359.39 / 30.96 | 2.6 | 6,085.1 |
| `FAISS-GPU Flat` (T4) | `single` / `batch` | 1.0000 | 61.5 / 1,581.9 | 16.24 / 0.63 | 16.44 / 0.63 | 1.0 | 4,647.9 |
| `FAISS IVF` (`nprobe=64` / `400`) | approx / exact | 0.9640 / 1.0000 | 17.4 / 2.9 | 58.19 / 340.75 | 66.25 / 358.84 | 21.0 | 7,091.7 |
| `hnswlib` (`ef=64` / `256`) | approx | 0.9665 / 0.9930 | 1,099.2 / 338.8 | 0.91 / 2.97 | 1.23 / 3.99 | 720.5 | 6,280.6 |

### 3.3 GIST-960 (`gist-960-euclidean`, `N = 1,000,000`, `D = 960`, `NQ = 200`, `C = 400`, `H = 64`)

| Engine | Run | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| M-Grid Baseline (`mmap`) | `seq` / `par_4t` | 0.9995* | 3.7 / 8.5 | 298.35 / 130.33 | 342.87 / 146.70 | 36.8 | 3,863.7 |
| **M-Grid++ (`mmap`)** | `seq` / **`par_4t`** / **`batch`** | **0.9995*** | 20.1 / **48.2** / **58.0** | 48.19 / **20.46** / 66.88 | 86.72 / **34.69** / 128.54 | **165.7** | **4,289.6** |
| **M-Grid++ GPU (T4)** | **`single`** / `batch` | **0.9995*** | **215.5** / 845.3 | **4.49** / 1.18 | **6.92** / 1.18 | 246.0 | 7,612.1 |
| `FAISS Flat` CPU | `1t` / `4t` / `batch` | 0.9995* | 2.3 / 2.3 / 26.3 | 426.01 / 426.70 / 38.01 | 443.56 / 448.93 / 38.01 | 3.3 | 7,554.1 |
| `FAISS-GPU Flat` (T4) | `single` / `batch` | 0.9995* | 52.8 / 1,471.8 | 18.92 / 0.68 | 19.00 / 0.68 | 1.2 | 4,282.3 |
| `FAISS IVF` (`nprobe=16` / `64` / `400`) | approx / approx / exact | 0.9000 / 0.9930 / 0.9995 | 40.0 / 10.4 / 2.3 | 24.80 / 99.00 / 434.32 | 35.47 / 114.55 / 451.26 | 25.9 | 8,868.0 |
| `hnswlib` (`ef=64` / `256`) | approx | 0.8365 / **0.9700** | 996.9 / 324.5 | 1.01 / 3.10 | 1.49 / 4.50 | 693.9 | 7,746.6 |

### 3.4 DBpedia-1536 (`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`, `N = 999,500`, `D = 1,536`, `NQ = 200`, `C = 400`, `H = 64`)

| Engine | Run | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **M-Grid++ (`mmap`)** | `seq` / **`par_4t`** / `batch` | **1.0000** | 4.4 / **11.2** / 13.0 | 245.96 / **94.42** / 321.26 | 334.36 / **131.30** / 472.75 | **394.1** | **8,253.5** |
| **M-Grid++ GPU (T4)** | **`single`** / `batch` | **1.0000** | **85.4** / 183.5 | **11.51** / 5.45 | **17.68** / 5.45 | 605.1 | 12,043.2 |
| `FAISS Flat` CPU | `1t` / `4t` / `batch` | 1.0000 | 1.4 / 1.4 / 16.4 | 690.14 / 690.74 / 61.11 | 718.27 / 715.78 / 61.11 | 5.4 | 11,941.7 |
| `FAISS-GPU Flat` (T4) | `single` / `batch` | 1.0000 | 34.6 / 824.7 | 28.86 / 1.21 | 29.07 / 1.21 | 1.7 | 8,253.5 |
| `FAISS IVF` (`nprobe=64` / `400`) | approx / exact | 0.9795 / 1.0000 | 8.6 / 1.4 | 117.22 / 705.03 | 129.45 / 722.71 | 41.0 | 13,554.2 |
| `hnswlib` (`ef=64` / `256`) | approx | 0.9705 / 0.9960 | 705.1 / 222.2 | 1.43 / 4.58 | 2.16 / 6.71 | 1,188.6 | 12,135.4 |

### 3.5 Deep-10M (`deep-image-96-angular`, `N = 9,990,000`, `D = 96`, `NQ = 200`, `C = 1,024`, `H = 32`)

| Engine | Run | Recall@10 | QPS | p50 (ms) | p99 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **M-Grid++ (`mmap`)** | `seq` / **`par_4t`** | **1.0000** | 5.3 / **13.0** | 204.45 / **83.97** | 396.50 / **156.85** | **100.7** | **5,771.6** |
| **M-Grid++ GPU (T4)** | **`single`** / `batch` | **1.0000** | **119.8** / 161.0 | **8.96** / 6.21 | **12.70** / 6.21 | 110.8 | 8,202.5 |
| `FAISS Flat` CPU | `1t` / `4t` / `batch` | 1.0000 | 2.5 / 2.5 / 16.3 | 403.74 / 404.51 / 61.33 | 422.41 / 426.97 / 61.33 | 3.3 | 7,573.5 |
| `FAISS-GPU Flat` (T4) | `single` / `batch` | 1.0000 | 19.7 / 998.7 | 50.91 / 1.00 | 50.99 / 1.00 | 1.2 | 4,270.0 |
| `FAISS IVF` (`nprobe=64` / `1024`) | approx / exact | 0.9955 / 1.0000 | 38.6 / 2.4 | 25.43 / 420.57 | 35.28 / 439.23 | 69.3 | 8,914.2 |
| `hnswlib` (`ef=64` / `256`) | approx | 0.9405 / 0.9935 | 3,130.4 / 939.6 | 0.32 / 1.09 | 0.50 / 1.57 | 2,355.3 | 11,048.8 |

*\*Exact recall matching `FAISS Flat` (1 equidistant rank-10 tie out of 5,000 neighbors on Deep-1M and 1 out of 2,000 on GIST-960).*

---

## 4. Reproducing These Benchmarks

```bash
# Run the full 5-dataset suite locally or on Kaggle (with Tesla T4 GPU):
python3 Benchmarks/run_multidataset_kaggle.py \
  --datasets deep1m,arxiv768,gist960,dbpedia1536,deep10m \
  --out-dir bench_results --data-dir /tmp/bench_data --mgrid-bin ./build/MGridBench

# Or trigger directly on Kaggle via the automated CLI launcher:
./Benchmarks/kaggle_run.sh --gpu --suite multi
```
