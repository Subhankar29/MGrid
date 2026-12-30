# M-Grid SIFT-1M & SIFT-250K Benchmark Findings

This document records the measured benchmark progression of the C++17 **M-Grid** engine across Kaggle CPU runs (**Version 4**, **Version 5**, and **Version 6**) using subprocess-isolated execution (`Benchmarks/run_sota_benchmark.py`).

## Hardware & Methodology

- **Platform**: Kaggle Notebooks CPU runtime (`Intel Xeon @ 2.20 GHz`, 4 vCPUs, 31 GiB RAM)
- **Compiler**: Linux x86_64 `g++ 13.3.0`, `-O3 -march=native`
- **Dataset**: `sift-128-euclidean` (`D = 128`, `Metric = L2`, `NQ = 500`, `K = 10`)
- **Isolation**: Every engine runs in its own OS subprocess so Peak RSS is measured cleanly and 100% of RAM is freed between engines.
- **Exactness Note (`0.9994` on SIFT-1M)**: On full `sift-128-euclidean.hdf5` (`N = 1,000,000`), `Recall@10 = 0.9994` is **100% mathematically exact** — identical to `FAISS IndexFlatL2` (`1t`, `4t`, and batched) and `FAISS IndexIVFFlat (nprobe=400)` — because of 3 exact equidistant rank-10 integer ties across the 500 queries.

---

## 1. Kaggle Version 4: SIFT-250K (`N = 250,000`, `P = 6`, `R = 12`, `C = 200`)

After switching to the pure `float32` 8-wide zero-`sqrt` SIMD fast-reject kernel, compact `float32` pivot table, and multi-threaded `buildFromFlatFloat`:

| Engine | Run | Recall@10 | QPS | p50 (µs) | p99 (µs) | Build (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| MGrid (RAM fp32, P=6) | `mgrid_seq_p6` | 1.0000 | 100.6 | 9,404.5 | 17,060.3 | 5,132.5 | 394.0 |
| MGrid (RAM fp32, P=6) | `mgrid_par_4t_p6` | 1.0000 | 239.0 | 3,888.5 | 6,670.8 | 5,132.5 | 394.0 |
| MGrid (RAM fp32, P=6) | `mgrid_batch_4t_p6` | 1.0000 | 269.4 | 13,891.7 | 24,648.7 | 5,132.5 | 394.0 |
| **MGrid (Disk mmap, P=6)** | `mgrid_mmap_seq_p6` | **1.0000** | 114.9 | 8,104.4 | 14,390.9 | 4,769.1 | **327.8** |
| **MGrid (Disk mmap, P=6)** | `mgrid_mmap_par_4t_p6` | **1.0000** | **259.4** | **3,601.0** | **6,179.2** | **4,769.1** | **327.8** |
| **MGrid (Disk mmap, P=6)** | `mgrid_mmap_batch_4t_p6` | **1.0000** | **294.2** | 12,746.1 | 22,610.5 | 4,769.1 | **327.8** |
| `faiss_flat` | `faiss_flat_1t` | 1.0000 | 79.2 | 12,504.6 | 15,453.0 | 120.3 | 327.8 |
| `faiss_flat` | `faiss_flat_4t` | 1.0000 | 65.9 | 15,118.4 | 16,578.9 | 120.3 | 327.8 |
| `faiss_ivf` | `faiss_ivf_nprobe64` | 1.0000 | 239.3 | 4,154.3 | 4,633.8 | 634.5 | 368.8 |
| `faiss_ivf` | `faiss_ivf_nprobe200` | 1.0000 | 76.8 | 12,906.5 | 15,465.9 | 634.5 | 368.8 |
| `faiss_hnsw` | `faiss_hnsw_ef256` | 0.9990 | 1,117.0 | 919.6 | 1,142.6 | 37,028.2 | 380.6 |
| `hnswlib` | `hnswlib_ef256` | 0.9988 | 1,374.8 | 746.7 | 946.2 | 33,883.1 | 384.0 |
| `usearch` | `usearch_hnsw_ef256` | 0.9990 | 564.0 | 1,828.1 | 2,362.9 | 56,452.1 | 386.7 |

- `mgrid_mmap_par_4t_p6` achieved **`3.28×` faster** single-query exact latency than `faiss_flat_1t` (`259.4` vs `79.2 QPS`).

---

## 2. Kaggle Version 5: Full SIFT-1M Baseline (`N = 1,000,000`, `P = 6`, `R = 12`, `C = 400`)

| Engine | Run | Recall@10 | QPS | p50 (µs) | p99 (µs) | Build (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| MGrid (RAM fp32, P=6) | `mgrid_seq_p6` | 0.9994 | 30.0 | 32,364.8 | 59,102.7 | 35,568.0 | 1,563.9 |
| MGrid (RAM fp32, P=6) | `mgrid_par_4t_p6` | 0.9994 | 70.0 | 13,672.4 | 24,541.0 | 35,568.0 | 1,563.9 |
| MGrid (RAM fp32, P=6) | `mgrid_batch_4t_p6` | 0.9994 | 76.7 | 50,960.0 | 93,196.7 | 35,568.0 | 1,563.9 |
| MGrid (Disk mmap, P=6) | `mgrid_mmap_seq_p6` | 0.9994 | 32.4 | 29,709.8 | 54,720.7 | 35,213.6 | 1,036.9 |
| **MGrid (Disk mmap, P=6)** | `mgrid_mmap_par_4t_p6` | **0.9994** | **74.7** | **12,916.6** | **22,819.8** | **35,213.6** | **1,036.9** |
| MGrid (Disk mmap, P=6) | `mgrid_mmap_batch_4t_p6` | 0.9994 | 79.9 | 48,518.9 | 87,586.2 | 35,213.6 | 1,036.9 |
| `faiss_flat` | `faiss_flat_1t` / `4t` | 0.9994 | 21.0 / 18.0 | 47,500.0 / 54,803.1 | 51,912.9 / 75,473.1 | 449.5 | 1,049.3 |
| `faiss_ivf` | `faiss_ivf_nprobe64` / `400` | 0.9994 | 123.8 / 20.6 | 8,127.2 / 48,439.9 | 9,197.5 / 52,105.2 | 2,521.6 | 1,260.8 |
| `faiss_hnsw` | `faiss_hnsw_ef256` | 0.9984 | 848.8 | 1,208.8 | 1,606.0 | 196,360.4 | 1,318.7 |
| `hnswlib` | `hnswlib_ef256` | 0.9982 | 1,075.6 | 960.5 | 1,241.3 | 178,723.1 | 1,396.7 |
| `usearch` | `usearch_hnsw_ef256` | 0.9978 | 387.3 | 2,609.4 | 3,609.4 | 315,368.6 | 1,399.2 |

---

## 3. Kaggle Version 6: Exact Centered PCA Split-Head/Tail + Ball/Annulus Ablation (`N = 1,000,000`, `P = 6`, `R = 12`, `C = 400`, `H = 32`)

Same VM ablation comparing baseline M-Grid, PCA Split-Head/Tail early exit (`16 → 32 → +32` chunks), and PCA + 32D K-Means++ ball/sorted-annulus pruning (branch `feat/pca-early-exit`, commit `e44a7af`):

| Engine / Variant | Run | Recall@10 | QPS | Speedup vs. Base | p50 (µs) | p99 (µs) | Avg Evals / 1M | Prune Ratio | Clusters Visited | Build (s) | Index RAM (MB) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MGrid Baseline (RAM) | `seq` | 0.9994 | 31.5 | 1.00× | 30,651.9 | 57,061.6 | 468,911 | 2.13× | 255.6 / 400 | 43.7 | 519.0 | 1,564.7 |
| MGrid + PCA-EE (RAM) | `seq` | 0.9994 | 56.9 | **1.81×** | 16,937.7 | 30,660.2 | 468,923 | 2.13× | 255.6 / 400 | 46.1 | 523.5 | 1,580.6 |
| **MGrid + PCA-EE + Ball (RAM)** | `seq` | **0.9994** | **71.7** | **2.28×** | **14,255.1** | **24,363.0** | **412,473** | **2.42×** | 298.3 / 400 | **11.1** | 524.0 | 1,592.3 |
| MGrid Baseline (`mmap`) | `par_4t` | 0.9994 | 68.3 | 1.00× | 13,969.6 | 24,905.2 | 487,063 | 2.05× | 263.4 / 400 | 43.2 | 30.7 | 1,036.5 |
| MGrid + PCA-EE (`mmap`) | `par_4t` | 0.9994 | 97.5 | **1.43×** | 9,876.4 | 17,909.3 | 486,889 | 2.05× | 263.1 / 400 | 46.1 | 153.0 | 1,036.5 |
| **MGrid + PCA-EE + Ball (`mmap`)** | `par_4t` | **0.9994** | **118.0** | **1.73×** | **8,652.7** | **14,702.9** | **422,564** | **2.37×** | 302.4 / 400 | **11.0** | 157.8 | **1,036.5** |
| MGrid Baseline (RAM) | `batch_4t` | 0.9994 | 72.1 | 1.00× | 53,533.6 | 99,302.5 | 468,911 | 2.13× | 255.6 / 400 | 43.7 | 519.0 | 1,564.7 |
| **MGrid + PCA-EE + Ball (RAM)** | `batch_4t` | **0.9994** | **135.3** | **1.88×** | **30,104.8** | **51,128.8** | **412,473** | **2.42×** | 298.3 / 400 | **11.1** | 524.0 | 1,592.3 |

### Head-to-Head vs. SOTA Baselines (Kaggle Version 6, Same VM)

| Engine | Exact Guarantee? | Recall@10 | Single-Query QPS | p50 (ms) | Build (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| **`M-Grid PCA+Ball (mmap, 4t)`** | **Yes (100% exact)** | **0.9994** | **118.0** | **8.65** | **11.0** | **1,036.5** |
| `FAISS IndexFlatL2` (`1t` / `4t`) | Yes (exact brute force) | 0.9994 | 20.2 / 15.9 | 49.42 / 62.34 | 0.37 | 1,047.8 |
| `FAISS IndexIVFFlat` (`nprobe=400`) | Yes (exact full scan) | 0.9994 | 20.0 | 49.84 | 3.09 | 1,260.4 |
| `FAISS IndexIVFFlat` (`nprobe=64`) | No (approx, 16% scan) | 0.9994 | 119.2 | 8.42 | 3.09 | 1,260.4 |
| `USearch HNSW` (`ef=256`) | No (approx graph) | 0.9980 | 483.8 | 2.14 | 309.2 | 1,399.4 |
| `FAISS HNSW` (`ef=256`) | No (approx graph) | 0.9984 | 1,080.4 | 0.94 | 183.1 | 1,318.0 |
| `hnswlib` (`ef=256`) | No (approx graph) | 0.9986 | 1,268.2 | 0.82 | 167.3 | 1,396.8 |

### Key Insights & Bottleneck Diagnosis

1. **Exactness & Speed**: `M-Grid PCA+Ball (mmap, 4t)` is **`5.84×` faster** than `FAISS IndexFlatL2 (1t)`, **`7.42×` faster** than `FAISS IndexFlatL2 (4t)`, and matches approximate `FAISS IVF (nprobe=64)` (`119.2 QPS`) while keeping a **100% mathematical exactness guarantee**.
2. **Build Speed & Memory**: Sampled 32D-PCA K-means++ cut build time **`3.9×`** (`43.2 s` → **`11.0 s`**) — **`15.2×` faster than `hnswlib`**, **`16.6×` faster than `FAISS HNSW`**, and **`28.0×` faster than `USearch`**, with the lowest Peak RSS of all engines (**`1,036.5 MB`**).
3. **Why 4-Core Scaling Tapered (DRAM Bandwidth Ceiling)**:
   - Single-thread (`mgrid_seq`): `71.7 QPS`
   - 4-thread (`par_4t` / `batch_4t`): `118.0` / `135.3 QPS` *(only `1.65×–1.88×` scaling on 4 vCPUs)*
   - Scanning `422.6K` vectors × `128 B` (32D `float32` head) + pivot bounds + tail survivors streams **`~85 MB/query`**, so `135 QPS` saturates Kaggle's 4-vCPU memory bus at **`~11.5 GB/s`**.
   - **High-128D Covering Radius Inflation**: Because `coveringRadius` in Version 6 was computed in full 128D space (where noisy tail dimensions `33..127` inflate $R_c$), `302 / 400` clusters still survived Level-2 pruning.

### Next Steps
1. **32D-Subspace Dual Annulus Pruning (`feat/pca-dual-annulus-gpu`)**: Because any orthogonal projection is 1-Lipschitz, $\|q - x\|_2 \ge \|q_{1..32} - x_{1..32}\|_2 \ge |d_H(q, \mu_c) - r_{i,H}|$. Sorting each cluster by exact 32D-head distance $r_{i,H}$, adding a tighter 32D covering ball check, and applying an $O(1)$ per-object 128D annulus filter cuts DRAM traffic and overlapping clusters while keeping 100% exactness — tested at both `C = 400` and `C = 1,024`.
2. **CUDA GPU Exact M-Grid Evaluation**: Because M-Grid's contiguous dual-annulus scans fit GPU memory bandwidth (`~320 GB/s` on T4 vs. `~11.5 GB/s` CPU) far better than pointer-chasing graph walks, benchmark a warp-ballot coalesced exact CUDA implementation (`Benchmarks/MGridGpuBench.cu`) against both HNSW and `FAISS-GPU IndexFlatL2` on Kaggle T4.
