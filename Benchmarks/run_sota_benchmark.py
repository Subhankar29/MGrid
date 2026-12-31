#!/usr/bin/env python3
"""
Subprocess-isolated SOTA Vector Search Benchmark Runner for M-Grid.

Designed for both Kaggle Notebooks (30 GB RAM, free) and local/cloud machines.
Each engine runs in its own isolated OS subprocess so:
  1. Peak RSS is measured cleanly per engine.
  2. 100% of RAM is freed between engines (crucial for 250k-1M+ vector runs).

Supported engines:
  - M-Grid (C++17 compact float32 + optional POSIX mmap Level-3; seq, par, batch)
  - FAISS (IndexFlat exact, IndexIVFFlat, IndexHNSWFlat)
  - hnswlib (HNSW)
  - USearch (SIMD HNSW & Exact)
  - Qdrant (optional in-memory vector DB via --include-qdrant)
"""

import argparse
import json
import os
import platform
import resource
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ANN_BENCHMARK_URLS = {
    "fashion-mnist-784-euclidean": [
        "https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5",
        "https://huggingface.co/datasets/hhy3/ann-datasets/resolve/main/fashion-mnist-784-euclidean.hdf5",
    ],
    "mnist-784-euclidean": [
        "https://ann-benchmarks.com/mnist-784-euclidean.hdf5",
        "https://huggingface.co/datasets/hhy3/ann-datasets/resolve/main/mnist-784-euclidean.hdf5",
    ],
    "sift-128-euclidean": [
        "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
        "https://huggingface.co/datasets/hhy3/ann-datasets/resolve/main/sift-128-euclidean.hdf5",
    ],
    "gist-960-euclidean": [
        "https://ann-benchmarks.com/gist-960-euclidean.hdf5",
    ],
    "deep-image-96-angular": [
        "https://ann-benchmarks.com/deep-image-96-angular.hdf5",
    ],
    "glove-100-angular": [
        "https://ann-benchmarks.com/glove-100-angular.hdf5",
        "https://huggingface.co/datasets/hhy3/ann-datasets/resolve/main/glove-100-angular.hdf5",
    ],
}

# Real-world high-dimensional text embedding datasets hosted as public Parquet shards on Hugging Face.
# Streamed shard-by-shard so peak disk usage stays near the final .bin size.
HF_PARQUET_DATASETS = {
    "arxiv-768-angular": {
        "repo": "Qdrant/arxiv-titles-instructorxl-embeddings",
        "subdir": "data",
        "column": "vector",
        "dim": 768,
        "normalize": True,
    },
    "dbpedia-1536-angular": {
        "repo": "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M",
        "subdir": "data",
        "column": "text-embedding-3-large-1536-embedding",
        "dim": 1536,
        "normalize": True,
    },
}


def download_file_with_mirrors(urls: list, dest_path: Path) -> None:
    """Download file trying HTTPS mirrors with a standard User-Agent (avoids Cloudflare 403)."""
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_err = None
    for url in urls:
        try:
            print(f"[Dataset] Downloading {url} -> {dest_path} ...")
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    )
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_path.replace(dest_path)
            return
        except Exception as exc:
            last_err = exc
            print(f"[Dataset] Mirror failed ({url}): {exc}")
            if tmp_path.exists():
                tmp_path.unlink()
    raise RuntimeError(f"All download mirrors failed for {dest_path.name}: {last_err}")


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def write_bin_float(path: Path, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, d))
        f.write(arr.tobytes())


def read_bin_float(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.fromfile(f, dtype=np.float32, count=n * d)
    return arr.reshape(n, d)


def write_bin_int(path: Path, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n, k = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, k))
        f.write(arr.tobytes())


def read_bin_int(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, k = struct.unpack("<II", f.read(8))
        arr = np.fromfile(f, dtype=np.int32, count=n * k)
    return arr.reshape(n, k)


def l2_normalize_inplace(arr: np.ndarray) -> np.ndarray:
    """In-place chunked float32 L2 normalization (makes exact L2 equivalent to exact cosine/angular)."""
    chunk = 250000
    n = arr.shape[0]
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sub = arr[start:end]
        norms = np.linalg.norm(sub, axis=1, keepdims=True)
        np.maximum(norms, 1e-12, out=norms)
        sub /= norms
    return arr


def compute_exact_gt(base: np.ndarray, queries: np.ndarray, k: int, metric: str) -> np.ndarray:
    """Compute exact ground-truth top-k IDs for sliced, Parquet, or synthetic datasets (GPU-accelerated if available)."""
    try:
        import faiss  # type: ignore

        n, d = base.shape
        nq = queries.shape[0]
        use_gpu = (
            metric == "l2"
            and hasattr(faiss, "get_num_gpus")
            and faiss.get_num_gpus() > 0
        )
        if use_gpu:
            # Chunked GPU exact search avoids VRAM OOM even for 10M vectors or 1536D
            res = faiss.StandardGpuResources()
            chunk_rows = max(50000, min(n, int((3 * 1024**3) // max(1, d * 4))))
            best_d = np.full((nq, k), np.inf, dtype=np.float32)
            best_i = np.full((nq, k), -1, dtype=np.int32)
            for start in range(0, n, chunk_rows):
                end = min(n, start + chunk_rows)
                gpu_idx = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(d))
                gpu_idx.add(np.ascontiguousarray(base[start:end], dtype=np.float32))
                dists, ids = gpu_idx.search(np.ascontiguousarray(queries, dtype=np.float32), k)
                del gpu_idx
                ids = ids.astype(np.int32) + np.int32(start)
                comb_d = np.concatenate([best_d, dists], axis=1)
                comb_i = np.concatenate([best_i, ids], axis=1)
                order = np.argsort(comb_d, axis=1, kind="stable")[:, :k]
                row_idx = np.arange(nq)[:, None]
                best_d = comb_d[row_idx, order]
                best_i = comb_i[row_idx, order]
            return best_i

        index = faiss.IndexFlatL1(d) if metric == "l1" else faiss.IndexFlatL2(d)
        index.add(base)
        _, ids = index.search(queries, k)
        return ids.astype(np.int32)
    except Exception as exc:
        print(f"[Dataset] FAISS exact GT fallback ({exc}); using NumPy...")

    # Fallback: chunked float64 NumPy exact search (keeps RAM bounded)
    nq = queries.shape[0]
    gt = np.empty((nq, k), dtype=np.int32)
    chunk_size = 5000
    n = base.shape[0]
    for q in range(nq):
        qv = queries[q].astype(np.float64)
        best_d = np.full(k, np.inf, dtype=np.float64)
        best_i = np.full(k, -1, dtype=np.int32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            diff = base[start:end].astype(np.float64) - qv
            if metric == "l1":
                dists = np.sum(np.abs(diff), axis=1)
            else:
                dists = np.sum(diff * diff, axis=1)
            comb_d = np.concatenate([best_d, dists])
            comb_i = np.concatenate([best_i, np.arange(start, end, dtype=np.int32)])
            top_idx = np.argpartition(comb_d, k)[:k]
            order = np.argsort(comb_d[top_idx], kind="stable")
            sel = top_idx[order]
            best_d = comb_d[sel]
            best_i = comb_i[sel]
        gt[q] = best_i
    return gt


def prepare_hf_parquet_dataset(
    dataset_name: str,
    spec: dict,
    data_dir: Path,
    base_bin: Path,
    query_bin: Path,
    gt_bin: Path,
    max_base: int,
    max_queries: int,
    k: int,
    metric: str,
):
    """Stream HuggingFace Parquet embedding shards one-by-one into base/query .bin files + exact GT."""
    import pyarrow.parquet as pq  # type: ignore

    repo = spec["repo"]
    subdir = spec["subdir"]
    col = spec["column"]
    dim = int(spec["dim"])
    normalize = bool(spec.get("normalize", True))

    api_url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    parquet_paths = sorted(e["path"] for e in entries if e.get("path", "").endswith(".parquet"))
    if not parquet_paths:
        raise RuntimeError(f"No .parquet shards found in {api_url}")

    use_nq = max_queries if max_queries > 0 else 500
    target_base = max_base if max_base > 0 else 1000000
    need_total = target_base + use_nq
    print(
        f"[Dataset] Streaming {dataset_name} ({repo}, D={dim}, {len(parquet_paths)} shards; "
        f"target base={target_base:,}, queries={use_nq})..."
    )

    tmp_shard = data_dir / f"_{dataset_name}_shard.parquet"
    tmp_base = data_dir / f"_{dataset_name}_base.tmp"
    query_chunks = []
    written_base = 0
    collected_q = 0

    with open(tmp_base, "wb") as bf:
        bf.write(struct.pack("<II", 0, dim))  # placeholder header
        for shard_idx, rel_path in enumerate(parquet_paths):
            if written_base >= target_base and collected_q >= use_nq:
                break
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
            download_file_with_mirrors([url], tmp_shard)
            try:
                table = pq.read_table(tmp_shard, columns=[col])
                pa_col = table.column(col).combine_chunks()
                del table
                try:
                    flat = pa_col.values.to_numpy(zero_copy_only=False)
                    mat = np.array(flat, dtype=np.float32, copy=True).reshape(-1, dim)
                    del flat, pa_col
                except Exception:
                    arr_list = pa_col.to_pylist()
                    del pa_col
                    mat = np.asarray(arr_list, dtype=np.float32)
                    del arr_list
                if mat.ndim != 2 or mat.shape[1] != dim:
                    raise RuntimeError(f"Unexpected shard shape {mat.shape}, expected (*, {dim})")
                if normalize and metric == "l2":
                    l2_normalize_inplace(mat)

                # If this is the very last shard and we still don't have enough rows to fill target_base + use_nq,
                # reserve the last use_nq rows as disjoint queries so queries never overlap base.
                rows = mat.shape[0]
                is_last = (shard_idx == len(parquet_paths) - 1)
                if is_last and (written_base + rows < need_total) and collected_q == 0:
                    take_q = min(use_nq, rows)
                    take_b = rows - take_q
                    if take_b > 0:
                        bf.write(np.ascontiguousarray(mat[:take_b], dtype=np.float32).tobytes())
                        written_base += take_b
                    if take_q > 0:
                        query_chunks.append(np.ascontiguousarray(mat[take_b:], dtype=np.float32))
                        collected_q += take_q
                else:
                    rem_b = target_base - written_base
                    if rem_b > 0:
                        take_b = min(rem_b, rows)
                        bf.write(np.ascontiguousarray(mat[:take_b], dtype=np.float32).tobytes())
                        written_base += take_b
                        leftover = mat[take_b:]
                    else:
                        leftover = mat
                    if leftover.shape[0] > 0 and collected_q < use_nq:
                        take_q = min(use_nq - collected_q, leftover.shape[0])
                        query_chunks.append(np.ascontiguousarray(leftover[:take_q], dtype=np.float32))
                        collected_q += take_q
                print(f"[Dataset]   shard {shard_idx+1}/{len(parquet_paths)}: base={written_base:,}, queries={collected_q}")
            finally:
                if tmp_shard.exists():
                    tmp_shard.unlink()

        bf.seek(0)
        bf.write(struct.pack("<II", written_base, dim))

    tmp_base.replace(base_bin)
    queries = np.vstack(query_chunks).astype(np.float32) if query_chunks else np.empty((0, dim), dtype=np.float32)
    write_bin_float(query_bin, queries)

    print(f"[Dataset] Computing exact GT for {dataset_name} (N={written_base:,}, D={dim}, NQ={queries.shape[0]})...")
    base_mem = np.memmap(base_bin, dtype=np.float32, mode="r", offset=8, shape=(written_base, dim))
    gt = compute_exact_gt(base_mem, queries, k, metric)
    del base_mem
    write_bin_int(gt_bin, gt)
    return written_base, dim, queries.shape[0]


def prepare_dataset(
    dataset_name: str,
    data_dir: Path,
    max_base: int,
    max_queries: int,
    k: int,
    metric: str,
    syn_n: int,
    syn_dim: int,
    syn_nq: int,
    delete_raw: bool = False,
):
    data_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset_name}_n{max_base or syn_n}_q{max_queries or syn_nq}_k{k}_{metric}"
    base_bin = data_dir / f"{tag}_base.bin"
    query_bin = data_dir / f"{tag}_queries.bin"
    gt_bin = data_dir / f"{tag}_gt.ibin"

    if base_bin.exists() and query_bin.exists() and gt_bin.exists():
        with open(base_bin, "rb") as f:
            n, d = struct.unpack("<II", f.read(8))
        with open(query_bin, "rb") as f:
            nq, _ = struct.unpack("<II", f.read(8))
        print(f"[Dataset] Reusing cached binary dataset: {tag} (N={n}, D={d}, NQ={nq})")
        return base_bin, query_bin, gt_bin, n, d, nq

    if dataset_name in HF_PARQUET_DATASETS:
        n, d, nq = prepare_hf_parquet_dataset(
            dataset_name,
            HF_PARQUET_DATASETS[dataset_name],
            data_dir,
            base_bin,
            query_bin,
            gt_bin,
            max_base,
            max_queries,
            k,
            metric,
        )
        print(f"[Dataset] Prepared {tag}: N={n:,}, D={d}, NQ={nq}")
        return base_bin, query_bin, gt_bin, n, d, nq

    if dataset_name == "synthetic":
        rng = np.random.default_rng(20250101)
        n = max_base if max_base > 0 else syn_n
        nq = max_queries if max_queries > 0 else syn_nq
        d = syn_dim
        modes = 32
        centers = rng.uniform(-5.0, 5.0, size=(modes, d)).astype(np.float32)
        base_modes = rng.integers(0, modes, size=n)
        query_modes = rng.integers(0, modes, size=nq)
        base = centers[base_modes] + rng.normal(0.0, 0.35, size=(n, d)).astype(np.float32)
        queries = centers[query_modes] + rng.normal(0.0, 0.35, size=(nq, d)).astype(np.float32)
        print(f"[Dataset] Computing exact ground truth for synthetic N={n}, D={d}, NQ={nq}...")
        gt = compute_exact_gt(base, queries, k, metric)
        write_bin_float(base_bin, base)
        write_bin_float(query_bin, queries)
        write_bin_int(gt_bin, gt)
        print(f"[Dataset] Prepared {tag}: N={n}, D={d}, NQ={nq}")
        return base_bin, query_bin, gt_bin, n, d, nq

    import h5py  # type: ignore

    hdf5_path = data_dir / f"{dataset_name}.hdf5"
    if not hdf5_path.exists():
        if dataset_name not in ANN_BENCHMARK_URLS:
            all_ds = list(ANN_BENCHMARK_URLS) + list(HF_PARQUET_DATASETS)
            raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from: synthetic, {all_ds}")
        download_file_with_mirrors(ANN_BENCHMARK_URLS[dataset_name], hdf5_path)

    is_angular = dataset_name.endswith("-angular")
    with h5py.File(hdf5_path, "r") as hf:
        full_n, d = hf["train"].shape
        use_n = min(full_n, max_base) if max_base > 0 else full_n
        full_nq = hf["test"].shape[0]
        use_nq = min(full_nq, max_queries) if max_queries > 0 else full_nq

        queries = np.array(hf["test"][:use_nq], dtype=np.float32)
        if is_angular and metric == "l2":
            l2_normalize_inplace(queries)

        # Stream train vectors in chunks to base_bin so Deep-10M (3.84 GB) never doubles RAM
        chunk_rows = 500000
        with open(base_bin, "wb") as bf:
            bf.write(struct.pack("<II", use_n, d))
            for start in range(0, use_n, chunk_rows):
                end = min(use_n, start + chunk_rows)
                blk = np.array(hf["train"][start:end], dtype=np.float32)
                if is_angular and metric == "l2":
                    l2_normalize_inplace(blk)
                bf.write(np.ascontiguousarray(blk, dtype=np.float32).tobytes())
                del blk

        write_bin_float(query_bin, queries)

        if use_n == full_n and metric == "l2" and "neighbors" in hf and hf["neighbors"].shape[1] >= k:
            gt = np.array(hf["neighbors"][:use_nq, :k], dtype=np.int32)
        else:
            print(
                f"[Dataset] Slicing/metric requires exact GT recomputation "
                f"(N={use_n:,}/{full_n:,}, D={d}, NQ={use_nq}, metric={metric})..."
            )
            base_mem = np.memmap(base_bin, dtype=np.float32, mode="r", offset=8, shape=(use_n, d))
            gt = compute_exact_gt(base_mem, queries, k, metric)
            del base_mem
        write_bin_int(gt_bin, gt)

    if delete_raw and hdf5_path.exists():
        print(f"[Dataset] Removing raw HDF5 {hdf5_path} to free disk space.")
        hdf5_path.unlink()

    print(f"[Dataset] Prepared {tag}: N={use_n:,}, D={d}, NQ={use_nq} (angular_norm={is_angular})")
    return base_bin, query_bin, gt_bin, use_n, d, use_nq


def compute_recall(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int) -> float:
    nq = gt_ids.shape[0]
    eff_k = min(k, gt_ids.shape[1], pred_ids.shape[1])
    hits = 0
    for i in range(nq):
        gt_set = set(int(x) for x in gt_ids[i, :eff_k])
        for x in pred_ids[i, :eff_k]:
            if int(x) in gt_set:
                hits += 1
    return hits / float(nq * eff_k)


def summarize_latencies(latencies_us: np.ndarray, total_sec: float, nq: int) -> dict:
    return {
        "mean_us": float(np.mean(latencies_us)),
        "p50_us": float(np.percentile(latencies_us, 50)),
        "p95_us": float(np.percentile(latencies_us, 95)),
        "p99_us": float(np.percentile(latencies_us, 99)),
        "qps": float(nq / total_sec) if total_sec > 0 else 0.0,
    }


def run_worker_engine(args) -> int:
    """Runs ONE engine inside an isolated subprocess and writes JSON metrics."""
    base = read_bin_float(Path(args.base_bin))
    queries = read_bin_float(Path(args.query_bin))
    gt = read_bin_int(Path(args.gt_bin))
    n, d = base.shape
    nq = queries.shape[0]
    k = args.k
    metric = args.metric
    threads = args.threads
    warmup = min(args.warmup, nq)

    result = {
        "engine": args.worker,
        "n": int(n),
        "dim": int(d),
        "nq": int(nq),
        "k": int(k),
        "metric": metric,
        "threads": int(threads),
        "build_ms": 0.0,
        "peak_rss_mb": 0.0,
        "runs": [],
    }

    if args.worker == "faiss_flat":
        import faiss  # type: ignore

        faiss.omp_set_num_threads(threads)
        t0 = time.perf_counter()
        index = faiss.IndexFlatL1(d) if metric == "l1" else faiss.IndexFlatL2(d)
        index.add(base)
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        # Single-query latency (1 thread & multi-thread)
        for label, n_th in [("faiss_flat_1t", 1), (f"faiss_flat_{threads}t", threads)]:
            faiss.omp_set_num_threads(n_th)
            for i in range(warmup):
                index.search(queries[i : i + 1], k)
            lats = np.empty(nq, dtype=np.float64)
            pred = np.empty((nq, k), dtype=np.int32)
            t_all = time.perf_counter()
            for i in range(nq):
                ts = time.perf_counter()
                _, ids = index.search(queries[i : i + 1], k)
                lats[i] = (time.perf_counter() - ts) * 1e6
                pred[i] = ids[0]
            total_s = time.perf_counter() - t_all
            m = summarize_latencies(lats, total_s, nq)
            m["name"] = label
            m["recall_at_k"] = compute_recall(pred, gt, k)
            result["runs"].append(m)

        # Batched throughput
        faiss.omp_set_num_threads(threads)
        t_b = time.perf_counter()
        _, pred_b = index.search(queries, k)
        total_b = time.perf_counter() - t_b
        result["runs"].append(
            {
                "name": f"faiss_flat_batch_{threads}t",
                "mean_us": (total_b * 1e6) / nq,
                "p50_us": (total_b * 1e6) / nq,
                "p95_us": (total_b * 1e6) / nq,
                "p99_us": (total_b * 1e6) / nq,
                "qps": nq / total_b,
                "recall_at_k": compute_recall(pred_b, gt, k),
            }
        )

    elif args.worker == "faiss_gpu_flat":
        import faiss  # type: ignore

        if not hasattr(faiss, "get_num_gpus") or faiss.get_num_gpus() <= 0:
            print("[faiss_gpu_flat] Skipping: no CUDA GPU available for FAISS.")
            return 0
        res = faiss.StandardGpuResources()
        t0 = time.perf_counter()
        cpu_idx = faiss.IndexFlatL1(d) if metric == "l1" else faiss.IndexFlatL2(d)
        index = faiss.index_cpu_to_gpu(res, 0, cpu_idx)
        index.add(base)
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        for i in range(warmup):
            index.search(queries[i : i + 1], k)
        lats = np.empty(nq, dtype=np.float64)
        pred = np.empty((nq, k), dtype=np.int32)
        t_all = time.perf_counter()
        for i in range(nq):
            ts = time.perf_counter()
            _, ids = index.search(queries[i : i + 1], k)
            lats[i] = (time.perf_counter() - ts) * 1e6
            pred[i] = ids[0]
        total_s = time.perf_counter() - t_all
        m = summarize_latencies(lats, total_s, nq)
        m["name"] = "faiss_gpu_flat_single"
        m["recall_at_k"] = compute_recall(pred, gt, k)
        result["runs"].append(m)

        t_b = time.perf_counter()
        _, pred_b = index.search(queries, k)
        total_b = time.perf_counter() - t_b
        result["runs"].append(
            {
                "name": "faiss_gpu_flat_batch",
                "mean_us": (total_b * 1e6) / nq,
                "p50_us": (total_b * 1e6) / nq,
                "p95_us": (total_b * 1e6) / nq,
                "p99_us": (total_b * 1e6) / nq,
                "qps": nq / total_b,
                "recall_at_k": compute_recall(pred_b, gt, k),
            }
        )

    elif args.worker == "faiss_ivf":
        import faiss  # type: ignore

        faiss.omp_set_num_threads(threads)
        nlist = max(16, min(args.clusters, n // 40))
        t0 = time.perf_counter()
        quantizer = faiss.IndexFlatL2(d)
        metric_id = faiss.METRIC_L1 if metric == "l1" else faiss.METRIC_L2
        index = faiss.IndexIVFFlat(quantizer, d, nlist, metric_id)
        train_n = min(n, max(100000, nlist * 256))
        index.train(base[:train_n])
        index.add(base)
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        faiss.omp_set_num_threads(1)
        nprobes = sorted(set(p for p in [1, 2, 4, 8, 16, 32, 64, nlist] if p <= nlist))
        for nprobe in nprobes:
            index.nprobe = nprobe
            for i in range(warmup):
                index.search(queries[i : i + 1], k)
            lats = np.empty(nq, dtype=np.float64)
            pred = np.empty((nq, k), dtype=np.int32)
            t_all = time.perf_counter()
            for i in range(nq):
                ts = time.perf_counter()
                _, ids = index.search(queries[i : i + 1], k)
                lats[i] = (time.perf_counter() - ts) * 1e6
                pred[i] = ids[0]
            total_s = time.perf_counter() - t_all
            m = summarize_latencies(lats, total_s, nq)
            m["name"] = f"faiss_ivf_nprobe{nprobe}"
            m["recall_at_k"] = compute_recall(pred, gt, k)
            result["runs"].append(m)

    elif args.worker == "faiss_hnsw":
        import faiss  # type: ignore

        if metric != "l2":
            print("[faiss_hnsw] Skipping: IndexHNSWFlat default benchmark is L2 only.")
            return 0
        faiss.omp_set_num_threads(threads)
        t0 = time.perf_counter()
        index = faiss.IndexHNSWFlat(d, 32)
        index.hnsw.efConstruction = 128
        index.add(base)
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        faiss.omp_set_num_threads(1)
        for ef in [16, 32, 64, 128, 256]:
            index.hnsw.efSearch = max(ef, k)
            for i in range(warmup):
                index.search(queries[i : i + 1], k)
            lats = np.empty(nq, dtype=np.float64)
            pred = np.empty((nq, k), dtype=np.int32)
            t_all = time.perf_counter()
            for i in range(nq):
                ts = time.perf_counter()
                _, ids = index.search(queries[i : i + 1], k)
                lats[i] = (time.perf_counter() - ts) * 1e6
                pred[i] = ids[0]
            total_s = time.perf_counter() - t_all
            m = summarize_latencies(lats, total_s, nq)
            m["name"] = f"faiss_hnsw_ef{ef}"
            m["recall_at_k"] = compute_recall(pred, gt, k)
            result["runs"].append(m)

    elif args.worker == "hnswlib":
        import hnswlib  # type: ignore

        if metric != "l2":
            print("[hnswlib] Skipping: hnswlib supports l2/ip/cosine (not l1).")
            return 0
        t0 = time.perf_counter()
        index = hnswlib.Index(space="l2", dim=d)
        index.init_index(max_elements=n, ef_construction=128, M=32)
        index.set_num_threads(threads)
        index.add_items(base, np.arange(n, dtype=np.int32))
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        index.set_num_threads(1)
        for ef in [16, 32, 64, 128, 256]:
            index.set_ef(max(ef, k))
            for i in range(warmup):
                index.knn_query(queries[i : i + 1], k=k)
            lats = np.empty(nq, dtype=np.float64)
            pred = np.empty((nq, k), dtype=np.int32)
            t_all = time.perf_counter()
            for i in range(nq):
                ts = time.perf_counter()
                labels, _ = index.knn_query(queries[i : i + 1], k=k)
                lats[i] = (time.perf_counter() - ts) * 1e6
                pred[i] = labels[0]
            total_s = time.perf_counter() - t_all
            m = summarize_latencies(lats, total_s, nq)
            m["name"] = f"hnswlib_ef{ef}"
            m["recall_at_k"] = compute_recall(pred, gt, k)
            result["runs"].append(m)

    elif args.worker == "usearch":
        from usearch.index import Index, MetricKind  # type: ignore

        metric_kind = MetricKind.L1 if metric == "l1" else MetricKind.L2sq
        t0 = time.perf_counter()
        index = Index(ndim=d, metric=metric_kind, dtype="f32", connectivity=32, expansion_add=128)
        index.add(np.arange(n, dtype=np.uint64), base, threads=threads)
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        for ef in [16, 64, 128, 256]:
            index.expansion_search = max(ef, k)
            for i in range(warmup):
                index.search(queries[i], k, threads=1)
            lats = np.empty(nq, dtype=np.float64)
            pred = np.empty((nq, k), dtype=np.int32)
            t_all = time.perf_counter()
            for i in range(nq):
                ts = time.perf_counter()
                matches = index.search(queries[i], k, threads=1)
                lats[i] = (time.perf_counter() - ts) * 1e6
                pred[i] = np.asarray(matches.keys, dtype=np.int32)[:k]
            total_s = time.perf_counter() - t_all
            m = summarize_latencies(lats, total_s, nq)
            m["name"] = f"usearch_hnsw_ef{ef}"
            m["recall_at_k"] = compute_recall(pred, gt, k)
            result["runs"].append(m)

    elif args.worker == "qdrant":
        from qdrant_client import QdrantClient  # type: ignore
        from qdrant_client.models import Distance, PointStruct, VectorParams  # type: ignore

        dist = Distance.MANHATTAN if metric == "l1" else Distance.EUCLID
        t0 = time.perf_counter()
        client = QdrantClient(":memory:")
        client.create_collection(
            collection_name="bench",
            vectors_config=VectorParams(size=d, distance=dist),
        )
        batch_sz = 2000
        for start in range(0, n, batch_sz):
            end = min(n, start + batch_sz)
            pts = [
                PointStruct(id=i, vector=base[i].tolist())
                for i in range(start, end)
            ]
            client.upsert(collection_name="bench", points=pts)
        result["build_ms"] = (time.perf_counter() - t0) * 1000.0

        for i in range(warmup):
            client.query_points(collection_name="bench", query=queries[i].tolist(), limit=k)
        lats = np.empty(nq, dtype=np.float64)
        pred = np.empty((nq, k), dtype=np.int32)
        t_all = time.perf_counter()
        for i in range(nq):
            ts = time.perf_counter()
            resp = client.query_points(collection_name="bench", query=queries[i].tolist(), limit=k)
            lats[i] = (time.perf_counter() - ts) * 1e6
            pred[i] = [int(p.id) for p in resp.points[:k]]
        total_s = time.perf_counter() - t_all
        m = summarize_latencies(lats, total_s, nq)
        m["name"] = "qdrant_in_memory"
        m["recall_at_k"] = compute_recall(pred, gt, k)
        result["runs"].append(m)

    else:
        raise ValueError(f"Unknown worker engine: {args.worker}")

    result["peak_rss_mb"] = peak_rss_mb()
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return 0


def module_available(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def plot_results(all_results: list, out_dir: Path, title_suffix: str) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        print("[Plot] matplotlib not installed; skipping PNG plots.")
        return

    # 1. Recall@K vs QPS Pareto chart
    plt.figure(figsize=(10, 6))
    for eng in all_results:
        label = eng["engine"]
        runs = [r for r in eng["runs"] if r.get("recall_at_k", -1) >= 0]
        if not runs:
            continue
        xs = [r["recall_at_k"] for r in runs]
        ys = [r["qps"] for r in runs]
        if len(runs) > 1 and "MGrid" not in label and "flat" not in label:
            order = np.argsort(xs)
            plt.plot(
                [xs[i] for i in order],
                [ys[i] for i in order],
                marker="o",
                linewidth=2,
                label=label,
            )
        else:
            for r in runs:
                plt.scatter([r["recall_at_k"]], [r["qps"]], s=100, zorder=5, label=r["name"])

    plt.yscale("log")
    plt.xlabel("Recall@K (higher is better; 1.0 = exact)")
    plt.ylabel("Queries Per Second — QPS (log scale, higher is better)")
    plt.title(f"M-Grid vs. SOTA Vector Search — Recall@K vs QPS ({title_suffix})")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(out_dir / "pareto_recall_qps.png", dpi=150)
    plt.close()

    # 2. Build time & Peak RSS comparison
    names = [e["engine"] for e in all_results]
    builds = [e["build_ms"] / 1000.0 for e in all_results]
    rss = [e["peak_rss_mb"] for e in all_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.barh(names, builds, color="#3b82f6")
    ax1.set_xlabel("Build Time (seconds)")
    ax1.set_title("Index Build Time")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    ax2.barh(names, rss, color="#10b981")
    ax2.set_xlabel("Peak Process RSS (MB)")
    ax2.set_title("Peak Memory Footprint (Subprocess Isolated)")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(f"Build Time & Memory Footprint ({title_suffix})")
    plt.tight_layout()
    plt.savefig(out_dir / "memory_build_comparison.png", dpi=150)
    plt.close()
    print(f"[Plot] Saved charts to {out_dir / 'pareto_recall_qps.png'} and {out_dir / 'memory_build_comparison.png'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Subprocess-isolated M-Grid vs SOTA benchmark")
    parser.add_argument("--worker", type=str, default="", help="Internal worker engine name")
    parser.add_argument("--base-bin", type=str, default="")
    parser.add_argument("--query-bin", type=str, default="")
    parser.add_argument("--gt-bin", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")

    parser.add_argument("--dataset", type=str, default="fashion-mnist-784-euclidean")
    parser.add_argument("--data-dir", type=str, default="bench_data")
    parser.add_argument("--out-dir", type=str, default="bench_results")
    parser.add_argument("--mgrid-bin", type=str, default="build/MGridBench")
    parser.add_argument("--mgrid-gpu-bin", type=str, default="", help="Optional CUDA MGridGpuBench binary")
    parser.add_argument("--max-base", type=int, default=0, help="0 = full dataset")
    parser.add_argument("--max-queries", type=int, default=500)
    parser.add_argument("--syn-n", type=int, default=20000)
    parser.add_argument("--syn-dim", type=int, default=128)
    parser.add_argument("--syn-nq", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", type=str, default="l2", choices=["l2", "l1"])
    parser.add_argument("--pivots", type=int, default=6)
    parser.add_argument("--rings", type=int, default=12)
    parser.add_argument("--clusters", type=int, default=100)
    parser.add_argument("--pseudo-grid", type=int, default=1)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--pca-head-dim", type=int, default=0, help="0 = auto (64 if D>=512, 32 if D>=64)")
    parser.add_argument("--mgrid-variants", type=str, default="all", help="all or comma-separated: base,pca,pca_dual,pca_dual_c1024")
    parser.add_argument("--engines", type=str, default="all", help="all or comma-separated: faiss_flat,faiss_gpu_flat,faiss_ivf,faiss_hnsw,hnswlib,usearch,qdrant")
    parser.add_argument("--include-mmap", action="store_true", help="Also benchmark disk-backed POSIX mmap M-Grid")
    parser.add_argument("--include-qdrant", action="store_true", help="Also benchmark Qdrant in-memory (best for <=100k)")
    parser.add_argument("--delete-raw", action="store_true", help="Delete downloaded raw HDF5 after writing .bin")
    args = parser.parse_args()

    if args.worker:
        return run_worker_engine(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    base_bin, query_bin, gt_bin, n, d, nq = prepare_dataset(
        args.dataset,
        data_dir,
        args.max_base,
        args.max_queries,
        args.k,
        args.metric,
        args.syn_n,
        args.syn_dim,
        args.syn_nq,
        delete_raw=args.delete_raw,
    )

    all_results = []

    # 1. Run M-Grid (in-RAM float32 + optional mmap) in isolated subprocesses.
    mgrid_bin = Path(args.mgrid_bin)
    if not mgrid_bin.exists():
        raise FileNotFoundError(f"MGridBench binary not found at {mgrid_bin}. Build with cmake first.")

    if args.pca_head_dim > 0:
        auto_head_dim = args.pca_head_dim
    elif d >= 512:
        auto_head_dim = 64
    elif d >= 64:
        auto_head_dim = 32
    else:
        auto_head_dim = min(32, max(8, (d // 4) & ~7))

    requested_variants = None if args.mgrid_variants.strip().lower() == "all" else {
        v.strip() for v in args.mgrid_variants.split(",") if v.strip()
    }

    # Benchmark M-Grid Baseline alongside exact PCA Split-Head Early-Exit and PCA + Dual Annulus Pruning.
    # Each variant runs in its own isolated OS subprocess for clean Peak RSS measurement.
    mgrid_variants = [
        ("base", "Baseline", 0, 0, auto_head_dim, args.clusters),
    ]
    if args.metric == "l2" and d >= 16 and n >= 100:
        mgrid_variants.append(("pca", f"PCA-EE(H={auto_head_dim})", 1, 0, auto_head_dim, args.clusters))
        mgrid_variants.append(("pca_dual", f"PCA-EE+DualAnnulus(H={auto_head_dim},C={args.clusters})", 1, 1, auto_head_dim, args.clusters))
        if d >= 64 and n >= 100000 and args.clusters < 1024:
            mgrid_variants.append(("pca_dual_c1024", f"PCA-EE+DualAnnulus(H={auto_head_dim},C=1024)", 1, 1, auto_head_dim, 1024))
    if requested_variants is not None:
        mgrid_variants = [v for v in mgrid_variants if v[0] in requested_variants]

    piv_count = args.pivots
    for tag, label_suffix, pca_flag, ball_flag, head_dim, cl_count in mgrid_variants:
        mgrid_json = out_dir / f"mgrid_{tag}_ram_p{piv_count}.json"
        cmd = [
            str(mgrid_bin),
            "--dataset", str(base_bin),
            "--queries", str(query_bin),
            "--gt", str(gt_bin),
            "--k", str(args.k),
            "--pivots", str(piv_count),
            "--rings", str(args.rings),
            "--clusters", str(cl_count),
            "--metric", args.metric,
            "--pseudo-grid", str(args.pseudo_grid),
            "--pca-early-exit", str(pca_flag),
            "--ball-pruning", str(ball_flag),
            "--pca-head-dim", str(head_dim),
            "--threads", str(args.threads),
            "--warmup", str(args.warmup),
            "--mode", "all",
            "--out-json", str(mgrid_json),
        ]
        print(f"\n[Run] M-Grid {label_suffix} (RAM fp32, P={piv_count}): {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        with open(mgrid_json, "r", encoding="utf-8") as f:
            res = json.load(f)
            res["engine"] = f"MGrid {label_suffix} (RAM fp32, P={piv_count})"
            for r in res["runs"]:
                r["name"] = f"{r['name']}_{tag}_p{piv_count}"
            all_results.append(res)

        if args.include_mmap:
            mmap_json = out_dir / f"mgrid_{tag}_mmap_p{piv_count}.json"
            mmap_file = out_dir / f"mgrid_{tag}_level3_p{piv_count}.mmap"
            cmd_mmap = cmd[:-2] + ["--mmap-file", str(mmap_file), "--out-json", str(mmap_json)]
            print(f"\n[Run] M-Grid {label_suffix} (Disk mmap, P={piv_count}): {' '.join(cmd_mmap)}")
            subprocess.run(cmd_mmap, check=True)
            with open(mmap_json, "r", encoding="utf-8") as f:
                res = json.load(f)
                res["engine"] = f"MGrid {label_suffix} (Disk mmap, P={piv_count})"
                for r in res["runs"]:
                    r["name"] = f"{r['name'].replace('mgrid_', 'mgrid_mmap_')}_{tag}_p{piv_count}"
                all_results.append(res)
            if mmap_file.exists():
                mmap_file.unlink()

    # Optional: CUDA GPU exact M-Grid benchmark (dual subspace/full annulus + warp-ballot PCA split-head)
    if args.mgrid_gpu_bin and args.metric == "l2" and d >= 16:
        gpu_bin = Path(args.mgrid_gpu_bin)
        if gpu_bin.exists():
            gpu_clusters = [args.clusters]
            if (requested_variants is None or "pca_dual_c1024" in requested_variants) and d >= 64 and n >= 100000 and args.clusters < 1024:
                gpu_clusters.append(1024)
            head_dim = auto_head_dim
            for cl_count in gpu_clusters:
                gpu_json = out_dir / f"mgrid_gpu_c{cl_count}.json"
                g_cmd = [
                    str(gpu_bin),
                    "--dataset", str(base_bin),
                    "--queries", str(query_bin),
                    "--gt", str(gt_bin),
                    "--k", str(args.k),
                    "--pivots", str(args.pivots),
                    "--rings", str(args.rings),
                    "--clusters", str(cl_count),
                    "--pca-head-dim", str(head_dim),
                    "--warmup", str(args.warmup),
                    "--out-json", str(gpu_json),
                ]
                print(f"\n[Run] M-Grid CUDA GPU (C={cl_count}, H={head_dim}): {' '.join(g_cmd)}")
                subprocess.run(g_cmd, check=True)
                with open(gpu_json, "r", encoding="utf-8") as f:
                    res = json.load(f)
                    dev_name = res.get("device", "CUDA")
                    res["engine"] = f"MGrid-GPU ({dev_name}, C={cl_count})"
                    for r in res["runs"]:
                        r["name"] = f"{r['name']}_c{cl_count}"
                    all_results.append(res)

    # 3. Subprocess-isolated SOTA engines
    allowed_engines = None if args.engines.strip().lower() == "all" else {
        e.strip() for e in args.engines.split(",") if e.strip()
    }
    candidate_workers = []
    if module_available("faiss"):
        candidate_workers.extend(["faiss_flat", "faiss_gpu_flat", "faiss_ivf", "faiss_hnsw"])
    else:
        print("[Skip] faiss not installed (install with `pip install faiss-cpu`).")

    if module_available("hnswlib"):
        candidate_workers.append("hnswlib")
    else:
        print("[Skip] hnswlib not installed (install with `pip install hnswlib`).")

    if module_available("usearch"):
        candidate_workers.append("usearch")
    else:
        print("[Skip] usearch not installed (install with `pip install usearch`).")

    if args.include_qdrant:
        if module_available("qdrant_client"):
            candidate_workers.append("qdrant")
        else:
            print("[Skip] qdrant-client not installed (install with `pip install qdrant-client`).")

    if allowed_engines is not None:
        candidate_workers = [w for w in candidate_workers if w in allowed_engines]

    for worker in candidate_workers:
        w_json = out_dir / f"{worker}.json"
        w_cmd = [
            sys.executable,
            __file__,
            "--worker", worker,
            "--base-bin", str(base_bin),
            "--query-bin", str(query_bin),
            "--gt-bin", str(gt_bin),
            "--k", str(args.k),
            "--metric", args.metric,
            "--clusters", str(args.clusters),
            "--threads", str(args.threads),
            "--warmup", str(args.warmup),
            "--out-json", str(w_json),
        ]
        print(f"\n[Run] Subprocess engine: {worker}")
        subprocess.run(w_cmd, check=True)
        if w_json.exists():
            with open(w_json, "r", encoding="utf-8") as f:
                all_results.append(json.load(f))

    # Save combined JSON and print Markdown table
    combined_path = out_dir / "summary.json"
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    header = (
        f"\n## Benchmark Summary: `{args.dataset}` "
        f"(N={n:,}, D={d}, NQ={nq}, K={args.k}, metric={args.metric}, threads={args.threads})\n\n"
        "| Engine | Run | Recall@K | QPS | p50 (us) | p99 (us) | Build (ms) | Peak RSS (MB) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for eng in all_results:
        for r in eng["runs"]:
            rec = f"{r['recall_at_k']:.4f}" if r.get("recall_at_k", -1) >= 0 else "N/A"
            rows.append(
                f"| {eng['engine']} | `{r['name']}` | {rec} | {r['qps']:,.1f} | "
                f"{r['p50_us']:,.1f} | {r['p99_us']:,.1f} | {eng['build_ms']:,.1f} | {eng['peak_rss_mb']:,.1f} |"
            )

    md_table = header + "\n".join(rows) + "\n"
    print(md_table)
    (out_dir / "summary.md").write_text(md_table, encoding="utf-8")

    plot_results(all_results, out_dir, f"{args.dataset}, N={n:,}, D={d}, K={args.k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
