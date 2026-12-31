#!/usr/bin/env python3
"""
Resilient multi-dataset orchestrator for Kaggle GPU+CPU benchmarks.
Runs each requested dataset in sequence via Benchmarks/run_sota_benchmark.py,
cleans /tmp/bench_data between datasets to stay safely under Kaggle's disk cap,
isolates failures per dataset, and writes a combined multi_summary.md + .json.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SUITE_PRESETS = {
    "deep1m": {
        "dataset": "deep-image-96-angular",
        "max_base": 1_000_000,
        "max_queries": 500,
        "k": 10,
        "metric": "l2",
        "pivots": 6,
        "rings": 12,
        "clusters": 400,
        "pca_head_dim": 32,
        "mgrid_variants": "base,pca_dual",
        "include_mmap": True,
        "engines": "faiss_flat,faiss_gpu_flat,faiss_ivf,hnswlib",
    },
    "gist960": {
        "dataset": "gist-960-euclidean",
        "max_base": 1_000_000,
        "max_queries": 200,
        "k": 10,
        "metric": "l2",
        "pivots": 6,
        "rings": 12,
        "clusters": 400,
        "pca_head_dim": 64,
        "mgrid_variants": "base,pca_dual",
        "include_mmap": True,
        "engines": "faiss_flat,faiss_gpu_flat,faiss_ivf,hnswlib",
    },
    "arxiv768": {
        "dataset": "arxiv-768-angular",
        "max_base": 1_000_000,
        "max_queries": 200,
        "k": 10,
        "metric": "l2",
        "pivots": 6,
        "rings": 12,
        "clusters": 400,
        "pca_head_dim": 64,
        "mgrid_variants": "base,pca_dual",
        "include_mmap": True,
        "engines": "faiss_flat,faiss_gpu_flat,faiss_ivf,hnswlib",
    },
    "dbpedia1536": {
        "dataset": "dbpedia-1536-angular",
        "max_base": 999_500,
        "max_queries": 200,
        "k": 10,
        "metric": "l2",
        "pivots": 6,
        "rings": 12,
        "clusters": 400,
        "pca_head_dim": 64,
        "mgrid_variants": "pca_dual",
        "include_mmap": True,
        "engines": "faiss_flat,faiss_gpu_flat,faiss_ivf,hnswlib",
    },
    "deep10m": {
        "dataset": "deep-image-96-angular",
        "max_base": 0,
        "max_queries": 200,
        "k": 10,
        "metric": "l2",
        "pivots": 6,
        "rings": 12,
        "clusters": 1024,
        "pca_head_dim": 32,
        "mgrid_variants": "pca_dual",
        "include_mmap": True,
        "engines": "faiss_flat,faiss_gpu_flat,faiss_ivf,hnswlib",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-dataset M-Grid++ SOTA benchmark runner")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        help="Comma-separated presets from: " + ",".join(SUITE_PRESETS.keys()),
    )
    parser.add_argument("--data-dir", type=str, default="/tmp/bench_data")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/bench_results")
    parser.add_argument("--mgrid-bin", type=str, default="build/MGridBench")
    parser.add_argument("--mgrid-gpu-bin", type=str, default="")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    runner_py = Path(__file__).resolve().parent / "run_sota_benchmark.py"

    selected = [s.strip() for s in args.suite.split(",") if s.strip()]
    for name in selected:
        if name not in SUITE_PRESETS:
            raise ValueError(f"Unknown suite preset '{name}'. Available: {list(SUITE_PRESETS)}")

    combined_md_parts = []
    combined_json = {}
    errors = {}

    for idx, name in enumerate(selected, 1):
        cfg = SUITE_PRESETS[name]
        sub_out = out_root / name
        sub_out.mkdir(parents=True, exist_ok=True)
        print(
            f"\n========================================================================\n"
            f"[MultiSuite {idx}/{len(selected)}] Starting '{name}' ({cfg['dataset']}, "
            f"N={cfg['max_base']:,}, NQ={cfg['max_queries']}, C={cfg['clusters']}, H={cfg['pca_head_dim']})\n"
            f"========================================================================",
            flush=True,
        )
        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            str(runner_py),
            "--dataset", str(cfg["dataset"]),
            "--data-dir", str(data_dir),
            "--out-dir", str(sub_out),
            "--mgrid-bin", args.mgrid_bin,
            "--max-base", str(cfg["max_base"]),
            "--max-queries", str(cfg["max_queries"]),
            "--k", str(cfg["k"]),
            "--metric", str(cfg["metric"]),
            "--pivots", str(cfg["pivots"]),
            "--rings", str(cfg["rings"]),
            "--clusters", str(cfg["clusters"]),
            "--pca-head-dim", str(cfg["pca_head_dim"]),
            "--mgrid-variants", str(cfg["mgrid_variants"]),
            "--engines", str(cfg["engines"]),
            "--threads", str(args.threads),
            "--delete-raw",
        ]
        if cfg["include_mmap"]:
            cmd.append("--include-mmap")
        if args.mgrid_gpu_bin and Path(args.mgrid_gpu_bin).exists():
            cmd.extend(["--mgrid-gpu-bin", args.mgrid_gpu_bin])

        try:
            subprocess.run(cmd, check=True)
            elapsed = time.perf_counter() - t0
            print(f"[MultiSuite] Finished '{name}' cleanly in {elapsed/60.0:.1f} min.", flush=True)
            md_path = sub_out / "summary.md"
            js_path = sub_out / "summary.json"
            if md_path.exists():
                combined_md_parts.append(f"### Preset: `{name}` ({elapsed/60.0:.1f} min)\n" + md_path.read_text(encoding="utf-8"))
            if js_path.exists():
                combined_json[name] = json.loads(js_path.read_text(encoding="utf-8"))
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[MultiSuite ERROR] '{name}' failed after {elapsed/60.0:.1f} min: {err_msg}", flush=True)
            errors[name] = err_msg
            combined_md_parts.append(f"### Preset: `{name}` — FAILED ({err_msg})\n")
        finally:
            # Remove temporary .bin/.hdf5/.parquet files before the next dataset to preserve disk space
            if data_dir.exists():
                shutil.rmtree(data_dir, ignore_errors=True)
                data_dir.mkdir(parents=True, exist_ok=True)
            # Persist partial progress after every dataset
            (out_root / "summary.md").write_text("\n\n".join(combined_md_parts), encoding="utf-8")
            (out_root / "summary.json").write_text(
                json.dumps({"results": combined_json, "errors": errors}, indent=2),
                encoding="utf-8",
            )

    print("\n================ MULTI-DATASET RUN COMPLETE ================", flush=True)
    print(f"Succeeded: {list(combined_json.keys())} | Failed: {list(errors.keys())}", flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
