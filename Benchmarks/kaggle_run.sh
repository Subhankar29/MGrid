#!/usr/bin/env bash
set -euo pipefail

# One-command Kaggle CLI automation for M-Grid SOTA benchmarks.
#
# Usage:
#   ./Benchmarks/kaggle_run.sh status
#   ./Benchmarks/kaggle_run.sh pull [out_dir]
#   ./Benchmarks/kaggle_run.sh push [--dataset sift-128-euclidean] [--max-base 1000000] \
#       [--max-queries 500] [--k 10] [--metric l2] [--pivots 6] [--rings 12] [--clusters 200] \
#       [--include-mmap 1] [--include-qdrant 0] [--skip-dataset] [--wait] [--out-dir bench_results_kaggle] \
#       [--message "Update MGrid source"]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

KAGGLE_USER="${KAGGLE_USER:-subhankar29}"
DATASET_SLUG="${DATASET_SLUG:-mgrid-src}"
KERNEL_SLUG="${KERNEL_SLUG:-notebook84e2920442}"
DATASET_ID="${KAGGLE_USER}/${DATASET_SLUG}"
KERNEL_ID="${KAGGLE_USER}/${KERNEL_SLUG}"

if ! command -v kaggle >/dev/null 2>&1; then
    echo "Error: 'kaggle' CLI not found on PATH. Install via: pip3 install kaggle" >&2
    exit 1
fi

ACTION="${1:-status}"
shift || true

case "${ACTION}" in
    status)
        echo "=== Kaggle CLI ==="
        kaggle --version
        echo "=== Dataset (${DATASET_ID}) ==="
        kaggle datasets status "${DATASET_ID}"
        echo ""
        echo "=== Kernel (${KERNEL_ID}) ==="
        kaggle kernels status "${KERNEL_ID}"
        ;;

    pull)
        OUT_DIR="${1:-${REPO_ROOT}/bench_results_kaggle}"
        mkdir -p "${OUT_DIR}"
        echo "Downloading outputs from ${KERNEL_ID} -> ${OUT_DIR} ..."
        kaggle kernels output "${KERNEL_ID}" -p "${OUT_DIR}"
        echo ""
        if [[ -f "${OUT_DIR}/bench_results/summary.md" ]]; then
            cat "${OUT_DIR}/bench_results/summary.md"
        fi
        ;;

    push)
        DATASET_NAME="sift-128-euclidean"
        MAX_BASE="250000"
        MAX_QUERIES="500"
        K_VAL="10"
        METRIC="l2"
        PIVOTS="6"
        RINGS="12"
        CLUSTERS="200"
        INCLUDE_MMAP="True"
        INCLUDE_QDRANT="False"
        MGRID_VARIANTS="all"
        ENGINES="all"
        PCA_HEAD_DIM="0"
        MULTI_SUITE=""
        ENABLE_GPU="false"
        SKIP_DATASET=0
        WAIT_FOR_DONE=0
        OUT_DIR="${REPO_ROOT}/bench_results_kaggle"
        VERSION_MSG="Automated MGrid update via kaggle-cli"

        while [[ $# -gt 0 ]]; do
            case "$1" in
                --dataset) DATASET_NAME="$2"; shift 2 ;;
                --max-base) MAX_BASE="$2"; shift 2 ;;
                --max-queries) MAX_QUERIES="$2"; shift 2 ;;
                --k) K_VAL="$2"; shift 2 ;;
                --metric) METRIC="$2"; shift 2 ;;
                --pivots) PIVOTS="$2"; shift 2 ;;
                --rings) RINGS="$2"; shift 2 ;;
                --clusters) CLUSTERS="$2"; shift 2 ;;
                --include-mmap) [[ "$2" == "0" || "$2" == "false" || "$2" == "False" ]] && INCLUDE_MMAP="False" || INCLUDE_MMAP="True"; shift 2 ;;
                --include-qdrant) [[ "$2" == "1" || "$2" == "true" || "$2" == "True" ]] && INCLUDE_QDRANT="True" || INCLUDE_QDRANT="False"; shift 2 ;;
                --mgrid-variants) MGRID_VARIANTS="$2"; shift 2 ;;
                --engines) ENGINES="$2"; shift 2 ;;
                --pca-head-dim) PCA_HEAD_DIM="$2"; shift 2 ;;
                --suite) MULTI_SUITE="$2"; shift 2 ;;
                --gpu) ENABLE_GPU="true"; shift ;;
                --skip-dataset) SKIP_DATASET=1; shift ;;
                --wait) WAIT_FOR_DONE=1; shift ;;
                --out-dir) OUT_DIR="$2"; shift 2 ;;
                --message) VERSION_MSG="$2"; shift 2 ;;
                *) echo "Unknown flag: $1" >&2; exit 1 ;;
            esac
        done

        TMP_STAGE="$(mktemp -d)"
        trap 'rm -rf "${TMP_STAGE}"' EXIT

        if [[ "${SKIP_DATASET}" -eq 0 ]]; then
            DS_STAGE="${TMP_STAGE}/dataset"
            mkdir -p "${DS_STAGE}"
            (cd "${REPO_ROOT}" && zip -qr "${DS_STAGE}/mgrid-src.zip" \
                CMakeLists.txt main.cpp README.md MGrid Query MetricStructs GenerateData Tests Benchmarks \
                -x '*/.DS_Store' '*/__pycache__/*')
            cat > "${DS_STAGE}/dataset-metadata.json" <<EOF
{
  "title": "${DATASET_SLUG}",
  "id": "${DATASET_ID}",
  "licenses": [{"name": "unknown"}]
}
EOF
            echo "Uploading new dataset version to ${DATASET_ID} ..."
            kaggle datasets version -p "${DS_STAGE}" -m "${VERSION_MSG}" --dir-mode zip
            echo "Waiting for dataset ${DATASET_ID} to reach 'ready' status ..."
            for _ in $(seq 1 30); do
                DS_STATUS="$(kaggle datasets status "${DATASET_ID}" 2>&1 || true)"
                if [[ "${DS_STATUS}" == *"ready"* ]]; then
                    echo "Dataset is ready."
                    break
                fi
                sleep 3
            done
        fi

        KN_STAGE="${TMP_STAGE}/kernel"
        mkdir -p "${KN_STAGE}"
        python3 - "${REPO_ROOT}/Benchmarks/kaggle_mgrid_sota_benchmark.ipynb" "${KN_STAGE}/${KERNEL_SLUG}.ipynb" \
            "${DATASET_NAME}" "${MAX_BASE}" "${MAX_QUERIES}" "${K_VAL}" "${METRIC}" "${PIVOTS}" "${RINGS}" "${CLUSTERS}" \
            "${INCLUDE_MMAP}" "${INCLUDE_QDRANT}" "${MGRID_VARIANTS}" "${ENGINES}" "${PCA_HEAD_DIM}" "${MULTI_SUITE}" <<'PY'
import json, re, sys

src_nb, dst_nb, ds, max_base, max_q, k_val, metric, piv, rings, clusters, inc_mmap, inc_qdrant, mg_vars, engines, pca_hd, multi_suite = sys.argv[1:]
with open(src_nb, "r", encoding="utf-8") as f:
    nb = json.load(f)

replacements = {
    "DATASET": f'"{ds}"',
    "MAX_BASE": max_base,
    "MAX_QUERIES": max_q,
    "K": k_val,
    "METRIC": f'"{metric}"',
    "PIVOTS": piv,
    "RINGS": rings,
    "CLUSTERS": clusters,
    "INCLUDE_MMAP": inc_mmap,
    "INCLUDE_QDRANT": inc_qdrant,
    "MGRID_VARIANTS": f'"{mg_vars}"',
    "ENGINES": f'"{engines}"',
    "PCA_HEAD_DIM": pca_hd,
    "MULTI_SUITE": f'"{multi_suite}"',
}

for cell in nb.get("cells", []):
    if cell.get("cell_type") != "code":
        continue
    new_src = []
    for line in cell.get("source", []):
        updated = line
        for key, val in replacements.items():
            m = re.match(rf'^({key}\s*=\s*)([^#\n]+)(.*)$', line)
            if m:
                suffix = m.group(3)
                updated = f"{m.group(1)}{val}{suffix}"
                if not updated.endswith("\n") and line.endswith("\n"):
                    updated += "\n"
                break
        new_src.append(updated)
    cell["source"] = new_src

with open(dst_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
PY

        cat > "${KN_STAGE}/kernel-metadata.json" <<EOF
{
  "id": "${KERNEL_ID}",
  "title": "${KERNEL_SLUG}",
  "code_file": "${KERNEL_SLUG}.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": ${ENABLE_GPU},
  "enable_tpu": false,
  "enable_internet": true,
  "keywords": [],
  "dataset_sources": ["${DATASET_ID}"],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": []
}
EOF

        echo "Pushing and starting Kaggle kernel ${KERNEL_ID} (dataset=${DATASET_NAME}, N=${MAX_BASE}, P=${PIVOTS}, C=${CLUSTERS}) ..."
        kaggle kernels push -p "${KN_STAGE}"

        if [[ "${WAIT_FOR_DONE}" -eq 1 ]]; then
            echo "Polling ${KERNEL_ID} until completion..."
            while true; do
                ST="$(kaggle kernels status "${KERNEL_ID}" 2>&1 || true)"
                echo "  $(date '+%H:%M:%S') ${ST}"
                if [[ "${ST}" == *"COMPLETE"* ]]; then
                    mkdir -p "${OUT_DIR}"
                    kaggle kernels output "${KERNEL_ID}" -p "${OUT_DIR}"
                    if [[ -f "${OUT_DIR}/bench_results/summary.md" ]]; then
                        echo ""
                        cat "${OUT_DIR}/bench_results/summary.md"
                    fi
                    break
                elif [[ "${ST}" == *"ERROR"* || "${ST}" == *"CANCEL"* ]]; then
                    echo "Kernel failed: ${ST}" >&2
                    exit 1
                fi
                sleep 15
            done
        fi
        ;;

    *)
        echo "Unknown action '${ACTION}'. Use: status | pull | push" >&2
        exit 1
        ;;
esac
