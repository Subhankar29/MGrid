FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/MGrid
COPY CMakeLists.txt main.cpp README.md ./
COPY MetricStructs ./MetricStructs
COPY MGrid ./MGrid
COPY Query ./Query
COPY GenerateData ./GenerateData
COPY Tests ./Tests
COPY Benchmarks ./Benchmarks

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3" \
    && cmake --build build -j \
    && ctest --test-dir build --output-on-failure

RUN pip3 install --no-cache-dir --break-system-packages \
    numpy h5py matplotlib faiss-cpu hnswlib usearch qdrant-client

ENTRYPOINT ["python3", "Benchmarks/run_sota_benchmark.py"]
CMD ["--dataset", "synthetic", "--syn-n", "20000", "--syn-dim", "128", "--k", "10", "--include-mmap"]
