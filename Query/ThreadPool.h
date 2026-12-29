#ifndef MGRID_THREADPOOL_H
#define MGRID_THREADPOOL_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

class ThreadPool {
public:
    explicit ThreadPool(size_t numThreads = defaultThreadCount())
        : numThreads_(std::max<size_t>(1, numThreads == 0 ? defaultThreadCount() : numThreads)) {
        // Spawn (numThreads_ - 1) background workers when numThreads_ > 1, or keep at least 1
        // background worker so concurrent callers always make parallel progress.
        const size_t bgCount = std::max<size_t>(1, numThreads_ > 1 ? numThreads_ - 1 : 1);
        workers_.reserve(bgCount);
        for (size_t i = 0; i < bgCount; ++i) {
            workers_.emplace_back([this] { workerLoop(); });
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    size_t size() const noexcept { return numThreads_; }

    static size_t defaultThreadCount() noexcept {
        unsigned int hc = std::thread::hardware_concurrency();
        return hc > 0 ? static_cast<size_t>(hc) : 4u;
    }

    // Executes fn(workerIdx, totalWorkers) exactly once for each workerIdx in [0, totalWorkers).
    // Safe to call concurrently from multiple reader threads without deadlock.
    template <typename Fn>
    void run(size_t requestedWorkers, Fn&& fn) {
        const size_t totalWorkers = effectiveWorkers(requestedWorkers);
        if (totalWorkers <= 1) {
            fn(0, 1);
            return;
        }

        auto job = std::make_shared<BatchJob>();
        job->totalWorkers = totalWorkers;
        job->nextWorkerIdx.store(1, std::memory_order_relaxed); // Slice 0 reserved for caller
        job->remaining.store(totalWorkers, std::memory_order_relaxed);
        job->fn = std::forward<Fn>(fn);

        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (totalWorkers > 1) {
                activeJobs_.push_back(job);
            }
        }
        if (totalWorkers == 2) {
            cv_.notify_one();
        } else {
            cv_.notify_all();
        }

        // Caller participates directly on slice 0, then steals remaining slices if workers are busy.
        runSlice(*job, 0);
        while (true) {
            const size_t s = job->nextWorkerIdx.fetch_add(1, std::memory_order_relaxed);
            if (s >= totalWorkers) {
                break;
            }
            runSlice(*job, s);
        }

        // Wait for all in-flight worker slices to complete.
        if (job->remaining.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> doneLk(job->doneMutex);
            job->doneCv.wait(doneLk, [&job] {
                return job->remaining.load(std::memory_order_acquire) == 0;
            });
        }

        // Release captured callable state before returning to caller's stack frame.
        job->fn = nullptr;

        if (job->exception) {
            std::rethrow_exception(job->exception);
        }
    }

    // Dynamic tile-based parallel loop over [begin, end).
    // Invokes body(workerIdx, tileBegin, tileEnd) across up to requestedWorkers workers.
    template <typename Body>
    void parallelFor(size_t begin, size_t end, size_t tileSize, size_t requestedWorkers, Body&& body) {
        if (begin >= end) {
            return;
        }
        const size_t step = std::max<size_t>(1, tileSize);
        const size_t totalItems = end - begin;
        const size_t numTiles = (totalItems + step - 1) / step;
        const size_t workers = std::min<size_t>(effectiveWorkers(requestedWorkers), numTiles);
        if (workers <= 1) {
            body(0, begin, end);
            return;
        }

        std::atomic<size_t> nextOffset{begin};
        run(workers, [&](size_t workerIdx, size_t /*numWorkers*/) {
            while (true) {
                const size_t chunkBegin = nextOffset.fetch_add(step, std::memory_order_relaxed);
                if (chunkBegin >= end) {
                    break;
                }
                const size_t chunkEnd = std::min<size_t>(end, chunkBegin + step);
                body(workerIdx, chunkBegin, chunkEnd);
            }
        });
    }

private:
    struct BatchJob {
        std::function<void(size_t, size_t)> fn;
        size_t totalWorkers = 0;
        std::atomic<size_t> nextWorkerIdx{0};
        std::atomic<size_t> remaining{0};
        std::mutex doneMutex;
        std::condition_variable doneCv;
        std::mutex errMutex;
        std::exception_ptr exception = nullptr;
    };

    size_t effectiveWorkers(size_t requested) const noexcept {
        if (requested == 0) {
            return numThreads_;
        }
        // Allow up to workers_.size() + 1 (caller + all background workers) when explicitly requested
        const size_t cap = workers_.size() + 1;
        return std::max<size_t>(1, std::min<size_t>(requested, cap));
    }

    static void runSlice(BatchJob& job, size_t sliceIdx) noexcept {
        try {
            job.fn(sliceIdx, job.totalWorkers);
        } catch (...) {
            std::lock_guard<std::mutex> errLk(job.errMutex);
            if (!job.exception) {
                job.exception = std::current_exception();
            }
        }

        if (job.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> doneLk(job.doneMutex);
            job.doneCv.notify_all();
        }
    }

    void workerLoop() {
        while (true) {
            std::shared_ptr<BatchJob> job;
            size_t firstSlice = 0;
            {
                std::unique_lock<std::mutex> lk(mutex_);
                while (true) {
                    while (!activeJobs_.empty() &&
                           activeJobs_.front()->nextWorkerIdx.load(std::memory_order_relaxed) >=
                               activeJobs_.front()->totalWorkers) {
                        activeJobs_.pop_front();
                    }

                    if (!activeJobs_.empty()) {
                        job = activeJobs_.front();
                        firstSlice = job->nextWorkerIdx.fetch_add(1, std::memory_order_relaxed);
                        if (firstSlice + 1 >= job->totalWorkers) {
                            activeJobs_.pop_front();
                        }
                        if (firstSlice < job->totalWorkers) {
                            break;
                        }
                        job.reset();
                        continue;
                    }

                    if (stop_) {
                        return;
                    }
                    cv_.wait(lk);
                }
            }

            runSlice(*job, firstSlice);
            while (true) {
                const size_t s = job->nextWorkerIdx.fetch_add(1, std::memory_order_relaxed);
                if (s >= job->totalWorkers) {
                    break;
                }
                runSlice(*job, s);
            }
        }
    }

    size_t numThreads_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<BatchJob>> activeJobs_;
    bool stop_ = false;
};

#endif // MGRID_THREADPOOL_H
