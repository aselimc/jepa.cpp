// One background thread with room for one waiting job, so that inference neither blocks the
// executor nor queues up behind a fast camera.
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace jepa_ros {

class Worker {
public:
    using Job = std::function<void()>;   // must not throw

    Worker() : thread_([this] { run(); }) {}
    // Discards a waiting job and waits for the running one.
    ~Worker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }
    Worker(const Worker &) = delete;
    Worker & operator=(const Worker &) = delete;

    // Run `job` next, in place of one that has not started yet.
    void replace(Job job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = std::move(job);
        }
        wake_.notify_one();
    }
    // Run `job` only if nothing is running or waiting.
    bool offer(Job job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (busy_ || job_) return false;
            job_ = std::move(job);
        }
        wake_.notify_one();
        return true;
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return stop_ || job_; });
            if (stop_) return;
            Job job = std::exchange(job_, nullptr);
            busy_ = true;
            lock.unlock();
            job();
            job = nullptr;   // release what it captured outside the lock
            lock.lock();
            busy_ = false;
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    Job job_;
    bool busy_ = false, stop_ = false;
    std::thread thread_;   // last: it uses everything above
};

}  // namespace jepa_ros
