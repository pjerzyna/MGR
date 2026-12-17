#pragma once
// Lekka, deterministyczna pula trwałych wątków roboczych (czysty C++17 STL, zero zależności).
// Zaprojektowana pod 4-rdzeniowe ARM64 Cortex-A76 (Raspberry Pi 5) oraz x86_64:
//   - zero alokacji na stercie per parallel_for / parallel_tasks (brak std::function na ścieżce gorącej),
//   - hybrydowe krótkie aktywne oczekiwanie (spin + yield/pause) przed snem na CV (~2-5 us narzutu bariery,
//     0% użycia CPU w bezczynności między oknami),
//   - pełna ochrona przed zagnieżdżonym zakleszczeniem (in_worker_ -> automatyczny fallback sekwencyjny).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace evimo2 {

class PersistentThreadPool {
public:
    explicit PersistentThreadPool(int num_threads)
        : num_threads_(std::max(1, num_threads)) {
        const int n_bg = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(n_bg));
        for (int w = 0; w < n_bg; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            stop_atomic_.store(true, std::memory_order_seq_cst);
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    PersistentThreadPool(const PersistentThreadPool&) = delete;
    PersistentThreadPool& operator=(const PersistentThreadPool&) = delete;

    int num_threads() const noexcept { return num_threads_; }

    // Równolegle dzieli przedział [0, count) na spójne podzakresy [begin, end) i wykonuje fn(begin, end).
    // Wątek wywołujący sam przetwarza pierwszy kawałek, dzięki czemu threads=4 wykorzystuje 4 rdzenie (1 główny + 3 robocze).
    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
        if (count == 0) return;
        if (count == 1 || workers_.empty() || in_worker_) {
            fn(static_cast<size_t>(0), count);
            return;
        }

        const size_t n_tasks = std::min(count, static_cast<size_t>(num_threads_));
        const int n_bg = static_cast<int>(workers_.size());

        // Zapis parametrów bieżącego zlecenia (widoczne przed release/seq_cst na epoch_atomic_)
        using FnType = std::remove_reference_t<Fn>;
        cur_fn_ptr_ = static_cast<const void*>(&fn);
        cur_invoker_ = [](const void* ptr, size_t b, size_t e) {
            (*static_cast<const FnType*>(ptr))(b, e);
        };
        total_count_ = count;
        active_tasks_ = n_tasks;

        // Czekamy na WSZYSTKIE wątki w puli (nawet gdy n_tasks < num_threads_),
        // dzięki czemu żadne poprzednie pokolenie nie czyta już pól zlecenia przy starcie kolejnego parallel_for.
        remaining_.store(n_bg, std::memory_order_release);
        epoch_atomic_.fetch_add(1, std::memory_order_seq_cst);

        // Budzimy uśpione wątki tylko gdy któryś faktycznie śpi na CV (protokół Dekkera seq_cst -> zero utraconych pobudek)
        if (workers_sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_work_.notify_all();
        }

        // Wątek główny wykonuje pierwszy podprzedział (task_idx = 0 — dostaje ew. +1 z reszty dzielenia,
        // bo startuje bez opóźnienia pobudki) pod ochroną InWorkerGuard
        const size_t q = count / n_tasks;
        const size_t rem = count % n_tasks;
        const size_t b0 = 0;
        const size_t e0 = q + (rem > 0 ? 1 : 0);
        {
            InWorkerGuard guard;
            fn(b0, e0);
        }

        // Oczekiwanie na zakończenie wątków roboczych: adaptacyjny spin ograniczony zegarem (odporny na architekturę i wywłaszczenia)
        if (remaining_.load(std::memory_order_acquire) != 0) {
            if (spin_wait_until([this]() {
                    return remaining_.load(std::memory_order_acquire) == 0;
                })) {
                return;
            }
            if (remaining_.load(std::memory_order_acquire) != 0) {
                std::unique_lock<std::mutex> lk(mu_);
                main_waiting_.store(true, std::memory_order_seq_cst);
                cv_done_.wait(lk, [this]() {
                    return remaining_.load(std::memory_order_seq_cst) == 0;
                });
                main_waiting_.store(false, std::memory_order_release);
            }
        }
    }

    // Równoległe wykonanie n_tasks niezależnych zadań indeksowanych t = 0 .. n_tasks - 1
    template <typename Fn>
    void parallel_tasks(size_t n_tasks, Fn&& fn) {
        parallel_for(n_tasks, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                fn(i);
            }
        });
    }

private:
    static inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(__arm__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
        asm volatile("pause" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    // Krótki, ograniczony czasem wall-clock (~250 us) aktywny spin przed snem na CV.
    // Niezależny od kosztu instrukcji pause/yield (x86_64 vs ARM64 Cortex-A76) i natychmiast
    // przerywa kręcenie po wykryciu wywłaszczenia przez scheduler OS (brak efektu konwoju).
    template <typename Pred>
    static inline bool spin_wait_until(Pred&& pred) noexcept {
        constexpr int kBatch =
#if defined(__aarch64__) || defined(__arm__)
            256;
#else
            64;
#endif
        constexpr int64_t kMaxSpinNs = 250000;      // 250 us — mostkuje bariery w obrębie okna bez futexów
        constexpr int64_t kPreemptJumpNs = 50000;   // 50 us na małą paczkę => wątek został wywłaszczony

        for (int i = 0; i < kBatch; ++i) {
            if (pred()) return true;
            cpu_relax();
        }
        const auto t_start = std::chrono::steady_clock::now();
        auto t_prev = t_start;
        for (;;) {
            for (int i = 0; i < kBatch; ++i) {
                if (pred()) return true;
                cpu_relax();
            }
            const auto t_now = std::chrono::steady_clock::now();
            const auto batch_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_now - t_prev).count();
            const auto total_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t_now - t_start).count();
            if (batch_ns > kPreemptJumpNs || total_ns >= kMaxSpinNs) {
                return pred();
            }
            t_prev = t_now;
        }
    }

    struct InWorkerGuard {
        InWorkerGuard() noexcept { in_worker_ = true; }
        ~InWorkerGuard() noexcept { in_worker_ = false; }
    };

    void worker_loop(int worker_idx) {
        uint64_t my_epoch = 0;
        const size_t task_idx = static_cast<size_t>(worker_idx) + 1;

        for (;;) {
            uint64_t cur = epoch_atomic_.load(std::memory_order_acquire);
            if (cur == my_epoch) {
                spin_wait_until([this, my_epoch, &cur]() {
                    cur = epoch_atomic_.load(std::memory_order_acquire);
                    return (cur != my_epoch) || stop_atomic_.load(std::memory_order_acquire);
                });
            }

            if (cur == my_epoch) {
                if (stop_atomic_.load(std::memory_order_acquire)) return;
                std::unique_lock<std::mutex> lk(mu_);
                workers_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                cv_work_.wait(lk, [this, my_epoch]() {
                    return stop_ || epoch_atomic_.load(std::memory_order_seq_cst) != my_epoch;
                });
                workers_sleeping_.fetch_sub(1, std::memory_order_release);
                cur = epoch_atomic_.load(std::memory_order_acquire);
                if (stop_ && cur == my_epoch) return;
            }

            my_epoch = cur;
            const size_t n_tasks = active_tasks_;
            if (task_idx < n_tasks) {
                const size_t cnt = total_count_;
                const size_t q = cnt / n_tasks;
                const size_t rem = cnt % n_tasks;
                const size_t b = (task_idx < rem)
                                     ? (task_idx * (q + 1))
                                     : (rem * (q + 1) + (task_idx - rem) * q);
                const size_t e = b + q + (task_idx < rem ? 1 : 0);
                {
                    InWorkerGuard guard;
                    cur_invoker_(cur_fn_ptr_, b, e);
                }
            }
            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_waiting_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;

    const void* cur_fn_ptr_ = nullptr;
    void (*cur_invoker_)(const void*, size_t, size_t) = nullptr;
    size_t total_count_ = 0;
    size_t active_tasks_ = 0;

    alignas(64) std::atomic<uint64_t> epoch_atomic_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> workers_sleeping_{0};
    alignas(64) std::atomic<bool> main_waiting_{false};
    alignas(64) std::atomic<bool> stop_atomic_{false};

    static inline thread_local bool in_worker_ = false;
};

} // namespace evimo2
