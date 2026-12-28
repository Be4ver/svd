#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace svd_batch {
// A submitter reuses its own small team across panels and --jobs requests.
// Workers only touch disjoint host memory. No ACL calls leave the submitter.
// Finish all slices, including when a validation failure throws in one of them.
class PanelTeam {
    static constexpr int limit = 8;
    inline static thread_local bool active = false;
    std::array<std::thread, limit-1> threads;
    std::array<std::exception_ptr, limit> errors{};
    std::mutex lock;
    std::condition_variable ready, finished;
    bool stop = false;
    unsigned long long generation = 0;
    int started = 0, participants = 0, pending = 0;
    void (*task)(void*,int) = nullptr;
    void* context = nullptr;

    void Execute(int id) noexcept {
        errors[id] = nullptr;
        active = true;
        try { task(context,id); }
        catch(...) { errors[id] = std::current_exception(); }
        active = false;
    }
    void Work(int id,unsigned long long seen) {
        std::unique_lock<std::mutex> guard(lock);
        for(;;) {
            ready.wait(guard,[&]{ return stop || generation!=seen; });
            if(stop) return;
            seen=generation;
            if(id>=participants) continue;
            guard.unlock();
            Execute(id);
            guard.lock();
            if(--pending==0) finished.notify_one();
        }
    }
public:
    static bool Active() noexcept { return active; }
    ~PanelTeam() {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop=true;
        }
        ready.notify_all();
        for(int i=0;i<started;++i) threads[i].join();
    }
    template<class Function>
    void Run(int count,Function& run) {
        if (count<1 || count>limit || active) throw std::logic_error("invalid panel team dispatch");
        std::unique_lock<std::mutex> guard(lock);
        while(started<count-1) {
            threads[started]=std::thread(&PanelTeam::Work,this,started+1,generation);
            ++started;
        }
        task=[](void* context,int id){ (*static_cast<Function*>(context))(id); };
        context=&run;
        participants=count;
        pending=count-1;
        ++generation;
        guard.unlock();
        ready.notify_all();
        Execute(0);
        guard.lock();
        finished.wait(guard,[&]{return pending==0;});
        for(int i=0;i<count;++i)
            if(errors[i]) std::rethrow_exception(errors[i]);
    }
};

// Split on panel boundaries. Workers own disjoint output, including the
// final partially filled panel. Do not issue DMA or writes until all have
// finished. Work is expressed in approximate elements touched.
inline PanelTeam& HostTeam() {
    static thread_local PanelTeam team;
    return team;
}
template<class Function>
inline void ForPanels(int count, int width, int64_t work, Function run)
{
    const int panels = 1 + (count - 1) / width;
    const int workers = std::min({panels, 8, int(std::thread::hardware_concurrency()),
                                  int(std::min<int64_t>(8, work / (128 * 1024)))});
    // Nested panel work belongs to its outer slice. In particular, the
    // submitting thread must not overwrite an in-flight team's callable.
    if (workers < 2 || PanelTeam::Active()) {
        for (int i = 0; i < count; ++i) run(i);
        return;
    }
    auto range = [&](int part) {
        const int first = int(int64_t(panels) * part / workers) * width;
        const int end = part + 1 == workers ? count : int(int64_t(panels) * (part + 1) / workers) * width;
        for (int i = first; i < end; ++i) run(i);
    };
    HostTeam().Run(workers,range);
}

// Host-only completion of a thin factor with at most 32 vectors. A row of
// V^H has (step,inc)=(N,1). A column of U has (step,inc)=(1,K).
inline double Conj(double x) { return x; }
inline std::complex<double> Conj(std::complex<double> x) { return std::conj(x); }
inline double Squared(double x) { return x * x; }
inline double Squared(std::complex<double> x) { return std::norm(x); }

// Strong vectors are untouched. Use the computed direction of each weak
// nonzero row first. Only a missing or numerically dependent direction needs
// a coordinate seed. Never change a singular value or the public row order.
template<class T>
inline void CompleteBasis(T* out, int step, int inc, int k, int length,
                          const float* norms, const int* order, double floor)
{
    using Wide = std::conditional_t<std::is_same_v<T, float>, double, std::complex<double>>;
    auto norm = [&](int i) { return norms[order ? order[i] : i]; };
    int live[32], weak[32], count = 0, pending = 0;
    for (int i = 0; i < k; ++i) {
        if (norm(i) > floor) live[count++] = i;
        else weak[pending++] = i;
    }
    if (!pending) return;
    std::sort(weak, weak + pending, [&](int i, int j) {
        return norm(i) > norm(j) || (norm(i) == norm(j) && i < j);
    });
    if (!count && norm(weak[0]) == 0) {
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < length; ++j) out[i * step + j * inc] = float(i == j);
        return;
    }
    // Only the single-matrix narrow path can need longer workspace.
    // Allocate it once, and only after a weak direction was detected.
    std::vector<double> longUsed(length>32?length:0);
    std::vector<Wide> longX(length>32?length:0);
    double smallUsed[32]{};
    Wide smallX[32]{};
    double* used=length>32?longUsed.data():smallUsed;
    Wide* x=length>32?longX.data():smallX;
    for (int i = 0; i < count; ++i) {
        const auto* q = out + live[i] * step;
        for (int j = 0; j < length; ++j) used[j] += Squared(Wide(q[j * inc]));
    }
    for (int w = 0; w < pending; ++w) {
        const int index = weak[w];
        auto* target = out + index * step;
        auto project = [&]() {
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < count; ++i) {
                    const auto* q = out + live[i] * step;
                    Wide dot{};
                    for (int j = 0; j < length; ++j) dot += Conj(Wide(q[j * inc])) * x[j];
                    for (int j = 0; j < length; ++j) x[j] -= Wide(q[j * inc]) * dot;
                }
            }
            double squared = 0;
            for (int j = 0; j < length; ++j) squared += Squared(x[j]);
            return squared;
        };
        double squared = 0;
        if (norm(index) > 0) {
            for (int j = 0; j < length; ++j) x[j] = Wide(target[j * inc]);
            squared = project();
        }
        if (squared < 1e-12) {
            std::fill_n(x, length, Wide{});
            x[std::min_element(used, used + length) - used] = 1.0;
            squared = project();
        }
        if (!(squared > 0 && std::isfinite(squared)))
            throw std::runtime_error("cannot complete singular vector basis");
        const double scale = 1.0 / std::sqrt(squared);
        for (int j = 0; j < length; ++j) {
            x[j] *= scale;
            target[j * inc] = T(x[j]);
            used[j] += Squared(x[j]);
        }
        live[count++] = index;
    }
}
} // namespace svd_batch
