// dump_mesi_arm64_k64_1M.cpp
// Captura 1,000,000 muestras MESI con K=64 handoffs por muestra (multisemillado / oversampling)
// para superar la cuantizacion de 52.08 ns de cntvct_el0 en ARM64.
// Evaluacion oficial NIST SP 800-90B: ea_non_iid -i -a -v mesi_arm64_k64_1M.bin 8

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using u64 = uint64_t;
using u8  = uint8_t;

static inline u64 hw_cycles_start() noexcept {
#if defined(__aarch64__)
    u64 v;
    asm volatile("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#elif defined(__x86_64__)
    unsigned lo, hi;
    asm volatile("lfence; rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return (static_cast<u64>(hi) << 32) | lo;
#else
    return static_cast<u64>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

static inline u64 hw_cycles_end() noexcept {
#if defined(__aarch64__)
    u64 v;
    asm volatile("mrs %0, cntvct_el0; isb" : "=r"(v) :: "memory");
    return v;
#elif defined(__x86_64__)
    unsigned lo, hi, aux;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    return (static_cast<u64>(hi) << 32) | lo;
#else
    return static_cast<u64>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

struct alignas(64) CacheLineSlot {
    std::atomic<u64> val{0};
    std::atomic<int> last_tid{-1};
};

int main() {
    constexpr size_t TOTAL_SAMPLES = 1000000;
    constexpr int K_HANDOFFS = 64; // 64 handoffs MESI por muestra medida

    unsigned hw = std::thread::hardware_concurrency();
    int num_threads = (hw >= 2) ? static_cast<int>(hw) : 2;
    size_t iters_per_thread = (TOTAL_SAMPLES + num_threads - 1) / num_threads;

    CacheLineSlot pool[4];
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<size_t> handoffs{0};

    std::vector<std::vector<u8>> raw_bytes(num_threads, std::vector<u8>(iters_per_thread));
    std::vector<std::thread> workers;
    workers.reserve(num_threads);

    auto t_wall0 = std::chrono::steady_clock::now();

    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {}

            size_t local_ho = 0;
            u64 acc = static_cast<u64>(t + 1) * 0x9E3779B97F4A7C15ULL;
            for (size_t i = 0; i < iters_per_thread; ++i) {
                u64 t0 = hw_cycles_start();
                for (int k = 0; k < K_HANDOFFS; ++k) {
                    size_t idx = (acc + static_cast<size_t>(k) + static_cast<size_t>(t)) & 3u;
                    int prev_t = pool[idx].last_tid.exchange(t, std::memory_order_acq_rel);
                    u64 prev = pool[idx].val.fetch_add(acc ^ static_cast<u64>(k), std::memory_order_acq_rel);
                    if (prev_t != -1 && prev_t != t) ++local_ho;
                    acc ^= (prev >> 17) + 0x9E3779B97F4A7C15ULL;
                }
                u64 t1 = hw_cycles_end();
                u64 dt = t1 - t0;
                raw_bytes[t][i] = static_cast<u8>(dt & 0xFFu);
                acc ^= (dt * 0xBF58476D1CE4E5B9ULL);
            }
            handoffs.fetch_add(local_ho, std::memory_order_relaxed);
        });
    }

    while (ready.load(std::memory_order_acquire) < num_threads) {}
    go.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();

    auto t_wall1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();

    std::vector<u8> flat;
    flat.reserve(TOTAL_SAMPLES);
    for (int t = 0; t < num_threads && flat.size() < TOTAL_SAMPLES; ++t) {
        for (size_t i = 0; i < iters_per_thread && flat.size() < TOTAL_SAMPLES; ++i) {
            flat.push_back(raw_bytes[t][i]);
        }
    }

    size_t hist[256]{};
    size_t max_run = 1, cur_run = 1;
    hist[flat[0]]++;
    for (size_t i = 1; i < flat.size(); ++i) {
        hist[flat[i]]++;
        if (flat[i] == flat[i - 1]) {
            if (++cur_run > max_run) max_run = cur_run;
        } else {
            cur_run = 1;
        }
    }
    int mode_val = 0;
    size_t mode_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        if (hist[b] > mode_cnt) { mode_cnt = hist[b]; mode_val = b; }
    }

    std::string out_path = "/storage/emulated/0/Download/mesi_arm64_k64_1M.bin";
    std::ofstream f(out_path, std::ios::binary);
    if (!f) {
        out_path = "mesi_arm64_k64_1M.bin";
        f.open(out_path, std::ios::binary);
    }
    if (!f) {
        std::printf("ERROR: no se pudo abrir archivo de salida.\n");
        return 1;
    }
    f.write(reinterpret_cast<const char*>(flat.data()), static_cast<std::streamsize>(flat.size()));
    f.close();

    double total_ops = static_cast<double>(static_cast<size_t>(num_threads) * iters_per_thread * K_HANDOFFS);
    double ho_pct = 100.0 * static_cast<double>(handoffs.load()) / total_ops;
    std::printf("==================================================================\n");
    std::printf("MESI K=%d 1,000,000-SAMPLE DUMP COMPLETADO\n", K_HANDOFFS);
    std::printf("  Hilos activos        : %d\n", num_threads);
    std::printf("  Tiempo total         : %.2f ms\n", ms);
    std::printf("  Cross-thread handoffs: %zu (%.2f%%)\n", handoffs.load(), ho_pct);
    std::printf("  Byte mas frecuente   : %d (%zu veces = %.2f%%)\n",
                mode_val, mode_cnt, 100.0 * mode_cnt / flat.size());
    std::printf("  Ceros (0x00)         : %zu (%.2f%%)\n",
                hist[0], 100.0 * hist[0] / flat.size());
    std::printf("  RCT max run (8-bit)  : %zu\n", max_run);
    std::printf("  Archivo generado     : %s (%zu bytes)\n", out_path.c_str(), flat.size());
    std::printf("==================================================================\n");
    return 0;
}
