#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace aft {

// Normalized rectangle in OBS top-left coordinate space [0, 1].
struct FaceRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    constexpr float cx() const noexcept { return x + w * 0.5f; }
    constexpr float cy() const noexcept { return y + h * 0.5f; }
    constexpr float area() const noexcept { return (w > 0.0f && h > 0.0f) ? (w * h) : 0.0f; }
    constexpr bool valid() const noexcept { return w > 1e-4f && h > 1e-4f; }
};

struct FaceDetection {
    FaceRect rect{};
    float roll_rad = 0.0f;
    float yaw_rad = 0.0f;
    float confidence = 0.0f;
};

// Trivially copyable snapshot published by the ANE Vision worker
// and consumed lock-free by the OBS video_render thread.
struct FaceDetectionSnapshot {
    bool has_face = false;
    bool is_locked = false;
    int32_t face_count = 0;
    FaceDetection locked_face{};
    uint64_t capture_ns = 0;
    uint64_t vision_us = 0;
    uint64_t gpu_downscale_us = 0;
    uint64_t frame_seq = 0;
    uint64_t dropped_gpu_frames = 0;
    uint64_t dropped_ane_frames = 0;
    float effective_hz = 0.0f;
};

static_assert(std::is_trivially_copyable_v<FaceDetectionSnapshot>);

// Single-writer, multi-reader wait-free-read/lock-free SeqLock.
// Uses atomic 64-bit word storage + proper hardware acquire/release fences so
// it is both formally data-race-free in C++20 and rock-solid on ARM64's weak
// memory model (Apple Silicon).
template <typename T>
class SeqLock {
    static_assert(std::is_trivially_copyable_v<T>, "SeqLock requires trivially copyable T");
    static constexpr size_t kWordCount = (sizeof(T) + sizeof(uint64_t) - 1) / sizeof(uint64_t);

public:
    SeqLock() noexcept {
        for (auto &w : words_) {
            w.store(0, std::memory_order_relaxed);
        }
    }

    explicit SeqLock(const T &initial) noexcept {
        std::array<uint64_t, kWordCount> buf{};
        std::memcpy(buf.data(), &initial, sizeof(T));
        for (size_t i = 0; i < kWordCount; ++i) {
            words_[i].store(buf[i], std::memory_order_relaxed);
        }
    }

    SeqLock(const SeqLock &) = delete;
    SeqLock &operator=(const SeqLock &) = delete;

    void write(const T &value) noexcept {
        std::array<uint64_t, kWordCount> buf{};
        std::memcpy(buf.data(), &value, sizeof(T));

        const uint64_t seq = seq_.load(std::memory_order_relaxed);
        // Mark write in progress (odd) and prevent following stores from hoisting before it.
        seq_.store(seq + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);

        for (size_t i = 0; i < kWordCount; ++i) {
            words_[i].store(buf[i], std::memory_order_relaxed);
        }

        // Publish completed write (even) after all payload words are visible.
        seq_.store(seq + 2, std::memory_order_release);
    }

    T read() const noexcept {
        std::array<uint64_t, kWordCount> buf{};
        for (;;) {
            const uint64_t seq0 = seq_.load(std::memory_order_acquire);
            if (seq0 & 1ULL) {
                continue;
            }
            for (size_t i = 0; i < kWordCount; ++i) {
                buf[i] = words_[i].load(std::memory_order_relaxed);
            }
            // Prevent payload loads from reordering past the trailing seq load on ARM64.
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t seq1 = seq_.load(std::memory_order_relaxed);
            if (seq0 == seq1) {
                break;
            }
        }

        T copy{};
        std::memcpy(&copy, buf.data(), sizeof(T));
        return copy;
    }

private:
    alignas(64) std::atomic<uint64_t> seq_{0};
    alignas(64) std::array<std::atomic<uint64_t>, kWordCount> words_{};
};

} // namespace aft
