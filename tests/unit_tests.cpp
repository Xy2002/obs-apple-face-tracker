#include "adaptive_rate.hpp"
#include "camera_controller.hpp"
#include "lock_free_state.hpp"
#include "speaker_selector.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, eps, msg) CHECK(std::fabs((a) - (b)) <= (eps), (msg))

uint64_t secToNs(double s) {
    return static_cast<uint64_t>(s * 1e9);
}

void test_seqlock_concurrent() {
    aft::SeqLock<aft::FaceDetectionSnapshot> lock;
    std::atomic<bool> done{false};
    std::atomic<uint64_t> reads{0};
    std::atomic<bool> torn{false};

    std::thread writer([&] {
        for (uint64_t i = 1; i <= 200000; ++i) {
            aft::FaceDetectionSnapshot s{};
            s.has_face = true;
            s.frame_seq = i;
            s.capture_ns = i * 1000ULL;
            s.vision_us = i * 3ULL;
            s.locked_face.rect = {0.1f, 0.2f, 0.3f, 0.4f};
            s.locked_face.confidence = static_cast<float>(i);
            lock.write(s);
        }
        done.store(true, std::memory_order_release);
    });

    std::thread reader([&] {
        uint64_t prev_seq = 0;
        while (!done.load(std::memory_order_acquire)) {
            const auto s = lock.read();
            if (s.frame_seq > 0) {
                if (s.capture_ns != s.frame_seq * 1000ULL ||
                    s.vision_us != s.frame_seq * 3ULL ||
                    s.locked_face.confidence != static_cast<float>(s.frame_seq) ||
                    s.frame_seq < prev_seq) {
                    torn.store(true, std::memory_order_release);
                }
                prev_seq = s.frame_seq;
                reads.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    writer.join();
    reader.join();
    CHECK(!torn.load(), "SeqLock must never return torn or out-of-order snapshots");
    CHECK(reads.load() > 0, "SeqLock reader executed reads");
    std::printf("[PASS] SeqLock concurrent (%llu reads, 0 torn)\n",
                static_cast<unsigned long long>(reads.load()));
}

void test_speaker_selector_anti_hijack() {
    aft::SpeakerSelectorConfig cfg{};
    cfg.hijack_hold_sec = 1.5f;
    cfg.lost_timeout_sec = 2.0f;
    aft::SpeakerSelector sel(cfg);

    aft::FaceDetection speaker{{0.20f, 0.25f, 0.18f, 0.22f}, 0.0f, 0.0f, 0.99f};
    aft::FaceDetection passerby{{0.65f, 0.20f, 0.26f, 0.32f}, 0.0f, 0.0f, 0.99f};

    // 1. Acquire initial speaker
    std::vector<aft::FaceDetection> f1 = {speaker};
    auto r = sel.select(f1, secToNs(0.0));
    CHECK(r.has_face && r.is_locked, "Initial face locked");
    CHECK_NEAR(r.face.rect.cx(), speaker.rect.cx(), 1e-4f, "Locked onto speaker");

    // 2. Larger passer-by enters for 0.8s (< hijack_hold_sec 1.5s) -> must NOT hijack
    std::vector<aft::FaceDetection> f2 = {speaker, passerby};
    for (double t = 0.1; t <= 0.9; t += 0.1) {
        r = sel.select(f2, secToNs(t));
        CHECK(r.has_face && r.is_locked, "Still tracking");
        CHECK_NEAR(r.face.rect.cx(), speaker.rect.cx(), 1e-4f, "Anti-hijack holds speaker before 1.5s");
    }

    // 3. Passer-by dominates continuously past 1.5s -> switches smoothly
    r = sel.select(f2, secToNs(1.7));
    CHECK(r.has_face && r.is_locked, "Switch succeeds after hold time");
    CHECK_NEAR(r.face.rect.cx(), passerby.rect.cx(), 1e-4f, "Switched to dominant challenger");

    // 4. Temporary occlusion (0.5s) -> holds lock without dropping immediately
    std::vector<aft::FaceDetection> empty;
    r = sel.select(empty, secToNs(2.2));
    CHECK(!r.has_face && r.is_locked, "Lock held during short occlusion");

    // 5. Face returns -> re-locks immediately
    r = sel.select(f1, secToNs(4.5)); // after lost_timeout_sec
    CHECK(r.has_face && r.is_locked, "Re-acquired after lost timeout");
    CHECK_NEAR(r.face.rect.cx(), speaker.rect.cx(), 1e-4f, "Locked back to speaker");

    std::printf("[PASS] SpeakerSelector anti-hijack & occlusion recovery\n");
}

void test_camera_controller_kalman_deadzone_spring() {
    aft::CameraControllerConfig cfg{};
    cfg.target_face_height = 0.30f;
    cfg.min_zoom = 1.0f;
    cfg.max_zoom = 2.5f;
    cfg.vertical_offset = 0.05f;
    cfg.smooth_omega = 9.0f;
    cfg.deadzone_radius = 0.03f;
    cfg.deadzone_zoom = 0.05f;
    cfg.lost_timeout_sec = 2.0f;
    aft::CameraController cam(cfg);

    // 1. Feed steady face off-center at (0.7, 0.45), height 0.15 -> should zoom ~2.0x and converge
    aft::FaceDetectionSnapshot snap{};
    snap.has_face = true;
    snap.is_locked = true;
    snap.face_count = 1;
    snap.locked_face.rect = {0.64f, 0.375f, 0.12f, 0.15f};
    snap.locked_face.confidence = 1.0f;

    aft::CameraStateOutput out{};
    for (int i = 1; i <= 90; ++i) {
        const uint64_t t_ns = secToNs(static_cast<double>(i) / 60.0);
        if (i % 2 == 1) {
            snap.frame_seq++;
            snap.capture_ns = t_ns;
        }
        out = cam.update(1.0f / 60.0f, t_ns, snap);
        CHECK(out.crop_rect.x >= -1e-5f && out.crop_rect.y >= -1e-5f, "Crop origin >= 0");
        CHECK(out.crop_rect.x + out.crop_rect.w <= 1.0f + 1e-5f, "Crop right <= 1");
        CHECK(out.crop_rect.y + out.crop_rect.h <= 1.0f + 1e-5f, "Crop bottom <= 1");
    }

    CHECK(out.crop_rect.w < 0.60f, "Camera zoomed in toward ~2.0x");
    CHECK(out.crop_rect.cx() > 0.60f, "Camera panned right to follow speaker");

    // 2. Micro-jitter inside deadzone (0.008) must NOT trigger movement
    const float stable_cx = out.crop_rect.cx();
    for (int i = 91; i <= 150; ++i) {
        const uint64_t t_ns = secToNs(static_cast<double>(i) / 60.0);
        const float jitter = (i % 2 == 0) ? 0.006f : -0.006f;
        snap.frame_seq++;
        snap.capture_ns = t_ns;
        snap.locked_face.rect = {0.64f + jitter, 0.375f, 0.12f, 0.15f};
        out = cam.update(1.0f / 60.0f, t_ns, snap);
    }
    CHECK(out.in_deadzone, "Small jitter stays inside deadzone");
    CHECK_NEAR(out.crop_rect.cx(), stable_cx, 0.01f, "Deadzone suppresses micro-jitter");

    // 3. Lost face past timeout -> smoothly eases back to full frame [0,0,1,1]
    snap.has_face = false;
    for (int i = 151; i <= 420; ++i) {
        const uint64_t t_ns = secToNs(static_cast<double>(i) / 60.0);
        out = cam.update(1.0f / 60.0f, t_ns, snap);
    }
    CHECK_NEAR(out.crop_rect.w, 1.0f, 0.02f, "Eases back to full frame width");
    CHECK_NEAR(out.crop_rect.h, 1.0f, 0.02f, "Eases back to full frame height");

    // 4. Kalman latency prediction test: moving face extrapolated forward
    cam.reset();
    aft::FaceDetectionSnapshot moving{};
    moving.has_face = true;
    moving.is_locked = true;
    moving.locked_face.confidence = 1.0f;
    for (int i = 0; i < 10; ++i) {
        const double t = static_cast<double>(i) * 0.0333;
        const float x = 0.2f + static_cast<float>(t) * 0.5f;
        moving.frame_seq = i + 1;
        moving.capture_ns = secToNs(t);
        moving.locked_face.rect = {x - 0.06f, 0.35f, 0.12f, 0.15f};
        out = cam.update(0.0333f, secToNs(t), moving);
    }
    const float last_meas_cx = moving.locked_face.rect.cx();
    // Ask 50ms later without new measurement -> prediction should move forward!
    out = cam.update(0.050f, moving.capture_ns + secToNs(0.050), moving);
    CHECK(out.predicted_face.cx() > last_meas_cx + 0.008f, "Kalman extrapolates moving face forward");

    std::printf("[PASS] CameraController Kalman prediction, deadzone, spring & clamping\n");
}

void test_adaptive_rate_controller() {
    aft::AdaptiveRateConfig cfg{};
    cfg.active_hz = 30.0f;
    cfg.idle_hz = 10.0f;
    aft::AdaptiveRateController rate(cfg);

    int active_submits = 0;
    for (int i = 0; i < 60; ++i) {
        if (rate.shouldSubmit(secToNs(static_cast<double>(i) / 60.0), true, true)) {
            ++active_submits;
        }
    }
    CHECK(active_submits >= 28 && active_submits <= 32, "Active rate submits ~30Hz");

    rate.reset();
    int idle_submits = 0;
    for (int i = 0; i < 60; ++i) {
        if (rate.shouldSubmit(secToNs(static_cast<double>(i) / 60.0), false, true)) {
            ++idle_submits;
        }
    }
    CHECK(idle_submits >= 9 && idle_submits <= 12, "Idle rate submits ~10Hz");
    std::printf("[PASS] AdaptiveRateController (active=%dHz, idle=%dHz)\n", active_submits, idle_submits);
}

} // namespace

int main() {
    test_seqlock_concurrent();
    test_speaker_selector_anti_hijack();
    test_camera_controller_kalman_deadzone_spring();
    test_adaptive_rate_controller();

    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("ALL UNIT TESTS PASSED (0 failed)\n");
    return EXIT_SUCCESS;
}
