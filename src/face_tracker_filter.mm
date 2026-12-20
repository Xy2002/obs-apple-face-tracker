#import "face_tracker_filter.hpp"

#import "adaptive_rate.hpp"
#import "camera_controller.hpp"
#import "lock_free_state.hpp"
#import "metal_iosurface_pool.hpp"
#import "speaker_selector.hpp"
#import "vision_engine.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <graphics/graphics.h>
#import <graphics/vec2.h>
#import <graphics/vec4.h>
#import <obs-module.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

namespace {

constexpr int kRenderRingSize = 3;

inline uint64_t monotonicNowNs() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

// Settings keys
constexpr const char *kKeyTargetFaceHeight = "target_face_height";
constexpr const char *kKeyMinZoom          = "min_zoom";
constexpr const char *kKeyMaxZoom          = "max_zoom";
constexpr const char *kKeyVerticalOffset   = "vertical_offset";
constexpr const char *kKeyHorizontalOffset = "horizontal_offset";
constexpr const char *kKeySmoothOmega      = "smooth_omega";
constexpr const char *kKeyDeadzoneRadius   = "deadzone_radius";
constexpr const char *kKeyLostTimeoutSec   = "lost_timeout_sec";
constexpr const char *kKeyHijackHoldSec    = "hijack_hold_sec";
constexpr const char *kKeyInferenceRes     = "inference_res";
constexpr const char *kKeyActiveHz         = "active_hz";
constexpr const char *kKeyIdleHz           = "idle_hz";
constexpr const char *kKeySharpenAmount    = "sharpen_amount";
constexpr const char *kKeyDebugOverlay     = "debug_overlay";
constexpr const char *kKeyTelemetry        = "telemetry_text";
constexpr const char *kKeyRefreshTelemetry = "refresh_telemetry";
constexpr const char *kKeyResetLock        = "reset_lock";

struct FaceTrackerContext {
    obs_source_t *source = nullptr;

    // Triple-buffered OBS render targets for zero-race GPU pipelining:
    // frame N renders into ring[curr_idx], while ANE downscale reads ring[prev_idx].
    gs_texrender_t *input_render[kRenderRingSize] = {nullptr, nullptr, nullptr};
    uint64_t ring_capture_ns[kRenderRingSize] = {0, 0, 0};
    int curr_idx = 0;
    int prev_idx = -1;

    // Custom OBS effect + cached uniform parameters (zero string lookups per frame).
    gs_effect_t *crop_effect = nullptr;
    gs_eparam_t *ep_image = nullptr;
    gs_eparam_t *ep_crop_rect = nullptr;
    gs_eparam_t *ep_src_tex_size = nullptr;
    gs_eparam_t *ep_out_tex_size = nullptr;
    gs_eparam_t *ep_sharpen_amount = nullptr;
    gs_eparam_t *ep_debug_enabled = nullptr;
    gs_eparam_t *ep_debug_face_rect = nullptr;
    gs_eparam_t *ep_debug_deadzone_rect = nullptr;
    gs_eparam_t *ep_debug_has_face = nullptr;

    // Apple Silicon zero-copy pipeline.
    aft::SeqLock<aft::FaceDetectionSnapshot> snapshot{};
    aft::MetalIOSurfacePool pool{};
    std::unique_ptr<aft::VisionEngine> vision{};
    aft::CameraController camera{};
    aft::AdaptiveRateController rate_ctrl{};
    aft::CameraStateOutput last_cam_state{};

    // Runtime configuration (updated from OBS settings).
    uint32_t inference_res = 320;
    float sharpen_amount = 0.25f;
    bool debug_overlay = false;

    // Timing & backend state.
    bool device_checked = false;
    bool is_metal = false;
    bool pool_ready = false;
    bool logged_pool_ready = false;
    bool warned_non_metal = false;
    uint32_t last_src_w = 0;
    uint32_t last_src_h = 0;
    uint64_t last_render_ns = 0;
    std::atomic<bool> reconfig_needed{false};

    explicit FaceTrackerContext(obs_source_t *src) : source(src) {
        vision = std::make_unique<aft::VisionEngine>(pool, snapshot);
    }

    ~FaceTrackerContext() {
        // Ensure all in-flight GPU and ANE work drains before freeing OBS textures.
        pool.waitUntilIdle();
        if (vision) {
            vision->flush();
            vision.reset();
        }
        obs_enter_graphics();
        for (int i = 0; i < kRenderRingSize; ++i) {
            if (input_render[i]) {
                gs_texrender_destroy(input_render[i]);
                input_render[i] = nullptr;
            }
        }
        if (crop_effect) {
            gs_effect_destroy(crop_effect);
            crop_effect = nullptr;
        }
        obs_leave_graphics();
    }

    void cacheEffectParams() noexcept {
        if (!crop_effect) {
            return;
        }
        ep_image              = gs_effect_get_param_by_name(crop_effect, "image");
        ep_crop_rect          = gs_effect_get_param_by_name(crop_effect, "crop_rect");
        ep_src_tex_size       = gs_effect_get_param_by_name(crop_effect, "src_tex_size");
        ep_out_tex_size       = gs_effect_get_param_by_name(crop_effect, "out_tex_size");
        ep_sharpen_amount     = gs_effect_get_param_by_name(crop_effect, "sharpen_amount");
        ep_debug_enabled      = gs_effect_get_param_by_name(crop_effect, "debug_enabled");
        ep_debug_face_rect    = gs_effect_get_param_by_name(crop_effect, "debug_face_rect");
        ep_debug_deadzone_rect = gs_effect_get_param_by_name(crop_effect, "debug_deadzone_rect");
        ep_debug_has_face     = gs_effect_get_param_by_name(crop_effect, "debug_has_face");
    }

    std::string formatTelemetry() const {
        const aft::FaceDetectionSnapshot snap = snapshot.read();
        char buf[384];
        if (!device_checked) {
            std::snprintf(buf, sizeof(buf), "Waiting for first video frame...");
        } else if (!is_metal) {
            std::snprintf(buf, sizeof(buf),
                          "DISABLED: OBS Renderer is not Metal. Set Settings -> Video -> Renderer: Metal (Experimental), then restart OBS (or set [Video] Renderer=Metal in global.ini).");
        } else {
            const double vision_ms = static_cast<double>(snap.vision_us) / 1000.0;
            std::snprintf(
                buf, sizeof(buf),
                "Backend: Metal+IOSurface+ANE (%ux%u)\n"
                "GPU Downscale: %llu us | ANE Vision: %.2f ms\n"
                "Effective Rate: %.1f Hz | Faces: %d | Lock: %s\n"
                "Dropped (GPU/ANE): %llu / %llu | Seq: %llu",
                pool.width(), pool.height(),
                static_cast<unsigned long long>(snap.gpu_downscale_us),
                vision_ms,
                snap.effective_hz,
                snap.face_count,
                snap.has_face ? "TRACKING" : (snap.is_locked ? "HOLDING" : "SEARCHING"),
                static_cast<unsigned long long>(pool.droppedGpuFrames()),
                static_cast<unsigned long long>(vision ? vision->droppedAneFrames() : 0),
                static_cast<unsigned long long>(snap.frame_seq));
        }
        return std::string(buf);
    }
};

const char *filter_get_name(void *unused) {
    (void)unused;
    return "Apple Silicon Face Tracker (Metal + ANE)";
}

void filter_get_defaults(obs_data_t *settings) {
    obs_data_set_default_double(settings, kKeyTargetFaceHeight, 0.32);
    obs_data_set_default_double(settings, kKeyMinZoom, 1.0);
    obs_data_set_default_double(settings, kKeyMaxZoom, 2.6);
    obs_data_set_default_double(settings, kKeyVerticalOffset, 0.08);
    obs_data_set_default_double(settings, kKeyHorizontalOffset, 0.0);
    obs_data_set_default_double(settings, kKeySmoothOmega, 7.5);
    obs_data_set_default_double(settings, kKeyDeadzoneRadius, 0.025);
    obs_data_set_default_double(settings, kKeyLostTimeoutSec, 2.0);
    obs_data_set_default_double(settings, kKeyHijackHoldSec, 1.5);
    obs_data_set_default_int(settings, kKeyInferenceRes, 320);
    obs_data_set_default_int(settings, kKeyActiveHz, 30);
    obs_data_set_default_int(settings, kKeyIdleHz, 12);
    obs_data_set_default_double(settings, kKeySharpenAmount, 0.25);
    obs_data_set_default_bool(settings, kKeyDebugOverlay, false);
}

void filter_update(void *data, obs_data_t *settings) {
    auto *ctx = static_cast<FaceTrackerContext *>(data);
    if (!ctx) {
        return;
    }

    aft::CameraControllerConfig cam_cfg{};
    cam_cfg.target_face_height = static_cast<float>(obs_data_get_double(settings, kKeyTargetFaceHeight));
    cam_cfg.min_zoom           = static_cast<float>(obs_data_get_double(settings, kKeyMinZoom));
    cam_cfg.max_zoom           = static_cast<float>(obs_data_get_double(settings, kKeyMaxZoom));
    cam_cfg.vertical_offset    = static_cast<float>(obs_data_get_double(settings, kKeyVerticalOffset));
    cam_cfg.horizontal_offset  = static_cast<float>(obs_data_get_double(settings, kKeyHorizontalOffset));
    cam_cfg.smooth_omega       = static_cast<float>(obs_data_get_double(settings, kKeySmoothOmega));
    cam_cfg.deadzone_radius    = static_cast<float>(obs_data_get_double(settings, kKeyDeadzoneRadius));
    cam_cfg.lost_timeout_sec   = static_cast<float>(obs_data_get_double(settings, kKeyLostTimeoutSec));
    ctx->camera.setConfig(cam_cfg);

    aft::SpeakerSelectorConfig sel_cfg{};
    sel_cfg.hijack_hold_sec  = static_cast<float>(obs_data_get_double(settings, kKeyHijackHoldSec));
    sel_cfg.lost_timeout_sec = cam_cfg.lost_timeout_sec;
    if (ctx->vision) {
        ctx->vision->setSelectorConfig(sel_cfg);
    }

    aft::AdaptiveRateConfig rate_cfg{};
    rate_cfg.active_hz = static_cast<float>(obs_data_get_int(settings, kKeyActiveHz));
    rate_cfg.idle_hz   = static_cast<float>(obs_data_get_int(settings, kKeyIdleHz));
    ctx->rate_ctrl.setConfig(rate_cfg);

    const uint32_t new_res = static_cast<uint32_t>(
        std::clamp<long long>(obs_data_get_int(settings, kKeyInferenceRes), 160, 1280));
    if (new_res != ctx->inference_res) {
        ctx->inference_res = new_res;
        ctx->reconfig_needed.store(true, std::memory_order_release);
    }

    ctx->sharpen_amount = static_cast<float>(
        std::clamp(obs_data_get_double(settings, kKeySharpenAmount), 0.0, 1.0));
    ctx->debug_overlay = obs_data_get_bool(settings, kKeyDebugOverlay);
}

void *filter_create(obs_data_t *settings, obs_source_t *source) {
    auto *ctx = new FaceTrackerContext(source);

    obs_enter_graphics();
    for (int i = 0; i < kRenderRingSize; ++i) {
        ctx->input_render[i] = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
    }
    char *effect_path = obs_module_file("effects/face_tracker_crop.effect");
    if (effect_path) {
        char *err = nullptr;
        ctx->crop_effect = gs_effect_create_from_file(effect_path, &err);
        if (!ctx->crop_effect) {
            blog(LOG_ERROR, "[obs-apple-face-tracker] Failed to compile crop effect '%s': %s",
                 effect_path, err ? err : "unknown error");
        }
        bfree(err);
        bfree(effect_path);
    } else {
        blog(LOG_ERROR, "[obs-apple-face-tracker] Missing resource effects/face_tracker_crop.effect");
    }
    ctx->cacheEffectParams();
    obs_leave_graphics();

    filter_update(ctx, settings);
    return ctx;
}

void filter_destroy(void *data) {
    delete static_cast<FaceTrackerContext *>(data);
}

bool on_refresh_telemetry(obs_properties_t *props, obs_property_t *property, void *data) {
    (void)property;
    auto *ctx = static_cast<FaceTrackerContext *>(data);
    if (!ctx) {
        return false;
    }
    obs_property_t *tel = obs_properties_get(props, kKeyTelemetry);
    if (!tel) {
        return false;
    }
    const std::string text = ctx->formatTelemetry();
    obs_property_set_description(tel, text.c_str());
    obs_property_text_set_info_type(
        tel, (ctx->device_checked && !ctx->is_metal) ? OBS_TEXT_INFO_WARNING : OBS_TEXT_INFO_NORMAL);
    return true;
}

bool on_reset_lock(obs_properties_t *props, obs_property_t *property, void *data) {
    (void)props;
    (void)property;
    auto *ctx = static_cast<FaceTrackerContext *>(data);
    if (!ctx) {
        return false;
    }
    if (ctx->vision) {
        ctx->vision->resetSelector();
    }
    ctx->camera.reset();
    return false;
}

obs_properties_t *filter_get_properties(void *data) {
    obs_properties_t *props = obs_properties_create();
    auto *ctx = static_cast<FaceTrackerContext *>(data);

    // Framing group
    obs_properties_t *framing = obs_properties_create();
    obs_properties_add_float_slider(framing, kKeyTargetFaceHeight, "Target Face Height", 0.12, 0.70, 0.01);
    obs_properties_add_float_slider(framing, kKeyMinZoom, "Min Zoom", 1.0, 2.5, 0.05);
    obs_properties_add_float_slider(framing, kKeyMaxZoom, "Max Zoom", 1.0, 4.0, 0.05);
    obs_properties_add_float_slider(framing, kKeyVerticalOffset, "Vertical Offset (Headroom)", -0.30, 0.30, 0.01);
    obs_properties_add_float_slider(framing, kKeyHorizontalOffset, "Horizontal Offset", -0.30, 0.30, 0.01);
    obs_properties_add_group(props, "grp_framing", "Framing", OBS_GROUP_NORMAL, framing);

    // Motion group
    obs_properties_t *motion = obs_properties_create();
    obs_properties_add_float_slider(motion, kKeySmoothOmega, "Smoothing (Spring Speed)", 2.0, 18.0, 0.25);
    obs_properties_add_float_slider(motion, kKeyDeadzoneRadius, "Deadzone Radius", 0.0, 0.12, 0.002);
    obs_properties_add_float_slider(motion, kKeyLostTimeoutSec, "Lost-Face Timeout (sec)", 0.3, 6.0, 0.1);
    obs_properties_add_float_slider(motion, kKeyHijackHoldSec, "Anti-Hijack Hold Time (sec)", 0.3, 4.0, 0.1);
    obs_properties_add_button2(motion, kKeyResetLock, "Reset Speaker Lock", on_reset_lock, ctx);
    obs_properties_add_group(props, "grp_motion", "Motion & Locking", OBS_GROUP_NORMAL, motion);

    // Apple Silicon Performance group
    obs_properties_t *perf = obs_properties_create();
    obs_property_t *res_list = obs_properties_add_list(
        perf, kKeyInferenceRes, "ANE Inference Resolution (Long Edge)", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(res_list, "320 px (Ultra Fast / Default)", 320);
    obs_property_list_add_int(res_list, "480 px (Balanced)", 480);
    obs_property_list_add_int(res_list, "640 px (Long Range)", 640);

    obs_property_t *active_hz_list = obs_properties_add_list(
        perf, kKeyActiveHz, "Active Inference Rate", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(active_hz_list, "15 Hz (Eco)", 15);
    obs_property_list_add_int(active_hz_list, "30 Hz (Recommended)", 30);
    obs_property_list_add_int(active_hz_list, "60 Hz (Lowest Latency)", 60);

    obs_property_t *idle_hz_list = obs_properties_add_list(
        perf, kKeyIdleHz, "Idle Inference Rate (In Deadzone)", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(idle_hz_list, "8 Hz (Coolest)", 8);
    obs_property_list_add_int(idle_hz_list, "12 Hz (Recommended)", 12);
    obs_property_list_add_int(idle_hz_list, "15 Hz (Snappy)", 15);

    obs_properties_add_float_slider(perf, kKeySharpenAmount, "Zoom Sharpening (CAS)", 0.0, 1.0, 0.05);
    obs_properties_add_group(props, "grp_perf", "Apple Silicon Performance", OBS_GROUP_NORMAL, perf);

    // Diagnostics group
    obs_properties_t *diag = obs_properties_create();
    obs_properties_add_bool(diag, kKeyDebugOverlay, "Show Debug Overlay (Face BBox / Deadzone)");
    const std::string text = ctx ? ctx->formatTelemetry() : "Waiting for first video frame...";
    obs_property_t *tel = obs_properties_add_text(diag, kKeyTelemetry, text.c_str(), OBS_TEXT_INFO);
    obs_property_text_set_info_type(
        tel, (ctx && ctx->device_checked && !ctx->is_metal) ? OBS_TEXT_INFO_WARNING : OBS_TEXT_INFO_NORMAL);
    obs_properties_add_button2(diag, kKeyRefreshTelemetry, "Refresh Telemetry", on_refresh_telemetry, ctx);
    obs_properties_add_group(props, "grp_diag", "Diagnostics", OBS_GROUP_NORMAL, diag);

    return props;
}

void filter_video_render(void *data, gs_effect_t *effect) {
    (void)effect;
    auto *ctx = static_cast<FaceTrackerContext *>(data);
    if (!ctx || !ctx->source) {
        return;
    }

    // 1. Strict Metal backend check (cached once).
    if (!ctx->device_checked) {
        ctx->device_checked = true;
        ctx->is_metal = (gs_get_device_type() == GS_DEVICE_METAL);
        if (!ctx->is_metal && !ctx->warned_non_metal) {
            ctx->warned_non_metal = true;
            blog(LOG_WARNING,
                 "[obs-apple-face-tracker] Non-Metal OBS graphics backend detected (type=%d). "
                 "This plugin requires OBS Metal renderer (Settings -> Video -> Renderer: Metal (Experimental), then restart OBS; or set [Video] Renderer=Metal in global.ini). "
                 "Passing through unmodified.",
                 gs_get_device_type());
        }
    }

    if (!ctx->is_metal || !ctx->crop_effect) {
        obs_source_skip_video_filter(ctx->source);
        return;
    }

    obs_source_t *target = obs_filter_get_target(ctx->source);
    if (!target) {
        obs_source_skip_video_filter(ctx->source);
        return;
    }

    const uint32_t cx = obs_source_get_base_width(target);
    const uint32_t cy = obs_source_get_base_height(target);
    if (cx == 0 || cy == 0) {
        obs_source_skip_video_filter(ctx->source);
        return;
    }

    // 2. Initialize or resize triple-buffered IOSurface pool.
    if (!ctx->pool_ready || cx != ctx->last_src_w || cy != ctx->last_src_h ||
        ctx->reconfig_needed.exchange(false, std::memory_order_acq_rel)) {
        void *raw_dev = gs_get_device_obj();
        id<MTLDevice> mtl_dev = raw_dev ? (__bridge id<MTLDevice>)raw_dev : nil;
        if (!mtl_dev) {
            obs_source_skip_video_filter(ctx->source);
            return;
        }
        if (!ctx->pool_ready) {
            ctx->pool_ready = ctx->pool.initialize(mtl_dev, cx, cy, ctx->inference_res);
        } else {
            ctx->pool_ready = ctx->pool.reconfigureIfNeeded(cx, cy, ctx->inference_res);
        }
        if (ctx->pool_ready && !ctx->logged_pool_ready) {
            ctx->logged_pool_ready = true;
            blog(LOG_INFO,
                 "[obs-apple-face-tracker] Active on Metal device '%s' (%ux%u -> IOSurface %ux%u -> Vision ANE)",
                 mtl_dev.name ? mtl_dev.name.UTF8String : "unknown",
                 cx, cy, ctx->pool.width(), ctx->pool.height());
        }
        ctx->last_src_w = cx;
        ctx->last_src_h = cy;
    }

    // 3. Render upstream frame N into ring[curr_idx] (GS_BGRA render-target MTLTexture).
    gs_texrender_t *curr_tr = ctx->input_render[ctx->curr_idx];
    if (!curr_tr) {
        obs_source_skip_video_filter(ctx->source);
        return;
    }

    const uint64_t now_ns = monotonicNowNs();
    const float dt_sec = (ctx->last_render_ns > 0 && now_ns > ctx->last_render_ns)
                             ? static_cast<float>(static_cast<double>(now_ns - ctx->last_render_ns) * 1e-9)
                             : (1.0f / 60.0f);
    ctx->last_render_ns = now_ns;

    gs_texrender_reset(curr_tr);
    if (!gs_texrender_begin(curr_tr, cx, cy)) {
        obs_source_skip_video_filter(ctx->source);
        return;
    }

    struct vec4 clear_color;
    vec4_zero(&clear_color);
    gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
    gs_ortho(0.0f, static_cast<float>(cx), 0.0f, static_cast<float>(cy), -100.0f, 100.0f);

    gs_blend_state_push();
    gs_enable_blending(false);

    gs_effect_t *default_effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if (obs_source_process_filter_begin(ctx->source, GS_BGRA, OBS_NO_DIRECT_RENDERING)) {
        obs_source_process_filter_end(ctx->source, default_effect, cx, cy);
    }

    gs_blend_state_pop();
    gs_texrender_end(curr_tr);

    ctx->ring_capture_ns[ctx->curr_idx] = now_ns;
    gs_texture_t *curr_tex = gs_texrender_get_texture(curr_tr);
    if (!curr_tex) {
        return;
    }

    // 4. Read latest ANE detection lock-free & advance Kalman + critically-damped spring.
    const aft::FaceDetectionSnapshot snap = ctx->snapshot.read();
    const aft::CameraStateOutput cam = ctx->camera.update(dt_sec, now_ns, snap);
    ctx->last_cam_state = cam;

    // 5. Zero-race pipelined async submission of frame N-1 (ring[prev_idx]) to Metal->IOSurface->ANE.
    if (ctx->pool_ready && ctx->prev_idx >= 0 &&
        ctx->rate_ctrl.shouldSubmit(now_ns, cam.is_moving, cam.has_active_face)) {
        gs_texture_t *prev_tex = gs_texrender_get_texture(ctx->input_render[ctx->prev_idx]);
        if (prev_tex) {
            void *raw_tex = gs_texture_get_obj(prev_tex);
            if (raw_tex) {
                id<MTLTexture> prev_mtl = (__bridge id<MTLTexture>)raw_tex;
                const uint64_t prev_cap_ns = ctx->ring_capture_ns[ctx->prev_idx];
                const float eff_hz = ctx->rate_ctrl.effectiveHz();
                aft::VisionEngine *vision_ptr = ctx->vision.get();

                ctx->pool.submitDownscale(
                    prev_mtl, prev_cap_ns,
                    [vision_ptr, eff_hz](int slot_idx, uint64_t gpu_us, uint64_t cap_ns) {
                        if (vision_ptr) {
                            vision_ptr->enqueueSlot(slot_idx, gpu_us, cap_ns, eff_hz);
                        }
                    });
            }
        }
    }

    // 6. Draw frame N to OBS output with Catmull-Rom 5-tap + CAS + optional debug overlay.
    struct vec4 v_crop;
    struct vec2 v_src;
    struct vec2 v_out;
    struct vec4 v_face;
    struct vec4 v_dz;
    vec4_set(&v_crop, cam.crop_rect.x, cam.crop_rect.y, cam.crop_rect.w, cam.crop_rect.h);
    vec2_set(&v_src, static_cast<float>(cx), static_cast<float>(cy));
    vec2_set(&v_out, static_cast<float>(cx), static_cast<float>(cy));
    vec4_set(&v_face, cam.predicted_face.x, cam.predicted_face.y, cam.predicted_face.w, cam.predicted_face.h);
    vec4_set(&v_dz, cam.deadzone_rect.x, cam.deadzone_rect.y, cam.deadzone_rect.w, cam.deadzone_rect.h);

    if (ctx->ep_image)               gs_effect_set_texture(ctx->ep_image, curr_tex);
    if (ctx->ep_crop_rect)           gs_effect_set_vec4(ctx->ep_crop_rect, &v_crop);
    if (ctx->ep_src_tex_size)        gs_effect_set_vec2(ctx->ep_src_tex_size, &v_src);
    if (ctx->ep_out_tex_size)        gs_effect_set_vec2(ctx->ep_out_tex_size, &v_out);
    if (ctx->ep_sharpen_amount)      gs_effect_set_float(ctx->ep_sharpen_amount, ctx->sharpen_amount);
    if (ctx->ep_debug_enabled)       gs_effect_set_float(ctx->ep_debug_enabled, ctx->debug_overlay ? 1.0f : 0.0f);
    if (ctx->ep_debug_face_rect)     gs_effect_set_vec4(ctx->ep_debug_face_rect, &v_face);
    if (ctx->ep_debug_deadzone_rect) gs_effect_set_vec4(ctx->ep_debug_deadzone_rect, &v_dz);
    if (ctx->ep_debug_has_face)      gs_effect_set_float(ctx->ep_debug_has_face, cam.has_active_face ? 1.0f : 0.0f);

    const bool previous = gs_set_linear_srgb(false);
    while (gs_effect_loop(ctx->crop_effect, "Draw")) {
        gs_draw_sprite(curr_tex, 0, cx, cy);
    }
    gs_set_linear_srgb(previous);

    // 7. Advance ring buffer indices.
    ctx->prev_idx = ctx->curr_idx;
    ctx->curr_idx = (ctx->curr_idx + 1) % kRenderRingSize;
}

uint32_t filter_get_width(void *data) {
    auto *ctx = static_cast<FaceTrackerContext *>(data);
    obs_source_t *target = (ctx && ctx->source) ? obs_filter_get_target(ctx->source) : nullptr;
    return target ? obs_source_get_base_width(target) : 0;
}

uint32_t filter_get_height(void *data) {
    auto *ctx = static_cast<FaceTrackerContext *>(data);
    obs_source_t *target = (ctx && ctx->source) ? obs_filter_get_target(ctx->source) : nullptr;
    return target ? obs_source_get_base_height(target) : 0;
}

} // namespace

struct obs_source_info apple_face_tracker_filter_info = {
    .id = "apple_face_tracker_filter",
    .type = OBS_SOURCE_TYPE_FILTER,
    .output_flags = OBS_SOURCE_VIDEO,
    .get_name = filter_get_name,
    .create = filter_create,
    .destroy = filter_destroy,
    .get_width = filter_get_width,
    .get_height = filter_get_height,
    .get_defaults = filter_get_defaults,
    .get_properties = filter_get_properties,
    .update = filter_update,
    .video_render = filter_video_render,
};
