#include "face_tracker_filter.hpp"

#include <obs-module.h>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-apple-face-tracker", "en-US")

MODULE_EXPORT const char *obs_module_description(void)
{
    return "Pure Apple Silicon Metal + IOSurface + Vision ANE Face Tracker Filter";
}

bool obs_module_load(void)
{
    obs_register_source(&apple_face_tracker_filter_info);
    blog(LOG_INFO, "[obs-apple-face-tracker] Loaded (Apple Silicon Metal + Vision ANE native filter)");
    return true;
}

void obs_module_unload(void)
{
    blog(LOG_INFO, "[obs-apple-face-tracker] Unloaded");
}
