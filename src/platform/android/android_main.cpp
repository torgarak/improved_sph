// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
//
// Android entry point (NativeActivity + native_app_glue). The glue runs
// android_main() on its own thread; this file pumps the activity's events,
// creates and destroys the graphics surface with the activity's window, and
// translates touch and key input.
//
// Command line options can be passed as an intent extra, e.g.
//   adb shell am start -n <package>/android.app.NativeActivity --es args "--api opengl"
#include "app/application.hpp"
#include "app/options.hpp"
#include "platform/android/android_window.hpp"
#include "platform/android/touch_gestures.hpp"
#include "platform/window.hpp"

#include <android/configuration.h>
#include <android/input.h>
#include <android/keycodes.h>
#include <android/log.h>
#include <android/looper.h>
#include <android/native_activity.h>
#include <android/window.h>
#include <android_native_app_glue.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <glm/ext/vector_float2.hpp>
#include <iostream>
#include <jni.h>
#include <limits>
#include <memory>
#include <sstream>
#include <streambuf>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace sph {

namespace {

constexpr const char* k_log_tag = "improved_sph";
// Phone GPUs are several times slower than desktop ones; --particles overrides it.
constexpr const char* k_default_arguments = "--particles 30000";
constexpr const char* k_intent_extra = "args";
constexpr float k_tap_slop_dp = 10.0F;
constexpr float k_dp_per_inch = 160.0F;
constexpr float k_wheel_zoom_step = 0.9F;
constexpr double k_seconds_per_nanosecond = 1e-9;
constexpr std::size_t k_no_pointer = std::numeric_limits<std::size_t>::max();

// Sends std::cout / std::cerr to logcat, one line per entry.
class logcat_buffer final : public std::streambuf {
public:
    explicit logcat_buffer(android_LogPriority priority) : priority_(priority) {}

protected:
    int_type overflow(int_type ch) override
    {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        if (traits_type::to_char_type(ch) == '\n') {
            flush_line();
        }
        else {
            line_.push_back(traits_type::to_char_type(ch));
        }
        return ch;
    }

    int sync() override
    {
        flush_line();
        return 0;
    }

private:
    void flush_line()
    {
        if (!line_.empty()) {
            __android_log_write(priority_, k_log_tag, line_.c_str());
            line_.clear();
        }
    }

    android_LogPriority priority_;
    std::string line_;
};

// Intent.getStringExtra("args") of the activity, or "".
std::string intent_arguments(ANativeActivity* activity)
{
    JNIEnv* env = nullptr;
    if (activity->vm->AttachCurrentThread(&env, nullptr) != JNI_OK || env == nullptr) {
        return {};
    }
    std::string result;
    // The jvalue-array (...A) forms of JNI calls avoid C varargs.
    jobject intent = env->CallObjectMethodA(activity->clazz,
                                            env->GetMethodID(env->GetObjectClass(activity->clazz),
                                                             "getIntent",
                                                             "()Landroid/content/Intent;"),
                                            nullptr);
    if (intent != nullptr) {
        jstring key = env->NewStringUTF(k_intent_extra);
        const std::array<jvalue, 1> arguments = {jvalue{.l = key}};
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast): it is a String
        auto* value = static_cast<jstring>(
            env->CallObjectMethodA(intent,
                                   env->GetMethodID(env->GetObjectClass(intent),
                                                    "getStringExtra",
                                                    "(Ljava/lang/String;)Ljava/lang/String;"),
                                   arguments.data()));
        if (value != nullptr) {
            const char* chars = env->GetStringUTFChars(value, nullptr);
            result = chars;
            env->ReleaseStringUTFChars(value, chars);
            env->DeleteLocalRef(value);
        }
        env->DeleteLocalRef(key);
        env->DeleteLocalRef(intent);
    }
    if (env->ExceptionCheck() == JNI_TRUE) {
        env->ExceptionClear();
    }
    activity->vm->DetachCurrentThread();
    return result;
}

app_options android_options(ANativeActivity* activity)
{
    const std::string extra = intent_arguments(activity);
    std::istringstream words(std::string(k_default_arguments) + ' ' + extra);
    std::vector<std::string> arguments{"improved_sph"};
    for (std::string word; words >> word;) {
        arguments.push_back(std::move(word));
    }
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) {
        argv.push_back(argument.data());
    }
    std::cout << "[INFO] arguments:" << (extra.empty() ? " (none)" : " " + extra) << '\n';
    return parse_options(static_cast<int>(argv.size()), argv.data());
}

struct key_binding {
    int32_t key_code;
    input_action action;
};

// Same layout as the desktop keyboard (glfw_window.cpp), for emulators,
// Chromebooks and phones with a keyboard attached.
constexpr std::array k_key_bindings = {
    key_binding{.key_code = AKEYCODE_DPAD_LEFT, .action = input_action::rotate_left},
    key_binding{.key_code = AKEYCODE_A, .action = input_action::rotate_left},
    key_binding{.key_code = AKEYCODE_DPAD_RIGHT, .action = input_action::rotate_right},
    key_binding{.key_code = AKEYCODE_D, .action = input_action::rotate_right},
    key_binding{.key_code = AKEYCODE_DPAD_UP, .action = input_action::rotate_up},
    key_binding{.key_code = AKEYCODE_W, .action = input_action::rotate_up},
    key_binding{.key_code = AKEYCODE_DPAD_DOWN, .action = input_action::rotate_down},
    key_binding{.key_code = AKEYCODE_S, .action = input_action::rotate_down},
    key_binding{.key_code = AKEYCODE_EQUALS, .action = input_action::zoom_in},
    key_binding{.key_code = AKEYCODE_NUMPAD_ADD, .action = input_action::zoom_in},
    key_binding{.key_code = AKEYCODE_E, .action = input_action::zoom_in},
    key_binding{.key_code = AKEYCODE_MINUS, .action = input_action::zoom_out},
    key_binding{.key_code = AKEYCODE_NUMPAD_SUBTRACT, .action = input_action::zoom_out},
    key_binding{.key_code = AKEYCODE_Q, .action = input_action::zoom_out},
    key_binding{.key_code = AKEYCODE_PERIOD, .action = input_action::single_step},
    key_binding{.key_code = AKEYCODE_SPACE, .action = input_action::toggle_pause},
    key_binding{.key_code = AKEYCODE_R, .action = input_action::reset_scene},
    key_binding{.key_code = AKEYCODE_TAB, .action = input_action::next_scene},
    key_binding{.key_code = AKEYCODE_1, .action = input_action::scene_1},
    key_binding{.key_code = AKEYCODE_2, .action = input_action::scene_2},
    key_binding{.key_code = AKEYCODE_3, .action = input_action::scene_3},
    key_binding{.key_code = AKEYCODE_G, .action = input_action::toggle_neighbor_search},
    key_binding{.key_code = AKEYCODE_RIGHT_BRACKET, .action = input_action::more_substeps},
    key_binding{.key_code = AKEYCODE_LEFT_BRACKET, .action = input_action::fewer_substeps},
    key_binding{.key_code = AKEYCODE_C, .action = input_action::reset_camera},
    key_binding{.key_code = AKEYCODE_P, .action = input_action::screenshot},
    key_binding{.key_code = AKEYCODE_F12, .action = input_action::screenshot},
};

struct android_state {
    application* app = nullptr;
    touch_gestures gestures{0.0F};
    bool window_ready = false;
    bool resumed = false;
    bool failed = false;
};

android_state& state_of(android_app* native)
{
    return *static_cast<android_state*>(native->userData);
}

void report_failure(android_app* native, const char* what)
{
    std::cerr << "[ERROR] " << what << '\n';
    state_of(native).failed = true;
    ANativeActivity_finish(native->activity);
}

// Called from the glue (C code): must not throw.
void handle_command(android_app* native, int32_t command)
{
    android_state& state = state_of(native);
    try {
        switch (command) {
            case APP_CMD_INIT_WINDOW:
                state.window_ready = true; // the surface is created in the main loop
                break;
            case APP_CMD_TERM_WINDOW:
                // The window is destroyed when this returns.
                state.window_ready = false;
                state.app->detach_graphics();
                break;
            case APP_CMD_RESUME:
                state.resumed = true;
                break;
            case APP_CMD_PAUSE:
                state.resumed = false;
                break;
            default:
                break;
        }
    }
    catch (const std::exception& e) {
        report_failure(native, e.what());
    }
}

std::vector<touch_point> touch_points(const AInputEvent* event, std::size_t lifted)
{
    const std::size_t count = AMotionEvent_getPointerCount(event);
    std::vector<touch_point> points;
    points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (i != lifted) {
            points.push_back(
                {.id = AMotionEvent_getPointerId(event, i),
                 .position = glm::vec2(AMotionEvent_getX(event, i), AMotionEvent_getY(event, i))});
        }
    }
    return points;
}

bool handle_motion(android_state& state, const AInputEvent* event)
{
    const int32_t action = AMotionEvent_getAction(event);
    const int32_t kind = action & AMOTION_EVENT_ACTION_MASK;
    const auto index =
        static_cast<std::size_t>((action & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >>
                                 AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT);
    const double time =
        static_cast<double>(AMotionEvent_getEventTime(event)) * k_seconds_per_nanosecond;
    switch (kind) {
        case AMOTION_EVENT_ACTION_DOWN:
        case AMOTION_EVENT_ACTION_POINTER_DOWN:
            state.gestures.on_pointers_changed(touch_points(event, k_no_pointer), time);
            return true;
        case AMOTION_EVENT_ACTION_UP:
        case AMOTION_EVENT_ACTION_POINTER_UP:
            state.gestures.on_pointers_changed(touch_points(event, index), time);
            return true;
        case AMOTION_EVENT_ACTION_MOVE:
            state.gestures.on_move(touch_points(event, k_no_pointer));
            return true;
        case AMOTION_EVENT_ACTION_CANCEL:
            state.gestures.on_cancel();
            return true;
        case AMOTION_EVENT_ACTION_SCROLL: {
            const float wheel = AMotionEvent_getAxisValue(event, AMOTION_EVENT_AXIS_VSCROLL, 0);
            state.app->on_zoom(std::pow(k_wheel_zoom_step, wheel));
            return true;
        }
        default:
            return false;
    }
}

bool handle_key(android_state& state, const AInputEvent* event)
{
    const int32_t key_code = AKeyEvent_getKeyCode(event);
    for (const key_binding& binding : k_key_bindings) {
        if (binding.key_code == key_code) {
            if (AKeyEvent_getAction(event) == AKEY_EVENT_ACTION_DOWN) {
                state.app->on_action(binding.action);
            }
            return true;
        }
    }
    return false; // e.g. Back: the activity finishes
}

// Called from the glue (C code): must not throw. Returns 1 when handled.
int32_t handle_input(android_app* native, AInputEvent* event)
{
    android_state& state = state_of(native);
    if (state.app == nullptr || !state.app->has_graphics()) {
        return 0;
    }
    try {
        switch (AInputEvent_getType(event)) {
            case AINPUT_EVENT_TYPE_MOTION:
                return handle_motion(state, event) ? 1 : 0;
            case AINPUT_EVENT_TYPE_KEY:
                return handle_key(state, event) ? 1 : 0;
            default:
                return 0;
        }
    }
    catch (const std::exception& e) {
        report_failure(native, e.what());
        return 1;
    }
}

// Processes pending events. Blocks for the next one while nothing is drawn.
void pump_events(android_app* native, bool animating)
{
    int timeout = animating ? 0 : -1;
    while (native->destroyRequested == 0) {
        void* data = nullptr;
        const int result = ALooper_pollOnce(timeout, nullptr, nullptr, &data);
        if (result == ALOOPER_POLL_TIMEOUT || result == ALOOPER_POLL_ERROR) {
            return;
        }
        auto* source = static_cast<android_poll_source*>(data);
        if (source != nullptr) {
            source->process(native, source);
        }
        timeout = 0; // drain what is queued, then return
    }
}

// Steps the app once. Returns false when it is done (quit, --benchmark or --validate finished).
bool step(const android_state& state, application& app, const app_options& options)
{
    if (options.validate) {
        if (!state.window_ready) {
            return true;
        }
        const int code = app.run(); // headless checks, prints PASS / FAIL
        std::cout << "[INFO] validation exit code " << code << '\n';
        return false;
    }
    if (state.window_ready && !app.has_graphics()) {
        app.attach_graphics();
    }
    if (app.has_graphics() && state.resumed && !app.run_frame()) {
        app.detach_graphics();
        return false;
    }
    return true;
}

// Keeps answering the activity until it is destroyed (after finishing or a failure).
void wait_for_destroy(android_app* native)
{
    while (native->destroyRequested == 0) {
        pump_events(native, false);
    }
}

void run(android_app* native)
{
    const app_options options = android_options(native->activity);

    // Screenshots (P key) land in /sdcard/Android/data/<package>/files.
    if (native->activity->externalDataPath != nullptr) {
        chdir(native->activity->externalDataPath);
    }
    ANativeActivity_setWindowFlags(native->activity, AWINDOW_FLAG_KEEP_SCREEN_ON, 0);

    const auto density = static_cast<float>(AConfiguration_getDensity(native->config));
    android_state state{.gestures = touch_gestures(k_tap_slop_dp * density / k_dp_per_inch)};
    native->userData = &state;
    native->onAppCmd = handle_command;
    native->onInputEvent = handle_input;

    application app(
        options,
        [native, &state](graphics_api api, int /*width*/, int /*height*/, bool /*visible*/)
            -> std::unique_ptr<platform_window> {
            return std::make_unique<android_window>(api, native->window, state.gestures);
        });
    state.app = &app;

    bool finished = false;
    while (native->destroyRequested == 0) {
        pump_events(native, app.has_graphics() && state.resumed && !finished);
        if (native->destroyRequested != 0 || state.failed || finished) {
            continue;
        }
        try {
            if (!step(state, app, options)) {
                finished = true;
                ANativeActivity_finish(native->activity);
            }
        }
        catch (const std::exception& e) {
            report_failure(native, e.what());
        }
    }
    try {
        app.detach_graphics();
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
    }
    state.app = nullptr;
    native->onInputEvent = nullptr;
    native->onAppCmd = nullptr;
}

} // namespace

} // namespace sph

// Entry point called by native_app_glue on its own thread. The name is fixed by the glue.
void android_main(android_app* app)
{
    static sph::logcat_buffer out_buffer(ANDROID_LOG_INFO);
    static sph::logcat_buffer error_buffer(ANDROID_LOG_WARN);
    std::cout.rdbuf(&out_buffer);
    std::cerr.rdbuf(&error_buffer);
    try {
        sph::run(app);
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        ANativeActivity_finish(app->activity);
        sph::wait_for_destroy(app);
    }
    catch (...) {
        std::cerr << "[ERROR] unknown exception\n";
        ANativeActivity_finish(app->activity);
        sph::wait_for_destroy(app);
    }
    std::cout.flush();
    std::cerr.flush();
}
