#include "ann_glfw.h"

#ifdef ANN_HEADLESS
/* built without GLFW (the linux-headless preset): no window. The tools' selftests and command-line modes run; their
 * window refuses with this message */
namespace ann {

GLFWwindow *glfw_open(const GlfwWindowSpec &, std::string &err)
{
    err = "this build has no display (built without GLFW: the linux-headless preset); --selftest and the command-line modes work";
    return nullptr;
}
bool glfw_imgui_init(GLFWwindow *) { return false; }
void glfw_imgui_new_frame() {}
void glfw_imgui_render() {}
void glfw_imgui_shutdown() {}
bool glfw_pump(GLFWwindow *, bool &input) { input = false; return false; }
void glfw_wait(double) {}
void glfw_wake() {}
bool glfw_take_wake() { return false; }
bool glfw_take_refresh() { return false; }
float glfw_content_scale(GLFWwindow *) { return 1.0f; }
void glfw_drawable_size(GLFWwindow *, int &fw, int &fh, float &scale) { fw = fh = 0; scale = 1.0f; }
void glfw_set_title(GLFWwindow *, const std::string &) {}
void glfw_request_close(GLFWwindow *) {}
void glfw_placement(GLFWwindow *, int &, int &, int &, int &, bool &) {}
void glfw_close(GLFWwindow *) {}

}  // namespace ann
#else

#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <atomic>
#include <cstdio>

namespace ann {

static std::atomic<bool> g_input{false};                  /* an input event since the last pump */
static std::atomic<bool> g_wake{false};                   /* a wake-up since the last glfw_take_wake */
static std::atomic<bool> g_refresh{true};
static bool g_glfw_up = false;

static void on_glfw_error(int code, const char *text)
{
    std::fprintf(stderr, "[glfw] error %d: %s\n", code, text ? text : "?");
}

/* every event that changes what is drawn counts as input; ImGui's own callbacks chain these */
static void on_cursor(GLFWwindow *, double, double) { g_input = true; }
static void on_button(GLFWwindow *, int, int, int) { g_input = true; }
static void on_scroll(GLFWwindow *, double, double) { g_input = true; }
static void on_key(GLFWwindow *, int, int, int, int) { g_input = true; }
static void on_char(GLFWwindow *, unsigned int) { g_input = true; }
static void on_focus(GLFWwindow *, int) { g_input = true; g_refresh = true; }
static void on_enter(GLFWwindow *, int) { g_input = true; }
static void on_size(GLFWwindow *, int, int) { g_input = true; g_refresh = true; }
static void on_refresh(GLFWwindow *) { g_input = true; g_refresh = true; }

GLFWwindow *glfw_open(const GlfwWindowSpec &s, std::string &err)
{
    glfwSetErrorCallback(on_glfw_error);
    if (!g_glfw_up) {
        if (!glfwInit()) { err = "GLFW: no display (is DISPLAY or WAYLAND_DISPLAY set?)"; return nullptr; }
        g_glfw_up = true;
    }
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_TRUE);
    glfwWindowHint(GLFW_SRGB_CAPABLE, GLFW_FALSE);
    glfwWindowHint(GLFW_MAXIMIZED, s.maximized && !s.offscreen ? GLFW_TRUE : GLFW_FALSE);
    if (s.offscreen) {
        glfwWindowHint(GLFW_FOCUSED, GLFW_FALSE);
        glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_FALSE);
    }
    GLFWwindow *w = glfwCreateWindow(s.w, s.h, s.title.c_str(), nullptr, nullptr);
    if (!w) {
        err = "GLFW: cannot make a window with an OpenGL 3.3 core context";
        return nullptr;
    }
    if (s.offscreen) glfwSetWindowPos(w, -20000, -20000);
    else if (!s.maximized) glfwSetWindowPos(w, s.x, s.y);
    glfwMakeContextCurrent(w);
    glfwSwapInterval(1);                                  /* vsync, as the D3D present */
    glfwSetCursorPosCallback(w, on_cursor);
    glfwSetMouseButtonCallback(w, on_button);
    glfwSetScrollCallback(w, on_scroll);
    glfwSetKeyCallback(w, on_key);
    glfwSetCharCallback(w, on_char);
    glfwSetWindowFocusCallback(w, on_focus);
    glfwSetCursorEnterCallback(w, on_enter);
    glfwSetWindowSizeCallback(w, on_size);
    glfwSetWindowRefreshCallback(w, on_refresh);
    return w;
}

bool glfw_imgui_init(GLFWwindow *w)
{
    return ImGui_ImplGlfw_InitForOpenGL(w, true) && ImGui_ImplOpenGL3_Init("#version 330 core");
}

void glfw_imgui_new_frame()
{
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
}

void glfw_imgui_render()
{
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void glfw_imgui_shutdown()
{
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
}

bool glfw_pump(GLFWwindow *w, bool &input)
{
    glfwPollEvents();
    input = g_input.exchange(false);
    return !glfwWindowShouldClose(w);
}

void glfw_wait(double seconds)
{
    glfwWaitEventsTimeout(seconds);
}

void glfw_wake()
{
    if (!g_wake.exchange(true) && g_glfw_up) glfwPostEmptyEvent();
}

bool glfw_take_wake()
{
    return g_wake.exchange(false);
}

bool glfw_take_refresh() { return g_refresh.exchange(false); }

float glfw_content_scale(GLFWwindow *w)
{
    float xs = 1, ys = 1;
    glfwGetWindowContentScale(w, &xs, &ys);
    return xs > 0 ? xs : 1.0f;
}

void glfw_drawable_size(GLFWwindow *w, int &fw, int &fh, float &scale)
{
    int ww = 0, wh = 0;
    glfwGetFramebufferSize(w, &fw, &fh);
    glfwGetWindowSize(w, &ww, &wh);
    scale = ww > 0 && fw > 0 ? (float)fw / (float)ww : 1.0f;
}

void glfw_set_title(GLFWwindow *w, const std::string &title)
{
    glfwSetWindowTitle(w, title.c_str());
}

void glfw_request_close(GLFWwindow *w)
{
    glfwSetWindowShouldClose(w, GLFW_TRUE);
    glfwPostEmptyEvent();
}

void glfw_placement(GLFWwindow *w, int &x, int &y, int &ww, int &hh, bool &maximized)
{
    maximized = glfwGetWindowAttrib(w, GLFW_MAXIMIZED) == GLFW_TRUE;
    if (maximized) return;
    glfwGetWindowPos(w, &x, &y);
    glfwGetWindowSize(w, &ww, &hh);
}

void glfw_close(GLFWwindow *w)
{
    if (w) glfwDestroyWindow(w);
    if (g_glfw_up) glfwTerminate();
    g_glfw_up = false;
}

}  // namespace ann
#endif  /* ANN_HEADLESS */
