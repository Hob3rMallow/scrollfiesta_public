#ifndef ANN_GLFW_H
#define ANN_GLFW_H

/* ann_glfw -- the GUI tools' window on Linux: GLFW with an OpenGL 3.3 core context, the event loop's waits and
 * wake-ups, and Dear ImGui's GLFW + OpenGL3 backends (the toolchain port, 2026-10-13). Windows keeps each app's Win32
 * window and Direct3D 11; there the apps never call these. Not built without GLFW (ANN_HEADLESS). */

#include <string>

struct GLFWwindow;

namespace ann {

struct GlfwWindowSpec {
    std::string title;
    int x = 100, y = 100, w = 1600, h = 1000;
    bool maximized = false;
    /* the scripted tests: never focused, placed far off the screen (as the Win32 tools' -20000, -20000) */
    bool offscreen = false;
};

/* GLFW (once), the window, its context current on this thread, vsync on: nullptr with err */
GLFWwindow *glfw_open(const GlfwWindowSpec &s, std::string &err);
/* Dear ImGui's platform and renderer backends for this window (they chain the input callbacks installed here) */
bool glfw_imgui_init(GLFWwindow *w);
void glfw_imgui_new_frame();
void glfw_imgui_render();                                 /* ImGui::GetDrawData() through OpenGL3 */
void glfw_imgui_shutdown();
/* every pending event; input: something other than a wake-up arrived (the Win32 loop's "any message but the wake");
 * false once the window was asked to close */
bool glfw_pump(GLFWwindow *w, bool &input);
void glfw_wait(double seconds);                           /* until an event or a wake-up, at most `seconds` */
void glfw_wake();                                         /* from any thread: the UI queue has work */
bool glfw_take_wake();                                    /* a wake-up arrived since the last call */
bool glfw_take_refresh();                                 /* expose/restore: redraw even if scene content is unchanged */
float glfw_content_scale(GLFWwindow *w);                  /* the desktop's scale: the tools' dpi_ */
/* the drawable in pixels, and its pixels per window unit (2 on a scaled Wayland desktop, else 1) */
void glfw_drawable_size(GLFWwindow *w, int &fw, int &fh, float &scale);
void glfw_set_title(GLFWwindow *w, const std::string &title);
void glfw_request_close(GLFWwindow *w);
/* the placement to keep in the settings: maximized, else the window's position and size (left as they are when
 * maximized: GLFW keeps no normal placement) */
void glfw_placement(GLFWwindow *w, int &x, int &y, int &ww, int &hh, bool &maximized);
void glfw_close(GLFWwindow *w);                           /* destroys the window and ends GLFW */

}  // namespace ann

#endif
