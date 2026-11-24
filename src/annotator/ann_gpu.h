#ifndef ANN_GPU_H
#define ANN_GPU_H
#include "ann_layout.h"

/* ann_gpu -- the annotator's canvas: Direct3D 11 on Windows (ann_gpu.cpp), OpenGL 3.3 core elsewhere (ann_gpu_gl.cpp,
 * the toolchain port 2026-10-13). One interface; each backend draws the same pixels from the same shader.
 *
 * A region is drawn from three tiled layers in the DISPLAY frame (pieces already turned): the view (the TIFF page or
 * a depth view), the chosen ink map, and the labels. Each layer is a grid of 4096 x 4096 R8 textures with mip
 * chains -- averaged on the GPU for the view and the map, OR-ed on the CPU for the labels (bit 1 ink, 2 not ink,
 * 4 unsure; a thin stroke never vanishes when zoomed out). One pixel shader composes them: gain and offset on the
 * view, the map in the ink display of record (CanvasLook) at its opacity, the label colours of the explorer
 * (ink 255,40,60 a120; not ink 40,210,255 a90; unsure 255,220,40 a110) at theirs. Panning and zooming re-encode
 * nothing; a stroke updates one box of the label mips. */

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#else
struct GLFWwindow;
#endif

#include <cstdint>
#include <string>
#include <vector>

namespace ann {

/* the window a Gpu draws into: an HWND, or a GLFW window whose OpenGL context is current on the UI thread */
#ifdef _WIN32
typedef HWND NativeWindow;
#else
typedef GLFWwindow *NativeWindow;
#endif

/* the hardware adapters by name (the panel's choice of the card that draws; OpenGL: the one the context runs on) */
std::vector<std::string> gpu_adapter_names();
/* milliseconds spent in texture uploads since the last call (the slow-frame log's "gpu uploads") */
double gpu_take_upload_ms();
/* UI-thread texture mutations; unchanged frames can leave the presented image alone. */
uint64_t gpu_content_version();

class Gpu {
public:
    /* prefer: a part of an adapter's name ("PRO 4000"); "" = the adapter that drives a monitor. A card that cannot
     * be used falls back to that one (fell_back says so). Drawing on a card without the monitor costs one copy
     * across cards per present, and keeps the canvas off a card that CUDA jobs saturate. OpenGL draws on the card
     * the context was made on (PRIME offload is the desktop's choice); prefer then only reports a mismatch. */
    bool init(NativeWindow window, std::string &err, const std::string &prefer = "");
    bool fell_back = false;
    void shutdown();
    /* the drawable's size in pixels; scale = drawable pixels per ImGui display unit (1 except on a scaled Wayland
     * desktop) */
    void resize(int w, int h, float scale = 1.0f);
#ifdef _WIN32
    ID3D11Device *device() const { return dev_; }
    ID3D11DeviceContext *context() const { return ctx_; }
#endif
    int width() const { return w_; }
    int height() const { return h_; }
    float scale() const { return scale_; }
    void begin_frame(float r, float g, float b);
    void present(bool vsync);
    /* the frame drawn so far (before present) as an RGB PNG: the scripted tests' screenshots */
    bool save_png(const std::string &path, std::string &err);
    std::string adapter_name;
    size_t adapter_vram = 0;

    /* what the desktop composed for the window (Windows: PrintWindow, full content; OpenGL: the front buffer, the
     * frame last presented): shows that a present reached the screen path, also from a card without the monitor
     * (the scripted tests) */
    bool save_window_png(NativeWindow window, const std::string &path, std::string &err);

private:
#ifdef _WIN32
    bool init_on(IDXGIAdapter1 *a, HWND hwnd, std::string &err, bool warp = false);   /* warp: Direct3D on the CPU */
    void create_target();
    ID3D11Device *dev_ = nullptr;
    ID3D11DeviceContext *ctx_ = nullptr;
    IDXGISwapChain *swap_ = nullptr;
    ID3D11RenderTargetView *rtv_ = nullptr;
#else
    NativeWindow win_ = nullptr;
#endif
    int w_ = 0, h_ = 0;
    float scale_ = 1.0f;
};

class TileLayer {
public:
    enum Kind { VALUE, BITS };
    static constexpr int T = 4096;   /* constexpr: inline (C++17), so std::min(T, w) needs no out-of-class definition at -O0 */
    ~TileLayer() { release(); }
    bool create(Gpu &g, int w, int h, Kind kind, std::string &err);
    void release();
    bool ready() const { return !tiles.empty(); }
    /* VALUE: level-0 rows [y0, y1) of the whole image, src pointing at row y0 (pitch = the image width) */
    void upload_rows(Gpu &g, const uint8_t *src, int y0, int y1);
    void finish_uploads(Gpu &g);                          /* VALUE: mips of the tiles touched */
    /* BITS: one box (level-0 coords) of every level, from the CPU pyramid (levels[L], each ceil(w / 2^L) wide) */
    void upload_box(Gpu &g, const std::vector<std::vector<uint8_t>> &levels, int x0, int y0, int x1, int y1);
    int w = 0, h = 0, tiles_x = 0, tiles_y = 0;
    Kind kind = VALUE;
    struct Tile {
#ifdef _WIN32
        ID3D11Texture2D *tex = nullptr;
        ID3D11ShaderResourceView *srv = nullptr;
#else
        unsigned tex = 0;                                 /* a GL texture name */
#endif
        int x0 = 0, y0 = 0, w = 0, h = 0, levels = 1;
        bool dirty = false;
    };
    std::vector<Tile> tiles;
};

/* an RGBA image the panel shows with ImGui::Image (the cross-sections); made again when its size changes */
class RgbaTexture {
public:
    RgbaTexture() = default;
    RgbaTexture(const RgbaTexture &) = delete;
    RgbaTexture &operator=(const RgbaTexture &) = delete;
    ~RgbaTexture() { release(); }
    /* w x h pixels, 4 bytes each, rows packed: false when no texture could be made (ready() then says no) */
    bool set(Gpu &g, const uint8_t *rgba, int w, int h);
    void release();
    bool ready() const;
    uint64_t imgui_id() const;                            /* (ImTextureID) for ImGui::Image */
    int w = 0, h = 0;

private:
#ifdef _WIN32
    ID3D11Texture2D *tex_ = nullptr;
    ID3D11ShaderResourceView *srv_ = nullptr;
#else
    unsigned tex_ = 0;
#endif
};

/* a smooth field over a layer that the canvas shader samples (bilinear between cell centres, the edge cells repeated):
 * the ink map's levelling excess (ann_level.h). One 16-bit texture of w x h cells covering ext_w x ext_h layer pixels
 * from the layer's origin; a texel of 1.0 means `range`. */
class FieldTexture {
public:
    FieldTexture() = default;
    FieldTexture(const FieldTexture &) = delete;
    FieldTexture &operator=(const FieldTexture &) = delete;
    ~FieldTexture() { release(); }
    /* texels: w x h, rows packed. false when no texture could be made (ready() then says no) */
    bool set(Gpu &g, const uint16_t *texels, int w, int h, float ext_w, float ext_h, float range);
    void release();
    bool ready() const;
    int w = 0, h = 0;
    float ext_w = 0, ext_h = 0, range = 1;

private:
#ifdef _WIN32
    ID3D11Texture2D *tex_ = nullptr;
    ID3D11ShaderResourceView *srv_ = nullptr;
#else
    unsigned tex_ = 0;
#endif
    friend class Canvas;
};

/* how the canvas looks (the shader's constants).  The ink map's darkness is on the linear levels of record (2026-11-02, the
 * PHerc0306B winners' rule, scripts/ink/ink_display.py): d = clip((m - ink_lo) / (ink_hi - ink_lo), 0, 1), ink_lo / ink_hi the
 * map's median / 99.9th percentile over its on-sheet pixels (texture units), NO threshold.  Two looks, toggled (the user,
 * 2026-11-02 evening: "make it a toggle. (Keep the linearized probability-to-color map, though!)"; key H):
 *   heat (default)   the hot colour map of d over the CT, alpha clip(1.4 d) x opacity (the map alone: on black);
 *   black on white   their display: near-black ink (22,20,18) over the CT shown faint (cmap 0: grey 205..245 from the view's
 *                    1st..99.5th percentile, ct_lo / ct_hi) or on the plain page (cmap 1, and the map alone: 243,236,222).
 * No scan, no map, off the sheet: black in both ("make sure that our backgrounds are black, not.. light blue??"). */
struct CanvasLook {
    float gain = 1, offset = 0;
    bool solo = false;                    /* the map alone: on black (heat) or on the page (black on white) */
    bool overlay = false;
    bool heat = true;                     /* the heat look; false = black on white */
    float overlay_opacity = 1.0f;         /* the look's own opacity (black on white: 1 = their display exactly) */
    int cmap = 0;                         /* black on white: 0 over the faint CT, 1 ink only on the page */
    float ink_lo = 0.0f, ink_hi = 1.0f;   /* the map's median and 99.9th percentile (0..1) */
    /* the map levelled (the user, 2026-11-09: "we should just level it"; key G; ann_level.h): each map value m becomes
     * q / (q + (1 - q) exp(e)), q = clip(m, 1/255, 254/255), e the levelling field under the pixel (Canvas::draw's
     * `level`), BEFORE the darkness above and at the same ink_lo / ink_hi: a saturated zone loses its pedestal, its
     * strokes stay. Drawn only when the field is there. */
    bool level = false;
    float ct_lo = 0.0f, ct_hi = 1.0f;     /* the view's 1st and 99.5th percentile (0..1) */
    /* the map hidden where the CT shown is black (0): the TIFF view and the raw depth views, where 0 means no scan
     * there (2026-10-07: PHerc0211c21fix_line01 showed a map over pieces whose layers leave the scan) */
    bool ovl_mask = false;
    bool labels = true;
    float label_opacity = 0.8f;
};

/* where the canvas looks: the display-frame point at the canvas centre, screen px per image px, a 180-degree turn */
struct CanvasView {
    double cx = 0, cy = 0, zoom = 1;
    bool rot180 = false;
    float vx = 0, vy = 0, vw = 1, vh = 1;                 /* the canvas rectangle in window px */
    LineLayout layout;
    void display_to_screen(double x, double y, float &sx, float &sy) const;
    void screen_to_display(float sx, float sy, double &x, double &y) const;
    void to_screen(double x, double y, float &sx, float &sy) const;
    void to_image(float sx, float sy, double &x, double &y) const;
};

class Canvas {
public:
    bool init(Gpu &g, std::string &err);
    void shutdown();
    /* draws the visible tiles of the three layers (overlay and labels may be absent: not ready). level: the overlay's
     * levelling field, used when look.level asks for it and it is ready */
    void draw(Gpu &g, const CanvasView &v, const CanvasLook &look, const TileLayer &base, const TileLayer *overlay,
              const TileLayer *labels, const FieldTexture *level = nullptr);

private:
#ifdef _WIN32
    ID3D11VertexShader *vs_ = nullptr;
    ID3D11PixelShader *ps_ = nullptr;
    ID3D11InputLayout *layout_ = nullptr;
    ID3D11Buffer *vb_ = nullptr, *cb_ = nullptr;
    ID3D11SamplerState *lin_ = nullptr, *pt_ = nullptr;
    ID3D11RasterizerState *rs_ = nullptr;
    ID3D11BlendState *bs_ = nullptr;
    ID3D11DepthStencilState *ds_ = nullptr;
    ID3D11Texture2D *zero_tex_ = nullptr;
    ID3D11ShaderResourceView *zero_srv_ = nullptr;
#else
    unsigned prog_ = 0, vao_ = 0, vbo_ = 0, lin_ = 0, pt_ = 0, zero_tex_ = 0;
    int loc_[32] = {0};                                   /* the uniforms' locations */
#endif
};

}  // namespace ann

#endif
