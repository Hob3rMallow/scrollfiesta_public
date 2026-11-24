#ifndef SI_RENDER_H
#define SI_RENDER_H

/* si_render -- the spiral inspector's Direct3D 11 canvas.
 *
 * One slice is one RGBA8 texture over the view region (R = CT, G = the first prediction, B = the second, A = inside
 * the box), mip-mapped on the GPU, composed by one pixel shader (CT window, prediction tints, the context ring dimmed);
 * the mesh's cut is one vertex buffer of line segments in slice coordinates, coloured by the vertex shader (one
 * colour, inward check, or chart); the view-wide TM3R mask is one more RGBA texture over part of the slice. Panning,
 * zooming and changing the look re-encode nothing; a new slice uploads one texture and one buffer. Everything
 * screen-space (the TM3R band of the hovered patch, markers, panels) is Dear ImGui on top. */

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>

#include <cstdint>
#include <string>
#include <vector>

namespace si {

class Gfx {
public:
    bool init(HWND hwnd, std::string &err);
    void shutdown();
    void resize(int w, int h);
    void begin_frame(float r, float g, float b);
    void present(bool vsync);
    /* the frame drawn so far (before present), RGB */
    bool grab_rgb(std::vector<uint8_t> &rgb, int &w, int &h);
    ID3D11Device *dev = nullptr;
    ID3D11DeviceContext *ctx = nullptr;
    std::string adapter;
    int w = 0, h = 0;
private:
    void create_target();
    IDXGISwapChain *swap_ = nullptr;
    ID3D11RenderTargetView *rtv_ = nullptr;
};

struct LineVertex {
    float x, y;                      /* slice coords (x = column, y = row) */
    uint32_t chart_rgba;             /* the chart's colour */
    uint32_t flags;                  /* 1 reversed (normal away from the umbilicus), 2 no render normal, 4 highlighted */
};

struct View {
    double cy = 0, cx = 0, zoom = 1; /* the slice point at the canvas centre; screen px per voxel */
    float vx = 0, vy = 0, vw = 1, vh = 1;                  /* the canvas rectangle in window px */
    void to_screen(double y, double x, float &sx, float &sy) const
    {
        sx = (float)(vx + vw * 0.5 + (x - cx) * zoom);
        sy = (float)(vy + vh * 0.5 + (y - cy) * zoom);
    }
    void to_slice(float sx, float sy, double &y, double &x) const
    {
        x = cx + (sx - vx - vw * 0.5) / zoom;
        y = cy + (sy - vy - vh * 0.5) / zoom;
    }
};

struct Look {
    bool ct = true;
    float ct_lo = 60, ct_hi = 210;   /* grey window */
    int pred = 1;                    /* 0 none, 1 the first prediction (F0 + fixer), 2 the second (F0) */
    bool fixer_added = true;         /* first & !second in yellow */
    float pred_alpha = 0.35f;
    float context_dim = 0.6f;        /* outside the box */
    bool mesh = true;
    int mesh_mode = 1;               /* 0 one colour, 1 inward check, 2 chart */
    float mesh_alpha = 0.95f;
    float band_alpha = 0.8f;         /* the TM3R band / view mask */
};

class SliceRenderer {
public:
    bool init(Gfx &g, std::string &err);
    void shutdown();
    /* the slice texture: w x h RGBA8 covering rows y0.. and cols x0.. */
    bool set_image(Gfx &g, int w, int h, int y0, int x0, const uint8_t *rgba);
    void set_lines(Gfx &g, const std::vector<LineVertex> &v);
    /* an RGBA overlay over rows y0.., cols x0.. (straight alpha), drawn over the slice; w = 0 removes it */
    bool set_overlay(Gfx &g, int w, int h, int y0, int x0, const uint8_t *rgba);
    bool has_overlay() const { return osrv_ != nullptr && ow_ > 0; }
    void draw(Gfx &g, const View &v, const Look &look);
    bool has_image() const { return srv_ != nullptr; }
private:
    ID3D11VertexShader *ivs_ = nullptr, *lvs_ = nullptr;
    ID3D11PixelShader *ips_ = nullptr, *lps_ = nullptr;
    ID3D11InputLayout *ilay_ = nullptr, *llay_ = nullptr;
    ID3D11Buffer *quad_ = nullptr, *lines_ = nullptr, *cb_ = nullptr;
    ID3D11Texture2D *tex_ = nullptr, *otex_ = nullptr;
    ID3D11ShaderResourceView *srv_ = nullptr, *osrv_ = nullptr;
    ID3D11PixelShader *ops_ = nullptr;
    int ow_ = 0, oh_ = 0, oy0_ = 0, ox0_ = 0, ocap_w_ = 0, ocap_h_ = 0;
    ID3D11SamplerState *lin_ = nullptr, *pt_ = nullptr;
    ID3D11BlendState *blend_ = nullptr;
    ID3D11RasterizerState *rs_ = nullptr;
    ID3D11DepthStencilState *ds_ = nullptr;
    int tw_ = 0, th_ = 0, ty0_ = 0, tx0_ = 0;
    size_t nline_ = 0, line_cap_ = 0;
};

}  // namespace si

#endif
