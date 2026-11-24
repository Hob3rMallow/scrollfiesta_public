#include "ann_gpu.h"

#include "ann_io.h"

#ifdef _WIN32
#include <d3dcompiler.h>
#include <dxgi.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace ann {

#ifdef _WIN32
template <class T> static void rel(T *&p)
{
    if (p) p->Release();
    p = nullptr;
}

static std::string narrow_w(const wchar_t *w)
{
    char b[256];
    WideCharToMultiByte(CP_UTF8, 0, w, -1, b, sizeof b, nullptr, nullptr);
    return b;
}
#endif

static std::atomic<long long> g_upload_us{0};
static uint64_t g_content_version = 0;                  /* GPU operations belong to the UI thread */
uint64_t gpu_content_version() { return g_content_version; }

double gpu_take_upload_ms() { return (double)g_upload_us.exchange(0) / 1000.0; }

struct UploadTimer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~UploadTimer() { g_upload_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); }
};

static bool icontains(const std::string &s, const std::string &part)
{
    auto low = [](std::string x) { for (char &c : x) c = (char)std::tolower((unsigned char)c); return x; };
    return low(s).find(low(part)) != std::string::npos;
}

#ifdef _WIN32
/* ================================================================================================= Direct3D 11 */

std::vector<std::string> gpu_adapter_names()
{
    std::vector<std::string> out;
    IDXGIFactory1 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **)&factory))) return out;
    IDXGIAdapter1 *a = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(a->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) out.push_back(narrow_w(d.Description));
        rel(a);
    }
    rel(factory);
    return out;
}

bool Gpu::init(HWND hwnd, std::string &err, const std::string &prefer)
{
    /* the preferred card by name, else the one that drives a monitor (no copy across cards on every present) */
    IDXGIFactory1 *factory = nullptr;
    IDXGIAdapter1 *pick = nullptr, *display = nullptr;
    fell_back = false;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **)&factory))) {
        IDXGIAdapter1 *a = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
            IDXGIOutput *out = nullptr;
            bool has_output = SUCCEEDED(a->EnumOutputs(0, &out));
            rel(out);
            DXGI_ADAPTER_DESC1 d;
            bool named = !prefer.empty() && SUCCEEDED(a->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && icontains(narrow_w(d.Description), prefer);
            if (named && !pick) { pick = a; a->AddRef(); }
            if (has_output && !display) { display = a; continue; }
            rel(a);
        }
    }
    if (!prefer.empty() && !pick) fell_back = true;
    bool ok = false;
    if (pick) {
        ok = init_on(pick, hwnd, err);
        if (!ok) { shutdown(); fell_back = true; }
    }
    const char *force_warp = std::getenv("VES_FORCE_WARP"); /* the tests of the fallback below, on a box whose cards draw */
    if (force_warp && std::atoi(force_warp) == 1) {
        if (ok) shutdown();
        ok = false;
        err = "VES_FORCE_WARP=1";
    } else if (!ok) {
        ok = init_on(display, hwnd, err);                 /* the monitor's card (or the default one) */
    }
    if (!ok) {
        /* no card that draws (a CI runner, a remote session, a VM without a GPU): WARP, Direct3D on the CPU (the toolchain
         * port, 2026-10-13). Slower, but the tools run; the panel and the log say so */
        std::string hw_err = err;
        shutdown();
        ok = init_on(nullptr, hwnd, err, true);
        if (ok) {
            adapter_name = "WARP (Direct3D on the CPU; no card could draw: " + hw_err + ")";
            fell_back = true;
        }
    }
    rel(pick);
    rel(display);
    rel(factory);
    return ok;
}

bool Gpu::init_on(IDXGIAdapter1 *pick, HWND hwnd, std::string &err, bool warp)
{
    D3D_FEATURE_LEVEL want[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
    D3D_FEATURE_LEVEL got;
    D3D_DRIVER_TYPE type = warp ? D3D_DRIVER_TYPE_WARP : pick ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
    HRESULT hr = D3D11CreateDevice(warp ? nullptr : pick, type, nullptr, 0, want, (UINT)(sizeof want / sizeof want[0]), D3D11_SDK_VERSION,
                                   &dev_, &got, &ctx_);
    if (pick) {
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(pick->GetDesc1(&d))) { adapter_name = narrow_w(d.Description); adapter_vram = d.DedicatedVideoMemory; }
    }
    if (FAILED(hr)) { err = "D3D11CreateDevice failed (" + std::to_string((long)hr) + ")"; return false; }
    IDXGIDevice *dxdev = nullptr;
    IDXGIAdapter *adapter = nullptr;
    IDXGIFactory *f = nullptr;
    dev_->QueryInterface(__uuidof(IDXGIDevice), (void **)&dxdev);
    if (dxdev) dxdev->GetAdapter(&adapter);
    if (adapter) adapter->GetParent(__uuidof(IDXGIFactory), (void **)&f);
    RECT rc;
    GetClientRect(hwnd, &rc);
    w_ = std::max(1, (int)(rc.right - rc.left));
    h_ = std::max(1, (int)(rc.bottom - rc.top));
    DXGI_SWAP_CHAIN_DESC sd;
    std::memset(&sd, 0, sizeof sd);
    sd.BufferCount = 2;
    sd.BufferDesc.Width = (UINT)w_;
    sd.BufferDesc.Height = (UINT)h_;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    hr = f ? f->CreateSwapChain(dev_, &sd, &swap_) : E_FAIL;
    if (FAILED(hr)) {                                     /* an older system: the blit model */
        sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        sd.BufferCount = 1;
        hr = f ? f->CreateSwapChain(dev_, &sd, &swap_) : E_FAIL;
    }
    if (f) f->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    rel(f);
    rel(adapter);
    rel(dxdev);
    if (FAILED(hr)) { err = "CreateSwapChain failed (" + std::to_string((long)hr) + ")"; return false; }
    create_target();
    return true;
}

void Gpu::create_target()
{
    ID3D11Texture2D *back = nullptr;
    if (SUCCEEDED(swap_->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back)) && back) {
        dev_->CreateRenderTargetView(back, nullptr, &rtv_);
        back->Release();
    }
}

void Gpu::resize(int w, int h, float scale)
{
    scale_ = scale > 0 ? scale : 1.0f;
    if (!swap_ || w <= 0 || h <= 0 || (w == w_ && h == h_)) return;
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    rel(rtv_);
    swap_->ResizeBuffers(0, (UINT)w, (UINT)h, DXGI_FORMAT_UNKNOWN, 0);
    w_ = w;
    h_ = h;
    create_target();
}

void Gpu::shutdown()
{
    rel(rtv_);
    rel(swap_);
    rel(ctx_);
    rel(dev_);
}

void Gpu::begin_frame(float r, float g, float b)
{
    float c[4] = {r, g, b, 1};
    ctx_->OMSetRenderTargets(1, &rtv_, nullptr);
    D3D11_VIEWPORT vp = {0, 0, (float)w_, (float)h_, 0, 1};
    ctx_->RSSetViewports(1, &vp);
    ctx_->ClearRenderTargetView(rtv_, c);
}

void Gpu::present(bool vsync)
{
    if (swap_) swap_->Present(vsync ? 1 : 0, 0);
}

bool Gpu::save_png(const std::string &path, std::string &err)
{
    ID3D11Texture2D *back = nullptr, *staging = nullptr;
    if (!swap_ || FAILED(swap_->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back)) || !back) { err = "no back buffer"; return false; }
    D3D11_TEXTURE2D_DESC d;
    back->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    d.MiscFlags = 0;
    bool ok = SUCCEEDED(dev_->CreateTexture2D(&d, nullptr, &staging));
    if (ok) {
        ctx_->CopyResource(staging, back);
        D3D11_MAPPED_SUBRESOURCE m;
        ok = SUCCEEDED(ctx_->Map(staging, 0, D3D11_MAP_READ, 0, &m));
        if (ok) {
            std::vector<uint8_t> rgb((size_t)d.Width * d.Height * 3);
            for (UINT y = 0; y < d.Height; y++) {
                const uint8_t *s = (const uint8_t *)m.pData + (size_t)y * m.RowPitch;
                uint8_t *o = &rgb[(size_t)y * d.Width * 3];
                for (UINT x = 0; x < d.Width; x++) { o[3 * x] = s[4 * x]; o[3 * x + 1] = s[4 * x + 1]; o[3 * x + 2] = s[4 * x + 2]; }
            }
            ctx_->Unmap(staging, 0);
            ok = png_write_rgb(path, rgb.data(), (int)d.Width, (int)d.Height, err);
        } else err = "cannot map the back buffer copy";
    } else err = "no staging texture";
    rel(staging);
    rel(back);
    return ok;
}

bool Gpu::save_window_png(HWND hwnd, const std::string &path, std::string &err)
{
    RECT rc;
    if (!GetClientRect(hwnd, &rc) || rc.right <= 0 || rc.bottom <= 0) { err = "no client area"; return false; }
    int w = rc.right, h = rc.bottom;
    HDC wdc = GetDC(hwnd), mdc = CreateCompatibleDC(wdc);
    BITMAPINFO bi;
    std::memset(&bi, 0, sizeof bi);
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h;                           /* top-down */
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void *bits = nullptr;
    HBITMAP bmp = CreateDIBSection(wdc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ prev = bmp ? SelectObject(mdc, bmp) : nullptr;
    bool ok = bmp && bits && PrintWindow(hwnd, mdc, PW_CLIENTONLY | 2 /* PW_RENDERFULLCONTENT */);
    if (ok) {
        std::vector<uint8_t> rgb((size_t)w * h * 3);
        const uint8_t *s = (const uint8_t *)bits;
        for (size_t i = 0; i < (size_t)w * h; i++) { rgb[3 * i] = s[4 * i + 2]; rgb[3 * i + 1] = s[4 * i + 1]; rgb[3 * i + 2] = s[4 * i]; }
        ok = png_write_rgb(path, rgb.data(), w, h, err);
    } else err = "PrintWindow failed";
    if (prev) SelectObject(mdc, prev);
    if (bmp) DeleteObject(bmp);
    DeleteDC(mdc);
    ReleaseDC(hwnd, wdc);
    return ok;
}
#endif

/* ---- tiles ---------------------------------------------------------------------- */

static int full_levels(int w, int h)
{
    int n = 1;
    for (int m = std::max(w, h); m > 1; m >>= 1) n++;
    return n;
}

#ifdef _WIN32
bool TileLayer::create(Gpu &g, int ww, int hh, Kind k, std::string &err)
{
    release();
    w = ww;
    h = hh;
    kind = k;
    ++g_content_version;
    tiles_x = (w + T - 1) / T;
    tiles_y = (h + T - 1) / T;
    for (int ty = 0; ty < tiles_y; ty++)
        for (int tx = 0; tx < tiles_x; tx++) {
            Tile t;
            t.x0 = tx * T;
            t.y0 = ty * T;
            t.w = std::min(T, w - t.x0);
            t.h = std::min(T, h - t.y0);
            t.levels = full_levels(t.w, t.h);
            D3D11_TEXTURE2D_DESC d;
            std::memset(&d, 0, sizeof d);
            d.Width = (UINT)t.w;
            d.Height = (UINT)t.h;
            d.MipLevels = (UINT)t.levels;
            d.ArraySize = 1;
            d.Format = DXGI_FORMAT_R8_UNORM;
            d.SampleDesc.Count = 1;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE | (k == VALUE ? D3D11_BIND_RENDER_TARGET : 0);
            d.MiscFlags = k == VALUE ? D3D11_RESOURCE_MISC_GENERATE_MIPS : 0;
            HRESULT hr = g.device()->CreateTexture2D(&d, nullptr, &t.tex);
            if (SUCCEEDED(hr)) hr = g.device()->CreateShaderResourceView(t.tex, nullptr, &t.srv);
            if (FAILED(hr)) {
                if (t.tex) t.tex->Release();
                release();
                err = "out of GPU memory for a " + std::to_string(ww) + " x " + std::to_string(hh) + " layer";
                return false;
            }
            tiles.push_back(t);
        }
    return true;
}

void TileLayer::release()
{
    if (!tiles.empty()) ++g_content_version;
    for (Tile &t : tiles) { rel(t.srv); rel(t.tex); }
    tiles.clear();
    w = h = tiles_x = tiles_y = 0;
}

void TileLayer::upload_rows(Gpu &g, const uint8_t *src, int y0, int y1)
{
    UploadTimer timer;
    y0 = std::max(0, y0);
    y1 = std::min(h, y1);
    if (y1 <= y0 || tiles.empty()) return;
    ++g_content_version;
    for (int ty = y0 / T; ty <= (y1 - 1) / T; ty++)
        for (int tx = 0; tx < tiles_x; tx++) {
            Tile &t = tiles[(size_t)ty * tiles_x + tx];
            int a = std::max(y0, t.y0), b = std::min(y1, t.y0 + t.h);
            if (b <= a) continue;
            D3D11_BOX box = {0, (UINT)(a - t.y0), 0, (UINT)t.w, (UINT)(b - t.y0), 1};
            g.context()->UpdateSubresource(t.tex, 0, &box, src + (size_t)(a - y0) * w + t.x0, (UINT)w, 0);
            t.dirty = true;
        }
}

void TileLayer::finish_uploads(Gpu &g)
{
    UploadTimer timer;
    if (kind != VALUE) return;
    for (Tile &t : tiles)
        if (t.dirty) { g.context()->GenerateMips(t.srv); t.dirty = false; }
}

void TileLayer::upload_box(Gpu &g, const std::vector<std::vector<uint8_t>> &levels, int x0, int y0, int x1, int y1)
{
    UploadTimer timer;
    if (tiles.empty()) return;
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
    if (x1 <= x0 || y1 <= y0) return;
    ++g_content_version;
    for (int L = 0; L < (int)levels.size(); L++) {
        int lw = (w + (1 << L) - 1) >> L, lh = (h + (1 << L) - 1) >> L;
        int lx0 = x0 >> L, ly0 = y0 >> L, lx1 = std::min(lw, (x1 + (1 << L) - 1) >> L), ly1 = std::min(lh, (y1 + (1 << L) - 1) >> L);
        bool any = false;
        for (Tile &t : tiles) {
            if (L >= t.levels) continue;
            any = true;
            int tox = t.x0 >> L, toy = t.y0 >> L, tw = std::max(1, t.w >> L), th = std::max(1, t.h >> L);
            int ix0 = std::max(lx0, tox), iy0 = std::max(ly0, toy), ix1 = std::min(lx1, tox + tw), iy1 = std::min(ly1, toy + th);
            if (ix1 <= ix0 || iy1 <= iy0) continue;
            D3D11_BOX box = {(UINT)(ix0 - tox), (UINT)(iy0 - toy), 0, (UINT)(ix1 - tox), (UINT)(iy1 - toy), 1};
            g.context()->UpdateSubresource(t.tex, D3D11CalcSubresource((UINT)L, 0, (UINT)t.levels), &box,
                                           &levels[(size_t)L][(size_t)iy0 * lw + ix0], (UINT)lw, 0);
        }
        if (!any) break;
    }
}

/* ---- the cross-sections' images ---------------------------------------------------- */

bool RgbaTexture::set(Gpu &g, const uint8_t *rgba, int ww, int hh)
{
    ++g_content_version;
    if (ww <= 0 || hh <= 0) return false;
    if (ww != w || hh != h) {                             /* made again only when the size changes */
        release();
        D3D11_TEXTURE2D_DESC d;
        std::memset(&d, 0, sizeof d);
        d.Width = (UINT)ww;
        d.Height = (UINT)hh;
        d.MipLevels = d.ArraySize = 1;
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (SUCCEEDED(g.device()->CreateTexture2D(&d, nullptr, &tex_))) g.device()->CreateShaderResourceView(tex_, nullptr, &srv_);
        w = ww;
        h = hh;
    }
    if (tex_) g.context()->UpdateSubresource(tex_, 0, nullptr, rgba, (UINT)ww * 4, 0);
    return srv_ != nullptr;
}

void RgbaTexture::release()
{
    if (ready()) ++g_content_version;
    rel(srv_);
    rel(tex_);
    w = h = 0;
}

bool RgbaTexture::ready() const { return srv_ != nullptr; }
uint64_t RgbaTexture::imgui_id() const { return (uint64_t)(uintptr_t)srv_; }

/* ---- a field over a layer (the levelling's excess) ----------------------------------- */

bool FieldTexture::set(Gpu &g, const uint16_t *texels, int ww, int hh, float ew, float eh, float rng)
{
    release();
    ++g_content_version;
    if (!texels || ww <= 0 || hh <= 0 || ww > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION || hh > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) return false;
    UploadTimer timer;
    D3D11_TEXTURE2D_DESC d;
    std::memset(&d, 0, sizeof d);
    d.Width = (UINT)ww;
    d.Height = (UINT)hh;
    d.MipLevels = d.ArraySize = 1;
    d.Format = DXGI_FORMAT_R16_UNORM;                     /* filterable on every feature level the canvas runs on */
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_IMMUTABLE;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = {texels, (UINT)ww * (UINT)sizeof(uint16_t), 0};
    if (FAILED(g.device()->CreateTexture2D(&d, &init, &tex_))) return false;
    if (FAILED(g.device()->CreateShaderResourceView(tex_, nullptr, &srv_))) { rel(tex_); return false; }
    w = ww; h = hh; ext_w = ew; ext_h = eh; range = rng;
    return true;
}

void FieldTexture::release()
{
    if (ready()) ++g_content_version;
    rel(srv_);
    rel(tex_);
    w = h = 0;
    ext_w = ext_h = 0;
}

bool FieldTexture::ready() const { return srv_ != nullptr; }
#endif

/* ---- the canvas ------------------------------------------------------------------ */

void CanvasView::to_screen(double x, double y, float &sx, float &sy) const
{
    layout.to_display(x,y);display_to_screen(x,y,sx,sy);
}

void CanvasView::display_to_screen(double x, double y, float &sx, float &sy) const
{
    double dx = (x - cx) * zoom, dy = (y - cy) * zoom;
    if (rot180) { dx = -dx; dy = -dy; }
    sx = (float)(vx + vw * 0.5 + dx);
    sy = (float)(vy + vh * 0.5 + dy);
}

void CanvasView::to_image(float sx, float sy, double &x, double &y) const
{
    screen_to_display(sx,sy,x,y);layout.to_source(x,y);
}

void CanvasView::screen_to_display(float sx, float sy, double &x, double &y) const
{
    double dx = (sx - vx - vw * 0.5) / zoom, dy = (sy - vy - vh * 0.5) / zoom;
    if (rot180) { dx = -dx; dy = -dy; }
    x = cx + dx;
    y = cy + dy;
}

#ifdef _WIN32
static const char *kShader = R"HLSL(
cbuffer C : register(b0) {
    float4 vp;            // canvas x, y, w, h (window px)
    float2 center; float zoom; float rot;
    float2 target; float gain; float offs;
    float solo; float base_point; float ovl_on; float ovl_op;
    float cmap; float ink_lo; float ink_hi; float lab_on;
    float lab_op; float ovl_point; float ovl_mask; float ct_lo;
    float ct_hi; float heat; float lev_on; float lev_range;
    float2 lev_size; float2 pad;
};
struct VSIn { float2 p : POSITION; float2 uv : TEXCOORD0; float2 src : TEXCOORD1; };
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; float2 src : TEXCOORD1; };
PSIn vs_main(VSIn i) {
    float2 d = (i.p - center) * zoom;
    if (rot > 0.5) d = -d;
    float2 s = vp.xy + vp.zw * 0.5 + d;
    PSIn o;
    o.pos = float4(s.x / target.x * 2.0 - 1.0, 1.0 - s.y / target.y * 2.0, 0.0, 1.0);
    o.uv = i.uv;
    o.src = i.src;
    return o;
}
Texture2D<float> tb : register(t0);
Texture2D<float> tov : register(t1);
Texture2D<float> tl : register(t2);
Texture2D<float> tlev : register(t3);
SamplerState s_lin : register(s0);
SamplerState s_pt : register(s1);
// The view and the map as an image viewer shows a TIFF (user 2026-10-08: the maps looked "a little blurrier" than
// the best-quality TIF, whose pixels they are). exact (zoom >= 1): the image pixel under the screen pixel, never a
// blend of neighbours -- bilinear had blurred every zoom below 2x (a 1 px checkerboard at 1x kept 18 % of its
// contrast at a fractional pan, at 1.5x 78 % of the screen were in-between colours: scripts/annotator/
// sampling_capture_test.py). Below 1x the trilinear downscale stays: a finer-level 4-tap alternative measured no
// sharper there (stripes at 0.75x / 0.4x: the same contrast).
float view_sample(Texture2D<float> t, float2 uv, float exact) {
    return exact > 0.5 ? t.Sample(s_pt, uv) : t.Sample(s_lin, uv);
}
static const float3 PAGE = float3(243.0, 236.0, 222.0) / 255.0;
static const float3 INK = float3(22.0, 20.0, 18.0) / 255.0;
static const float3 OFF = float3(0.0, 0.0, 0.0);      // off the sheet / no scan / no map: black (the user, 2026-11-02 evening)
float4 ps_main(PSIn i) : SV_Target {
    float b = view_sample(tb, i.uv, base_point);
    float v = saturate(((b * 255.0 - 128.0) * gain + 128.0 + offs) / 255.0);
    float3 c = solo > 0.5 ? (heat > 0.5 ? OFF : PAGE) : float3(v, v, v);
    uint lbits = (uint)(tl.Sample(s_pt, i.uv) * 255.0 + 0.5);
    if (ovl_on > 0.5) {
        // the map's darkness on the linear levels of record (2026-11-02; the PHerc0306B winners' rule, scripts/ink/ink_display.py):
        // from the map's median (ink_lo) to its 99.9th percentile (ink_hi), no threshold -- in either look
        float m = view_sample(tov, i.uv, ovl_point);
        float m0 = m;                                             // as read: 0 = no map there
        // the map levelled (the user, 2026-11-09: "we should just level it"; key G; ann_level.h): the zone's pedestal off in
        // log-odds, sigmoid(logit(q) - e), e the levelling field under this layer pixel (bilinear between cell centres);
        // the darkness below stays on the levels of the map as read, so what the levelling removes shows as removed
        if (lev_on > 0.5 && m0 * 255.0 >= 0.5) {
            float e = tlev.SampleLevel(s_lin, i.src / lev_size, 0.0) * lev_range;   // one level: no gradient in this branch
            float q = clamp(m, 1.0 / 255.0, 254.0 / 255.0);
            m = q / (q + (1.0 - q) * exp(e));
        }
        float d = saturate((m - ink_lo) / max(ink_hi - ink_lo, 1e-6));
        if (heat > 0.5) {
            // the heat look (the default; the user, 2026-11-02 evening: "make it a toggle. (Keep the linearized probability-to-
            // color map, though!)"): the hot colour map over the CT (on black for the map alone), its alpha graded with d
            float a = saturate(1.4 * d) * ovl_op;
            if (ovl_mask > 0.5) a *= saturate(b * 255.0 / 3.0);   // no map where the CT is black: no scan there
            if (m0 * 255.0 < 0.5 || (lbits & 8u)) a = 0.0;        // no map; a bad pixel: out of inference, never shown
            c = c * (1.0 - a) + float3(saturate(3.0 * d), saturate(3.0 * d - 1.0), saturate(3.0 * d - 2.0)) * a;
        } else {
            // black on white (the winners' look): near-black ink over the CT shown faint (cmap 0) or on the plain page (cmap 1,
            // and the map alone); no map, or no scan where 0 means none: black
            bool page = cmap > 0.5 || solo > 0.5;
            float t = saturate((b - ct_lo) / max(ct_hi - ct_lo, 1e-6));
            float3 bg = page ? PAGE : float3(1, 1, 1) * ((205.0 + 40.0 * t) / 255.0);
            if (m0 * 255.0 < 0.5 || (ovl_mask > 0.5 && b * 255.0 < 0.5)) { bg = OFF; d = 0.0; }
            if (lbits & 8u) d = 0.0;                              // a bad pixel: out of inference, never shown
            float a = d * ovl_op;
            c = bg * (1.0 - a) + INK * a;
        }
    }
    if (lab_on > 0.5) {
        uint bits = (uint)(tl.Sample(s_pt, i.uv) * 255.0 + 0.5);
        float4 L = float4(0, 0, 0, 0);
        if (bits & 32u) L = float4(70.0, 235.0, 130.0, 120.0) / 255.0;
        else if (bits & 1u) L = float4(255.0, 40.0, 60.0, 120.0) / 255.0;
        else if (bits & 2u) L = float4(40.0, 210.0, 255.0, 90.0) / 255.0;
        else if (bits & 4u) L = float4(255.0, 220.0, 40.0, 110.0) / 255.0;
        float a = L.a * lab_op;
        c = c * (1.0 - a) + L.rgb * a;
        if (bits & 8u) {                                      // bad pixels: violet hatching over whatever is there
            float st = fmod(floor((i.pos.x + i.pos.y) / 5.0), 2.0);
            float4 H = st < 0.5 ? float4(190.0, 110.0, 255.0, 150.0) / 255.0 : float4(60.0, 20.0, 90.0, 90.0) / 255.0;
            float ha = H.a * max(lab_op, 0.35);
            c = c * (1.0 - ha) + H.rgb * ha;
        } else if (bits & 16u) {                              // suggested (distortion), not yet bad: amber stripes the other way
            float st2 = fmod(floor((i.pos.x - i.pos.y + 8192.0) / 5.0), 2.0);
            float4 S = st2 < 0.5 ? float4(255.0, 170.0, 40.0, 140.0) / 255.0 : float4(90.0, 50.0, 0.0, 60.0) / 255.0;
            float sa = S.a * max(lab_op, 0.35);
            c = c * (1.0 - sa) + S.rgb * sa;
        }
    }
    return float4(c, 1.0);
}
)HLSL";

struct CB {
    float vp[4];
    float center[2], zoom, rot;
    float target[2], gain, offs;
    float solo, base_point, ovl_on, ovl_op;
    float cmap, ink_lo, ink_hi, lab_on;
    float lab_op, ovl_point, ovl_mask, ct_lo;
    float ct_hi, heat, lev_on, lev_range;
    float lev_size[2], pad[2];
};
#endif

/* a corner: its display position, its place in the tile's texture, and its layer pixel (the levelling field's frame) */
struct Vert { float x, y, u, v, sx, sy; };
static const int kMaxTiles = 4096;
struct CanvasQuad { int tile; Vert corners[4]; };
static std::vector<CanvasQuad> canvas_quads(const CanvasView &v,const TileLayer &base)
{
    double xa,ya,xb,yb;
    v.screen_to_display(v.vx,v.vy,xa,ya);
    v.screen_to_display(v.vx+v.vw,v.vy+v.vh,xb,yb);
    double x0=std::min(xa,xb),x1=std::max(xa,xb),y0=std::min(ya,yb),y1=std::max(ya,yb);
    std::vector<CanvasQuad> out;
    auto add=[&](const LayoutPart &part) {
        const auto &src=part.source,&dst=part.destination;
        if(dst.x1<x0||dst.x0>x1||dst.y1<y0||dst.y0>y1)return;
        for(int i=0;i<(int)base.tiles.size();i++) {
            const auto &t=base.tiles[(size_t)i];
            int a=std::max(src.x0,t.x0),b=std::max(src.y0,t.y0),e=std::min(src.x1,t.x0+t.w),f=std::min(src.y1,t.y0+t.h);
            if(a>=e||b>=f)continue;
            Box visible=part.display_box({a,b,e,f});
            if(visible.x1<x0||visible.x0>x1||visible.y1<y0||visible.y0>y1)continue;
            if(out.size()>=kMaxTiles)return;
            CanvasQuad quad;quad.tile=i;
            const int xs[]={a,e,a,e},ys[]={b,b,f,f};
            for(int k=0;k<4;k++) {
                double x=xs[k],y=ys[k];part.to_display(x,y);
                quad.corners[k]={(float)x,(float)y,(float)(xs[k]-t.x0)/t.w,(float)(ys[k]-t.y0)/t.h,(float)xs[k],(float)ys[k]};
            }
            out.push_back(quad);
        }
    };
    if(v.layout.empty())add({{0,0,base.w,base.h},{0,0,base.w,base.h}});
    else for(const auto &p:v.layout.parts)add(p);
    return out;
}
/* the view and the map show exact image pixels from this zoom up (screen px per image px; was 2.0, with bilinear
 * blending neighbours below it); 0.999 so a zoom that lands a rounding error under 1 still counts as 100 % */
static const double kExactZoom = 0.999;

#ifdef _WIN32
bool Canvas::init(Gpu &g, std::string &err)
{
    ID3DBlob *vsb = nullptr, *psb = nullptr, *msg = nullptr;
    HRESULT hr = D3DCompile(kShader, std::strlen(kShader), "canvas", nullptr, nullptr, "vs_main", "vs_4_0", 0, 0, &vsb, &msg);
    if (FAILED(hr)) { err = msg ? (const char *)msg->GetBufferPointer() : "vertex shader"; rel(msg); return false; }
    hr = D3DCompile(kShader, std::strlen(kShader), "canvas", nullptr, nullptr, "ps_main", "ps_4_0", 0, 0, &psb, &msg);
    if (FAILED(hr)) { err = msg ? (const char *)msg->GetBufferPointer() : "pixel shader"; rel(msg); rel(vsb); return false; }
    ID3D11Device *d = g.device();
    d->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs_);
    d->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps_);
    D3D11_INPUT_ELEMENT_DESC il[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 1, DXGI_FORMAT_R32G32_FLOAT, 0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    d->CreateInputLayout(il, 3, vsb->GetBufferPointer(), vsb->GetBufferSize(), &layout_);
    rel(vsb);
    rel(psb);
    D3D11_BUFFER_DESC bd;
    std::memset(&bd, 0, sizeof bd);
    bd.ByteWidth = (UINT)(sizeof(Vert) * 6 * kMaxTiles);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    d->CreateBuffer(&bd, nullptr, &vb_);
    bd.ByteWidth = (UINT)((sizeof(CB) + 15) / 16 * 16);  /* dynamic: written with Map, never UpdateSubresource */
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    d->CreateBuffer(&bd, nullptr, &cb_);
    D3D11_SAMPLER_DESC sd;
    std::memset(&sd, 0, sizeof sd);
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxAnisotropy = 1;
    sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    d->CreateSamplerState(&sd, &lin_);
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    d->CreateSamplerState(&sd, &pt_);
    D3D11_RASTERIZER_DESC rd;
    std::memset(&rd, 0, sizeof rd);
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.ScissorEnable = TRUE;
    rd.DepthClipEnable = TRUE;
    d->CreateRasterizerState(&rd, &rs_);
    D3D11_BLEND_DESC bl;
    std::memset(&bl, 0, sizeof bl);
    bl.RenderTarget[0].BlendEnable = FALSE;
    bl.RenderTarget[0].SrcBlend = bl.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    bl.RenderTarget[0].DestBlend = bl.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    bl.RenderTarget[0].BlendOp = bl.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bl.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    d->CreateBlendState(&bl, &bs_);
    D3D11_DEPTH_STENCIL_DESC dd;
    std::memset(&dd, 0, sizeof dd);
    dd.DepthEnable = FALSE;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    dd.DepthFunc = D3D11_COMPARISON_ALWAYS;
    dd.StencilEnable = FALSE;
    dd.FrontFace.StencilFailOp = dd.FrontFace.StencilDepthFailOp = dd.FrontFace.StencilPassOp = D3D11_STENCIL_OP_KEEP;
    dd.FrontFace.StencilFunc = D3D11_COMPARISON_ALWAYS;
    dd.BackFace = dd.FrontFace;
    d->CreateDepthStencilState(&dd, &ds_);
    D3D11_TEXTURE2D_DESC td;
    std::memset(&td, 0, sizeof td);
    td.Width = td.Height = 1;
    td.MipLevels = td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    uint8_t zero = 0;
    D3D11_SUBRESOURCE_DATA init = {&zero, 1, 0};
    d->CreateTexture2D(&td, &init, &zero_tex_);
    if (zero_tex_) d->CreateShaderResourceView(zero_tex_, nullptr, &zero_srv_);
    if (!vs_ || !ps_ || !layout_ || !vb_ || !cb_ || !lin_ || !pt_ || !rs_ || !bs_ || !ds_ || !zero_srv_) { err = "canvas resources"; return false; }
    return true;
}

void Canvas::shutdown()
{
    rel(zero_srv_); rel(zero_tex_); rel(ds_); rel(bs_); rel(rs_); rel(pt_); rel(lin_); rel(cb_); rel(vb_); rel(layout_); rel(ps_); rel(vs_);
}

void Canvas::draw(Gpu &g, const CanvasView &v, const CanvasLook &look, const TileLayer &base, const TileLayer *overlay,
                  const TileLayer *labels, const FieldTexture *level)
{
    if (!base.ready()) return;
    ID3D11DeviceContext *c = g.context();
    const auto vis=canvas_quads(v,base);
    if (vis.empty()) return;
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(c->Map(vb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return;
    Vert *q = (Vert *)m.pData;
    for (const auto &p : vis) {
        for(int k:{0,1,2,1,3,2}) *q++=p.corners[k];
    }
    c->Unmap(vb_, 0);
    CB cb;
    std::memset(&cb, 0, sizeof cb);
    cb.vp[0] = v.vx; cb.vp[1] = v.vy; cb.vp[2] = v.vw; cb.vp[3] = v.vh;
    cb.center[0] = (float)v.cx; cb.center[1] = (float)v.cy;
    cb.zoom = (float)v.zoom;
    cb.rot = v.rot180 ? 1.0f : 0.0f;
    cb.target[0] = (float)g.width(); cb.target[1] = (float)g.height();
    cb.gain = look.gain; cb.offs = look.offset;
    cb.solo = look.solo ? 1.0f : 0.0f;
    cb.base_point = v.zoom >= kExactZoom ? 1.0f : 0.0f;
    bool ovl = look.overlay && overlay && overlay->ready() && overlay->tiles.size() == base.tiles.size();
    cb.ovl_on = ovl ? 1.0f : 0.0f;
    cb.ovl_op = look.overlay_opacity;
    cb.cmap = (float)look.cmap;
    cb.ink_lo = look.ink_lo; cb.ink_hi = look.ink_hi;
    cb.ct_lo = look.ct_lo; cb.ct_hi = look.ct_hi;
    cb.heat = look.heat ? 1.0f : 0.0f;
    /* the map levelled: only with its field (a map still loading, or one without a sheet pixel, is drawn as read) */
    bool lev = ovl && look.level && level && level->ready() && level->ext_w > 0 && level->ext_h > 0;
    cb.lev_on = lev ? 1.0f : 0.0f;
    cb.lev_range = lev ? level->range : 1.0f;
    cb.lev_size[0] = lev ? level->ext_w : 1.0f; cb.lev_size[1] = lev ? level->ext_h : 1.0f;
    /* the label layer is bound whenever it is ready: its bad-pixel bit keeps the map off bad pixels even with the labels'
       colours hidden ("out of inference, never shown"; 2026-11-02: hiding the labels showed the map there again) */
    bool lab_tex = labels && labels->ready() && labels->tiles.size() == base.tiles.size();
    bool lab = look.labels && lab_tex;
    cb.lab_on = lab ? 1.0f : 0.0f;
    cb.lab_op = look.label_opacity;
    cb.ovl_point = v.zoom >= kExactZoom ? 1.0f : 0.0f;
    cb.ovl_mask = look.ovl_mask ? 1.0f : 0.0f;
    D3D11_MAPPED_SUBRESOURCE cm;
    if (FAILED(c->Map(cb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &cm))) return;
    std::memcpy(cm.pData, &cb, sizeof cb);
    c->Unmap(cb_, 0);
    UINT stride = sizeof(Vert), off = 0;
    c->IASetVertexBuffers(0, 1, &vb_, &stride, &off);
    c->IASetInputLayout(layout_);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(vs_, nullptr, 0);
    c->VSSetConstantBuffers(0, 1, &cb_);
    c->PSSetShader(ps_, nullptr, 0);
    c->PSSetConstantBuffers(0, 1, &cb_);
    ID3D11SamplerState *ss[2] = {lin_, pt_};
    c->PSSetSamplers(0, 2, ss);
    c->RSSetState(rs_);
    D3D11_RECT sc = {(LONG)v.vx, (LONG)v.vy, (LONG)(v.vx + v.vw), (LONG)(v.vy + v.vh)};
    c->RSSetScissorRects(1, &sc);
    float bf[4] = {0, 0, 0, 0};
    c->OMSetBlendState(bs_, bf, 0xffffffff);
    c->OMSetDepthStencilState(ds_, 0);
    for (size_t k = 0; k < vis.size(); k++) {
        int i = vis[k].tile;
        ID3D11ShaderResourceView *srv[4] = {base.tiles[(size_t)i].srv, ovl ? overlay->tiles[(size_t)i].srv : zero_srv_,
                                            lab_tex ? labels->tiles[(size_t)i].srv : zero_srv_, lev ? level->srv_ : zero_srv_};
        c->PSSetShaderResources(0, 4, srv);
        c->Draw(6, (UINT)(k * 6));
    }
    ID3D11ShaderResourceView *none[4] = {nullptr, nullptr, nullptr, nullptr};
    c->PSSetShaderResources(0, 4, none);
}
#endif  /* _WIN32: Direct3D 11 */

#ifndef _WIN32
/* ==================================================================================================================
 * OpenGL 3.3 core (Linux; the toolchain port, 2026-10-13). The same canvas as the Direct3D 11 one above: the same
 * tiles and mips, the same shader (translated from HLSL, line for line), the same samplers (exact image pixels from
 * 100 % up, trilinear below), the same scissor. The context is the window's (ann_glfw.cpp makes it current on the UI
 * thread); every call here happens on that thread, as the D3D immediate context's do. The GL entry points come from
 * glfwGetProcAddress; this file includes no GL header, so its names cannot clash with one. A build without GLFW
 * (ANN_HEADLESS, the linux-headless preset) keeps the GUI tools' selftests and command-line modes: init refuses. */

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef float GLfloat;
typedef unsigned char GLubyte;
typedef unsigned int GLbitfield;
typedef unsigned char GLboolean;
typedef char GLchar;
typedef std::ptrdiff_t GLsizeiptr;
typedef std::ptrdiff_t GLintptr;

enum : GLenum {
    GL_NO_ERROR = 0, GL_TRIANGLES = 0x0004, GL_FRONT = 0x0404, GL_BACK = 0x0405, GL_OUT_OF_MEMORY = 0x0505,
    GL_CULL_FACE = 0x0B44, GL_DEPTH_TEST = 0x0B71, GL_STENCIL_TEST = 0x0B90, GL_BLEND = 0x0BE2, GL_SCISSOR_TEST = 0x0C11,
    GL_UNPACK_ROW_LENGTH = 0x0CF2, GL_UNPACK_SKIP_ROWS = 0x0CF3, GL_UNPACK_SKIP_PIXELS = 0x0CF4, GL_UNPACK_ALIGNMENT = 0x0CF5,
    GL_PACK_ROW_LENGTH = 0x0D02, GL_PACK_SKIP_ROWS = 0x0D03, GL_PACK_SKIP_PIXELS = 0x0D04, GL_PACK_ALIGNMENT = 0x0D05,
    GL_MAX_TEXTURE_SIZE = 0x0D33, GL_TEXTURE_2D = 0x0DE1, GL_UNSIGNED_BYTE = 0x1401, GL_UNSIGNED_SHORT = 0x1403, GL_FLOAT = 0x1406,
    GL_RED = 0x1903, GL_R16 = 0x822A,
    GL_RGB = 0x1907, GL_RGBA = 0x1908, GL_VENDOR = 0x1F00, GL_RENDERER = 0x1F01, GL_VERSION = 0x1F02, GL_NEAREST = 0x2600,
    GL_LINEAR = 0x2601, GL_NEAREST_MIPMAP_NEAREST = 0x2700, GL_LINEAR_MIPMAP_LINEAR = 0x2703, GL_TEXTURE_MAG_FILTER = 0x2800,
    GL_TEXTURE_MIN_FILTER = 0x2801, GL_TEXTURE_WRAP_S = 0x2802, GL_TEXTURE_WRAP_T = 0x2803, GL_RGBA8 = 0x8058,
    GL_CLAMP_TO_EDGE = 0x812F, GL_TEXTURE_BASE_LEVEL = 0x813C, GL_TEXTURE_MAX_LEVEL = 0x813D, GL_R8 = 0x8229,
    GL_TEXTURE0 = 0x84C0, GL_ARRAY_BUFFER = 0x8892, GL_STREAM_DRAW = 0x88E0, GL_FRAGMENT_SHADER = 0x8B30,
    GL_VERTEX_SHADER = 0x8B31, GL_COMPILE_STATUS = 0x8B81, GL_LINK_STATUS = 0x8B82, GL_INFO_LOG_LENGTH = 0x8B84,
    GL_FRAMEBUFFER = 0x8D40, GL_FRAMEBUFFER_SRGB = 0x8DB9,
    GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX = 0x9047
};
static const GLbitfield GL_COLOR_BUFFER_BIT = 0x00004000;

/* the entry points this canvas uses: X(return type, name, parameters) */
#define ANN_GL_FUNCS(X)                                                                                              \
    X(void, glActiveTexture, (GLenum))                                                                              \
    X(void, glAttachShader, (GLuint, GLuint))                                                                       \
    X(void, glBindBuffer, (GLenum, GLuint))                                                                         \
    X(void, glBindFramebuffer, (GLenum, GLuint))                                                                    \
    X(void, glBindSampler, (GLuint, GLuint))                                                                        \
    X(void, glBindTexture, (GLenum, GLuint))                                                                        \
    X(void, glBindVertexArray, (GLuint))                                                                            \
    X(void, glBufferData, (GLenum, GLsizeiptr, const void *, GLenum))                                               \
    X(void, glBufferSubData, (GLenum, GLintptr, GLsizeiptr, const void *))                                          \
    X(void, glClear, (GLbitfield))                                                                                  \
    X(void, glClearColor, (GLfloat, GLfloat, GLfloat, GLfloat))                                                     \
    X(void, glCompileShader, (GLuint))                                                                              \
    X(GLuint, glCreateProgram, (void))                                                                              \
    X(GLuint, glCreateShader, (GLenum))                                                                             \
    X(void, glDeleteBuffers, (GLsizei, const GLuint *))                                                             \
    X(void, glDeleteProgram, (GLuint))                                                                              \
    X(void, glDeleteSamplers, (GLsizei, const GLuint *))                                                            \
    X(void, glDeleteShader, (GLuint))                                                                               \
    X(void, glDeleteTextures, (GLsizei, const GLuint *))                                                            \
    X(void, glDeleteVertexArrays, (GLsizei, const GLuint *))                                                        \
    X(void, glDisable, (GLenum))                                                                                    \
    X(void, glDrawArrays, (GLenum, GLint, GLsizei))                                                                 \
    X(void, glEnable, (GLenum))                                                                                     \
    X(void, glEnableVertexAttribArray, (GLuint))                                                                    \
    X(void, glGenBuffers, (GLsizei, GLuint *))                                                                      \
    X(void, glGenSamplers, (GLsizei, GLuint *))                                                                     \
    X(void, glGenTextures, (GLsizei, GLuint *))                                                                     \
    X(void, glGenVertexArrays, (GLsizei, GLuint *))                                                                 \
    X(void, glGenerateMipmap, (GLenum))                                                                             \
    X(GLenum, glGetError, (void))                                                                                   \
    X(void, glGetIntegerv, (GLenum, GLint *))                                                                       \
    X(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *))                                            \
    X(void, glGetProgramiv, (GLuint, GLenum, GLint *))                                                              \
    X(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *))                                             \
    X(void, glGetShaderiv, (GLuint, GLenum, GLint *))                                                               \
    X(const GLubyte *, glGetString, (GLenum))                                                                       \
    X(GLint, glGetUniformLocation, (GLuint, const GLchar *))                                                        \
    X(void, glLinkProgram, (GLuint))                                                                                \
    X(void, glPixelStorei, (GLenum, GLint))                                                                         \
    X(void, glReadBuffer, (GLenum))                                                                                 \
    X(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *))                                 \
    X(void, glSamplerParameteri, (GLuint, GLenum, GLint))                                                           \
    X(void, glScissor, (GLint, GLint, GLsizei, GLsizei))                                                            \
    X(void, glShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *))                                \
    X(void, glTexImage2D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *))            \
    X(void, glTexParameteri, (GLenum, GLenum, GLint))                                                               \
    X(void, glTexSubImage2D, (GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *))         \
    X(void, glUniform1f, (GLint, GLfloat))                                                                          \
    X(void, glUniform1i, (GLint, GLint))                                                                            \
    X(void, glUniform2f, (GLint, GLfloat, GLfloat))                                                                 \
    X(void, glUniform4f, (GLint, GLfloat, GLfloat, GLfloat, GLfloat))                                               \
    X(void, glUseProgram, (GLuint))                                                                                 \
    X(void, glVertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void *))                       \
    X(void, glViewport, (GLint, GLint, GLsizei, GLsizei))

#define ANN_GL_DECLARE(ret, name, params) typedef ret (*Pfn_##name) params; [[maybe_unused]] static Pfn_##name name = nullptr;
ANN_GL_FUNCS(ANN_GL_DECLARE)
#undef ANN_GL_DECLARE

#ifndef ANN_HEADLESS
extern "C" {
typedef void (*AnnGlProc)(void);
AnnGlProc glfwGetProcAddress(const char *procname);           /* GLFW's: the context current on this thread */
void glfwSwapBuffers(GLFWwindow *window);
}

static bool gl_load(std::string &err)
{
    static bool loaded = false;
    if (loaded) return true;
#define ANN_GL_LOAD(ret, name, params)                                                                               \
    name = (Pfn_##name)glfwGetProcAddress(#name);                                                                   \
    if (!name) { err = "OpenGL 3.3: no " #name " (is a 3.3 core context current?)"; return false; }
    ANN_GL_FUNCS(ANN_GL_LOAD)
#undef ANN_GL_LOAD
    loaded = true;
    return true;
}
#endif

std::vector<std::string> gpu_adapter_names()
{
    return {};                                            /* OpenGL draws on the card its context was made on */
}

bool Gpu::init(NativeWindow window, std::string &err, const std::string &prefer)
{
    fell_back = false;
#ifdef ANN_HEADLESS
    (void)window;
    (void)prefer;
    err = "this build has no display (built without GLFW: the linux-headless preset)";
    return false;
#else
    win_ = window;
    if (!window) { err = "no window"; return false; }
    if (!gl_load(err)) return false;
    const char *r = (const char *)glGetString(GL_RENDERER), *ver = (const char *)glGetString(GL_VERSION);
    adapter_name = std::string(r ? r : "an OpenGL renderer") + (ver ? std::string(" (OpenGL ") + ver + ")" : std::string());
    GLint kb = 0;
    glGetIntegerv(GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX, &kb);    /* NVIDIA's; elsewhere an error, cleared here */
    if (glGetError() == GL_NO_ERROR && kb > 0) adapter_vram = (size_t)kb * 1024;
    while (glGetError() != GL_NO_ERROR) {}
    if (!prefer.empty() && !icontains(adapter_name, prefer)) fell_back = true;
    GLint maxtex = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxtex);
    if (maxtex < TileLayer::T) {
        err = "OpenGL: the largest texture here is " + std::to_string(maxtex) + " px; the canvas needs " + std::to_string(TileLayer::T);
        return false;
    }
    glDisable(GL_FRAMEBUFFER_SRGB);                       /* the D3D target is UNORM: colours written as they are */
    return true;
#endif
}

void Gpu::resize(int w, int h, float scale)
{
    if (w <= 0 || h <= 0) return;
    w_ = w;
    h_ = h;
    scale_ = scale > 0 ? scale : 1.0f;
}

void Gpu::shutdown()
{
    win_ = nullptr;
}

void Gpu::begin_frame(float r, float g, float b)
{
    if (!glClear) return;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, w_, h_);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(r, g, b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

void Gpu::present(bool vsync)
{
    (void)vsync;                                          /* the swap interval is the window's (ann_glfw.cpp) */
#ifndef ANN_HEADLESS
    if (win_) glfwSwapBuffers(win_);
#endif
}

/* the frame in `buffer` (GL_BACK: drawn so far; GL_FRONT: last presented) as an RGB PNG, rows top first */
static bool read_buffer_png(GLenum buffer, int w, int h, const std::string &path, std::string &err)
{
    if (!glReadPixels || w <= 0 || h <= 0) { err = "no frame"; return false; }
    std::vector<uint8_t> up((size_t)w * h * 3), rgb((size_t)w * h * 3);
    glReadBuffer(buffer);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, up.data());
    glReadBuffer(GL_BACK);
    if (glGetError() != GL_NO_ERROR) { err = "glReadPixels failed"; return false; }
    for (int y = 0; y < h; y++) std::memcpy(&rgb[(size_t)y * w * 3], &up[(size_t)(h - 1 - y) * w * 3], (size_t)w * 3);
    return png_write_rgb(path, rgb.data(), w, h, err);
}

bool Gpu::save_png(const std::string &path, std::string &err)
{
    return read_buffer_png(GL_BACK, w_, h_, path, err);
}

bool Gpu::save_window_png(NativeWindow window, const std::string &path, std::string &err)
{
    (void)window;
    return read_buffer_png(GL_FRONT, w_, h_, path, err);
}

/* ---- tiles ---------------------------------------------------------------------- */

bool TileLayer::create(Gpu &g, int ww, int hh, Kind k, std::string &err)
{
    (void)g;
    release();
    w = ww;
    h = hh;
    kind = k;
    ++g_content_version;
    tiles_x = (w + T - 1) / T;
    tiles_y = (h + T - 1) / T;
    while (glGetError() != GL_NO_ERROR) {}
    /* every level zeroed, as a D3D default texture is: a tile shows black until its rows arrive */
    std::vector<uint8_t> zeros((size_t)std::min(T, w) * (size_t)std::min(T, h));
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int ty = 0; ty < tiles_y; ty++)
        for (int tx = 0; tx < tiles_x; tx++) {
            Tile t;
            t.x0 = tx * T;
            t.y0 = ty * T;
            t.w = std::min(T, w - t.x0);
            t.h = std::min(T, h - t.y0);
            t.levels = full_levels(t.w, t.h);
            glGenTextures(1, &t.tex);
            glBindTexture(GL_TEXTURE_2D, t.tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, t.levels - 1);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            for (int L = 0; L < t.levels; L++)
                glTexImage2D(GL_TEXTURE_2D, L, (GLint)GL_R8, std::max(1, t.w >> L), std::max(1, t.h >> L), 0, GL_RED, GL_UNSIGNED_BYTE,
                             zeros.data());
            tiles.push_back(t);
            if (glGetError() != GL_NO_ERROR) {
                release();
                err = "out of GPU memory for a " + std::to_string(ww) + " x " + std::to_string(hh) + " layer";
                return false;
            }
        }
    glBindTexture(GL_TEXTURE_2D, 0);
    return true;
}

void TileLayer::release()
{
    if (!tiles.empty()) ++g_content_version;
    for (Tile &t : tiles)
        if (t.tex && glDeleteTextures) glDeleteTextures(1, &t.tex);
    tiles.clear();
    w = h = tiles_x = tiles_y = 0;
}

void TileLayer::upload_rows(Gpu &g, const uint8_t *src, int y0, int y1)
{
    (void)g;
    UploadTimer timer;
    y0 = std::max(0, y0);
    y1 = std::min(h, y1);
    if (y1 <= y0 || tiles.empty()) return;
    ++g_content_version;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, w);              /* the whole image's pitch */
    for (int ty = y0 / T; ty <= (y1 - 1) / T; ty++)
        for (int tx = 0; tx < tiles_x; tx++) {
            Tile &t = tiles[(size_t)ty * tiles_x + tx];
            int a = std::max(y0, t.y0), b = std::min(y1, t.y0 + t.h);
            if (b <= a) continue;
            glBindTexture(GL_TEXTURE_2D, t.tex);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, a - t.y0, t.w, b - a, GL_RED, GL_UNSIGNED_BYTE, src + (size_t)(a - y0) * w + t.x0);
            t.dirty = true;
        }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void TileLayer::finish_uploads(Gpu &g)
{
    (void)g;
    UploadTimer timer;
    if (kind != VALUE) return;
    for (Tile &t : tiles)
        if (t.dirty) {
            glBindTexture(GL_TEXTURE_2D, t.tex);
            glGenerateMipmap(GL_TEXTURE_2D);
            t.dirty = false;
        }
    glBindTexture(GL_TEXTURE_2D, 0);
}

void TileLayer::upload_box(Gpu &g, const std::vector<std::vector<uint8_t>> &levels, int x0, int y0, int x1, int y1)
{
    (void)g;
    UploadTimer timer;
    if (tiles.empty()) return;
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
    if (x1 <= x0 || y1 <= y0) return;
    ++g_content_version;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int L = 0; L < (int)levels.size(); L++) {
        int lw = (w + (1 << L) - 1) >> L, lh = (h + (1 << L) - 1) >> L;
        int lx0 = x0 >> L, ly0 = y0 >> L, lx1 = std::min(lw, (x1 + (1 << L) - 1) >> L), ly1 = std::min(lh, (y1 + (1 << L) - 1) >> L);
        bool any = false;
        glPixelStorei(GL_UNPACK_ROW_LENGTH, lw);
        for (Tile &t : tiles) {
            if (L >= t.levels) continue;
            any = true;
            int tox = t.x0 >> L, toy = t.y0 >> L, tw = std::max(1, t.w >> L), th = std::max(1, t.h >> L);
            int ix0 = std::max(lx0, tox), iy0 = std::max(ly0, toy), ix1 = std::min(lx1, tox + tw), iy1 = std::min(ly1, toy + th);
            if (ix1 <= ix0 || iy1 <= iy0) continue;
            glBindTexture(GL_TEXTURE_2D, t.tex);
            glTexSubImage2D(GL_TEXTURE_2D, L, ix0 - tox, iy0 - toy, ix1 - ix0, iy1 - iy0, GL_RED, GL_UNSIGNED_BYTE,
                            &levels[(size_t)L][(size_t)iy0 * lw + ix0]);
        }
        if (!any) break;
    }
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

/* ---- the cross-sections' images ---------------------------------------------------- */

bool RgbaTexture::set(Gpu &g, const uint8_t *rgba, int ww, int hh)
{
    ++g_content_version;
    (void)g;
    if (!glGenTextures || ww <= 0 || hh <= 0) return false;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (ww != w || hh != h) {                             /* made again only when the size changes, as before */
        release();
        glGenTextures(1, &tex_);
        glBindTexture(GL_TEXTURE_2D, tex_);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);   /* as ImGui's D3D sampler */
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, (GLint)GL_RGBA8, ww, hh, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        w = ww;
        h = hh;
    } else if (tex_) {
        glBindTexture(GL_TEXTURE_2D, tex_);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, ww, hh, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex_ != 0;
}

void RgbaTexture::release()
{
    if (ready()) ++g_content_version;
    if (tex_ && glDeleteTextures) glDeleteTextures(1, &tex_);
    tex_ = 0;
    w = h = 0;
}

bool RgbaTexture::ready() const { return tex_ != 0; }
uint64_t RgbaTexture::imgui_id() const { return (uint64_t)tex_; }

/* ---- a field over a layer (the levelling's excess) ----------------------------------- */

bool FieldTexture::set(Gpu &g, const uint16_t *texels, int ww, int hh, float ew, float eh, float rng)
{
    (void)g;
    release();
    ++g_content_version;
    if (!glGenTextures || !texels || ww <= 0 || hh <= 0) return false;
    GLint most = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &most);
    if (ww > most || hh > most) return false;
    UploadTimer timer;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
    glGenTextures(1, &tex_);
    glBindTexture(GL_TEXTURE_2D, tex_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);   /* one level: complete under the canvas's trilinear sampler too */
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)GL_R16, ww, hh, 0, GL_RED, GL_UNSIGNED_SHORT, texels);
    glBindTexture(GL_TEXTURE_2D, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (glGetError() != GL_NO_ERROR) { glDeleteTextures(1, &tex_); tex_ = 0; return false; }
    w = ww; h = hh; ext_w = ew; ext_h = eh; range = rng;
    return true;
}

void FieldTexture::release()
{
    if (ready()) ++g_content_version;
    if (tex_ && glDeleteTextures) glDeleteTextures(1, &tex_);
    tex_ = 0;
    w = h = 0;
    ext_w = ext_h = 0;
}

bool FieldTexture::ready() const { return tex_ != 0; }

/* ---- the canvas ------------------------------------------------------------------ */

static const char *kVertexGlsl = R"GLSL(#version 330 core
layout(location = 0) in vec2 p;
layout(location = 1) in vec2 uv_in;
layout(location = 2) in vec2 src_in;
uniform vec4 vp;            // canvas x, y, w, h (window px)
uniform vec2 center;
uniform float zoom;
uniform float rot;
uniform vec2 target;
out vec2 uv;
out vec2 src;               // the layer pixel (the levelling field's frame)
void main() {
    vec2 d = (p - center) * zoom;
    if (rot > 0.5) d = -d;
    vec2 s = vp.xy + vp.zw * 0.5 + d;
    gl_Position = vec4(s.x / target.x * 2.0 - 1.0, 1.0 - s.y / target.y * 2.0, 0.0, 1.0);
    uv = uv_in;
    src = src_in;
}
)GLSL";

/* the D3D pixel shader, line for line. A texture is bound twice, with the exact (point) sampler and the trilinear one,
 * since an OpenGL sampler belongs to a unit and HLSL picks one per sample. gl_FragCoord with origin_upper_left is
 * SV_Position: the hatching keeps its phase. */
static const char *kFragmentGlsl = R"GLSL(#version 330 core
layout(origin_upper_left) in vec4 gl_FragCoord;
in vec2 uv;
in vec2 src;
out vec4 frag;
uniform sampler2D tb_lin, tb_pt, tov_lin, tov_pt, tl_pt, tlev;
uniform float gain, offs, solo, base_point, ovl_on, ovl_op, cmap, ink_lo, ink_hi, ct_lo, ct_hi, heat, lab_on, lab_op, ovl_point,
              ovl_mask, lev_on, lev_range;
uniform vec2 lev_size;
float sat(float x) { return clamp(x, 0.0, 1.0); }
const vec3 PAGE = vec3(243.0, 236.0, 222.0) / 255.0;
const vec3 INK = vec3(22.0, 20.0, 18.0) / 255.0;
const vec3 OFF = vec3(0.0, 0.0, 0.0);                  // off the sheet / no scan / no map: black (the user, 2026-11-02 evening)
void main() {
    float b = base_point > 0.5 ? texture(tb_pt, uv).r : texture(tb_lin, uv).r;
    float v = sat(((b * 255.0 - 128.0) * gain + 128.0 + offs) / 255.0);
    vec3 c = solo > 0.5 ? (heat > 0.5 ? OFF : PAGE) : vec3(v, v, v);
    uint lbits = uint(texture(tl_pt, uv).r * 255.0 + 0.5);
    if (ovl_on > 0.5) {
        // the map's darkness on the linear levels of record, in the heat look or black on white (the D3D shader's, line for line)
        float m = ovl_point > 0.5 ? texture(tov_pt, uv).r : texture(tov_lin, uv).r;
        float m0 = m;                                             // as read: 0 = no map there
        // the map levelled (key G; ann_level.h): the zone's pedestal off in log-odds, at the levels of the map as read
        if (lev_on > 0.5 && m0 * 255.0 >= 0.5) {
            float e = textureLod(tlev, src / lev_size, 0.0).r * lev_range;   // one level: no gradient in this branch
            float q = clamp(m, 1.0 / 255.0, 254.0 / 255.0);
            m = q / (q + (1.0 - q) * exp(e));
        }
        float d = sat((m - ink_lo) / max(ink_hi - ink_lo, 1e-6));
        if (heat > 0.5) {
            float a = sat(1.4 * d) * ovl_op;
            if (ovl_mask > 0.5) a *= sat(b * 255.0 / 3.0);   // no map where the CT is black: no scan there
            if (m0 * 255.0 < 0.5 || (lbits & 8u) != 0u) a = 0.0;  // no map; a bad pixel: out of inference, never shown
            c = c * (1.0 - a) + vec3(sat(3.0 * d), sat(3.0 * d - 1.0), sat(3.0 * d - 2.0)) * a;
        } else {
            bool page = cmap > 0.5 || solo > 0.5;
            float t = sat((b - ct_lo) / max(ct_hi - ct_lo, 1e-6));
            vec3 bg = page ? PAGE : vec3(1.0) * ((205.0 + 40.0 * t) / 255.0);
            if (m0 * 255.0 < 0.5 || (ovl_mask > 0.5 && b * 255.0 < 0.5)) { bg = OFF; d = 0.0; }
            if ((lbits & 8u) != 0u) d = 0.0;               // a bad pixel: out of inference, never shown
            float a = d * ovl_op;
            c = bg * (1.0 - a) + INK * a;
        }
    }
    if (lab_on > 0.5) {
        uint bits = uint(texture(tl_pt, uv).r * 255.0 + 0.5);
        vec4 L = vec4(0.0, 0.0, 0.0, 0.0);
        if ((bits & 32u) != 0u) L = vec4(70.0, 235.0, 130.0, 120.0) / 255.0;
        else if ((bits & 1u) != 0u) L = vec4(255.0, 40.0, 60.0, 120.0) / 255.0;
        else if ((bits & 2u) != 0u) L = vec4(40.0, 210.0, 255.0, 90.0) / 255.0;
        else if ((bits & 4u) != 0u) L = vec4(255.0, 220.0, 40.0, 110.0) / 255.0;
        float a = L.a * lab_op;
        c = c * (1.0 - a) + L.rgb * a;
        if ((bits & 8u) != 0u) {                           // bad pixels: violet hatching over whatever is there
            float st = mod(floor((gl_FragCoord.x + gl_FragCoord.y) / 5.0), 2.0);
            vec4 H = st < 0.5 ? vec4(190.0, 110.0, 255.0, 150.0) / 255.0 : vec4(60.0, 20.0, 90.0, 90.0) / 255.0;
            float ha = H.a * max(lab_op, 0.35);
            c = c * (1.0 - ha) + H.rgb * ha;
        } else if ((bits & 16u) != 0u) {                   // suggested (distortion), not yet bad: amber stripes the other way
            float st2 = mod(floor((gl_FragCoord.x - gl_FragCoord.y + 8192.0) / 5.0), 2.0);
            vec4 S = st2 < 0.5 ? vec4(255.0, 170.0, 40.0, 140.0) / 255.0 : vec4(90.0, 50.0, 0.0, 60.0) / 255.0;
            float sa = S.a * max(lab_op, 0.35);
            c = c * (1.0 - sa) + S.rgb * sa;
        }
    }
    frag = vec4(c, 1.0);
}
)GLSL";

/* the uniforms, in loc_[] order */
static const char *kUniforms[] = {"vp", "center", "zoom", "rot", "target", "gain", "offs", "solo", "base_point", "ovl_on", "ovl_op",
                                  "cmap", "ink_lo", "ink_hi", "ct_lo", "ct_hi", "heat", "lab_on", "lab_op", "ovl_point",
                                  "ovl_mask", "tb_lin", "tb_pt", "tov_lin", "tov_pt", "tl_pt", "lev_on", "lev_range", "lev_size", "tlev"};
enum { U_VP, U_CENTER, U_ZOOM, U_ROT, U_TARGET, U_GAIN, U_OFFS, U_SOLO, U_BASE_POINT, U_OVL_ON, U_OVL_OP, U_CMAP, U_INK_LO, U_INK_HI,
       U_CT_LO, U_CT_HI, U_HEAT, U_LAB_ON, U_LAB_OP, U_OVL_POINT, U_OVL_MASK, U_TB_LIN, U_TB_PT, U_TOV_LIN, U_TOV_PT, U_TL_PT,
       U_LEV_ON, U_LEV_RANGE, U_LEV_SIZE, U_TLEV, U_COUNT };
static_assert(U_COUNT <= 32, "Canvas::loc_ holds 32 uniform locations");

static GLuint compile(GLenum kind, const char *src, std::string &err)
{
    GLuint s = glCreateShader(kind);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint n = 0;
        glGetShaderiv(s, GL_INFO_LOG_LENGTH, &n);
        std::string log((size_t)std::max(1, n), '\0');
        glGetShaderInfoLog(s, n, nullptr, &log[0]);
        err = std::string(kind == GL_VERTEX_SHADER ? "vertex" : "fragment") + " shader: " + log;
        glDeleteShader(s);
        return 0;
    }
    return s;
}

bool Canvas::init(Gpu &g, std::string &err)
{
    (void)g;
    if (!glCreateShader) { err = "OpenGL is not loaded"; return false; }
    GLuint vs = compile(GL_VERTEX_SHADER, kVertexGlsl, err);
    if (!vs) return false;
    GLuint fs = compile(GL_FRAGMENT_SHADER, kFragmentGlsl, err);
    if (!fs) { glDeleteShader(vs); return false; }
    prog_ = glCreateProgram();
    glAttachShader(prog_, vs);
    glAttachShader(prog_, fs);
    glLinkProgram(prog_);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog_, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint n = 0;
        glGetProgramiv(prog_, GL_INFO_LOG_LENGTH, &n);
        std::string log((size_t)std::max(1, n), '\0');
        glGetProgramInfoLog(prog_, n, nullptr, &log[0]);
        err = "canvas program: " + log;
        return false;
    }
    static_assert(U_COUNT <= (int)(sizeof loc_ / sizeof loc_[0]), "loc_ holds every uniform");
    for (int i = 0; i < U_COUNT; i++) loc_[i] = glGetUniformLocation(prog_, kUniforms[i]);
    glUseProgram(prog_);
    glUniform1i(loc_[U_TB_LIN], 0);                       /* units: base x2, overlay x2, labels */
    glUniform1i(loc_[U_TB_PT], 1);
    glUniform1i(loc_[U_TOV_LIN], 2);
    glUniform1i(loc_[U_TOV_PT], 3);
    glUniform1i(loc_[U_TL_PT], 4);
    glUniform1i(loc_[U_TLEV], 5);                         /* the levelling field */
    glUseProgram(0);
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(sizeof(Vert) * 6 * kMaxTiles), nullptr, GL_STREAM_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, (GLsizei)sizeof(Vert), (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, 0, (GLsizei)sizeof(Vert), (const void *)(2 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, 0, (GLsizei)sizeof(Vert), (const void *)(4 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glGenSamplers(1, &lin_);
    glSamplerParameteri(lin_, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glSamplerParameteri(lin_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glSamplerParameteri(lin_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(lin_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenSamplers(1, &pt_);
    glSamplerParameteri(pt_, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glSamplerParameteri(pt_, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glSamplerParameteri(pt_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(pt_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    uint8_t zero = 0;
    glGenTextures(1, &zero_tex_);
    glBindTexture(GL_TEXTURE_2D, zero_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)GL_R8, 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, &zero);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    if (glGetError() != GL_NO_ERROR || !vao_ || !vbo_ || !lin_ || !pt_ || !zero_tex_) { err = "canvas resources"; return false; }
    return true;
}

void Canvas::shutdown()
{
    if (!glDeleteProgram) return;
    if (zero_tex_) glDeleteTextures(1, &zero_tex_);
    if (pt_) glDeleteSamplers(1, &pt_);
    if (lin_) glDeleteSamplers(1, &lin_);
    if (vbo_) glDeleteBuffers(1, &vbo_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
    if (prog_) glDeleteProgram(prog_);
    prog_ = vao_ = vbo_ = lin_ = pt_ = zero_tex_ = 0;
}

void Canvas::draw(Gpu &g, const CanvasView &v, const CanvasLook &look, const TileLayer &base, const TileLayer *overlay,
                  const TileLayer *labels, const FieldTexture *level)
{
    if (!base.ready() || !prog_) return;
    const auto vis=canvas_quads(v,base);
    if (vis.empty()) return;
    std::vector<Vert> q;
    q.reserve(vis.size() * 6);
    for (const auto &p : vis) {
        for(int k:{0,1,2,1,3,2}) q.push_back(p.corners[k]);
    }
    bool ovl = look.overlay && overlay && overlay->ready() && overlay->tiles.size() == base.tiles.size();
    bool lab_tex = labels && labels->ready() && labels->tiles.size() == base.tiles.size();   /* bound for the bad bit too */
    bool lab = look.labels && lab_tex;
    float s = g.scale();
    glUseProgram(prog_);
    glUniform4f(loc_[U_VP], v.vx, v.vy, v.vw, v.vh);
    glUniform2f(loc_[U_CENTER], (float)v.cx, (float)v.cy);
    glUniform1f(loc_[U_ZOOM], (float)v.zoom);
    glUniform1f(loc_[U_ROT], v.rot180 ? 1.0f : 0.0f);
    glUniform2f(loc_[U_TARGET], (float)g.width() / s, (float)g.height() / s);    /* window units, as the canvas rectangle */
    glUniform1f(loc_[U_GAIN], look.gain);
    glUniform1f(loc_[U_OFFS], look.offset);
    glUniform1f(loc_[U_SOLO], look.solo ? 1.0f : 0.0f);
    glUniform1f(loc_[U_BASE_POINT], v.zoom >= kExactZoom ? 1.0f : 0.0f);
    glUniform1f(loc_[U_OVL_ON], ovl ? 1.0f : 0.0f);
    glUniform1f(loc_[U_OVL_OP], look.overlay_opacity);
    glUniform1f(loc_[U_CMAP], (float)look.cmap);
    glUniform1f(loc_[U_INK_LO], look.ink_lo);
    glUniform1f(loc_[U_INK_HI], look.ink_hi);
    glUniform1f(loc_[U_CT_LO], look.ct_lo);
    glUniform1f(loc_[U_CT_HI], look.ct_hi);
    glUniform1f(loc_[U_HEAT], look.heat ? 1.0f : 0.0f);
    glUniform1f(loc_[U_LAB_ON], lab ? 1.0f : 0.0f);
    glUniform1f(loc_[U_LAB_OP], look.label_opacity);
    glUniform1f(loc_[U_OVL_POINT], v.zoom >= kExactZoom ? 1.0f : 0.0f);
    glUniform1f(loc_[U_OVL_MASK], look.ovl_mask ? 1.0f : 0.0f);
    /* the map levelled: only with its field (a map still loading, or one without a sheet pixel, is drawn as read) */
    bool lev = ovl && look.level && level && level->ready() && level->ext_w > 0 && level->ext_h > 0;
    glUniform1f(loc_[U_LEV_ON], lev ? 1.0f : 0.0f);
    glUniform1f(loc_[U_LEV_RANGE], lev ? level->range : 1.0f);
    glUniform2f(loc_[U_LEV_SIZE], lev ? level->ext_w : 1.0f, lev ? level->ext_h : 1.0f);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(sizeof(Vert) * 6 * kMaxTiles), nullptr, GL_STREAM_DRAW);    /* orphaned: no stall */
    glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)(q.size() * sizeof(Vert)), q.data());
    glViewport(0, 0, g.width(), g.height());
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_SCISSOR_TEST);
    /* the D3D scissor rectangle (window px, top-left origin) in drawable pixels from the bottom */
    int sx0 = (int)(v.vx * s), sy0 = (int)(v.vy * s), sx1 = (int)((v.vx + v.vw) * s), sy1 = (int)((v.vy + v.vh) * s);
    glScissor(sx0, g.height() - sy1, std::max(0, sx1 - sx0), std::max(0, sy1 - sy0));
    const GLuint samplers[6] = {lin_, pt_, lin_, pt_, pt_, lin_};
    for (GLuint u = 0; u < 6; u++) glBindSampler(u, samplers[u]);
    glActiveTexture(GL_TEXTURE0 + 5);                     /* the levelling field: one texture for every tile */
    glBindTexture(GL_TEXTURE_2D, lev ? level->tex_ : zero_tex_);
    for (size_t k = 0; k < vis.size(); k++) {
        int i = vis[k].tile;
        GLuint tex[5] = {base.tiles[(size_t)i].tex, base.tiles[(size_t)i].tex, ovl ? overlay->tiles[(size_t)i].tex : zero_tex_,
                         ovl ? overlay->tiles[(size_t)i].tex : zero_tex_, lab_tex ? labels->tiles[(size_t)i].tex : zero_tex_};
        for (GLuint u = 0; u < 5; u++) {
            glActiveTexture(GL_TEXTURE0 + u);
            glBindTexture(GL_TEXTURE_2D, tex[u]);
        }
        glDrawArrays(GL_TRIANGLES, (GLint)(k * 6), 6);
    }
    for (GLuint u = 6; u-- > 0;) {                        /* ImGui's draw finds unit 0 active, unbound, without a sampler */
        glActiveTexture(GL_TEXTURE0 + u);
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindSampler(u, 0);
    }
    glDisable(GL_SCISSOR_TEST);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glUseProgram(0);
}

#endif  /* !_WIN32: OpenGL */

}  // namespace ann
