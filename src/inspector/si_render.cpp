#include "si_render.h"

#include <d3dcompiler.h>
#include <dxgi.h>

#include <algorithm>
#include <cstring>

namespace si {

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

/* ------------------------------------------------------------------------------------------------- device */
bool Gfx::init(HWND hwnd, std::string &err)
{
    D3D_FEATURE_LEVEL want[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
    D3D_FEATURE_LEVEL got;
    /* the card that drives the monitor (no copy across cards per present) */
    IDXGIFactory1 *factory = nullptr;
    IDXGIAdapter1 *display = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **)&factory))) {
        IDXGIAdapter1 *a = nullptr;
        for (UINT i = 0; !display && factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
            IDXGIOutput *out = nullptr;
            if (SUCCEEDED(a->EnumOutputs(0, &out))) { display = a; rel(out); continue; }
            rel(a);
        }
    }
    HRESULT hr = D3D11CreateDevice(display, display ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, want,
                                   (UINT)(sizeof want / sizeof want[0]), D3D11_SDK_VERSION, &dev, &got, &ctx);
    if (display) {
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(display->GetDesc1(&d))) adapter = narrow_w(d.Description);
    }
    rel(display);
    rel(factory);
    if (FAILED(hr)) { err = "D3D11CreateDevice failed (" + std::to_string((long)hr) + ")"; return false; }
    IDXGIDevice *dxdev = nullptr;
    IDXGIAdapter *ad = nullptr;
    IDXGIFactory *f = nullptr;
    dev->QueryInterface(__uuidof(IDXGIDevice), (void **)&dxdev);
    if (dxdev) dxdev->GetAdapter(&ad);
    if (ad) ad->GetParent(__uuidof(IDXGIFactory), (void **)&f);
    RECT rc;
    GetClientRect(hwnd, &rc);
    w = std::max(1, (int)(rc.right - rc.left));
    h = std::max(1, (int)(rc.bottom - rc.top));
    DXGI_SWAP_CHAIN_DESC sd;
    std::memset(&sd, 0, sizeof sd);
    sd.BufferCount = 2;
    sd.BufferDesc.Width = (UINT)w;
    sd.BufferDesc.Height = (UINT)h;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    hr = f ? f->CreateSwapChain(dev, &sd, &swap_) : E_FAIL;
    if (FAILED(hr)) {
        sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        sd.BufferCount = 1;
        hr = f ? f->CreateSwapChain(dev, &sd, &swap_) : E_FAIL;
    }
    if (f) f->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    rel(f);
    rel(ad);
    rel(dxdev);
    if (FAILED(hr)) { err = "CreateSwapChain failed (" + std::to_string((long)hr) + ")"; return false; }
    create_target();
    return true;
}

void Gfx::create_target()
{
    ID3D11Texture2D *back = nullptr;
    if (SUCCEEDED(swap_->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back)) && back) {
        dev->CreateRenderTargetView(back, nullptr, &rtv_);
        back->Release();
    }
}

void Gfx::resize(int nw, int nh)
{
    if (!swap_ || nw <= 0 || nh <= 0 || (nw == w && nh == h)) return;
    ctx->OMSetRenderTargets(0, nullptr, nullptr);
    rel(rtv_);
    swap_->ResizeBuffers(0, (UINT)nw, (UINT)nh, DXGI_FORMAT_UNKNOWN, 0);
    w = nw;
    h = nh;
    create_target();
}

void Gfx::shutdown()
{
    rel(rtv_);
    rel(swap_);
    rel(ctx);
    rel(dev);
}

void Gfx::begin_frame(float r, float g, float b)
{
    float c[4] = {r, g, b, 1};
    ctx->OMSetRenderTargets(1, &rtv_, nullptr);
    D3D11_VIEWPORT vp = {0, 0, (float)w, (float)h, 0, 1};
    ctx->RSSetViewports(1, &vp);
    ctx->ClearRenderTargetView(rtv_, c);
}

void Gfx::present(bool vsync)
{
    if (swap_) swap_->Present(vsync ? 1 : 0, 0);
}

bool Gfx::grab_rgb(std::vector<uint8_t> &rgb, int &ow, int &oh)
{
    ID3D11Texture2D *back = nullptr, *staging = nullptr;
    if (!swap_ || FAILED(swap_->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back)) || !back) return false;
    D3D11_TEXTURE2D_DESC d;
    back->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    d.MiscFlags = 0;
    bool ok = SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &staging));
    if (ok) {
        ctx->CopyResource(staging, back);
        D3D11_MAPPED_SUBRESOURCE m;
        ok = SUCCEEDED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &m));
        if (ok) {
            rgb.resize((size_t)d.Width * d.Height * 3);
            for (UINT y = 0; y < d.Height; y++) {
                const uint8_t *s = (const uint8_t *)m.pData + (size_t)y * m.RowPitch;
                uint8_t *o = &rgb[(size_t)y * d.Width * 3];
                for (UINT x = 0; x < d.Width; x++) { o[3 * x] = s[4 * x]; o[3 * x + 1] = s[4 * x + 1]; o[3 * x + 2] = s[4 * x + 2]; }
            }
            ctx->Unmap(staging, 0);
            ow = (int)d.Width;
            oh = (int)d.Height;
        }
    }
    rel(staging);
    rel(back);
    return ok;
}

/* ------------------------------------------------------------------------------------------------- shaders */
static const char *kShader = R"(
cbuffer C : register(b0) {
    float4 xf;     /* cx, cy, 2 zoom / vw, 2 zoom / vh */
    float4 win;    /* ct lo (0..1), 1 / (hi - lo), prediction alpha, context dim */
    float4 opt;    /* ct on, prediction (0 none, 1 first, 2 second), fixer additions, mesh alpha */
    float4 opt2;   /* mesh mode (0 one colour, 1 inward check, 2 chart) */
};
Texture2D T : register(t0);
SamplerState S : register(s0);
struct VI { float2 p : POSITION; float2 uv : TEXCOORD0; };
struct VO { float4 p : SV_POSITION; float2 uv : TEXCOORD0; };
VO vs_img(VI i) {
    VO o;
    o.p = float4((i.p.x - xf.x) * xf.z, -(i.p.y - xf.y) * xf.w, 0, 1);
    o.uv = i.uv;
    return o;
}
float4 ps_img(VO i) : SV_TARGET {
    float4 t = T.Sample(S, i.uv);
    float g = opt.x > 0.5 ? saturate((t.r - win.x) * win.y) : 0.0;
    float3 c = float3(g, g, g);
    float pa = opt.y > 1.5 ? t.b : (opt.y > 0.5 ? t.g : 0.0);
    if (pa > 0.5) c = lerp(c, float3(1.0, 0.22, 0.18), win.z);
    if (opt.z > 0.5 && t.g > 0.5 && t.b < 0.5) c = lerp(c, float3(1.0, 0.85, 0.1), saturate(win.z + 0.35));
    if (t.a < 0.5) c *= win.w;
    return float4(c, 1);
}
struct LI { float2 p : POSITION; float4 col : COLOR0; uint flags : BLENDINDICES0; };
struct LO { float4 p : SV_POSITION; float4 col : COLOR0; };
LO vs_line(LI i) {
    LO o;
    o.p = float4((i.p.x - xf.x) * xf.z, -(i.p.y - xf.y) * xf.w, 0, 1);
    float3 c = float3(1.0, 0.55, 0.1);
    if (opt2.x > 0.5 && opt2.x < 1.5)
        c = (i.flags & 2) ? float3(0.65, 0.65, 0.65) : ((i.flags & 1) ? float3(1.0, 0.2, 1.0) : float3(0.25, 1.0, 0.4));
    if (opt2.x > 1.5) c = i.col.rgb;
    if (i.flags & 4) c = float3(1.0, 1.0, 1.0);
    o.col = float4(c, opt.w);
    return o;
}
float4 ps_line(LO i) : SV_TARGET { return i.col; }
float4 ps_ovl(VO i) : SV_TARGET { float4 c = T.Sample(S, i.uv); c.a *= opt2.y; return c; }
)";

static bool compile(const char *entry, const char *target, ID3DBlob **out, std::string &err)
{
    ID3DBlob *errs = nullptr;
    HRESULT hr = D3DCompile(kShader, std::strlen(kShader), "spiral_inspector", nullptr, nullptr, entry, target,
                            D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, out, &errs);
    if (FAILED(hr)) {
        err = std::string("shader ") + entry + ": " + (errs ? (const char *)errs->GetBufferPointer() : "compile failed");
        rel(errs);
        return false;
    }
    rel(errs);
    return true;
}

struct CB {
    float xf[4], win[4], opt[4], opt2[4];
};

bool SliceRenderer::init(Gfx &g, std::string &err)
{
    ID3DBlob *b = nullptr;
    if (!compile("vs_img", "vs_4_0", &b, err)) return false;
    g.dev->CreateVertexShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &ivs_);
    D3D11_INPUT_ELEMENT_DESC il[] = {{"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
                                     {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0}};
    g.dev->CreateInputLayout(il, 2, b->GetBufferPointer(), b->GetBufferSize(), &ilay_);
    rel(b);
    if (!compile("ps_img", "ps_4_0", &b, err)) return false;
    g.dev->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &ips_);
    rel(b);
    if (!compile("vs_line", "vs_4_0", &b, err)) return false;
    g.dev->CreateVertexShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &lvs_);
    D3D11_INPUT_ELEMENT_DESC ll[] = {{"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
                                     {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0},
                                     {"BLENDINDICES", 0, DXGI_FORMAT_R32_UINT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0}};
    g.dev->CreateInputLayout(ll, 3, b->GetBufferPointer(), b->GetBufferSize(), &llay_);
    rel(b);
    if (!compile("ps_line", "ps_4_0", &b, err)) return false;
    g.dev->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &lps_);
    rel(b);
    if (!compile("ps_ovl", "ps_4_0", &b, err)) return false;
    g.dev->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &ops_);
    rel(b);
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = 4 * 4 * sizeof(float);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    g.dev->CreateBuffer(&bd, nullptr, &quad_);
    bd.ByteWidth = sizeof(CB);
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    g.dev->CreateBuffer(&bd, nullptr, &cb_);
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    g.dev->CreateSamplerState(&sd, &lin_);
    sd.Filter = D3D11_FILTER_MIN_LINEAR_MAG_MIP_POINT;
    g.dev->CreateSamplerState(&sd, &pt_);
    D3D11_BLEND_DESC bl = {};
    bl.RenderTarget[0].BlendEnable = TRUE;
    bl.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    bl.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    bl.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bl.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    bl.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    bl.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bl.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    g.dev->CreateBlendState(&bl, &blend_);
    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    rd.AntialiasedLineEnable = TRUE;
    g.dev->CreateRasterizerState(&rd, &rs_);
    D3D11_DEPTH_STENCIL_DESC dd = {};
    g.dev->CreateDepthStencilState(&dd, &ds_);
    if (!ivs_ || !ips_ || !lvs_ || !lps_ || !ilay_ || !llay_ || !quad_ || !cb_ || !lin_ || !pt_ || !blend_ || !rs_ || !ds_) {
        err = "Direct3D 11 resources could not be created";
        return false;
    }
    return true;
}

void SliceRenderer::shutdown()
{
    rel(ivs_); rel(lvs_); rel(ips_); rel(lps_); rel(ilay_); rel(llay_); rel(quad_); rel(lines_); rel(cb_);
    rel(tex_); rel(srv_); rel(lin_); rel(pt_); rel(blend_); rel(rs_); rel(ds_);
    rel(otex_); rel(osrv_); rel(ops_);
}

bool SliceRenderer::set_overlay(Gfx &g, int w, int h, int y0, int x0, const uint8_t *rgba)
{
    if (w <= 0 || h <= 0 || !rgba) { ow_ = 0; return true; }
    if (!otex_ || w > ocap_w_ || h > ocap_h_) {
        rel(osrv_);
        rel(otex_);
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = (UINT)w;
        td.Height = (UINT)h;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(g.dev->CreateTexture2D(&td, nullptr, &otex_)) || FAILED(g.dev->CreateShaderResourceView(otex_, nullptr, &osrv_))) {
            rel(otex_);
            ow_ = 0;
            return false;
        }
        ocap_w_ = w;
        ocap_h_ = h;
    }
    D3D11_BOX box = {0, 0, 0, (UINT)w, (UINT)h, 1};
    g.ctx->UpdateSubresource(otex_, 0, &box, rgba, (UINT)(w * 4), 0);
    ow_ = w; oh_ = h; oy0_ = y0; ox0_ = x0;
    return true;
}

bool SliceRenderer::set_image(Gfx &g, int w, int h, int y0, int x0, const uint8_t *rgba)
{
    if (!tex_ || w != tw_ || h != th_) {
        rel(srv_);
        rel(tex_);
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = (UINT)w;
        td.Height = (UINT)h;
        td.MipLevels = 0;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
        td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
        if (FAILED(g.dev->CreateTexture2D(&td, nullptr, &tex_)) || FAILED(g.dev->CreateShaderResourceView(tex_, nullptr, &srv_))) {
            rel(tex_);
            return false;
        }
        tw_ = w;
        th_ = h;
    }
    ty0_ = y0;
    tx0_ = x0;
    g.ctx->UpdateSubresource(tex_, 0, nullptr, rgba, (UINT)(w * 4), 0);
    g.ctx->GenerateMips(srv_);
    return true;
}

void SliceRenderer::set_lines(Gfx &g, const std::vector<LineVertex> &v)
{
    nline_ = v.size();
    if (v.empty()) return;
    if (!lines_ || v.size() > line_cap_) {
        rel(lines_);
        line_cap_ = v.size() + v.size() / 4;
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = (UINT)(line_cap_ * sizeof(LineVertex));
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(g.dev->CreateBuffer(&bd, nullptr, &lines_))) { nline_ = 0; line_cap_ = 0; return; }
    }
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(g.ctx->Map(lines_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        std::memcpy(m.pData, v.data(), v.size() * sizeof(LineVertex));
        g.ctx->Unmap(lines_, 0);
    } else nline_ = 0;
}

void SliceRenderer::draw(Gfx &g, const View &v, const Look &look)
{
    D3D11_VIEWPORT vp = {v.vx, v.vy, v.vw, v.vh, 0, 1};
    g.ctx->RSSetViewports(1, &vp);
    g.ctx->RSSetState(rs_);
    g.ctx->OMSetDepthStencilState(ds_, 0);
    float bf[4] = {0, 0, 0, 0};
    g.ctx->OMSetBlendState(blend_, bf, 0xffffffff);
    CB cb = {};
    cb.xf[0] = (float)v.cx; cb.xf[1] = (float)v.cy; cb.xf[2] = (float)(2.0 * v.zoom / v.vw); cb.xf[3] = (float)(2.0 * v.zoom / v.vh);
    cb.win[0] = look.ct_lo / 255.0f;
    cb.win[1] = 255.0f / std::max(1.0f, look.ct_hi - look.ct_lo);
    cb.win[2] = look.pred_alpha;
    cb.win[3] = look.context_dim;
    cb.opt[0] = look.ct ? 1.0f : 0.0f;
    cb.opt[1] = (float)look.pred;
    cb.opt[2] = look.fixer_added ? 1.0f : 0.0f;
    cb.opt[3] = look.mesh_alpha;
    cb.opt2[0] = (float)look.mesh_mode;
    cb.opt2[1] = look.band_alpha;
    D3D11_MAPPED_SUBRESOURCE m;
    if (SUCCEEDED(g.ctx->Map(cb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, &cb, sizeof cb); g.ctx->Unmap(cb_, 0); }
    g.ctx->VSSetConstantBuffers(0, 1, &cb_);
    g.ctx->PSSetConstantBuffers(0, 1, &cb_);
    if (srv_) {
        /* voxel (r, c) is centred on the integer coordinate: the texel covers [x - 0.5, x + 0.5) */
        const float x0 = (float)tx0_ - 0.5f, y0 = (float)ty0_ - 0.5f, x1 = x0 + (float)tw_, y1 = y0 + (float)th_;
        float q[16] = {x0, y0, 0, 0, x1, y0, 1, 0, x0, y1, 0, 1, x1, y1, 1, 1};
        if (SUCCEEDED(g.ctx->Map(quad_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, q, sizeof q); g.ctx->Unmap(quad_, 0); }
        UINT stride = 4 * sizeof(float), off = 0;
        g.ctx->IASetInputLayout(ilay_);
        g.ctx->IASetVertexBuffers(0, 1, &quad_, &stride, &off);
        g.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        g.ctx->VSSetShader(ivs_, nullptr, 0);
        g.ctx->PSSetShader(ips_, nullptr, 0);
        ID3D11SamplerState *s = v.zoom >= 1.0 ? pt_ : lin_;
        g.ctx->PSSetSamplers(0, 1, &s);
        g.ctx->PSSetShaderResources(0, 1, &srv_);
        g.ctx->Draw(4, 0);
        ID3D11ShaderResourceView *none = nullptr;
        g.ctx->PSSetShaderResources(0, 1, &none);
    }
    if (osrv_ && ow_ > 0) {                         /* the view-wide TM3R mask, voxel by voxel */
        const float x0 = (float)ox0_ - 0.5f, y0 = (float)oy0_ - 0.5f, x1 = x0 + (float)ow_, y1 = y0 + (float)oh_;
        const float us = (float)ow_ / (float)ocap_w_, vs = (float)oh_ / (float)ocap_h_;
        float q[16] = {x0, y0, 0, 0, x1, y0, us, 0, x0, y1, 0, vs, x1, y1, us, vs};
        if (SUCCEEDED(g.ctx->Map(quad_, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) { std::memcpy(m.pData, q, sizeof q); g.ctx->Unmap(quad_, 0); }
        UINT stride = 4 * sizeof(float), off = 0;
        g.ctx->IASetInputLayout(ilay_);
        g.ctx->IASetVertexBuffers(0, 1, &quad_, &stride, &off);
        g.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        g.ctx->VSSetShader(ivs_, nullptr, 0);
        g.ctx->PSSetShader(ops_, nullptr, 0);
        g.ctx->PSSetSamplers(0, 1, &pt_);
        g.ctx->PSSetShaderResources(0, 1, &osrv_);
        g.ctx->Draw(4, 0);
        ID3D11ShaderResourceView *none = nullptr;
        g.ctx->PSSetShaderResources(0, 1, &none);
    }
    if (look.mesh && lines_ && nline_) {
        UINT stride = sizeof(LineVertex), off = 0;
        g.ctx->IASetInputLayout(llay_);
        g.ctx->IASetVertexBuffers(0, 1, &lines_, &stride, &off);
        g.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
        g.ctx->VSSetShader(lvs_, nullptr, 0);
        g.ctx->PSSetShader(lps_, nullptr, 0);
        g.ctx->Draw((UINT)nline_, 0);
    }
    D3D11_VIEWPORT full = {0, 0, (float)g.w, (float)g.h, 0, 1};
    g.ctx->RSSetViewports(1, &full);
}

}  // namespace si
