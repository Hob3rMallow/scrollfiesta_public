#ifndef ANN_FRAME_H
#define ANN_FRAME_H

#include "ann_gpu.h"
#include "imgui.h"

namespace ann {

/* A polling tick need not submit the same enormous canvas to the GPU again.
 * Fingerprint draw data, camera/appearance and texture revisions, never image
 * pixels. Callbacks are opaque, so frames containing them always render. */
class FrameFingerprint {
public:
    uint64_t value = 14695981039346656037ull;
    bool reusable = true;
    void bytes(const void *data, size_t size)
    {
        const auto *p = static_cast<const unsigned char *>(data);
        for (size_t i = 0; i < size; ++i) { value ^= p[i]; value *= 1099511628211ull; }
    }
    template<class T> void add(const T &v) { bytes(&v, sizeof v); }
    void canvas(const CanvasView &v, const CanvasLook &look)
    {
        add(v.cx); add(v.cy); add(v.zoom); add(v.rot180);
        add(v.vx); add(v.vy); add(v.vw); add(v.vh);
        add(v.layout.parts.size());
        for (const auto &p : v.layout.parts) {
            add(p.source.x0); add(p.source.y0); add(p.source.x1); add(p.source.y1);
            add(p.destination.x0); add(p.destination.y0); add(p.destination.x1); add(p.destination.y1);
            add(p.rotation);
        }
        add(look.gain); add(look.offset); add(look.solo); add(look.overlay); add(look.heat);
        add(look.overlay_opacity); add(look.cmap); add(look.ink_lo); add(look.ink_hi); add(look.ct_lo); add(look.ct_hi);
        add(look.ovl_mask);
        add(look.level);                                  /* the levelling field's own changes bump the content version */
        add(look.labels); add(look.label_opacity);
    }
    void imgui(const ImDrawData &data)
    {
        add(data.DisplayPos); add(data.DisplaySize); add(data.FramebufferScale); add(data.CmdListsCount);
        for (const ImDrawList *list : data.CmdLists) {
            add(list->VtxBuffer.Size); add(list->IdxBuffer.Size); add(list->CmdBuffer.Size);
            bytes(list->VtxBuffer.Data, list->VtxBuffer.size_in_bytes());
            bytes(list->IdxBuffer.Data, list->IdxBuffer.size_in_bytes());
            for (const ImDrawCmd &cmd : list->CmdBuffer) {
                add(cmd.ClipRect); add(cmd.TextureId); add(cmd.VtxOffset); add(cmd.IdxOffset); add(cmd.ElemCount);
                add(cmd.UserCallback != nullptr);        /* removing an opaque callback must repaint too */
                if (cmd.UserCallback) reusable = false;
            }
        }
    }
};

} // namespace ann
#endif
