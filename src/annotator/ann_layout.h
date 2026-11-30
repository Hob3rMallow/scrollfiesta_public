#ifndef ANN_LAYOUT_H
#define ANN_LAYOUT_H

#include "ann_workspace.h"
#include <string>
#include <vector>

namespace ann {
/* Lossless presentation only. Stored images, strokes and selections keep their
 * original frame. Groups move and turn in quarter turns, with no resampling. */
struct LayoutInput { Box source; std::string group; int rotation = 0; };
struct LayoutPart {
    Box source, destination;
    int group = -1, rotation = 0;
    void to_source(double &x, double &y) const;
    void to_display(double &x, double &y) const;
    Box display_box(const Box &box) const;
};
struct LineLayout {
    int width = 0, height = 0;
    std::vector<LayoutPart> parts;
    void clear() { parts.clear(); width = height = 0; }
    bool empty() const { return parts.empty(); }
    bool build(const std::vector<LayoutInput> &input, bool reverse);
    int source_part(double x, double y) const;
    int display_part(double x, double y) const;
    bool to_source(double &x, double &y, bool nearest = false) const;
    bool same_group(double ax, double ay, double bx, double by) const;
    void to_display(double &x, double &y) const;
    std::vector<Box> display_boxes(const Box &source) const;
};
int layout_selftest();
}
#endif
