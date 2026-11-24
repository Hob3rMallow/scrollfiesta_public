#ifndef ANN_AREA_H
#define ANN_AREA_H
#include "ann_workspace.h"
#include <string>
#include <vector>

namespace ann {
/* Coordinates are pixel EDGES, not pixel centres. One connected simple perimeter;
   gaps inside the perimeter count toward its area. Concave outlines are allowed. */
struct AreaPoint { double x = 0, y = 0; };
using AreaPolygon = std::vector<AreaPoint>;
struct AreaSpan { int y = 0, x0 = 0, x1 = 0; };
double area_pixels(const AreaPolygon &p);
Box area_bounds(const AreaPolygon &p);
bool area_contains(const AreaPolygon &p, AreaPoint q);
bool area_valid(const AreaPolygon &p, int width, int height, std::string &why);
std::vector<AreaSpan> area_spans(const AreaPolygon &p, int width, int height);
/* Convex decomposition makes clipping a concave outline across multiple turned
   fragments exact, including cases where a rectangle cuts it into separate parts. */
std::vector<AreaPolygon> area_to_crop(const AreaPolygon &p, const std::vector<Turn> &turns);
AreaPolygon area_clip(const AreaPolygon &p, const Box &box);
int area_selftest();
}
#endif
