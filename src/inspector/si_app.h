#ifndef SI_APP_H
#define SI_APP_H

/* si_app -- spiral_inspector.exe, the spiral umbilicus inspector (2026-10-13).
 *
 * User 2026-10-13: "Go get me a spiral umbilicus inspector. I want to move down slices of a scroll (starting with
 * pherc0211) and see, at each slice: the volume, the pred, the mesh, moving over a point on the mesh, the winding mask
 * that we use to feed TM3R" and "also let me dump areas that are busted and why to a text file so that I can just refer
 * them to claude agents for debugging/inspection".
 *
 * A window with the axial slice (CT, the predictions, the sheet mesh's cut, the umbilicus) and a panel. Hovering the
 * mesh snaps to its nearest point, finds the canvas pixel whose 21-layer stack TM3R reads there (the sheet's layer
 * zarr), runs TM3R's declared own-turn mask on the 128 px patch around it (si_turnmask, == scripts/ink/turnmask.py)
 * and draws, in the slice, every layer of that patch along its render normal, kept or masked; the panel shows the
 * profile, the rule's decisions and the depth section. B flags the spot to the busted-area log (si_busted).
 *
 * Datasets: configs/inspector/<id>.json; the slice cache: spiral_cache.exe --build <dataset>. No file IO on the UI
 * thread (loader, stack and saver queues). Tests run off-screen only (SPIRAL_TEST_OFFSCREEN=1 + SPIRAL_TEST_SCRIPT). */

#include <string>

namespace si {

struct Options {
    std::string dataset;             /* --dataset <json> ("" = the last one used, else the first in configs/inspector) */
    bool has_goto = false;           /* --goto z,y,x */
    double goto_z = 0, goto_y = 0, goto_x = 0;
    std::string shot;                /* --shot <dataset> <z,y,x> <png>: render that spot off-screen, write the PNG, exit */
};

int inspector_main(void *hinstance, int show, const Options &opt);
int inspector_selftest(const std::string &scratch, const std::string &root);

}  // namespace si

#endif
