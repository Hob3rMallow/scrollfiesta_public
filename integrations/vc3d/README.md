# Take a mesh into VC3D

Keep the original volume package and verified patches intact. For the sample use
PHerc0343, scan 20250521140437 at 8.640 µm. Match the full scan origin and resolution.

```sh
python fiesta.py demo
python fiesta.py vc3d output/first-mesh output/sandbox/segments --prefix sf_demo
```

This creates seven new native segment directories with unique names in this group,
a matching metadata UUID, and `scrollfiesta` and `unverified` tags. Each directory
contains `x.tif`, `y.tif`, `z.tif`, `mask.tif` and `meta.json`. Use a different prefix
for each import. Open the resulting tifxyz patches in your reader or copy the
individual segment directories into an **isolated working copy** of the matching
volume package's segments directory. Reload its segment list. Check the seed,
the seam and neighboring turns in CT before using the surface. Do not merge
experimental output into verified geometry automatically.

The Villa Python reader at `84c449f94` loaded all seven segments and counted
170,884 valid samples and 168,230 valid quads. GUI testing is still pending.

## Use a focus point

The adapter accepts level-0 **X Y Z**. It snaps to 128-voxel cube boundaries.
The example point is exactly on the shared face. The following dry run checks
the included grid. Omit `--plan` after setup to create a fresh timestamped
run and staged segments in `output/vc3d`.

```sh
python integrations/vc3d/focus.py integrations/vc3d/example.json 4992 3904 11968 --plan
```

Copy [example.json](example.json) for your own data. Settings paths are relative
to the file. Use `size_zyx` for the number of cubes in each dimension. A width
of two selects the two cubes around the nearest boundary. Supply `grid` or
`zarr`, one `out` root and the scan's own calibration. See the
[region input rules](../../docs/FIRST_MESH.md). Switch to `binary` for a
mask or add `threshold` for probabilities. Add `ct` for an offline review.

## Optional menu patch

[VC3D.patch](VC3D.patch) is an opt-in Qt integration checked against Villa
`84c449f94`. It has passed `git apply --check` only. In a separate Villa
checkout run `git apply --check /path/to/VC3D.patch`. If compatible, apply it
and rebuild VC3D using that checkout's instructions. Set `SCROLLFIESTA_ROOT`
to this release directory and `SCROLLFIESTA_PYTHON` to an interpreter with
the input packages. Run `python fiesta.py setup` in ScrollFiesta first.

Set focus in VC3D, choose **ScrollFiesta → Make segments at focus…**, pick
the matching settings file and confirm XYZ. Keep the app open until it
reports the result. The adapter cannot infer the scan from the focus.
Review the output before importing anything.
