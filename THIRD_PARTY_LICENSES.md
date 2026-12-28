# Third-party licenses

ScrollFiesta's own code is MIT-licensed (see `LICENSE`). Vendored dependencies
retain their own terms. This file is a practical inventory, not legal advice;
use the license/notice files in each dependency directory as the authoritative
text.

## Important redistribution restrictions

### GCoptimization 3.0 — research use only

`docs/research/gco-v3.0/` is compiled into the overlap/ownership solver used by
the supported library and `scroll_unroll`. Its `GCO_README.TXT` permits use and
distribution for **research purposes only**, prohibits commercial use, restricts
redistribution, and requires the listed publications to be cited. Do not ship a
commercial binary containing this code without separate permission or replacing
the solver.

### Triangle — restricted commercial distribution

`deps/src/triangle/` is used for constrained-Delaunay hole filling. Its README
permits free redistribution only when notices remain and no compensation is
received; distribution as part of a commercial system requires a direct
arrangement with Jonathan Shewchuk. Build without that path or obtain permission
if commercial distribution matters.

## Dependencies compiled by supported builds

| Dependency | Path | Terms / notice | Used for |
|---|---|---|---|
| GCoptimization 3.0 | `docs/research/gco-v3.0/` | Research-only custom license and citation requirements in `GCO_README.TXT` | Graph-cut overlap ownership |
| Triangle | `deps/src/triangle/` | Shewchuk custom non-commercial redistribution terms in `README` | CDT hole filling |
| Clipper2 | `deps/src/Clipper2/` | Boost Software License 1.0 in `LICENSE` | 2D polygon booleans |
| andres/graph | `deps/src/graph/` | Vendored copy has no license text; verify upstream terms before redistribution | Lifted-multicut graph structures |
| attene-predicates | `deps/src/attene-predicates/` | Clean-room/project-authored subset; its README states it is covered by this repository's MIT license | Exact CVT/RVD predicates |
| libtiff 4.7.1 | `deps/src/tiff-4.7.1/` | BSD-like libtiff license in `LICENSE.md` | TIFF CLI I/O; optional in library-only builds |
| zlib | `deps/src/zlib/` | zlib license in `LICENSE` | Windows libtiff dependency |
| stb_image_write | `deps/include/stb_image_write.h` | Public-domain/MIT dual offer in the header | PNG diagnostic output |

## Dependencies used by auxiliary atlas tools

| Dependency | Path | Terms / notice | Used for |
|---|---|---|---|
| herculaneum-mls-cubecl | `deps/scrollfiesta-mls-cubecl/` | `MIT OR Apache-2.0` per its `Cargo.toml`; the pinned upstream (`VENDORED_FROM.md`) ships no separate license text file, so that declaration is the authoritative statement. Optional: only built when the GPU MLS backend is requested. | Optional CubeCL CPU/CUDA/HIP MLS projection backend |
| OSQP 1.0.0 + QDLDL 0.1.8 | `deps/osqp/` | Apache-2.0 in `LICENSE`; provenance and per-file hashes in `README.md` and `sources.json` | Constrained QPs in `sheet_assemble` |
| AMD (SuiteSparse) | `deps/osqp/amd/` | BSD-3-Clause in `amd/LICENSE` | Fill-reducing ordering for OSQP's direct solver |
| TAUCS | `deps/taucs/` | LGPL-3.0-or-later, GPL-3.0-or-later, or Apache-2.0 choice, plus the research-citation requirement in `LICENSE.txt` | Sparse solves in atlas tooling |
| CLAPACK 3.1.1 | `deps/clapack/` | Netlib CLAPACK/LAPACK distribution; no single top-level license file is present in this vendored release. Preserve its notices and audit the distribution before redistribution. `deps/clapack/TS/` holds the twelve routines TAUCS reaches, with their f2c locals made automatic so `sheet_assemble` can factor concurrently. | BLAS/LAPACK support for TAUCS |
| f2c runtime | `deps/clapack/F2CLIBS/` | AT&T/Lucent/Bellcore permission notice in `libf2c/Notice` plus notices in the bundled sources | CLAPACK runtime support |

The unused PoissonRecon and probabilistic-quadrics source drops were removed;
no current build includes them.

## Workstation, reader and engine sources

| Component | License and attribution | Use |
| --- | --- | --- |
| Dear ImGui 1.91.5 | MIT. [License](deps/src/imgui-1.91.5/LICENSE.txt) | Annotator and audit interfaces |
| Vesuvius Challenge ink runtime | MIT. [License](vendor/villa-ink-runtime/LICENSE) | Model construction and inference |
| ink9um | MIT, Armando Gaona. [License](vendor/ink9um/LICENSE) | Koine model code and evaluation tools |
| Volume Cartographer | Upstream GPLv3 license and bundled component notices. [License](engines/vc_render/LICENSE) · [Notices](engines/vc_render/NOTICE) | Pinned `vc_render_tifxyz` source archive |
| METIS 5.2.1 | Apache-2.0. [License](deps/src/metis-5.2.1/LICENSE) | Assembler graph partitioning |
| GKlib | Apache-2.0 with component-specific terms. [License inventory](deps/src/gklib-3b7d61b/LICENSES.md) | METIS support library |
| LEMON 1.3.1 | Boost Software License 1.0 with per-file notices. [License](deps/src/lemon-1.3.1/LICENSE) | Graph algorithms in recorded engines |
| Exact metric arithmetic | Attene predicate backend. [Provenance](deps/metric_exact/README.md) | Geometric predicates |

## Three-scroll evidence

The [path study](examples/papyrus_paths/) contains examples derived from
[Vesuvius Challenge data](https://scrollprize.org/data_browser), including
scanner crops, profiles, human reference comparisons and labels. Their source
terms continue to apply. The study's Python and browser code uses the repository
MIT license. NumPy, SciPy, tifffile and imagecodecs are separate runtime installs.

## Socratic Method surface prediction

The [paired prediction engine](engines/surface_prediction/) includes the runtime
modules from The Socratic Method and its accompanying cross-resolution inference
code. The [upstream notice](engines/surface_prediction/NOTICE) and
[Apache License 2.0](engines/surface_prediction/LICENSE) accompany the sources.
The public recipe selects the inference dependencies and rebuilds their archive.
The pretrained models, upstream model implementations and scan volumes are
separate inputs. The example panels in [PHerc0139](examples/reader_guard/)
derive from Vesuvius Challenge scans and human segmentations, subject to their
source terms.
