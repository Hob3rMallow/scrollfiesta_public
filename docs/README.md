# Documentation map

ScrollFiesta contains public documentation, implementation notebooks, a paper,
and vendored research code. They do not all have the same stability.

## Current interfaces and workflows

[December presentation](../examples/december_layouts/README.md) includes the full
PHerc0175A and PHerc0257 layouts, a PHerc0139 scanner lookup, the fitted MLP
checkpoints and instructions for reproducing the tests.

Start with [your first segment](FIRST_MESH.md), [VC3D handoff](../integrations/vc3d/README.md)
or [the December comparisons](DECEMBER.md). The [field test](FIELD_TEST.md) covers
the independent runs we still need.

[Three-scroll results](../examples/papyrus_paths/README.md) links the scanner
views, ink controls, route checks and VC3D winding collections.

| Document | Use it for |
|---|---|
| [`README.md`](../README.md) | Project overview, build instructions, quick start, and repository map. |
| [PHerc0139](PHERC0139.md) | Mesh recovery, Atlas fitting, joined-sheet repair and comparisons to human surfaces and ink. |
| [CT sampling check](../examples/reader_guard/README.md) | Run the two-sheet demo and inspect six real cases. |
| [`PIPELINE.md`](PIPELINE.md) | Supported whole-scroll stages and required run artifacts. |
| [`DECOUPLE.md`](DECOUPLE.md) | The untangler (November 2026): decoupling touching wraps in the prediction grid before meshing. |
| [`SHEET_ASSEMBLY.md`](SHEET_ASSEMBLY.md) | The native sheet assembler (September 2026): stages, configuration, artifacts and finishing tools. |
| [`CLOSEUPS.md`](CLOSEUPS.md) | Close-ups and fibre tools (October 2026): one region of a sheet rebuilt as one surface. |
| [`NEURAL_SCROLL.md`](NEURAL_SCROLL.md) | The MLP (December 2026): one network per scroll that returns every turn in order, checked against hand tracing beside the spiral, with a flat strip, a demo, four scrolls and the limits. |
| [`PLACEMENT.md`](PLACEMENT.md) | Placement (December 2026): a page laid out by turn and angle, its input tables, a made-up roll to try, the PHerc0139 numbers and the limits. |
| [`CLOSEUP_OWNERSHIP.md`](CLOSEUP_OWNERSHIP.md) | Competing close-ups (December 2026): many pieces grown at once, crack repair against the CT, and one owner for each place in the scan. |
| [`GLOBAL_CLOSEUP.md`](GLOBAL_CLOSEUP.md) | Global close-ups (December 2026): a whole sheet rebuilt as one atlas, with its small pieces attached and every original triangle kept. |
| [`configs/default.json`](../configs/default.json) | The shared public configuration, calibrated from the PHerc0139 4×5×5 profiles. |
| [`RELEASE_NOTES.md`](RELEASE_NOTES.md) | What each release changed, with its evidence and known issues. |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | Development profiles, validation expectations, how updates from the development tree arrive, and merge checklist. |
| [`include/scrollfiesta.h`](../include/scrollfiesta.h) | Authoritative public C API, ownership, errors, ABI, and coordinate conventions. |
| [`output/canonical_best/README.md`](../output/canonical_best/README.md) | Curated result bundle and artifact contract. |
| [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) | Dependency inventory and redistribution constraints. |

The generated API behavior, executable `--help` output, tests, and source code
take precedence when an implementation notebook disagrees with a current
interface document.

## Implementation notebooks

The Markdown files under `src/common/`, `src/extract/`, and `src/split/` are
useful design history. They predate parts of the current public API and contain
some references to retired private planning guides. Treat them as explanatory
notes, not as a supported contract, and verify signatures and behavior against
the adjacent headers and source.

## Paper and research dependencies

- [`submission.pdf`](../submission.pdf) is the current rendered paper.
- `submission_update/` contains its LaTeX source and figures.
- [September release evidence](../submission_update/release/README.md) records
  the public configuration's CT preview, geometry audit, and bake provenance.
- `previous_submissions/` contains superseded submissions.
- `docs/research/` contains vendored research code used by the implementation;
  its upstream documentation and licensing terms remain authoritative for that
  code.

To rebuild the paper with a LaTeX distribution that provides pdfLaTeX and
BibTeX, run these commands from `submission_update/`:

```text
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
bibtex submission
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
```

Inspect the rendered pages, then copy `submission_update/submission.pdf` to
the canonical `submission.pdf` at the repository root. Auxiliary LaTeX files
and the build copy of the PDF are ignored. Refresh the release evidence's
`SHA256SUMS.txt` when its PDF, result ledger, or figure changes.
