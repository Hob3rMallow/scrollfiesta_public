# Independent mesh trial

**Goal** — someone outside the project chooses a region, makes a segment from
their own prediction, and uses the segment in a reader or tracing workflow.
No external sessions have been run for this preview.

## Invitation draft

> Can we watch you try making a papyrus segment with ScrollFiesta? The demo
> has two small prediction cubes, the CT view and a finished segment you can
> inspect before installing anything. We'd like to see where you get stuck.
> If you have a prediction grid or Zarr region you can share, bring a difficult
> boundary. We can keep the data local. Is there a part of your current workflow
> that makes it hard to use the output?

Ask a VC3D operator, an automated tracing developer, an ink researcher and
two first-time users. For the maintainer of
[vesuvius-automesh](https://github.com/spencerdavis-tx/vesuvius-automesh),
ask what led them to replace their earlier ScrollFiesta route. Ask for a
specific failure and a region to use as an independent test.

## Session script

1. Days 1–3. Observe two clean installs. Give only the package. Ask participants
   to locate the seam in CT, reproduce the sample and open a segment in a reader.
   Record time to each milestone, every prompt, help given and the first blocker.
   Fix private paths, missing dependencies and repeated points of confusion first.
2. Days 4–8. Use a block picked by someone else, with their permission. Freeze
   the input checksums before tuning. Let the operator choose their usual workflow
   and record a matched baseline. Confirm calibration, run the region command
   and inspect any failure with the operator.
3. Days 9–14. Test with five prospective users without coaching. Retain all five
   rows, including failures. Targets are 3/5 reproductions, 2/5 own-region runs
   and 1/5 downstream uses. Record assisted results separately. Share files,
   testimony and names only with explicit permission.

Use [the empty session ledger](field-test.csv). Record active minutes separately
from elapsed time and compute. Copies of a finished segment do not count as
independent reconstructions. For blind CT review, distribute only the blind
section of the evidence kit, keep the key separate and preserve disagreements.
Use two reviewers, record indeterminate joins, and report numerator, denominator
and uncertainty by region. Do not count adjacent CT slices as independent scans.

## 90-second committee walkthrough

- 0–20 s. Open the example, show the broken grid and trace the seam on the CT.
- 20–40 s. Turn stitching on, compare the same planes and open the actual
  segment. State the input and the setup time separately.
- 40–65 s. Show every row, including the PHerc0211 Y4096 regression. Toggle
  the two surfaces at the same scan coordinates. Distinguish continuity from
  correct turn identity.
- 65–80 s. Show a new operator's result if available. Otherwise show the
  repeat command and label independent use pending.
- 80–90 s. Point to the downloadable files, receipts and remaining limitations.
