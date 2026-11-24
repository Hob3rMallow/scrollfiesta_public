# Trace an ink prediction back to training strokes

When we adapt an ink model to a scroll, a reviewer supplies brush strokes
marking examples of ink and background. This additional training is called
*fine-tuning*. Sometimes it raises the ink score on bare papyrus. We can
select the affected pixels and replay the fine-tune to see when the score
changed. The audit estimates which training strokes contributed and lets us
repeat the run with a suspected stroke removed.

Open a fine-tuned annotator workspace in the native `inkaudit` viewer. Select a
run and a line. In **Mark & explain**, paint a false positive where the ink map
lights up background, or a false negative where it misses ink. **Explain**
freezes the marked pixels and sends the request to the orchestrator.
[Workstation build and queue setup](WORKSTATION.md)

**Investigate results** ranks training strokes in both directions. Select a
stroke to see its location, brush class and contribution. The tool offers
three ways to rank the strokes.

| Method | What it measures |
| --- | --- |
| Last-layer influence | Estimates how training strokes affect the marked prediction through the trained output head. |
| Gradient rollback | Replays the fine-tune and attributes the head's updates to individual strokes. |
| Whole-network TracIn | During optimizer replay, estimates each stroke's first-order contribution to the marked ink probability. |

Select **Measure removing this stroke** to retrain from the same base without
one frozen stroke and compare the measured probability with the original
fine-tune. The ranking and the measured removal effect are separate results.
Complete-letter annotations retain ownership of their generated background
rings. Historical all-ink annotations use the original ink-stroke ownership.
[Attribution engine](../scripts/ink/inkinf.py)

## A recorded false positive on PHerc0211

On line 10 of fine-tune r57, a reviewer marked 15,978 false-positive pixels.
Their mean ink probability rose from 0.34984 at the base to 0.46848 after
400 replayed steps. The saved model gave 0.46839. TracIn ranked stroke 107
on line 4 first among the strokes pushing toward that error. The release
includes the probability every ten steps and the model, map and mask
checksums. This historical example used the r57 checkpoint.
[Recorded trace and stroke](../examples/ink_audit/pherc0211_r57.json)

## Run an audit from a terminal

List the runs in a workspace with saved fine-tunes and frozen annotations.
Pass a request written by the native viewer to replay its marked queries.
The final command runs the included numerical, replay and stroke-ownership
tests. [Native viewer](../src/inkaudit/ia_app.cpp)

```sh
python scripts/ink/inkinf.py runs --workspace WS
python scripts/ink/inkinf.py explain REQUEST.json --workspace WS
python scripts/ink/inkinf.py check-stroke REQUEST.json tracin QUERY_ID REGION ZERO_BASED_INDEX
python scripts/ink/inkinf.py selftest
```
