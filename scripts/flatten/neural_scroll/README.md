# The MLP (neural scroll)

One small network per scroll returns the radius of every turn at once, in order. Meshes and a surface prediction go
in. One flat strip with a scanner position behind every pixel comes out.

```sh
python -m pip install -r requirements.txt
python demo.py output          # a made-up roll with a known answer, about a minute
python run.py --help           # your own scroll
```

[How it works, results on four scrolls and the limits](../../../docs/NEURAL_SCROLL.md)

[Run the December layouts](../../../examples/december_layouts/README.md) with
the regional MLP checkpoints, or train from the native placement samples.
This path works without the surface prediction volume.

| Stage | File |
|---|---|
| Box, axis, grid | `frame.py` |
| Points from meshes | `mesh_evidence.py` |
| Winding depth | `flux.py`, `orient.py` |
| Turn numbers | `anchors.py` |
| Native acquisition checks, contact equations and placement training | `scan_policy.py`, `contact_order.py`, `placement.py` |
| Local MLP on one piece or a registered pair | `local_fit.py` |
| Prediction along rays | `volume.py` |
| The network and its training | `field.py`, `train.py` |
| Refinement | `refine.py` |
| Flat strip, lookup, tifxyz | `flatten.py`, `query.py`, `export.py` |
| Checks | `probe.py`, `sections.py`, `demo.py` |

`run.py` runs all stages and infers the number of turns from the meshes.
If an older run stopped after depth, repeat the command with `--start labels`
to continue from the saved samples and depth. No turn count is required.
