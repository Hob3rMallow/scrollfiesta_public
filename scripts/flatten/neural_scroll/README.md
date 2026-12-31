# The MLP (neural scroll)

One small network per scroll returns the radius of every turn at once, in order. Meshes and a surface prediction go
in. One flat strip with a scanner position behind every pixel comes out.

```sh
python -m pip install -r requirements.txt
python demo.py output          # a made-up roll with a known answer, about a minute
python run.py --help           # your own scroll
```

[How it works, results on four scrolls and the limits](../../../docs/NEURAL_SCROLL.md)

| Stage | File |
|---|---|
| Box, axis, grid | `frame.py` |
| Points from meshes | `mesh_evidence.py` |
| Winding depth | `flux.py`, `orient.py` |
| Turn numbers | `anchors.py` |
| Prediction along rays | `volume.py` |
| The network and its training | `field.py`, `train.py` |
| Refinement | `refine.py` |
| Flat strip, lookup, tifxyz | `flatten.py`, `query.py`, `export.py` |
| Checks | `probe.py`, `sections.py`, `demo.py` |

`run.py` runs all stages, or goes on from one of them with `--start`.
