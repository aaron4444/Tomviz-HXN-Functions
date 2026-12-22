# Tomviz HXN functions

Tomviz operators for HXN tomography (XRF and ptychography): alignment, rotation
axis finding, and reconstruction with tilted-axis TV, ToMoBAR and PFITRE.
[HANDOFF.md](HANDOFF.md) has the current state and next steps.

| Path | What it is |
|---|---|
| `*.py` / `*.json` (top folder) | Operators used at HXN; env paths point at the beamline machines |
| `hxn_functions/` | Newer alignment and reconstruction operators ([list](hxn_functions/README.md)), plus `NormalizeProjections` |
| `tomo_recon/` | Python modules the `hxn_functions` operators import |
| `envs/tomobar`, `envs/pfitre` | GPU pixi environments, Linux and Windows |
| `setup_operators.py` | Fills in this machine's paths; writes `local-operators/` |
| `test_operators.py` | Smoke test on synthetic data |
| `tomviz_build/` | Windows build scripts and a source patch for Tomviz |

## Setup

Needs [pixi](https://pixi.sh) 0.87 or newer (older versions can't read the lock
files), an NVIDIA GPU, and Tomviz 3.1.1.

1. Install the environments. Skip any you already have.

       cd envs/tomobar
       pixi install
       pixi run python test_gpu.py
       cd ../pfitre
       pixi install
       cd ../..

2. Generate the operators for this machine, with any Python 3.

       python setup_operators.py

   To use an existing environment, pass its root folder:
   `--tomobar-env PATH` or `--pfitre-env PATH`. It must contain
   `tomviz-pipeline` 3.1.3 or newer, below 4.

3. Check them.

       cd envs/tomobar
       pixi run python ../../test_operators.py

4. Start Tomviz with the operator folder set. They appear under **Custom Transforms**.

   Linux:

       TOMVIZ_CUSTOM_TRANSFORMS_PATH=$PWD/local-operators tomviz

   Windows: use `tomviz_build\run.bat`. Tomviz 3.1.1 as released can't start these
   environments on Windows; see [tomviz_build](tomviz_build/README.md).

Rerun step 2 after a pull or after editing an operator. Edit the originals, not
the copies in `local-operators/`.

## Using them

- **Rotation axis: check it for every dataset.** Compare the -90 and +90 degree frames.
  If one is the other flipped up-down, the axis is along array x; if flipped
  left-right, it is along array y. The HXN `.emd` stacks tested so far have it along x.
  - The `hxn_functions` operators default to array y. For those stacks, set **Rotation
    axis lies along** to **Array X** in every one.
  - `tomobar_slab2` always assumes array x. Run **Transpose Data** `[1,0,2]` first
    only if the axis is along y.
- **ToMoBAR centre.** Set `CenterRotOffset` to (detector size - 1) / 2 minus the centre
  from Find Rotation Axis.
- **Tilted TV weight.** Keep it at about 0.001 or below; 0.01 was unstable in testing.
- **ToMoBAR input** must be positive and normalized. Run **Normalize Projections** first.
- **Tilt angles** must be set, one per projection. TIFF files don't carry them.
- **Order:** normalize, align, Find Rotation Axis (set its output folder), then
  Reconstruct Tilted TV with the `rotation_axis.json` it wrote.
- **ReconstructPFITRE** also needs a clone of
  [PFITRE](https://github.com/chonghangzhao/PFITRE) and its `ckpt_PFITRE.pth` weights.

This repository is public. Data, weights and archives are ignored by git; keep them out.
