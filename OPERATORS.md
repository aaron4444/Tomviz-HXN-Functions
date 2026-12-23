# Tilted-axis operators (schema v2)

In `alignment/`, `reconstruction/`, `preprocessing/` and `other/`.

Each node is a pair: `Name.py` + `Name.json`. Tested against the real `tomviz-pipeline` 3.2.2 runtime.

| Node | Purpose |
|---|---|
| AlignTomographyStack | wraps `align_tomography_stack` (translation / event_affine / event_full_affine) |
| ResampleSavedTransforms | applies saved transforms (.npy) to a stack |
| NormalizeFrameSums | equalizes per-frame sums |
| FuseModalities | deconvolves element maps with the probe and sharpens them with the ptychography phase (three inputs), after Schwartz et al., npj Comput. Mater. 8, 16 (2022); panel tests per element whether the phase helps |
| ProbeDeconvolution | sharpens and denoises maps with the measured ptychography probe (two inputs); TV or BM3D; panel suggests the strength (needs `tomviz_build/operator-preview-widget.patch`) |
| MLLStageFix | rescales projections for the X/Z piezo calibration and angle offset (scan switches piezo at 45 deg); refit each cycle with the Scan button (needs `tomviz_build/hxn-widgets.patch`; same correction as MLLStageCorrection, so use only one) or `scan_stage_parameters()`; runs in Tomviz's own Python |
| SinogramMetrics | alignment quality metrics (pass-through) |
| AlignCoMCrossCorrelation | GENFIRE-style pre-alignment (CoM + cross-correlation) |
| GenfireAngularRefinement | reconstruct-reproject-NCC angle/shift refinement (angles off by default) |
| FindRotationCenter | single-slice center estimate |
| FindRotationAxis | center + axis tilt -> rotation_axis.json |
| ReconstructTiltedTV | tilted-axis SART/SIRT + TV |
| ReconstructToMoBAR | FBP, Fourier, Landweber, SIRT, CGLS, or FISTA with TV, ROF, Huber TV, TGV, wavelet, non-local means or quadratic smoothing; panel compares them on one slice (needs `tomviz_build/operator-preview-widget.patch`) |
| ReconstructRESIRE | tilted-axis RESIRE gradient descent (Pham et al., Sci. Rep. 13, 5624, 2023) |
| OpenOperatorTester | opens `operator_tester.py` with a copy of the data (pass-through) |
| ReconstructPFITRE | tilted-axis ADMM with the PFITRE CNN (github.com/chonghangzhao/PFITRE); needs its weights, torch, torchvision |

## Dependencies
- The `tomo_recon` folder (tomography_workflow.py, find_rotation_center.py, recon_tomo_tv_tilted.py, align_tomography_normalized.py). Set every node's `code_dir` to it.
- `rotation_axis` param: 0 = axis along array y (TIFF-loaded stacks), 1 = array x (tomviz convention, HXN `.emd` files; default).
- PFITRE: clone the repo, download `ckpt_PFITRE.pth` (README link), set `pfitre_dir` and `weights_file`.

## Testing (needs `pip install tomviz-pipeline==3.2.2`, tomviz/python, torch, torchvision)
`tests/` scripts have hard-coded paths (/home/claude/work/...) - edit the CODE/FUNCS/PF constants first.
Not tested: GUI parameter dialogs, external-process executor, GPU, real PFITRE weights (tests used random weights).
