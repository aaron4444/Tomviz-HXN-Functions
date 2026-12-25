# Tilted-axis operators (schema v2)

In `alignment/`, `reconstruction/`, `preprocessing/` and `other/`.

Each node is a pair: `Name.py` + `Name.json`. Tested against the real `tomviz-pipeline` 3.2.2 runtime.

| Node | Purpose |
|---|---|
| AlignTomographyStack | wraps `align_tomography_stack` (translation / event_affine / event_full_affine) |
| ResampleSavedTransforms | applies saved transforms (.npy) to a stack |
| NormalizeFrameSums | equalizes per-frame sums |
| CleanTiltSeries | flat phase background, equal brightness from line totals along the axis, finds (or removes) tilts where the sample leaves the scan |
| SelfAbsorption | corrects soft XRF lines for absorption in the sample, with the reconstruction of a hard line; fits strength and detector side; needs an aligned series with the axis in the middle column |
| FuseModalities | deconvolves element maps with the probe and sharpens them with the ptychography phase (three inputs), after Schwartz et al., npj Comput. Mater. 8, 16 (2022); panel tests per element whether the phase helps |
| FuseHAADF | the same for EDS or EELS maps and HAADF images (two inputs, matched by tilt angle), Gaussian blur and power of the intensities found from the data |
| SparseInpainting | completes sparsely scanned maps by dictionary learning (own implementation of BPFA: Zhou et al., IEEE Trans. Image Process. 21, 130 (2012); Stevens et al., Microscopy 63, 41 (2014)), optionally guided by phase or HAADF |
| DiffusionFusion | experimental: the same, and sharpens, with a conditional diffusion model (EDM: Karras et al., 2022) trained on simulated maps; also gives an uncertainty; needs torch and `fusion_diffusion.pth` |
| FuseTomography | 3D fusion: reconstructs all elements at once so that they also explain the phase projections, after Schwartz et al., Nat. Commun. 15, 3555 (2024); tilted axis |
| FuseTomographyHAADF | the same for EDS and a HAADF tilt series with its own tilt angles |
| ProbeDeconvolution | sharpens and denoises maps with the measured ptychography probe (two inputs); TV or BM3D; panel suggests the strength (needs `tomviz_build/operator-preview-widget.patch`) |
| MLLStageFix | rescales projections for the X/Z piezo calibration and angle offset (scan switches piezo at 45 deg); refit each cycle with the Scan button (needs `tomviz_build/hxn-widgets.patch`) or `scan_stage_parameters()`; runs in Tomviz's own Python |
| SinogramMetrics | alignment quality metrics (pass-through) |
| AlignCoMCrossCorrelation | GENFIRE-style pre-alignment (CoM + cross-correlation) |
| GenfireAngularRefinement | reconstruct-reproject-NCC angle/shift refinement (angles off by default) |
| ProjectionMatching | refines a rough alignment against its own reconstruction and puts the untilted axis in the middle column; needs CuPy |
| FindRotationCenter | single-slice center estimate |
| FindRotationAxis | center + axis tilt -> rotation_axis.json |
| ReconstructTiltedTV | tilted-axis SART/SIRT + TV, or accelerated SIRT on the GPU |
| ReconstructToMoBAR | FBP, Fourier, Landweber, SIRT, CGLS, or FISTA with TV, ROF, Huber TV, TGV, wavelet, non-local means or quadratic smoothing; panel compares them on one slice (needs `tomviz_build/operator-preview-widget.patch`) |
| ReconstructRESIRE | tilted-axis RESIRE gradient descent (Pham et al., Sci. Rep. 13, 5624, 2023) |
| SeparateParticles | numbers every particle of a dense lattice: joint fit of all particles, or watersheds from several kinds of seeds; panel compares them (needs `tomviz_build/operator-preview-widget.patch`) |
| LatticePeaks | finds lattice peaks in k-space, sorts them into domains with hkl, filters each back to real space (outputs: volume, k-space); panel to pick a domain |
| BondOrder | local bond order q4 and q6 of each particle, and crystal domains from symmetry-specific bond order (Logan, Michelson et al., J. Chem. Phys. 2023, arXiv:2309.15939); simple, face- and body-centered cubic, diamond; finds particles like SeparateParticles or reads its table (outputs: volume, table) |
| OpenAssistant | opens Claude Code in this repository with a copy of the data and a question (pass-through) |
| OpenOperatorTester | opens `operator_tester.py` with a copy of the data (pass-through) |
| ReconstructPFITRE | tilted-axis ADMM with the PFITRE CNN (github.com/chonghangzhao/PFITRE); needs its weights, torch, torchvision |

## Dependencies
- The `tomo_recon` folder (tomography_workflow.py, find_rotation_center.py, recon_tomo_tv_tilted.py, align_tomography_normalized.py). Set every node's `code_dir` to it.
- `rotation_axis` param: 0 = axis along array y (TIFF-loaded stacks), 1 = array x (tomviz convention, HXN `.emd` files; default).
- PFITRE: clone the repo, download `ckpt_PFITRE.pth` (README link), set `pfitre_dir` and `weights_file`.

## Testing (needs `pip install tomviz-pipeline==3.2.2`, tomviz/python, torch, torchvision)
`tests/` scripts have hard-coded paths (/home/claude/work/...) - edit the CODE/FUNCS/PF constants first.
Not tested: GUI parameter dialogs, external-process executor, GPU, real PFITRE weights (tests used random weights).
