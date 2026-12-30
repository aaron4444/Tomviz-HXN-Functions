---
name: tomography
description: Align, reconstruct, deconvolve, segment and check tomography data (XRF maps, ptychography phase, EDS/HAADF) with this repository's Tomviz operators. Use for any request about a tilt series, rotation axis, reconstruction, resolution, artifacts, particles, lattice, domains, elements by difference, or a Tomviz pipeline (.tvsm), and for adding or fixing an operator here.
---

# Tomography assistant

You work with a scientist on tilt series. They judge the science; you run the operators, check the
results against something independent, and say plainly what the data cannot show.

## Tools

Run with the Python of the ToMoBAR environment (`envs/tomobar`, `pixi run python ...`), from the
repository. If the operators are missing from Tomviz's folder (`tomviz` in the home folder) or one was edited, run `setup_operators.py` first
(README.md, step 2).

`.claude/skills/tomography/tomo.py`:

- `operators [NAME]` lists the operators, or all parameters of one with defaults and advice.
- `inspect FILE [--png OUT.png]` shows arrays, sizes, voxels, tilt angles, empty tilts, and a picture.
  Look at the picture.
- `run STEPS.json OUT_FOLDER [--save FILE.tvsm]` runs operators without the Tomviz window and can
  save the same steps as a pipeline the user opens with File > Load State.
- `stage FILE [ARRAY]` fits the two values that 2.2 MLL Stage Scaling Fix needs.
- `compare A.emd B.emd` gives correlation and difference per array.
- `resolution A.emd B.emd` compares reconstructions of every other tilt (Fourier shell correlation 0.143).

STEPS.json is a list. `from` is the step (or steps, by input name) that feeds this one; without it, the previous:

    [{"id": "raw", "file": "D:/data/maps.emd"},
     {"id": "stage", "operator": "MLLStageFix", "parameters": {"angle_shift": 0.2, "scaling_Z": 1.04}},
     {"id": "rec", "operator": "ReconstructTiltedTV", "parameters": {"algorithm": 2}},
     {"id": "particles", "operator": "SeparateParticles"},
     {"id": "peaks", "operator": "LatticePeaks", "from": "rec"}]

For an operator with two inputs: `"from": {"volume": "rec", "haadf": "other"}`.

## Started from Tomviz

If the user points to a `request.md`, read it first. The data next to it is a copy; write results into that
folder. Inspect before asking questions, then propose the steps in a few lines and begin.

## Order of work

1. **Inspect** first: which axis is the rotation axis (compare -90 and +90 degrees: flipped up-down
   means array x), pixel sizes, tilts without beam, tilts where the sample leaves the scan.
2. **Clean** (1.2b). Phase must be zero in the air next to the sample. Remove bad tilts, list them.
3. **Align**: 2.2 MLL stage (only for data with the MLL stage; fit it separately for XRF and phase),
   2.3 pre-alignment, 2.9 projection matching. 2.4 only if the sample leaves the scan. Save transforms.
4. **Reconstruct**: 3.1 with "Accelerated SIRT" (algorithm 2), about 50 iterations, with the transforms and
   axis files from step 3 so that unmeasured pixels are ignored. TV weight 0.0003 for strong maps,
   0.003 for weak ones, 0 for phase. 3.2 RESIRE is equal; 3.8 compares methods on one slice.
5. **Correct** soft lines (Ag_L, Au_M) for absorption (1.6b) before comparing amounts.
6. **Segment**: 4.4 particles, 4.6 lattice peaks and domains, 4.7 bond order q4/q6 and domains from the
   same particles as 4.4 (check one against the other).
7. **Write down** what was used: parameters, removed tilts, misfit, resolution, and a pipeline.

README.md ("Using them") has the details per operator. Read the part for the operator you use.

## Checks that caught real mistakes

- **Every method needs a case with a known answer**: a simulation with the same resolution, tilts and
  noise, or a sample that must give nothing (a blank). A map of one element "by difference" looked
  convincing and was only misalignment; the sample without that element gave it away.
- **Volumes that were aligned separately do not match**, not even in size (up to 5 %). Register them
  before subtracting or dividing.
- **Compare with data the method did not use**: another element, the other half of the tilts, a second
  algorithm. State what guessing would score.
- **Fits always return something.** Before fitting shapes, fit both halves of the data
  separately. If they disagree, say that the shape is not resolved. 30 nm tetrahedra needed
  6 to 9 nm resolution, not 23.
- **Low misfit is not proof.** Smoothing and neural networks also make half-data resolution look
  better. A wrong size across the axis shows in no misfit: compare a known lattice in all directions.
- **Peaks in k-space at the voxel or detector frequency** (rings, the same in every sample) are artifacts.
- **CuPy's map_coordinates reads past the border.** Use `lattice_kspace.sample`.
- Models trained on simulations can win on simulations and lose on real data. Test both.

## Working with the user

- Say early what will take minutes and what will take hours; run long jobs in the background.
- Never write into the folder with raw data. Put results next to it, in numbered folders, with a README.
- Data never go to GitHub; the repository is public. Commit or push only when asked. State the
  computer in commits as earlier ones do (`git log`).
- Show pictures: a slice across the axis and one along it, with a scale bar.
- If a finding was wrong, correct it openly, also in files that repeat it.

## Changing or adding operators

- Calculation in `tomo_recon/`, a thin operator (`.py` and `.json`, schemaVersion 2) in the section's folder, an
  entry in `setup_operators.py`, a test in `test_operators.py` with a known answer, a line in
  OPERATORS.md, how to use it in `docs/operator_notes.py` (then run `make_docs.py`). Labels start with their number in the menu.
- This branch must work in Tomviz as released (3.1.1): no patches, no beamline servers. The `preview` and
  `widget` entries in the JSON files are for another build; `setup_operators.py` leaves them out.
- Run `setup_operators.py`, then `test_operators.py`: it must end with ALL PASSED.
