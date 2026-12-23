# Chip dataset: alignment operator comparison (2026-12-21)

Handoff step 3: compare the alignment operators on XRF and ptychography using Sinogram
Metrics before and after. Script: `compare_alignment.py`. Run on Windows, CPU only.

## Data

From `Dataset\Chip` in Dropbox. All three `.emd` files have 181 frames, one per angle
(-90 to +90 deg in 1 deg steps). Their scan IDs match the angle CSV, `ptycho output`, `sam2`
and the used rows of `sam2_xrf`, and their angles agree with the CSV to within 0.002 deg.
The two TIFF stacks (184 and 75 frames) do not match the angles; don't use them.

| Stack | Array | Size (angle, dim2, dim3) | Values |
|---|---|---|---|
| Ptychography | `Phase` in `Ptycho_Source_object.emd` | 181 x 378 x 268, 7.84 nm | signed, about half negative |
| XRF | `Cu_K` in `PyXRF_Source_elements.emd` | 181 x 200 x 140, 15 nm | non-negative |

## Settings that differ from the defaults

- **rotation_axis = 1 (Array X).** The -90 deg frame matches the +90 deg frame mirrored
  along dim2 (NCC 0.81 phase, 0.92 Cu) far better than mirrored along dim3 (0.44, 0.71),
  so the axis runs along dim3, which is array x in Tomviz.
- **clip_nonnegative off for phase**, which is signed. Clipping would zero half the data.
  CoM alignment also assumes positive mass, so its phase result is not meaningful.
- Everything else at the operator defaults. Sinogram Metrics edge margin 10.

## Results

Angular difference RMS: lower is smoother between neighbouring angles. Scored only on
pixels that hold data in every frame of every result (84% of the ptycho frame, 50% of
the XRF frame), so the blank borders that shifting creates don't count.

| Method | Ptycho phase | XRF Cu | Time (ptycho / XRF) |
|---|---|---|---|
| None (original) | 0.642 | 0.198 | |
| CoM + cross-correlation | 0.483 | 0.075 | 7 s / 3 s |
| Translation only | 0.221 | 0.074 | 41 s / 10 s |
| Event affine (default) | 0.219 | 0.074 | 54 s / 12 s |
| Event full affine | 0.219 | 0.074 | 49 s / 12 s |
| CoM + CC, then event affine | 0.218 | 0.074 | 63 s / 13 s |

- **XRF:** every method cuts the angular residual to about 37% of the original, and they
  are within 2% of each other.
- **Ptychography:** the AlignTomographyStack methods cut it to about 34%. CoM + CC alone
  reaches only 75%, as expected for signed phase.
- **Affine events:** both modalities independently report one at frame 135 (+45 deg),
  about 2.5% smaller with 1.3% shear; XRF also reports frame 46 (-44 deg), about 1.7% larger.
  Event full affine adds almost nothing over event affine.
- **CoM + CC then event affine** has the lowest high-pass score (ptycho 0.266 vs 0.277),
  which suggests extra blur from resampling twice, not better alignment.
- The differences between the AlignTomographyStack methods are too small to choose
  between on these metrics. Smoother is not proof of correct registration.

## Scan geometry: piezo switch at 45 degrees

`sam2` shows the scan width changing with angle as 3 um / max(|cos theta|, |sin theta|), with
200 points throughout. That is intended, not an error: the X and Y scanning piezos sit on
top of the rotation stage, so a step along the sample's x axis projects onto the
beam-perpendicular direction as step x cos theta. Widening the scan by 1/cos theta keeps the
projected pixel at 15 nm, and past |theta| = 45 deg the scan switches to the other piezo
(sin theta). The 15 nm label in the EMD is therefore correct, provided the angles are.

(An earlier version of this file wrongly said the pixel grew to 21.2 nm at 45 deg. That
ignored the cos theta projection.)

What remains, and what `MLLstagefix_t.py` corrects:

- **Calibration of the two piezos.** If they differ, the magnification jumps where the
  scan changes piezo. The aligners found exactly that: scale events at frame 46
  (-44 deg, about +1.7%) and frame 135 (+45 deg, about -2.5%) in XRF, and frame 135 in
  ptychography. Frames 46 and 135 are also where the scan centre jumps by about 2.6 um.
- **An angle offset** between nominal and true angle, which gives a smooth
  cos(true)/cos(nominal) magnification drift that the aligners do not model.

Event affine already absorbs the jumps as bounded scale events; the angle-offset drift is
not corrected by any of the methods compared here.

## Stage fix: fitted parameters

`fit_stagefix.py` measures the scan-direction scale between every pair of neighbouring
frames (the aligner's ECC affine) and fits the stage model to the 180 ratios.

| Fit | angle_shift | scaling_Z / scaling_X |
|---|---|---|
| Ptychography alone | -0.20 deg | 1.019 |
| XRF alone | -0.12 deg | 1.021 |
| **Joint (used)** | **-0.159 deg** | **1.0198** |

- After correction the scale jumps at the piezo switch are within 0.3% in both
  modalities (raw: +1.7% at -45 deg, -2.5% at +45 deg); the frame-to-frame scale noise
  elsewhere is unchanged (0.12%). For ptychography this holds only when the zero-padded
  border is cropped from the measurement; see below.
- Holding the offset at the usual 1-5 deg makes the fit much worse: residual 0.0013 at
  0 deg, 0.0033-0.0044 at +/-1 deg, 0.0068-0.0080 at +/-2 deg, 0.018-0.019 at +/-5 deg.
  The Z/X ratio stays 1.020 whatever the offset. For this scan the angle offset is small.
- `skimage.rescale` (used by the original MLLstagefix_t) rounds each frame to whole
  pixels, so the applied scale moves in steps of about 0.3%, as large as the correction.
  The operator now scales by the exact factor (scipy affine_transform, cubic).

## Stage fix: comparison rerun

Same comparison on the corrected stacks (`*_stagefix_*` files). Angular difference RMS on
common coverage:

| Method | Ptycho raw | Ptycho fixed | XRF raw | XRF fixed |
|---|---|---|---|---|
| None | 0.642 | 0.634 | 0.198 | 0.218 |
| CoM + CC | 0.483 | 0.476 | 0.075 | 0.077 |
| Translation only | 0.221 | **0.218** | 0.074 | 0.076 |
| Event affine | 0.219 | 0.223 | 0.074 | 0.076 |
| Event full affine | 0.219 | 0.223 | 0.074 | 0.076 |
| CoM + CC, then event affine | 0.218 | 0.225 | 0.074 | 0.077 |

- **XRF:** after the fix the event-affine aligners find no scale events at all (before:
  frames 46 and 135). The scores are not comparable with the raw ones: the common
  coverage changed from 50% to 76% of the frame.
- **Ptychography:** translation only improves slightly. Event affine gets worse: it now
  reports false scale events of about 1.8% at frames 46, 50 and 58. Phase has non-zero
  background up to the frame edge, so the zero border the fix adds (4 px each side)
  is a hard edge that ECC registers on. The same bias appeared in the scale measurement
  until the border was cropped.
- **Recommendation:** stage fix, then translation-only alignment. The fix already
  removes the scale changes that event affine was there to absorb. For ptychography,
  filling the border with edge values instead of 0 would remove the false events.

## The operator in Tomviz

`Tomviz-HXN-Functions\hxn_functions\MLLStageFix.py` / `.json` (label "MLL Stage Scaling
Fix (HXN)", runs in Tomviz's own Python, listed in `setup_operators.py`). Parameters:
rotation axis (default Array X, as EMD files load), angle offset, scaling_X, scaling_Z.
Defaults are neutral (no change); set the fitted values for each cycle. Tested on the
chip XRF file with all 14 arrays: same result as the validated copy, tilt angles kept,
and the smoke test passes. Not yet tried in the Tomviz GUI.

## Suggested next steps

1. Optionally give MLLStageFix an edge-value border, then rerun ptychography alignment.
2. Check how the ptycho EMD was assembled: its pixel size comes from the reconstruction,
   not the scan, but the piezo calibration still affects the probe positions.
3. Then reconstruct (Tilted TV, ToMoBAR, PFITRE) from one aligned stack. ToMoBAR and
   PFITRE need the NVIDIA driver update first.

## Files here

- `MLLstagefix_centered.py`, `fit_stagefix.py`, `stagefix_fit.json`: the working copy of
  the stage fix, the fit script, and the fitted parameters with before/after checks.
- `ptycho_<method>.emd`, `xrf_<method>.emd`: aligned stacks with angles and scan IDs;
  they should open in Tomviz as tilt series (not yet tried in the GUI).
- `*_summary.json`: all metrics, shifts and timings. `*_metrics.json`: per-run Sinogram
  Metrics reports. `*_transforms.npy` and `*_report.json`: the aligners' transforms and
  detected events.

## Finding the parameters with the Scan button (MSE vs offset and scaling)

`scan_stage_parameters()` in `MLLStageFix.py` (the widget's Scan button) uses only the
projections within 2 deg of +45 and -45 deg: 6 pairs, each one X-piezo frame and one
Z-piezo frame. For every (angle offset, scaling_Z) on a 41 x 41 grid it fixes the pair,
removes their translation and takes the normalized MSE of their scan-direction
gradients. +45 and -45 move in opposite directions with the offset, which separates
it from the Z/X ratio.

| Data | Angle offset | scaling_Z | Time |
|---|---|---|---|
| Ptychography | -0.25 deg | 1.0187 | 7 s |
| XRF | -0.27 deg | 1.0189 | 11 s |
| Earlier fit (all pairs, ECC) | -0.16 deg | 1.0198 | |

Plain-intensity MSE found XRF (-0.35 deg, 1.020) but not ptychography (-1.6 deg,
0.989; the answer moved with the settings): slow phase background and the change in
content between angles outweigh a 2% scale. Gradients fixed that, and made the dip in
the scaling_Z curve 5-10 times deeper.
