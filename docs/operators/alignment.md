# Alignment

This category contains 8 operator(s).

:::{class} MLLStageFix
__2.2 Alignment: MLL Stage Scaling Fix__

Rescale each projection along the scan direction to correct the X/Z piezo calibration difference (the scan switches piezo at |angle| = 45 deg) and the angle offset. Factors: cos(a - angle_shift)/cos(a) * scaling_X for |a| < 45, |sin(a - angle_shift)/sin(a)| * scaling_Z for |a| >= 45. Keep scaling_X at 1; only the Z/X ratio matters. Refit the values each beamtime cycle. Run before alignment.
:::{method} transform(self, inputs, rotation_axis=1, angle_shift=0.0, scaling_X=1.0, scaling_Z=1.0)
:::
How to use
: Only for data taken with the MLL stage, before alignment. Fit the two values with `tomo.py stage FILE` (README, Using them), separately for XRF maps and phase, and again for each beamtime cycle. Without it the volume has the wrong size across the axis, which no misfit shows.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. The scan direction is perpendicular to the rotation axis. EMD files loaded in Tomviz use Array X; a TIFF stack with a vertical axis is Array Y.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __angle_shift__ (*double*) - Angle offset (deg). Offset between nominal and true angle: true = nominal - angle_shift. Chip dataset, Dec 2026 fit: -0.16.

    - default: `0.0`
    - precision: 3 decimal places

: - __scaling_X__ (*double*) - scaling_X (X piezo, |angle| < 45). X piezo calibration factor. Keep at 1 and set scaling_Z relative to it.

    - default: `1.0`
    - minimum: `0.5`
    - maximum: `1.5`
    - precision: 4 decimal places

: - __scaling_Z__ (*double*) - scaling_Z (Z piezo, |angle| >= 45). Z piezo calibration relative to X. Usually 2-4% from 1. Chip dataset, Dec 2026 fit: 1.0198.

    - default: `1.0`
    - minimum: `0.5`
    - maximum: `1.5`
    - precision: 4 decimal places

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `MLLStageFix.py`

: - **JSON descriptor:** `MLLStageFix.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} AlignCoMCrossCorrelation
__2.3 Alignment: Pre-alignment (cross-correlation + center of mass)__

Align along a VERTICAL tilt axis by cross-correlating rotation-invariant row profiles, and perpendicular to it by moving each projection's center of mass onto the cos/sin trajectory. Resamples original intensities once; angles unchanged.
:::{method} transform(self, inputs, **parameters)
:::
How to use
: The usual first alignment, after 2.2. The whole sample must be in the image at every tilt.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __align_vertical__ (*bool*) - Align along tilt axis (cross-correlation)

    - default: `True`

: - __align_horizontal__ (*bool*) - Align perpendicular (center of mass)

    - default: `True`

: - __max_vertical_shift__ (*double*) - Max vertical shift (px)

    - default: `20.0`
    - minimum: `1.0`
    - maximum: `1000.0`
    - precision: 1 decimal places

: - __vertical_iterations__ (*int*) - Vertical reference iterations

    - default: `4`
    - minimum: `1`
    - maximum: `20`

: - __background__ (*string*) - COM background (number or 'edge')

    - default: `0`

: - __interpolation__ (*enumeration*) - Final interpolation. How values between pixels are calculated when images are moved

    - default: `2`
    - options:
      - `0` - Linear (OpenCV)
      - `1` - Cubic (OpenCV)
      - `2` - Spline order 5 (SciPy)

: - __align_all_channels__ (*bool*) - Apply to all channels. Measure the alignment on the active channel and apply the same transforms to every other channel.

    - default: `True`

: - __clip_nonnegative__ (*bool*) - Clip negative overshoot to 0. Removes small negative values created by interpolation. Skipped for a channel that already has negative values, such as phase.

    - default: `True`

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __threads__ (*int*) - OpenCV threads

    - default: `2`
    - minimum: `1`
    - maximum: `128`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

: - __save_transforms__ (*save_file*) - Save transforms .npy (optional)

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `AlignCoMCrossCorrelation.py`

: - **JSON descriptor:** `AlignCoMCrossCorrelation.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} AlignTomographyStack
__2.4 Alignment (secondary): Align Tomography Stack__

Conservative registration of a tilt series: translation only, event-only affine, or event-only full affine. Original intensities are resampled once. Angles are not modified.
:::{method} transform(self, inputs, **parameters)
:::
How to use
: For series in which the sample leaves the scan at some tilts. On data that needs 2.2 it can hide the stretch and give a sharp volume of the wrong size.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __method__ (*enumeration*) - Method

    - default: `1`
    - options:
      - `0` - Translation only
      - `1` - Event affine
      - `2` - Event full affine

: - __translation_strategy__ (*enumeration*) - Translation strategy

    - default: `0`
    - options:
      - `0` - Preserve smooth horizontal motion
      - `1` - Full (diagnostic only)

: - __events__ (*string*) - Geometry event frames (blank = auto)

    - default: `""`

: - __smooth_spacing__ (*int*) - Smooth spline knot spacing

    - default: `35`
    - minimum: `5`
    - maximum: `1000`

: - __lags__ (*string*) - Registration lags

    - default: `1,2,4`

: - __registration_sigma__ (*double*) - Registration blur sigma (px)

    - default: `1.4`
    - minimum: `0.0`
    - maximum: `20.0`
    - precision: 2 decimal places

: - __scale_threshold__ (*double*) - Scale event threshold

    - default: `0.015`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 4 decimal places

: - __shear_threshold__ (*double*) - Shear event threshold

    - default: `0.012`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 4 decimal places

: - __max_scale__ (*double*) - Max scale change per event

    - default: `0.08`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 3 decimal places

: - __max_shear__ (*double*) - Max shear per event

    - default: `0.035`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 3 decimal places

: - __max_shift__ (*double*) - Max pairwise shift (px)

    - default: `60.0`
    - minimum: `1.0`
    - maximum: `10000.0`
    - precision: 1 decimal places

: - __interpolation__ (*enumeration*) - Final interpolation. How values between pixels are calculated when images are moved

    - default: `2`
    - options:
      - `0` - Linear (OpenCV)
      - `1` - Cubic (OpenCV)
      - `2` - Spline order 5 (SciPy)

: - __align_all_channels__ (*bool*) - Apply to all channels. Measure the alignment on the active channel and apply the same transforms to every other channel.

    - default: `True`

: - __clip_nonnegative__ (*bool*) - Clip negative overshoot to 0. Removes small negative values created by interpolation. Skipped for a channel that already has negative values, such as phase.

    - default: `True`

: - __normalize_sum__ (*bool*) - Equalize frame sums after alignment. Gives every projection the same total

    - default: `False`

: - __normalization_target__ (*string*) - Frame-sum target (mean, median, first, or number)

    - default: `mean`

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __threads__ (*int*) - OpenCV threads

    - default: `2`
    - minimum: `1`
    - maximum: `128`

: - __code_dir__ (*directory*) - Code folder (has align_tomography_normalized.py). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

: - __save_transforms__ (*save_file*) - Save transforms .npy (optional)

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `AlignTomographyStack.py`

: - **JSON descriptor:** `AlignTomographyStack.json`

: - **Runs in:** `tomobar`

:::
:::{class} ResampleSavedTransforms
__2.5 Alignment: Apply Saved Alignment Transforms__

Apply output-to-input transforms saved by Align Tomography Stack to the ORIGINAL (unaligned) tilt series. No registration is performed.
:::{method} transform(self, inputs, **parameters)
:::
How to use
: Applies an alignment again, for example to maps that were processed after it was found. Start from the unaligned series.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __transforms_file__ (*file*) - Transforms .npy. Transforms saved by the alignment. With them, pixels that were never measured are ignored

    - default: `""`

: - __interpolation__ (*enumeration*) - Final interpolation. How values between pixels are calculated when images are moved

    - default: `2`
    - options:
      - `0` - Linear (OpenCV)
      - `1` - Cubic (OpenCV)
      - `2` - Spline order 5 (SciPy)

: - __align_all_channels__ (*bool*) - Apply to all channels. Measure the alignment on the active channel and apply the same transforms to every other channel.

    - default: `True`

: - __clip_nonnegative__ (*bool*) - Clip negative overshoot to 0. Removes small negative values created by interpolation. Skipped for a channel that already has negative values, such as phase.

    - default: `True`

: - __normalize_sum__ (*bool*) - Equalize frame sums after alignment. Gives every projection the same total

    - default: `False`

: - __normalization_target__ (*string*) - Frame-sum target (mean, median, first, or number)

    - default: `mean`

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __threads__ (*int*) - OpenCV threads

    - default: `2`
    - minimum: `1`
    - maximum: `128`

: - __code_dir__ (*directory*) - Code folder (has align_tomography_normalized.py). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ResampleSavedTransforms.py`

: - **JSON descriptor:** `ResampleSavedTransforms.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} FindRotationCenter
__2.6 Alignment (secondary): Find Rotation Center, one slice__

Estimate the rotation center of one detector slice using opposite-angle symmetry, centroid and held-out FBP scores with cross-family consensus. Prints results; data unchanged. Run on the aligned stack.
:::{method} transform(self, inputs, **parameters)
:::
How to use
: A quick check on one row. It does not measure the tilt of the axis; use 2.7 or 2.9 for that.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __slice_index__ (*int*) - Detector row (-1 = middle)

    - default: `-1`
    - minimum: `-1`
    - maximum: `100000`

: - __slice_half_width__ (*int*) - Rows averaged each side

    - default: `2`
    - minimum: `0`
    - maximum: `100`

: - __center_guess__ (*double*) - Center guess (-1 = detector middle)

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 2 decimal places

: - __search_radius__ (*double*) - Search radius (px). How far from the guess to look

    - default: `25.0`
    - minimum: `1.0`
    - maximum: `10000.0`
    - precision: 1 decimal places

: - __coarse_step__ (*double*) - Coarse step (px). Step of the first search

    - default: `1.0`
    - minimum: `0.05`
    - maximum: `100.0`
    - precision: 2 decimal places

: - __fine_step__ (*double*) - Fine step (px). Step of the final search

    - default: `0.2`
    - minimum: `0.01`
    - maximum: `10.0`
    - precision: 2 decimal places

: - __max_recon_angles__ (*int*) - Max angles for FBP scores

    - default: `60`
    - minimum: `16`
    - maximum: `1000`

: - __agreement_tol__ (*double*) - Method agreement tolerance (px)

    - default: `1.5`
    - minimum: `0.05`
    - maximum: `100.0`
    - precision: 2 decimal places

: - __background__ (*string*) - Background (number or 'edge')

    - default: `0`

: - __nonnegative__ (*bool*) - Signal is nonnegative

    - default: `True`

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

: - __diagnostics_png__ (*save_file*) - Save diagnostics PNG (optional)

    - default: `""`

Results
: - __volume__ - the data, unchanged; the result is printed

Implementation

: - **Python script:** `FindRotationCenter.py`

: - **JSON descriptor:** `FindRotationCenter.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} FindRotationAxis
__2.7 Alignment: Find Rotation Axis: center + tilt__

Calibrate rotation center and detector-plane axis tilt from several detector rows (robust line fit) plus full-image opposite-angle refinement. Run on the aligned stack; data unchanged. Optionally saves rotation_axis.json for the reconstruction node.
:::{method} transform(self, inputs, **parameters)
:::
How to use
: Run on the aligned series and set the output folder. Give the `rotation_axis.json` it writes to the reconstruction operators.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __n_calibration_slices__ (*int*) - Calibration rows

    - default: `10`
    - minimum: `3`
    - maximum: `200`

: - __calibration_rows__ (*string*) - Explicit rows (blank = automatic)

    - default: `""`

: - __slice_half_width__ (*int*) - Rows averaged each side

    - default: `2`
    - minimum: `0`
    - maximum: `100`

: - __center_guess__ (*double*) - Center guess (-1 = detector middle)

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 2 decimal places

: - __search_radius__ (*double*) - Search radius (px). How far from the guess to look

    - default: `25.0`
    - minimum: `1.0`
    - maximum: `10000.0`
    - precision: 1 decimal places

: - __coarse_step__ (*double*) - Coarse step (px). Step of the first search

    - default: `1.0`
    - minimum: `0.05`
    - maximum: `100.0`
    - precision: 2 decimal places

: - __fine_step__ (*double*) - Fine step (px). Step of the final search

    - default: `0.2`
    - minimum: `0.01`
    - maximum: `10.0`
    - precision: 2 decimal places

: - __max_recon_angles__ (*int*) - Max angles for FBP scores

    - default: `60`
    - minimum: `16`
    - maximum: `1000`

: - __agreement_tol__ (*double*) - Method agreement tolerance (px)

    - default: `1.5`
    - minimum: `0.05`
    - maximum: `100.0`
    - precision: 2 decimal places

: - __fit_tolerance__ (*double*) - Axis fit tolerance (px)

    - default: `1.5`
    - minimum: `0.05`
    - maximum: `100.0`
    - precision: 2 decimal places

: - __axis_reference_row__ (*double*) - Reference row (-1 = middle). Row at which the center applies

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 1 decimal places

: - __opposite_axis_refinement__ (*bool*) - Opposite-image refinement

    - default: `True`

: - __allow_provisional__ (*bool*) - Continue if calibration is provisional

    - default: `True`

: - __transforms_file__ (*file*) - Alignment transforms .npy for FOV mask (optional). Transforms saved by the alignment. With them, pixels that were never measured are ignored

    - default: `""`

: - __mask_margin__ (*double*) - Mask margin (px). Also ignores this many pixels next to unmeasured ones

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 1 decimal places

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

: - __output_dir__ (*directory*) - Save calibration to folder (optional)

    - default: `""`

Results
: - __volume__ - the data, unchanged

: - __files__ - `rotation_axis.json` in the chosen folder

Implementation

: - **Python script:** `FindRotationAxis.py`

: - **JSON descriptor:** `FindRotationAxis.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} GenfireAngularRefinement
__2.8 Alignment (secondary): GENFIRE Angular + Shift Refinement__

GENFIRE-style refinement: reconstruct, reproject at angles around each measured angle, pick the best normalized cross-correlation (translation searched simultaneously), update, repeat. Run on the aligned series after calibrating the rotation axis. Writes refined tilt angles and resamples once.
:::{method} transform(self, inputs, **parameters)
:::
How to use
: After 2.3 and 2.7. Faster than 2.9 and a little less accurate. Refine the angles only if you doubt them.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __binning__ (*int*) - Binning for refinement

    - default: `2`
    - minimum: `1`
    - maximum: `16`

: - __rounds__ (*int*) - Refinement rounds

    - default: `5`
    - minimum: `1`
    - maximum: `50`

: - __search_deg__ (*double*) - Angle search +- (deg)

    - default: `3.0`
    - minimum: `0.0`
    - maximum: `20.0`
    - precision: 2 decimal places

: - __step_deg__ (*double*) - Angle step (deg)

    - default: `0.25`
    - minimum: `0.02`
    - maximum: `5.0`
    - precision: 2 decimal places

: - __max_shift__ (*double*) - Shift search +- (px, full res)

    - default: `6.0`
    - minimum: `0.5`
    - maximum: `200.0`
    - precision: 1 decimal places

: - __n_iter__ (*int*) - SART iterations per round. More fit the data more closely, noise included

    - default: `5`
    - minimum: `1`
    - maximum: `200`

: - __relaxation__ (*double*) - Relaxation. Step size; smaller is slower and calmer

    - default: `0.5`
    - minimum: `0.01`
    - maximum: `1.0`
    - precision: 2 decimal places

: - __tv_weight__ (*double*) - TV weight (0 = off). Strength of the smoothing by total variation

    - default: `0.0001`
    - minimum: `0.0`
    - maximum: `10.0`
    - precision: 6 decimal places

: - __tv_iterations__ (*int*) - TV iterations per pass

    - default: `3`
    - minimum: `0`
    - maximum: `1000`

: - __tv_step__ (*double*) - TV step

    - default: `0.05`
    - minimum: `0.0`
    - maximum: `10.0`
    - precision: 4 decimal places

: - __refine_angles__ (*bool*) - Refine tilt angles (best used with translations off)

    - default: `False`

: - __refine_shifts__ (*bool*) - Refine translations

    - default: `True`

: - __shift_only_rounds__ (*int*) - Shift-only rounds before angle search

    - default: `2`
    - minimum: `0`
    - maximum: `50`

: - __device__ (*enumeration*) - Device. Where to calculate: GPU or CPU

    - default: `0`
    - options:
      - `0` - Auto
      - `1` - CPU
      - `2` - GPU (CuPy)

: - __axis_file__ (*file*) - rotation_axis.json. The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __manual_axis__ (*bool*) - Use manual axis values instead

    - default: `False`

: - __rotation_center__ (*double*) - Manual center (px at reference row). Column of the rotation axis at the reference row, counted from 0

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 3 decimal places

: - __axis_tilt_deg__ (*double*) - Manual axis tilt (deg). Tilt of the axis in the detector plane

    - default: `0.0`
    - minimum: `-89.0`
    - maximum: `89.0`
    - precision: 3 decimal places

: - __axis_reference_row__ (*double*) - Manual reference row (-1 = middle). Row at which the center applies

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 1 decimal places

: - __interpolation__ (*enumeration*) - Final interpolation. How values between pixels are calculated when images are moved

    - default: `2`
    - options:
      - `0` - Linear (OpenCV)
      - `1` - Cubic (OpenCV)
      - `2` - Spline order 5 (SciPy)

: - __align_all_channels__ (*bool*) - Apply to all channels. Measure the alignment on the active channel and apply the same transforms to every other channel.

    - default: `True`

: - __clip_nonnegative__ (*bool*) - Clip negative overshoot to 0. Removes small negative values created by interpolation. Skipped for a channel that already has negative values, such as phase.

    - default: `True`

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __threads__ (*int*) - OpenCV threads

    - default: `2`
    - minimum: `1`
    - maximum: `128`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

: - __save_report__ (*save_file*) - Save refinement report JSON (optional)

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `GenfireAngularRefinement.py`

: - **JSON descriptor:** `GenfireAngularRefinement.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} ProjectionMatching
__2.9 Alignment: Refine by Projection Matching__

Reconstructs the series, projects the reconstruction again and moves every projection onto its reprojection, several times. Needs a rough alignment first (2.3 or 2.4). Also finds the rotation axis: afterwards it is the middle column, not tilted. Uses the active array and applies the result to all arrays.
:::{method} transform(self, inputs, code_dir='', **parameters)
:::
How to use
: The best refinement, after 2.2 and 2.3. The misfit it prints must fall clearly. Set the folder: the reconstruction needs the transforms and the `rotation_axis.json` saved there.

Inputs
: - __volume__ (*TiltSeries*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Compare the -90 and +90 degree images: mirrored up-down means array x

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __start__ (*enumeration*) - Start with the axis at. The center of mass needs a sample that is inside the image at every tilt.

    - default: `0`
    - options:
      - `0` - Center of mass of the sample
      - `1` - rotation_axis.json
      - `2` - Middle column

: - __axis_file__ (*file*) - rotation_axis.json. The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __tilt_range__ (*double*) - Search the axis tilt up to (degrees, 0 = off)

    - default: `6.0`
    - minimum: `0.0`
    - maximum: `30.0`

: - __rounds__ (*int*) - Rounds

    - default: `10`
    - minimum: `1`
    - maximum: `50`

: - __iterations__ (*int*) - Iterations of each reconstruction. More fit the data more closely, noise included

    - default: `30`
    - minimum: `5`
    - maximum: `200`

: - __max_step__ (*double*) - Largest move per round (pixels)

    - default: `2.0`
    - minimum: `0.1`
    - maximum: `50.0`

: - __clip_nonnegative__ (*bool*) - No negative values from interpolation

    - default: `True`

: - __save_dir__ (*directory*) - Save transforms and rotation_axis.json to folder. Folder for files the operator writes. Empty: none

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the aligned series, axis in the middle column

: - __files__ - transforms and `rotation_axis.json` in the chosen folder

Implementation

: - **Python script:** `ProjectionMatching.py`

: - **JSON descriptor:** `ProjectionMatching.json`

: - **Runs in:** `tomobar`

:::
