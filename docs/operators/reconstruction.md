# Reconstruction

This category contains 10 operator(s).

:::{class} ReconstructTiltedTV
__3.1 Reconstruction: SART/SIRT + TV, tilted axis__

Geometry-aware tilted-axis SART or SIRT reconstruction with 3D TV regularization. Use the aligned tilt series; geometry from rotation_axis.json (Find Rotation Axis) or manual values.
![One slice of a chip (phase, tilts from -65 to 65 degrees) with the direct method and the three methods of this operator.](../images/ReconstructTiltedTV.webp)

*One slice of a chip (phase, tilts from -65 to 65 degrees) with the direct method and the three methods of this operator.*

:::{method} transform(self, inputs, **parameters)
:::

**How it works**

Here *x* is the volume, *b* the measured projections, *A* the calculation of projections from a volume, and *Aᵀ* (backprojection) spreads projections back into the volume.

**SIRT** projects the volume, compares with the measurement, and corrects all voxels at once by the difference that is spread back. **SART** does the same after every single projection, which is faster and noisier. *C* and *R* are the sums of the columns and rows of *A*:

$$x \;\leftarrow\; \max\left(x + \lambda\, C^{-1} A^T R^{-1} (b - A x),\; 0\right)$$

**TV** steps in between remove noise and keep edges:

$$\mathrm{TV}(x) = \sum\, \sqrt{(\partial_x x)^2 + (\partial_y x)^2 + (\partial_z x)^2}$$

**Accelerated SIRT** makes each step from a point ahead of the last one (Nesterov momentum, as in FISTA). About 50 steps then do the work of many hundred.

The projector follows an axis that is tilted in the image and leaves out pixels outside the measured field.

**How to use**

The recommended reconstruction, with "Accelerated SIRT", about 50 iterations, and the axis and transforms files of the alignment. For accelerated SIRT a TV weight of 0.0003 suited strong maps, 0.003 weak ones, 0 phase; relaxation, TV iterations and TV step do not affect it. For SART and SIRT keep the TV weight at 0.001 or below.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays to reconstruct. Each one is reconstructed on its own with the same settings, so the time grows with their number.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __algorithm__ (*enumeration*) - Algorithm

    - default: `0`
    - options:
      - `0` - SART
      - `1` - SIRT
      - `2` - Accelerated SIRT (GPU; no relaxation or TV steps)

: - __n_iter__ (*int*) - Iterations. More fit the data more closely, noise included

    - default: `30`
    - minimum: `1`
    - maximum: `1000`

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

    - default: `5`
    - minimum: `0`
    - maximum: `1000`

: - __tv_step__ (*double*) - TV step

    - default: `0.05`
    - minimum: `0.0`
    - maximum: `10.0`
    - precision: 4 decimal places

: - __positivity__ (*bool*) - Enforce nonnegative. No negative values in the volume. Turn off for data with real negative values

    - default: `True`

: - __output_size__ (*int*) - Output x/y size (0 = automatic). Width of the volume across the axis, in voxels

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __device__ (*enumeration*) - Device. Where to calculate: GPU or CPU

    - default: `0`
    - options:
      - `0` - Auto
      - `1` - CPU
      - `2` - GPU (CuPy)

: - __axis_file__ (*file*) - rotation_axis.json (blank = middle of the image). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __manual_axis__ (*bool*) - Use manual axis values instead

    - default: `False`

: - __rotation_center__ (*double*) - Manual center (px at reference row, -1 = middle). Column of the rotation axis at the reference row, counted from 0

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

: - __transforms_file__ (*file*) - Alignment transforms .npy for FOV mask (optional). Transforms saved by the alignment. With them, pixels that were never measured are ignored

    - default: `""`

: - __mask_margin__ (*double*) - Mask margin (px). Also ignores this many pixels next to unmeasured ones

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 1 decimal places

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __save_every__ (*int*) - Save every N iterations (0 = off). Writes intermediate volumes as TIFF files into a new time-stamped folder.

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __save_dir__ (*directory*) - Save folder for intermediate results. Folder for files the operator writes. Empty: none

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ReconstructTiltedTV.py`

: - **JSON descriptor:** `ReconstructTiltedTV.json`

: - **Runs in:** Tomviz's own Python, or `tomobar` (GPU, faster) if it is installed

**Sources**

- P. Gilbert. Iterative methods for the three-dimensional reconstruction of an object from projections (SIRT). Journal of Theoretical Biology 36, 105-117 (1972). [10.1016/0022-5193(72)90180-4](https://doi.org/10.1016/0022-5193(72)90180-4)
- A. H. Andersen, A. C. Kak. Simultaneous Algebraic Reconstruction Technique (SART): a superior implementation of the ART algorithm. Ultrasonic Imaging 6, 81-94 (1984). [10.1177/016173468400600107](https://doi.org/10.1177/016173468400600107)
- R. Gordon, R. Bender, G. T. Herman. Algebraic Reconstruction Techniques (ART) for three-dimensional electron microscopy and X-ray photography. Journal of Theoretical Biology 29, 471-481 (1970). [10.1016/0022-5193(70)90109-8](https://doi.org/10.1016/0022-5193(70)90109-8)
- L. I. Rudin, S. Osher, E. Fatemi. Nonlinear total variation based noise removal algorithms. Physica D 60, 259-268 (1992). [10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- A. Beck, M. Teboulle. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. SIAM Journal on Imaging Sciences 2, 183-202 (2009). [10.1137/080716542](https://doi.org/10.1137/080716542)

:::
:::{class} ReconstructRESIRE
__3.2 Reconstruction: RESIRE, tilted axis__

RESIRE (Pham et al., Sci. Rep. 13, 5624, 2023): gradient descent on the projection mismatch in real space, with positivity and an optional support. Use the aligned tilt series; geometry from rotation_axis.json (Find Rotation Axis) or manual values.
![Copper in a chip after 3, 15 and 150 steps. Coarse shapes come first, then edges, and at the end also noise.](../images/ReconstructRESIRE.webp)

*Copper in a chip after 3, 15 and 150 steps. Coarse shapes come first, then edges, and at the end also noise.*

:::{method} transform(self, inputs, **parameters)
:::

**How it works**

Here *x* is the volume, *b* the measured projections, *A* the calculation of projections from a volume, and *Aᵀ* (backprojection) spreads projections back into the volume.

RESIRE minimizes the squared difference between measured and calculated projections by gradient descent. After each step negative values become 0. *n* is the number of projections, *N* the size along the beam, and *t* the step:

$$x \;\leftarrow\; \max\left(x - \dfrac{t}{n N} \sum_{i=1}^{n}\, A_i^T (A_i\, x - b_i),\; 0\right)$$

It has no smoothing, so the number of steps decides between blur and noise.

**How to use**

As good as accelerated SIRT, from a different approach: useful as a second opinion.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays to reconstruct. Each one is reconstructed on its own with the same settings, so the time grows with their number.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __n_iter__ (*int*) - Iterations. More fit the data more closely, noise included

    - default: `150`
    - minimum: `1`
    - maximum: `10000`

: - __step__ (*double*) - Normalized step t. The paper uses 2. Larger converges faster; a value that would diverge is reduced automatically.

    - default: `2.0`
    - minimum: `0.01`
    - maximum: `100.0`
    - precision: 2 decimal places

: - __support_radius__ (*double*) - Support cylinder radius (0 = off). Fraction of the half width. Voxels outside are kept at 0; use only if the whole sample is inside.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `1.5`
    - precision: 3 decimal places

: - __positivity__ (*bool*) - Enforce nonnegative. No negative values in the volume. Turn off for data with real negative values

    - default: `True`

: - __output_size__ (*int*) - Output x/y size (0 = automatic). Width of the volume across the axis, in voxels

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __device__ (*enumeration*) - Device. Where to calculate: GPU or CPU

    - default: `0`
    - options:
      - `0` - Auto
      - `1` - CPU
      - `2` - GPU (CuPy)

: - __axis_file__ (*file*) - rotation_axis.json (blank = middle of the image). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __manual_axis__ (*bool*) - Use manual axis values instead

    - default: `False`

: - __rotation_center__ (*double*) - Manual center (px at reference row, -1 = middle). Column of the rotation axis at the reference row, counted from 0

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

: - __transforms_file__ (*file*) - Alignment transforms .npy for FOV mask (optional). Transforms saved by the alignment. With them, pixels that were never measured are ignored

    - default: `""`

: - __mask_margin__ (*double*) - Mask margin (px). Also ignores this many pixels next to unmeasured ones

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 1 decimal places

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __save_every__ (*int*) - Save every N iterations (0 = off). Writes intermediate volumes as TIFF files into a new time-stamped folder.

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __save_dir__ (*directory*) - Save folder for intermediate results. Folder for files the operator writes. Empty: none

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ReconstructRESIRE.py`

: - **JSON descriptor:** `ReconstructRESIRE.json`

: - **Runs in:** Tomviz's own Python, or `tomobar` (GPU, faster) if it is installed

**Sources**

- M. Pham, Y. Yuan, A. Rana, S. Osher, J. Miao. Accurate real space iterative reconstruction (RESIRE) algorithm for tomography. Scientific Reports 13, 5624 (2023). [10.1038/s41598-023-31124-7](https://doi.org/10.1038/s41598-023-31124-7)

:::
:::{class} tomobar_slab2
__3.3 Reconstruction: ToMoBAR FISTA + TV__

CuPy 3D FISTA with optional thin-slab recon around a selected slice index (default 3 slices).
![Copper in a chip with three TV strengths. Strong smoothing removes noise and also thin lines.](../images/tomobar_slab2.webp)

*Copper in a chip with three TV strengths. Strong smoothing removes noise and also thin lines.*

:::{method} transform(self, dataset, **parameters)
:::

**How it works**

Here *x* is the volume, *b* the measured projections, *A* the calculation of projections from a volume, and *Aᵀ* (backprojection) spreads projections back into the volume.

FISTA looks for the volume that fits the projections and has little total variation:

$$\min_{x \geq 0}\;\; \dfrac{1}{2}\,\|A x - b\|^2 + \lambda\, \mathrm{TV}(x)$$

Each step moves against the gradient of the first part, removes noise by TV, and then jumps ahead in the direction of the last change:

$$x_{k+1} = \mathrm{prox}_{\lambda \mathrm{TV}/L}\left(y_k - \dfrac{1}{L} A^T(A y_k - b)\right), \qquad y_{k+1} = x_{k+1} + \dfrac{t_k - 1}{t_{k+1}}\,(x_{k+1} - x_k)$$

**How to use**

Assumes the axis along array x, not tilted, and positive normalized input (1.1). Try a thin slab first. CenterRotOffset is (detector size - 1) / 2 minus the center from 2.7.

Inputs
: - __volume__ (*volume*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __use_slab__ (*bool*) - Use thin slab (faster)

    - default: `True`

: - __slice_index__ (*int*) - Center slice (-1 = middle)

    - default: `-1`
    - minimum: `-1`

: - __slab_half_width__ (*int*) - Slab half-width (1 => 3 slices)

    - default: `1`
    - minimum: `0`

: - __fista_iterations__ (*int*) - FISTA iterations (outer)

    - default: `15`
    - minimum: `1`

: - __tv_regul_param__ (*double*) - TV regul_param

    - default: `1e-06`
    - minimum: `0.0`
    - precision: 10 decimal places

: - __tv_iterations__ (*int*) - TV iterations (inner)

    - default: `80`
    - minimum: `1`

: - __recon_mask_radius__ (*double*) - Reconstruction mask radius

    - default: `0.95`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 3 decimal places

: - __detectors_dim_h_pad__ (*int*) - DetectorsDimH_pad (pixels)

    - default: `0`
    - minimum: `0`

: - __center_rot_offset__ (*double*) - CenterRotOffset (pixels)

    - default: `0.0`
    - precision: 3 decimal places

: - __remove_nans__ (*bool*) - Replace NaN/inf with 0

    - default: `True`

: - __save_every__ (*int*) - Save every N iterations (0 = off). Writes intermediate volumes as TIFF files into a new time-stamped folder.

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __save_dir__ (*directory*) - Save folder for intermediate results. Folder for files the operator writes. Empty: none

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `tomobar_slab2.py`

: - **JSON descriptor:** `tomobar_slab2.json`

: - **Runs in:** `tomobar`

**Sources**

- D. Kazantsev, N. Wadeson, M. Basham. High performance Savu software for fast 3D model-based iterative reconstruction of large data at Diamond Light Source (ToMoBAR). SoftwareX 19, 101157 (2022). [10.1016/j.softx.2022.101157](https://doi.org/10.1016/j.softx.2022.101157)
- A. Beck, M. Teboulle. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. SIAM Journal on Imaging Sciences 2, 183-202 (2009). [10.1137/080716542](https://doi.org/10.1137/080716542)
- L. I. Rudin, S. Osher, E. Fatemi. Nonlinear total variation based noise removal algorithms. Physica D 60, 259-268 (1992). [10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- W. van Aarle et al. Fast and flexible X-ray tomography using the ASTRA toolbox. Optics Express 24, 25129 (2016). [10.1364/OE.24.025129](https://doi.org/10.1364/OE.24.025129)
- Code. [ToMoBAR](https://github.com/dkazanc/ToMoBAR)

:::
:::{class} ReconstructPFITRE
__3.4 Reconstruction: PFITRE (ADMM + CNN), tilted axis__

Tilted-axis ADMM reconstruction that uses the PFITRE CNN (Zhao et al., npj Comput Mater 2025) as the regularizer instead of TV. Same geometry inputs as the TV node. Aligned tilt series in, Volume out.
![Phase of a chip. The network removes streaks and closes edges that the missing tilts leave open.](../images/ReconstructPFITRE.webp)

*Phase of a chip. The network removes streaks and closes edges that the missing tilts leave open.*

:::{method} transform(self, inputs, **parameters)
:::

**How it works**

Here *x* is the volume, *b* the measured projections, *A* the calculation of projections from a volume, and *Aᵀ* (backprojection) spreads projections back into the volume.

PFITRE is a plug-and-play method: the problem is split into two easier ones that take turns (ADMM). The first fits the measurement, the second makes the volume look like a clean image. That second job goes to a neural network that was trained on simulated samples with missing tilts.

$$x \leftarrow \mathrm{arg\,min}_x\;\, \|A x - b\|^2 + \rho\,\|x - z + u\|^2, \qquad z \leftarrow \mathrm{CNN}(x + u), \qquad u \leftarrow u + x - z$$

A high *ρ* trusts the network more. The network and its training are the work of the PFITRE authors; the projector with a tilted axis was added here.

**How to use**

Uses a trained neural network. Start with rho 300; lower it for few tilts. Compare with 3.1, because a network can add detail. Needs the PFITRE code and weights (README, Setup).

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays to reconstruct. Each one is reconstructed on its own with the same settings, so the time grows with their number.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __regularizer__ (*enumeration*) - Regularizer. PFITRE needs the PFITRE repo folder, the pretrained weights, torch and torchvision.

    - default: `0`
    - options:
      - `0` - PFITRE network
      - `1` - None (plain ADMM baseline)

: - __pfitre_dir__ (*directory*) - PFITRE folder (has PFITRE_Net.py)

    - default: `""`

: - __weights_file__ (*file*) - PFITRE weights (ckpt_PFITRE.pth)

    - default: `""`

: - __n_iter__ (*int*) - ADMM iterations. More fit the data more closely, noise included

    - default: `10`
    - minimum: `1`
    - maximum: `200`

: - __rho__ (*double*) - Regularization weight rho. Higher = more pull toward the network output. The PFITRE demos use 20-50 for 2D slices; the data term grows with the number of angles, so scale rho up for many angles. On a 181-angle chip Cu stack 25 did not converge and 300 gave clean results.

    - default: `300.0`
    - minimum: `0.001`
    - maximum: `100000.0`
    - precision: 3 decimal places

: - __cg_iterations__ (*int*) - CG iterations per ADMM step

    - default: `15`
    - minimum: `1`
    - maximum: `500`

: - __cg_tol__ (*double*) - CG relative tolerance

    - default: `1e-05`
    - minimum: `1e-12`
    - maximum: `1.0`
    - precision: 8 decimal places

: - __normalization__ (*enumeration*) - Slice normalization before the network

    - default: `0`
    - options:
      - `0` - Min/max of each slice
      - `1` - Quantiles (for hot pixels)

: - __norm_quantile__ (*double*) - Quantile (quantile mode)

    - default: `0.02`
    - minimum: `0.0`
    - maximum: `0.49`
    - precision: 3 decimal places

: - __mask_boundary__ (*bool*) - Zero outside a circle before the network

    - default: `False`

: - __mask_ratio__ (*double*) - Circle diameter / image width

    - default: `0.95`
    - minimum: `0.1`
    - maximum: `1.0`
    - precision: 2 decimal places

: - __apply_tv__ (*bool*) - Extra per-slice TV after the network

    - default: `False`

: - __tv_weight__ (*double*) - TV Bregman weight (smaller = smoother). Strength of the smoothing by total variation

    - default: `200.0`
    - minimum: `0.01`
    - maximum: `100000.0`
    - precision: 2 decimal places

: - __positivity__ (*bool*) - Enforce nonnegative. No negative values in the volume. Turn off for data with real negative values

    - default: `True`

: - __output__ (*enumeration*) - Return

    - default: `0`
    - options:
      - `0` - Data-consistent x (as the original code)
      - `1` - Network-regularized z

: - __batch_size__ (*int*) - Slices per network batch. Smaller needs less GPU memory

    - default: `4`
    - minimum: `1`
    - maximum: `256`

: - __output_size__ (*int*) - Output x/y size (0 = automatic). Width of the volume across the axis, in voxels

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __device__ (*enumeration*) - Device. Applies to both the projector (CuPy) and the network (torch CUDA).

    - default: `0`
    - options:
      - `0` - Auto
      - `1` - CPU
      - `2` - GPU (CuPy)

: - __axis_file__ (*file*) - rotation_axis.json (blank = middle of the image). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __manual_axis__ (*bool*) - Use manual axis values instead

    - default: `False`

: - __rotation_center__ (*double*) - Manual center (px at reference row, -1 = middle). Column of the rotation axis at the reference row, counted from 0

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

: - __transforms_file__ (*file*) - Alignment transforms .npy for FOV mask (optional). Transforms saved by the alignment. With them, pixels that were never measured are ignored

    - default: `""`

: - __mask_margin__ (*double*) - Mask margin (px). Also ignores this many pixels next to unmeasured ones

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 1 decimal places

: - __replace_nonfinite__ (*bool*) - Replace NaN/Inf with 0. Invalid values become 0

    - default: `True`

: - __save_every__ (*int*) - Save every N iterations (0 = off). Writes intermediate volumes as TIFF files into a new time-stamped folder.

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __save_dir__ (*directory*) - Save folder for intermediate results. Folder for files the operator writes. Empty: none

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ReconstructPFITRE.py`

: - **JSON descriptor:** `ReconstructPFITRE.json`

: - **Runs in:** `pfitre`

**Sources**

- C. Zhao, M. Ge, X. Yang et al. Limited-angle x-ray nano-tomography with machine-learning enabled iterative reconstruction engine (PFITRE). npj Computational Materials 11, 240 (2025). [10.1038/s41524-025-01724-0](https://doi.org/10.1038/s41524-025-01724-0)
- S. V. Venkatakrishnan, C. A. Bouman, B. Wohlberg. Plug-and-play priors for model based reconstruction. IEEE GlobalSIP 2013, 945-948. [10.1109/GlobalSIP.2013.6737048](https://doi.org/10.1109/GlobalSIP.2013.6737048)
- S. Boyd et al. Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends in Machine Learning 3, 1-122 (2011). [10.1561/2200000016](https://doi.org/10.1561/2200000016)
- Code. [PFITRE](https://github.com/chonghangzhao/PFITRE)

:::
:::{class} ReconstructDOLCE
__3.4b Reconstruction: DOLCE (diffusion), limited tilt range__

For tilt series with a large missing range (about 60 to 120 degrees measured): a diffusion model trained on CT slices (Liu et al., ICCV 2023) fills in what the angles do not show, while the volume keeps fitting the measured projections. Aligned tilt series in, Volume out. What it adds is an educated guess: compare with 3.1.
![Phase of a chip. DOLCE starts from the reconstruction in the middle. Outlines are cleaner, the finest lines weaker.](../images/ReconstructDOLCE.webp)

*Phase of a chip. DOLCE starts from the reconstruction in the middle. Outlines are cleaner, the finest lines weaker.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

Here *x* is the volume, *b* the measured projections, *A* the calculation of projections from a volume, and *Aᵀ* (backprojection) spreads projections back into the volume.

DOLCE is a diffusion model that was trained on CT images. It starts from noise. In every step the network, which also sees a first reconstruction, proposes a cleaner slice, and the slice is then pulled to the measurement:

$$x \;\leftarrow\; \mathrm{arg\,min}_x\;\; \|A x - b\|^2 + \lambda\,\|x - x_{\mathrm{network}}\|^2$$

In directions that were measured the data decides, in the missing wedge the network does. Several draws with different noise show how sure it is. Network and weights are those of the DOLCE authors.

**How to use**

Only for a large missing range: 60 to 120 degrees measured. It gives better outlines and large shapes than 3.1, not better fine detail: a lattice of small particles stays smeared. Try a few slices first (about 2 to 7 s per slice and volume), and always compare with 3.1. The uncertainty shows only how much the network varies: it can be sure and wrong. Needs the DOLCE code and weights (README, Setup).

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays to reconstruct. Each one is reconstructed on its own with the same settings, so the time grows with their number.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __samples__ (*int*) - Volumes to average. Each starts from other noise. With 2 or more, their spread is saved as an uncertainty: where it is large, the network is guessing. The time grows in proportion.

    - default: `1`
    - minimum: `1`
    - maximum: `64`

: - __first_slice__ (*int*) - First slice. Along the rotation axis. Try a few slices before a whole volume.

    - default: `0`
    - minimum: `0`
    - maximum: `100000`

: - __last_slice__ (*int*) - Last slice (-1 = last)

    - default: `-1`
    - minimum: `-1`
    - maximum: `100000`

: - __tv__ (*double*) - TV of the first reconstruction. The network starts from a reconstruction with total variation. It should look clean: from a noisy one the network invents structure. Raise it for noisy data.

    - default: `0.003`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 4 decimal places

: - __weight__ (*double*) - Weight of the network. Against the measured projections. The original code corresponds to 3, which suits patients and luggage; 0.1 was best on simulated samples. Lower follows the projections, and their noise, more closely.

    - default: `0.1`
    - minimum: `0.0001`
    - maximum: `100.0`
    - precision: 4 decimal places

: - __brightness__ (*double*) - Brightness for the network. Value that bright parts of the sample get inside the network. Its training images reach about 0.05 to 0.2. The result keeps the units of the data.

    - default: `0.1`
    - minimum: `0.01`
    - maximum: `1.0`
    - precision: 3 decimal places

: - __steps__ (*int*) - Denoising steps. 20 is almost as good and twice as fast; 10 is worse.

    - default: `40`
    - minimum: `5`
    - maximum: `1000`

: - __turn__ (*bool*) - Turn the sample as in the training. The network knows missing angles only where the training had them. Without this it gained nothing over TV.

    - default: `True`

: - __seed__ (*int*) - Seed of the noise

    - default: `0`
    - minimum: `0`
    - maximum: `1000000`

: - __batch_size__ (*int*) - Slices per network batch. Lower it if the GPU runs out of memory.

    - default: `2`
    - minimum: `1`
    - maximum: `64`

: - __output_size__ (*int*) - Output x/y size (0 = automatic). Width of the volume across the axis, in voxels

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __axis_file__ (*file*) - rotation_axis.json (blank = middle of the image). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __manual_axis__ (*bool*) - Use manual axis values instead

    - default: `False`

: - __rotation_center__ (*double*) - Manual center (px at reference row, -1 = middle). Column of the rotation axis at the reference row, counted from 0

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

: - __transforms_file__ (*file*) - Alignment transforms .npy for FOV mask (optional). Transforms saved by the alignment. With them, pixels that were never measured are ignored

    - default: `""`

: - __mask_margin__ (*double*) - Mask margin (px). Also ignores this many pixels next to unmeasured ones

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 1 decimal places

: - __dolce_dir__ (*directory*) - DOLCE folder (has guided_diffusion)

    - default: `""`

: - __dolce_weights__ (*file*) - DOLCE weights (model512_all.pt)

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ReconstructDOLCE.py`

: - **JSON descriptor:** `ReconstructDOLCE.json`

: - **Runs in:** `pfitre`

**Sources**

- J. Liu et al. DOLCE: a model-based probabilistic diffusion framework for limited-angle CT reconstruction. ICCV 2023, 10464-10474. [10.1109/ICCV51070.2023.00963](https://doi.org/10.1109/ICCV51070.2023.00963)
- Code. [DOLCE](https://github.com/wustl-cig/DOLCE)

:::
:::{class} PFITRE_2d_centers
__3.5 Reconstruction: PFITRE center test, one slice__

PFITRE reconstruction of one slice at a range of center shifts, to find the sharpest one. The result is one image per shift, stacked along x.
![One copper slice of a chip with five shifts of the rotation center. The right one, here 0, has straight and sharp edges.](../images/PFITRE_2d_centers.webp)

*One copper slice of a chip with five shifts of the rotation center. The right one, here 0, has straight and sharp edges.*

:::{method} transform(self, dataset, **parameters)
:::

**How it works**

The same method as 3.4, on one slice and for several shifts of the rotation center. Look for the slice with the straightest and sharpest edges.

**How to use**

Find the shift that gives the sharpest slice, then enter it in 3.6.

Inputs
: - __volume__ (*volume*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __slice_index__ (*int*) - Slice (-1 = middle)

    - default: `-1`
    - minimum: `-1`
    - maximum: `100000`

: - __start__ (*int*) - First center shift (px)

    - default: `-20`
    - minimum: `-10000`
    - maximum: `10000`

: - __stop__ (*int*) - Last center shift (px)

    - default: `20`
    - minimum: `-10000`
    - maximum: `10000`

: - __num__ (*int*) - Number of shifts

    - default: `10`
    - minimum: `1`
    - maximum: `10000`

: - __iter__ (*int*) - Iterations

    - default: `5`
    - minimum: `1`
    - maximum: `1000`

: - __rho__ (*double*) - Regularization weight rho. Higher = more pull toward the network output. Scale it up with the number of angles.

    - default: `300.0`
    - minimum: `0.001`
    - maximum: `100000.0`
    - precision: 3 decimal places

Results
: - __volume__ - one image per shift, stacked along x

Implementation

: - **Python script:** `PFITRE_2d_centers.py`

: - **JSON descriptor:** `PFITRE_2d_centers.json`

: - **Runs in:** `pfitre`

**Sources**

- C. Zhao, M. Ge, X. Yang et al. Limited-angle x-ray nano-tomography with machine-learning enabled iterative reconstruction engine (PFITRE). npj Computational Materials 11, 240 (2025). [10.1038/s41524-025-01724-0](https://doi.org/10.1038/s41524-025-01724-0)
- Code. [PFITRE](https://github.com/chonghangzhao/PFITRE)

:::
:::{class} PFITRE_150
__3.6 Reconstruction: PFITRE, slice by slice__

PFITRE reconstruction of a range of slices, one after the other, each starting from the previous result. Leave first and last slice at 0 and -1 for the whole dataset.
![Each slice starts from the result of the slice before, which looks almost the same.](../images/PFITRE_150.webp)

*Each slice starts from the result of the slice before, which looks almost the same.*

:::{method} transform(self, dataset, **parameters)
:::

**How it works**

The same method as 3.4, in 2D and slice by slice. Neighboring slices are nearly equal, so starting from the last result saves steps.

**How to use**

Enter the shift found with 3.5. Runs the whole dataset unless you set the first and last slice.

Inputs
: - __volume__ (*volume*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __shift__ (*double*) - Center shift (px)

    - default: `0`
    - minimum: `-10000`
    - maximum: `10000`

: - __start__ (*int*) - First slice (0 = first in the dataset)

    - default: `0`
    - minimum: `0`
    - maximum: `100000`

: - __stop__ (*int*) - Last slice, included (-1 = last in the dataset)

    - default: `-1`
    - minimum: `-1`
    - maximum: `100000`

: - __num__ (*int*) - Iterations

    - default: `5`
    - minimum: `1`
    - maximum: `1000`

: - __rho__ (*double*) - Regularization weight rho. Higher = more pull toward the network output. Scale it up with the number of angles.

    - default: `300.0`
    - minimum: `0.001`
    - maximum: `100000.0`
    - precision: 3 decimal places

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `PFITRE_150.py`

: - **JSON descriptor:** `PFITRE_150.json`

: - **Runs in:** `pfitre`

**Sources**

- C. Zhao, M. Ge, X. Yang et al. Limited-angle x-ray nano-tomography with machine-learning enabled iterative reconstruction engine (PFITRE). npj Computational Materials 11, 240 (2025). [10.1038/s41524-025-01724-0](https://doi.org/10.1038/s41524-025-01724-0)
- Code. [PFITRE](https://github.com/chonghangzhao/PFITRE)

:::
:::{class} ReconstructToMoBAR
__3.8 Reconstruction: ToMoBAR Compare and Run__

All ToMoBAR methods and a choice of regularizers.
![The same slice of a chip (phase) with eight choices of method and regularizer.](../images/ReconstructToMoBAR.webp)

*The same slice of a chip (phase) with eight choices of method and regularizer.*

:::{method} transform(self, inputs, **parameters)
:::

**How it works**

Here *x* is the volume, *b* the measured projections, *A* the calculation of projections from a volume, and *Aᵀ* (backprojection) spreads projections back into the volume.

**FBP** filters the projections and spreads them back. **Fourier** puts their Fourier transforms into Fourier space and transforms back. Both are done in one step.

**Landweber**, **SIRT** and **CGLS** repeat: project, compare, correct. They differ in the size and direction of the step; CGLS needs the fewest steps and must be stopped early.

**FISTA** also uses a regularizer *R*, a rule for what a good image looks like:

$$\min_{x}\;\; \dfrac{1}{2}\,\|A x - b\|^2 + \lambda\, R(x)$$

- **TV** and **TV (ROF)**: few edges, flat areas. Best for pieces of uniform material.
- **Huber TV**: like TV, but gentle slopes are allowed.
- **TGV**: flat or evenly sloped areas, without the steps that TV makes.
- **Wavelet**: few coefficients in a wavelet transform.
- **Non-local means**: averages places that look alike.
- **Smooth gradient**: no large differences at all; it also blurs edges.

**How to use**

Set the axis, then compare methods, regularizers or strengths on a few rows with the operator tester (5.3), then run the best on all.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays to reconstruct. Each one is reconstructed on its own with the same settings, so the time grows with their number.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __method__ (*enumeration*) - Method. FISTA is the only one that uses the regularizer.

    - default: `5`
    - options:
      - `0` - FBP
      - `1` - Fourier
      - `2` - Landweber
      - `3` - SIRT
      - `4` - CGLS
      - `5` - FISTA

: - __regularizer__ (*enumeration*) - Regularizer (FISTA)

    - default: `1`
    - options:
      - `0` - None
      - `1` - TV
      - `2` - TV (ROF)
      - `3` - Huber TV
      - `4` - TGV
      - `5` - Wavelet
      - `6` - Non-local means
      - `7` - Smooth gradient

: - __strength__ (*double*) - Regularization strength. Relative to the image brightness, so it means the same for every data set. Higher is smoother.

    - default: `0.003`
    - minimum: `0.0`
    - maximum: `10.0`
    - precision: 6 decimal places

: - __iterations__ (*int*) - Iterations. CGLS needs only about 5: more adds noise. Not used by FBP and Fourier.

    - default: `30`
    - minimum: `1`
    - maximum: `5000`

: - __inner_iterations__ (*int*) - Regularizer iterations

    - default: `50`
    - minimum: `1`
    - maximum: `2000`

: - __subsets__ (*int*) - Ordered subsets (FISTA). Several updates per iteration: with 6, about 8 iterations are enough.

    - default: `1`
    - minimum: `1`
    - maximum: `24`

: - __nonnegative__ (*bool*) - Keep values positive. For Landweber, SIRT and FISTA. Untick for phase with negative values.

    - default: `True`

: - __axis_file__ (*file*) - Axis file (blank = values below). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __rotation_center__ (*double*) - Rotation center (-1 = middle). Column of the rotation axis at the reference row, counted from 0

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 4 decimal places

: - __axis_tilt_deg__ (*double*) - Axis tilt (deg). Tilt of the axis in the detector plane

    - default: `0.0`
    - minimum: `-45.0`
    - maximum: `45.0`
    - precision: 4 decimal places

: - __axis_reference_row__ (*double*) - Axis reference row (-1 = middle). Row at which the center applies

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 2 decimal places

: - __pad__ (*int*) - Detector padding (pixels)

    - default: `0`
    - minimum: `0`
    - maximum: `4096`

: - __mask_radius__ (*double*) - Circular mask radius (0 = off)

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 3 decimal places

: - __save_every__ (*int*) - Save every N iterations (0 = off). Writes intermediate volumes as TIFF files into a new time-stamped folder.

    - default: `0`
    - minimum: `0`
    - maximum: `10000`

: - __save_dir__ (*directory*) - Save folder for intermediate results. Folder for files the operator writes. Empty: none

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ReconstructToMoBAR.py`

: - **JSON descriptor:** `ReconstructToMoBAR.json`

: - **Runs in:** `tomobar`

**Sources**

- D. Kazantsev, N. Wadeson, M. Basham. High performance Savu software for fast 3D model-based iterative reconstruction of large data at Diamond Light Source (ToMoBAR). SoftwareX 19, 101157 (2022). [10.1016/j.softx.2022.101157](https://doi.org/10.1016/j.softx.2022.101157)
- D. Kazantsev et al. CCPi-Regularisation toolkit for computed tomographic image reconstruction with proximal splitting algorithms. SoftwareX 9, 317-323 (2019). [10.1016/j.softx.2019.04.003](https://doi.org/10.1016/j.softx.2019.04.003)
- W. van Aarle et al. Fast and flexible X-ray tomography using the ASTRA toolbox. Optics Express 24, 25129 (2016). [10.1364/OE.24.025129](https://doi.org/10.1364/OE.24.025129)
- A. Beck, M. Teboulle. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. SIAM Journal on Imaging Sciences 2, 183-202 (2009). [10.1137/080716542](https://doi.org/10.1137/080716542)
- L. Landweber. An iteration formula for Fredholm integral equations of the first kind. American Journal of Mathematics 73, 615 (1951). [10.2307/2372313](https://doi.org/10.2307/2372313)
- P. Gilbert. Iterative methods for the three-dimensional reconstruction of an object from projections (SIRT). Journal of Theoretical Biology 36, 105-117 (1972). [10.1016/0022-5193(72)90180-4](https://doi.org/10.1016/0022-5193(72)90180-4)
- M. R. Hestenes, E. Stiefel. Methods of conjugate gradients for solving linear systems. Journal of Research of the National Bureau of Standards 49, 409 (1952). [10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
- L. I. Rudin, S. Osher, E. Fatemi. Nonlinear total variation based noise removal algorithms. Physica D 60, 259-268 (1992). [10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- K. Bredies, K. Kunisch, T. Pock. Total generalized variation. SIAM Journal on Imaging Sciences 3, 492-526 (2010). [10.1137/090769521](https://doi.org/10.1137/090769521)
- A. Buades, B. Coll, J.-M. Morel. A non-local algorithm for image denoising. CVPR 2005, vol. 2, 60-65. [10.1109/CVPR.2005.38](https://doi.org/10.1109/CVPR.2005.38)
- Code. [ToMoBAR](https://github.com/dkazanc/ToMoBAR)

:::
:::{class} FuseTomography
__3.9a Reconstruction: 3D Fusion of XRF and Phase__

Reconstructs all elements together so that they also reproduce the ptychography phase (fused multi-modal tomography). Input: the aligned tilt series with the elements and "Phase_on_maps", which "Fuse XRF, Phase and Probe" adds.
![Titanium and copper in a chip from the maps alone and together with the phase. With 130 good tilts the change is small: thin lines get a little clearer.](../images/FuseTomography.webp)

*Titanium and copper in a chip from the maps alone and together with the phase. With 130 good tilts the change is small: thin lines get a little clearer.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

The same idea as 1.7, for volumes. All elements *xᵢ* are reconstructed at once. Each must reproduce its own maps, and together they must reproduce the phase projections *φ*:

$$\min_{x_i \geq 0}\;\; \sum_i\, \dfrac{\|h * A x_i - d_i\|^2}{2\,\sigma_i^2} \;+\; \alpha\, H\,\left(\dfrac{F(A^{\prime} \sum_i\, w_i x_i - \varphi)}{s}\right) \;+\; \beta \sum_i\, \dfrac{\mathrm{TV}(x_i)}{\sigma_i}$$

*A* and *A′* project at the angles of the maps and of the phase. They may differ, so a few slow maps can be combined with many fast images.

**How to use**

For few or weak map tilts. Run 1.7 with "Fuse the maps" unticked, align all arrays together (2.3), find the axis (2.7), then this. With many good tilts of both it changes next to nothing.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Elements. Include every element that contributes to the image.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __influence__ (*double*) - Influence of the phase. 0 ignores it, 1 is its statistical weight. Too much gives elements signal from material that has no map (their total rises).

    - default: `0.1`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __smoothing__ (*double*) - Smoothing strength (3D TV; 1 = noise level). Larger is smoother

    - default: `1.5`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __iterations__ (*int*) - Iterations. More fit the data more closely, noise included

    - default: `150`
    - minimum: `10`
    - maximum: `5000`

: - __max_shift__ (*double*) - Largest shift (pixels). Corrects small remaining shifts between the phase and the maps. 0 trusts the alignment.

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `20.0`
    - precision: 1 decimal places

: - __blur__ (*double*) - Blur of the maps in pixels. Gaussian sigma. Removed during the reconstruction; leave 0 for deconvolved maps.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `10.0`
    - precision: 2 decimal places

: - __axis_file__ (*file*) - Axis file (blank = values below). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __rotation_center__ (*double*) - Rotation center (-1 = middle). Column of the rotation axis at the reference row, counted from 0

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 4 decimal places

: - __axis_tilt_deg__ (*double*) - Axis tilt (deg). Tilt of the axis in the detector plane

    - default: `0.0`
    - minimum: `-45.0`
    - maximum: `45.0`
    - precision: 4 decimal places

: - __axis_reference_row__ (*double*) - Axis reference row (-1 = middle). Row at which the center applies

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 2 decimal places

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `FuseTomography.py`

: - **JSON descriptor:** `FuseTomography.json`

: - **Runs in:** `tomobar`

**Sources**

- J. Schwartz et al. Imaging 3D chemistry at 1 nm resolution with fused multi-modal electron tomography. Nature Communications 15, 3555 (2024). [10.1038/s41467-024-47558-0](https://doi.org/10.1038/s41467-024-47558-0)

:::
:::{class} FuseTomographyHAADF
__3.9b Reconstruction: 3D Fusion of EDS and HAADF (EM)__

Reconstructs all EDS or EELS elements together so that they also reproduce the HAADF tilt series (fused multi-modal tomography). Both must be aligned to the same axis; HAADF may have many more tilts.
![Copper from only 17 maps, alone and together with 130 structural images. The phase of the chip stands in for HAADF here.](../images/FuseTomographyHAADF.webp)

*Copper from only 17 maps, alone and together with 130 structural images. The phase of the chip stands in for HAADF here.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

As 3.9a, with the HAADF image in place of the phase and *xᵢ* to the power *γ* in the sum, because heavy elements are brighter in HAADF.

**How to use**

As 3.9a, with 1.8 instead of 1.7. The HAADF tilt series is the second input, aligned to the maps and on the same pixels.

Inputs
: - __volume__ (*ImageData*)

: - __haadf__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Elements. Include every element that contributes to the image.


: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __influence__ (*double*) - Influence of the HAADF images. 0 ignores it, 1 is its statistical weight. Too much gives elements signal from material that has no map (their total rises).

    - default: `0.3`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __smoothing__ (*double*) - Smoothing strength (3D TV; 1 = noise level). Larger is smoother

    - default: `1.5`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __iterations__ (*int*) - Iterations. More fit the data more closely, noise included

    - default: `150`
    - minimum: `10`
    - maximum: `5000`

: - __gamma__ (*double*) - Power of the HAADF model (-1 = automatic). HAADF is taken as projections of a weighted sum of element ^ power. The original papers use about 1.6.

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `3.0`
    - precision: 2 decimal places

: - __max_shift__ (*double*) - Largest shift (pixels). Corrects small remaining shifts between the HAADF images and the maps. 0 trusts the alignment.

    - default: `2.0`
    - minimum: `0.0`
    - maximum: `20.0`
    - precision: 1 decimal places

: - __blur__ (*double*) - Blur of the maps in pixels. Gaussian sigma. Removed during the reconstruction; leave 0 for deconvolved maps.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `10.0`
    - precision: 2 decimal places

: - __axis_file__ (*file*) - Axis file (blank = values below). The `rotation_axis.json` that 2.7 or 2.9 saved. Replaces the manual values

    - default: `""`

: - __rotation_center__ (*double*) - Rotation center (-1 = middle). Column of the rotation axis at the reference row, counted from 0

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 4 decimal places

: - __axis_tilt_deg__ (*double*) - Axis tilt (deg). Tilt of the axis in the detector plane

    - default: `0.0`
    - minimum: `-45.0`
    - maximum: `45.0`
    - precision: 4 decimal places

: - __axis_reference_row__ (*double*) - Axis reference row (-1 = middle). Row at which the center applies

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `100000.0`
    - precision: 2 decimal places

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `FuseTomographyHAADF.py`

: - **JSON descriptor:** `FuseTomographyHAADF.json`

: - **Runs in:** `tomobar`

**Sources**

- J. Schwartz et al. Imaging 3D chemistry at 1 nm resolution with fused multi-modal electron tomography. Nature Communications 15, 3555 (2024). [10.1038/s41467-024-47558-0](https://doi.org/10.1038/s41467-024-47558-0)

:::
