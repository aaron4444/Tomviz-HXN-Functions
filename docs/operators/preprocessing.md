# Pre-processing

This category contains 12 operator(s).

:::{class} NormalizeProjections
__1.1 Pre-processing: Normalize Projections (background to 0, scale 0-1)__

Per projection, subtract the background (median of the edges on both sides of the sample, across the rotation axis), clip negatives to 0, then divide the whole stack by one global percentile so it lies in about 0..1. Use before ToMoBAR or other iterative reconstructions.
![Phase of a chip at one tilt. The background, here above 0, becomes 0 and the rest is scaled.](../images/NormalizeProjections.webp)

*Phase of a chip at one tilt. The background, here above 0, becomes 0 and the rest is scaled.*

:::{method} transform(dataset, edge_rows=15, clip_negative=True, scale_percentile=99.9, rotation_axis=1)
:::

**How it works**

The background of each projection is the median of the strips on both sides of the sample. It is subtracted, negative values become 0, and the whole series is divided by one number, a high percentile, so ratios between tilts are kept.

$$p^{\prime} = \dfrac{\max(p - \mathrm{median}(p_{\,\mathrm{edges}}),\; 0)}{P_{\,\mathrm{high}}}$$

**How to use**

Run before ToMoBAR and PFITRE, which need positive input near 0 to 1, and before center-of-mass alignment of a phase whose mean was subtracted. The background is read at the top and bottom edge of each image, so those rows must be empty. It warns when much of the signal lies below the background.

Inputs
: - __volume__ (*volume*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __edge_rows__ (*int*) - Background width at both sides (px)

    - default: `15`
    - minimum: `1`

: - __clip_negative__ (*bool*) - Clip negatives to 0

    - default: `True`

: - __scale_percentile__ (*double*) - Scale percentile (maps to 1.0)

    - default: `99.9`
    - minimum: `50.0`
    - maximum: `100.0`
    - precision: 2 decimal places

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `NormalizeProjections.py`

: - **JSON descriptor:** `NormalizeProjections.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} NormalizeFrameSums
__1.2 Pre-processing: Normalize Frame Sums__

Scale each projection so its full-frame sum equals a common target. Use only if the total projected signal should be constant versus angle.
![Total copper signal of 130 projections of a chip before and after. The vertical scale does not start at 0.](../images/NormalizeFrameSums.webp)

*Total copper signal of 130 projections of a chip before and after. The vertical scale does not start at 0.*

:::{method} transform(self, inputs, rotation_axis=1, target='mean', code_dir='')
:::

**How it works**

A sample that is completely in the image has the same total signal at every tilt. Each projection *i* is scaled so that its sum equals a common target *T*, which removes changes of beam intensity.

$$p_i^{\,\prime} = p_i \; \dfrac{T}{\sum\, p_i}$$

**How to use**

Only for series in which the whole sample is in the image at every tilt. Otherwise use Clean Tilt Series (1.2b), which compares line by line.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __target__ (*string*) - Target (mean, median, first, or number)

    - default: `mean`

: - __code_dir__ (*directory*) - Code folder (has align_tomography_normalized.py). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `NormalizeFrameSums.py`

: - **JSON descriptor:** `NormalizeFrameSums.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} CleanTiltSeries
__1.2b Pre-processing: Clean Tilt Series (phase background, brightness)__

Sets the air next to the sample to zero in phase images, gives all projections the same brightness (from the lines across the axis, so a sample that leaves the image along the axis is no problem), and lists or removes tilts at which the sample leaves the scan sideways. All arrays are treated.
![Phase of a chip. Before, the average of every image is 0, so the air is not. Afterwards the air is 0 and the brightness can be compared from tilt to tilt.](../images/CleanTiltSeries.webp)

*Phase of a chip. Before, the average of every image is 0, so the air is not. Afterwards the air is 0 and the brightness can be compared from tilt to tilt.*

:::{method} transform(self, inputs, rotation_axis=1, flatten_phase=True, smooth_along=6.0, equalize=True, remove_cut_off=False, cut_off_limit=0.15, code_dir='')
:::

**How it works**

Ptychography finds the phase only up to a constant and a slope. Both are fitted in the air on the two sides of the sample and subtracted.

For the brightness, the operator uses the sum of each line across the rotation axis. The sample only turns within such a line, so the sum should be the same at every tilt, also when the sample is cut off at the top or bottom of the image. The median ratio of the lines gives one factor for each tilt.

**How to use**

First step for raw maps and phase. Run it once without removing tilts and read the list it prints, then decide. Set the rotation axis first.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Compare the -90 and +90 degree images: mirrored up-down means array x

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __flatten_phase__ (*bool*) - Flatten the phase background. For arrays with "phase" in their name.

    - default: `True`

: - __smooth_along__ (*double*) - Smoothing along the axis (pixels). For the phase background. Use more (20 to 60) for thin or noisy samples.

    - default: `6.0`
    - minimum: `1.0`
    - maximum: `200.0`

: - __equalize__ (*bool*) - Equal brightness of all projections. Counts use the factors of the active array, phase its own.

    - default: `True`

: - __remove_cut_off__ (*bool*) - Remove tilts where the sample leaves the scan sideways

    - default: `False`

: - __cut_off_limit__ (*double*) - Limit (signal at the border / signal of the sample)

    - default: `0.15`
    - minimum: `0.01`
    - maximum: `1.0`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `CleanTiltSeries.py`

: - **JSON descriptor:** `CleanTiltSeries.json`

: - **Runs in:** Tomviz's own Python, nothing to install

**Sources**

- P. Thibault et al. High-resolution scanning X-ray diffraction microscopy. Science 321, 379-382 (2008). [10.1126/science.1158573](https://doi.org/10.1126/science.1158573)

:::
:::{class} SCUNetDenoise
__1.3 Pre-processing: SCUNet Denoise (image or stack)__

Denoise the active array with a pretrained SCUNet, one image at a time. The networks were trained on photographs: check that the result adds no false detail.
![A noisy titanium map of a chip. The frame marks the enlarged part. The fine horizontal lines disappear together with the noise: compare with the original before you trust a detail.](../images/SCUNetDenoise.webp)

*A noisy titanium map of a chip. The frame marks the enlarged part. The fine horizontal lines disappear together with the noise: compare with the original before you trust a detail.*

:::{method} transform(self, inputs, model=0, axis=2, image_index=-1, strength=1.0, batch_size=4, tile=512, scunet_dir='', weights_dir='', code_dir='')
:::

**How it works**

SCUNet is a neural network (a U-Net with convolution and transformer blocks) that was trained on photographs with many kinds of artificial noise. It replaces every pixel by what is likely, given its surroundings and what it learned. The image is scaled to 0 to 1 first and back afterwards, so units are kept.

A network can remove real detail that looks like noise, and it can add detail. Do not measure anything that is not visible before.

**How to use**

Try one image first ("Only this image"), compare with the original, then run all. Needs the SCUNet code and weights (README, Setup).

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __model__ (*enumeration*) - Model. Sigma is the noise level on a 0-255 scale. Start light; too strong a model removes real detail.

    - default: `0`
    - options:
      - `0` - Gray, light noise (sigma 15)
      - `1` - Gray, medium noise (sigma 25)
      - `2` - Gray, heavy noise (sigma 50)
      - `3` - Real photo noise, blind (color model)

: - __axis__ (*enumeration*) - Images are stacked along. Array axis along which the images are stacked

    - default: `2`
    - options:
      - `0` - X
      - `1` - Y
      - `2` - Z (tilt series, image stack, single image)

: - __image_index__ (*int*) - Only this image (-1 = all). To try the settings on one image

    - default: `-1`
    - minimum: `-1`

: - __strength__ (*double*) - Strength (0 = original, 1 = network output). Mixes the original with the result of the network

    - default: `1.0`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 2 decimal places

: - __batch_size__ (*int*) - Images per GPU batch. Smaller needs less GPU memory

    - default: `4`
    - minimum: `1`
    - maximum: `64`

: - __tile__ (*int*) - Tile size for large images (0 = off). Splits large images if the GPU memory is too small

    - default: `512`
    - minimum: `0`

: - __scunet_dir__ (*directory*) - SCUNet folder (clone of cszn/SCUNet)

    - default: `""`

: - __weights_dir__ (*directory*) - Weights folder. Folder with the trained weights; see README, Setup

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has image_restoration.py). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `SCUNetDenoise.py`

: - **JSON descriptor:** `SCUNetDenoise.json`

: - **Runs in:** `scunet`

**Sources**

- K. Zhang et al. Practical blind image denoising via Swin-Conv-UNet and data synthesis (SCUNet). Machine Intelligence Research 20, 822-836 (2023). [10.1007/s11633-023-1466-0](https://doi.org/10.1007/s11633-023-1466-0)
- Code. [SCUNet](https://github.com/cszn/SCUNet)

:::
:::{class} NAFNetRestore
__1.4 Pre-processing: NAFNet Denoise / Deblur (image or stack)__

Restore the active array with a pretrained NAFNet, one image at a time. The networks were trained on photographs: check that the result adds no false detail.
![The same titanium map with NAFNet. Large shapes become clearer, fine texture is lost.](../images/NAFNetRestore.webp)

*The same titanium map with NAFNet. Large shapes become clearer, fine texture is lost.*

:::{method} transform(self, inputs, model=0, axis=2, image_index=-1, strength=1.0, batch_size=4, tile=512, nafnet_dir='', weights_dir='', code_dir='')
:::

**How it works**

NAFNet is a U-Net without nonlinear activation functions: it multiplies two halves of its features instead. It was trained on pairs of noisy and clean photographs (SIDD), or blurred and sharp ones (GoPro).

The same warning as for SCUNet holds: compare with the original.

**How to use**

Try one image first ("Only this image"), compare with the original, then run all. Avoid the deblur models for measurements. Needs the NAFNet code and weights (README, Setup).

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __model__ (*enumeration*) - Model. SIDD models remove noise. GoPro models remove motion blur; on chip data they invented texture and were unstable on noisy images.

    - default: `0`
    - options:
      - `0` - Denoise, large (SIDD width 64)
      - `1` - Denoise, small (SIDD width 32)
      - `2` - Deblur, large (GoPro width 64)
      - `3` - Deblur, small (GoPro width 32)

: - __axis__ (*enumeration*) - Images are stacked along. Array axis along which the images are stacked

    - default: `2`
    - options:
      - `0` - X
      - `1` - Y
      - `2` - Z (tilt series, image stack, single image)

: - __image_index__ (*int*) - Only this image (-1 = all). To try the settings on one image

    - default: `-1`
    - minimum: `-1`

: - __strength__ (*double*) - Strength (0 = original, 1 = network output). Mixes the original with the result of the network

    - default: `1.0`
    - minimum: `0.0`
    - maximum: `1.0`
    - precision: 2 decimal places

: - __batch_size__ (*int*) - Images per GPU batch. Smaller needs less GPU memory

    - default: `4`
    - minimum: `1`
    - maximum: `64`

: - __tile__ (*int*) - Tile size for large images (0 = off). Splits large images if the GPU memory is too small

    - default: `512`
    - minimum: `0`

: - __nafnet_dir__ (*directory*) - NAFNet folder (clone of megvii-research/NAFNet)

    - default: `""`

: - __weights_dir__ (*directory*) - Weights folder. Folder with the trained weights; see README, Setup

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has image_restoration.py). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `NAFNetRestore.py`

: - **JSON descriptor:** `NAFNetRestore.json`

: - **Runs in:** `nafnet`

**Sources**

- L. Chen, X. Chu, X. Zhang, J. Sun. Simple baselines for image restoration (NAFNet). ECCV 2022, 17-33. [10.1007/978-3-031-20071-7_2](https://doi.org/10.1007/978-3-031-20071-7_2)
- Code. [NAFNet](https://github.com/megvii-research/NAFNet)

:::
:::{class} transpose
__1.5 Pre-processing: Transpose Data__

Transpose every scalar array using numpy.transpose.
![The same copper map with the axes in two orders.](../images/transpose.webp)

*The same copper map with the axes in two orders.*

:::{method} transform(self, inputs, axes='[0,1,2]')
:::

**How it works**

Only the order of the array axes changes, no value does.

**How to use**

The new order of the axes, counted from 0. `[1,0,2]` swaps x and y, for data with the rotation axis along y before operators that assume x.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __axes__ (*string*) - Axes

    - default: `[0,1,2]`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `transpose.py`

: - **JSON descriptor:** `transpose.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} ProbeDeconvolution
__1.6 Pre-processing: Probe Deconvolution__

Sharpen and denoise X-ray maps with the probe measured by ptychography. Connect the maps and the probe amplitude; frames are matched by scan ID.
![Copper map of a chip, the probe intensity from ptychography, and the result. The pixels here are about as large as the probe, so the gain is small: noise goes down and valleys get a little deeper.](../images/ProbeDeconvolution.webp)

*Copper map of a chip, the probe intensity from ptychography, and the result. The pixels here are about as large as the probe, so the gain is small: noise goes down and valleys get a little deeper.*

:::{method} transform(self, inputs, selected_scalars=None, method=1, strength=1.0, iterations=40, upsampling=1, probe_pixel_size=0.0, kernel_size=0, center_probe=True, nonnegative=True, code_dir='')
:::

**How it works**

A map is the sample blurred by the probe intensity. Ptychography measures the probe, so the blur *h* is known. The operator looks for the image *x* that gives the map *d* when it is blurred, and has little noise:

$$\min_{x \geq 0}\;\; \dfrac{1}{2}\,\|h * x - d\|^2 + \lambda\, \mathrm{TV}(x), \qquad h = \dfrac{|P|^2}{\sum\, |P|^2}$$

TV (total variation) is the sum of all differences between neighboring pixels, so noise costs much and a few sharp edges cost little. It is solved by ADMM or by accelerated gradient steps. The third method puts the denoiser BM3D in the place of TV.

The strength *λ* is set relative to the measured noise of each map.

**How to use**

Connect the maps and the ptychography probe. Enter the pixel size of the ptychography image, start with a strength of 0.15 to 1 and compare a few by eye. The log gives the misfit: near 1 is right, above it is too smooth, below it fits noise. Do not combine it with 1.7 or 1.9b.

Inputs
: - __volume__ (*ImageData*)

: - __probe__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Maps to process. The arrays to process; the others are passed on


: - __probe_pixel_size__ (*double*) - Probe pixel size (0 = from file). Pixel size of the ptychography image of the same scans, in the unit of the maps (nm). Probe files usually do not contain it.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `1000000.0`
    - precision: 4 decimal places

: - __method__ (*enumeration*) - Method. The two TV methods give nearly the same result; TV (ADMM) is fastest but cannot upsample. BM3D keeps texture better and is much slower.

    - default: `1`
    - options:
      - `0` - TV (ADMM)
      - `1` - TV (accelerated gradient)
      - `2` - BM3D (accelerated gradient)

: - __strength__ (*double*) - Smoothing strength (1 = noise level). Same meaning in all methods: 1 removes detail about as weak as the noise, higher is smoother, 0 does not smooth.

    - default: `1.0`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __iterations__ (*int*) - Iterations. TV: 30 to 60. BM3D: 5 to 10.

    - default: `40`
    - minimum: `1`
    - maximum: `1000`

: - __upsampling__ (*int*) - Upsampling. 2 gives half the pixel size. Only useful when the probe is smaller than the pixels or the probe has fine structure.

    - default: `1`
    - minimum: `1`
    - maximum: `4`

: - __nonnegative__ (*bool*) - Keep values positive

    - default: `True`

: - __kernel_size__ (*int*) - Blur size in pixels (0 = automatic). Automatic takes 98% of the probe intensity, at most 61 pixels.

    - default: `0`
    - minimum: `0`
    - maximum: `151`

: - __center_probe__ (*bool*) - Center the probe. Off: an off-center probe also shifts the maps.

    - default: `True`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `ProbeDeconvolution.py`

: - **JSON descriptor:** `ProbeDeconvolution.json`

: - **Runs in:** `tomobar`

**Sources**

- L. I. Rudin, S. Osher, E. Fatemi. Nonlinear total variation based noise removal algorithms. Physica D 60, 259-268 (1992). [10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- A. Beck, M. Teboulle. Fast gradient-based algorithms for constrained total variation image denoising and deblurring problems. IEEE Transactions on Image Processing 18, 2419-2434 (2009). [10.1109/TIP.2009.2028250](https://doi.org/10.1109/TIP.2009.2028250)
- S. Boyd et al. Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends in Machine Learning 3, 1-122 (2011). [10.1561/2200000016](https://doi.org/10.1561/2200000016)
- K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian. Image denoising by sparse 3-D transform-domain collaborative filtering (BM3D). IEEE Transactions on Image Processing 16, 2080-2095 (2007). [10.1109/TIP.2007.901238](https://doi.org/10.1109/TIP.2007.901238)

:::
:::{class} SelfAbsorption
__1.6b Pre-processing: Self-absorption Correction (aligned XRF)__

Corrects soft X-ray lines (such as Ag_L or Au_M) for absorption in the sample on the way to the detector, using the reconstruction of a hard line of the heavy element (such as Au_L). The series must be aligned with the rotation axis in the middle column (2.9). The strength and the side of the detector can be fitted.
![Left: X-rays that must cross more of the sample arrive weaker. Right: silicon in a chip, corrected for absorption in the copper.](../images/SelfAbsorption.webp)

*Left: X-rays that must cross more of the sample arrive weaker. Right: silicon in a chip, corrected for absorption in the copper.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

The detector looks at the sample from the side. An X-ray that starts at a point has to cross the material between that point and the detector, and only a part of it arrives. The share that arrives from depth *s* along the beam depends on the amount of absorber on the way:

$$T(s) = \exp\left(-\mu \int_{s}^{\,\mathrm{detector}}\, \rho(l)\,dl\right), \qquad p^{\prime} = \dfrac{p}{\langle T \rangle}$$

The absorber *ρ* comes from the reconstruction of a hard line, which is hardly absorbed itself. The average ⟨*T*⟩ along the beam is weighted by the absorber, because the soft line usually comes from the same places. The strength *μ* is the one with which the corrected series fits a single volume best.

**How to use**

Align with 2.9 and reconstruct a hard line of the absorber (Au_L) first. Fit the strength on a strong soft line of the absorber (Au_M must look like Au_L) and enter that value for weak maps.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Compare the -90 and +90 degree images: mirrored up-down means array x

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __selected_scalars__ (*select_scalars*) - Maps to correct. The arrays to process; the others are passed on


: - __absorber__ (*string*) - Array of the absorbing element

    - default: `Au_L`

: - __side__ (*enumeration*) - The detector is at. Which end of the columns across the axis faces the fluorescence detector.

    - default: `0`
    - options:
      - `0` - Find it
      - `1` - the end of the image (last column)
      - `2` - the start of the image (first column)

: - __strength__ (*double*) - Absorption exponent over the thickest absorber (0 = fit). A weak map cannot be fitted: correct a stronger line of similar energy first and enter its value.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `5.0`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `SelfAbsorption.py`

: - **JSON descriptor:** `SelfAbsorption.json`

: - **Runs in:** `tomobar`

**Sources**

- M. Ge et al. Three-dimensional imaging of grain boundaries via quantitative fluorescence X-ray tomography analysis. Communications Materials 3, 37 (2022). [10.1038/s43246-022-00259-x](https://doi.org/10.1038/s43246-022-00259-x)

:::
:::{class} FuseModalities
__1.7 Pre-processing: Fuse XRF, Phase and Probe__

Deconvolves element maps with the measured probe and sharpens them with the ptychography phase of the same scans, each element as much as it stands. Connect the maps, the ptychography object and the probe, before alignment. The phase is added as an array, for 3D fusion and inpainting. Includes Probe Deconvolution: do not use both.
![Weak titanium and strong copper maps of a chip before and after fusion with the phase of the same scan.](../images/FuseModalities.webp)

*Weak titanium and strong copper maps of a chip before and after fusion with the phase of the same scan.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

Fluorescence maps show which element is where, but they are noisy and blurred. The phase of the same scan is sharp, but it does not tell elements apart. The operator looks for element maps *xᵢ* that explain both:

$$\min_{x_i \geq 0}\;\; \sum_i\, \dfrac{\|h * x_i - d_i\|^2}{2\,\sigma_i^2} \;+\; \alpha\, H\,\left(\dfrac{F(\sum_i\, w_i x_i - \varphi)}{s}\right) \;+\; \beta \sum_i\, \dfrac{\mathrm{TV}(x_i)}{\sigma_i}$$

The first part keeps every map close to its measurement *dᵢ* (*h* is the blur by the probe, *σᵢ* the noise). The second says that the sum of all maps must look like the phase *φ*; the weights *wᵢ* are fitted. *F* keeps only fine detail, because ptychography often loses slow changes, and the Huber function *H* limits the pull of details that no map explains. The third part removes noise.

The idea is fused multi-modal microscopy of the Hovden group; this is a separate implementation for X-ray data.

**How to use**

Before alignment. The log says how much of the phase the maps explain and what was chosen for each element. Compare the sum of each map before and after: if it rises, material without a map of its own is put into that element. The images are matched by tilt angle, so set the angles of the phase and the probe too. Untick "Fuse the maps" to only add the phase, as 1.9a and 3.9a need it.

Inputs
: - __volume__ (*ImageData*)

: - __phase__ (*ImageData*)

: - __probe__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Elements. Include every element that contributes to the phase. Arrays that are not emission lines are ignored.


: - __element_settings__ (*string*) - Settings per element. Name, influence of the phase and smoothing strength, such as: Ag_L 0.3 0.5; Au_L 0.1 0.1. Elements not listed use the two values below.

    - default: `""`

: - __influence__ (*double*) - Influence of the phase (others). 0 ignores the phase, 1 is its statistical weight. Too much gives elements signal from material that has no map (their total rises).

    - default: `0.1`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __smoothing__ (*double*) - Smoothing strength (others; 1 = noise level). Larger is smoother

    - default: `0.25`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __measured_probe__ (*bool*) - Deconvolve with the measured probe. Off: a Gaussian blur fitted to the data instead.

    - default: `True`

: - __iterations__ (*int*) - Iterations. More fit the data more closely, noise included

    - default: `40`
    - minimum: `1`
    - maximum: `2000`

: - __max_shift__ (*double*) - Largest shift (pixels). The phase of every projection is moved onto the maps by at most this much.

    - default: `5.0`
    - minimum: `0.0`
    - maximum: `50.0`
    - precision: 1 decimal places

: - __fuse_maps__ (*bool*) - Fuse the maps. Off: the maps stay as measured, and only the phase is added on their pixels ("Phase_on_maps"). Use this before 3D fusion or inpainting.

    - default: `True`

: - __all_scanned__ (*bool*) - Every pixel was scanned. Tick this for weak maps with many pixels without a count. Otherwise a map with gaps in its bright areas is taken for a sparse scan.

    - default: `False`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `FuseModalities.py`

: - **JSON descriptor:** `FuseModalities.json`

: - **Runs in:** Tomviz's own Python, or `tomobar` (GPU, faster) if it is installed

**Sources**

- J. Schwartz et al. Imaging atomic-scale chemistry from fused multi-modal electron microscopy. npj Computational Materials 8, 16 (2022). [10.1038/s41524-021-00692-5](https://doi.org/10.1038/s41524-021-00692-5)
- J. Schwartz et al. Imaging 3D chemistry at 1 nm resolution with fused multi-modal electron tomography. Nature Communications 15, 3555 (2024). [10.1038/s41467-024-47558-0](https://doi.org/10.1038/s41467-024-47558-0)

:::
:::{class} FuseHAADF
__1.8 Pre-processing: Fuse EDS with HAADF (EM)__

Sharpens and denoises EDS or EELS element maps with the HAADF image of the same area, each element as much as it stands. Single images or tilt series; images are matched by tilt angle. The HAADF image is added as an array.
![The same chip maps. No HAADF image of this sample exists, so the phase stands in for it here.](../images/FuseHAADF.webp)

*The same chip maps. No HAADF image of this sample exists, so the phase stands in for it here.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

The same equation as in 1.7. In a HAADF image heavy atoms are much brighter, about as *Z* to the power 1.7, so the sum of the maps contains a power *γ*:

$$\mathrm{HAADF} \approx \sum_i\, w_i\, x_i^{\,\gamma}$$

**How to use**

Like 1.7, for electron microscopy. The images may have finer pixels and more tilts than the maps; each map uses the image at its own angle.

Inputs
: - __volume__ (*ImageData*)

: - __haadf__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Elements. Include every element that contributes to the image.


: - __element_settings__ (*string*) - Settings per element. Name, influence of the phase and smoothing strength, such as: Ag_L 0.3 0.5; Au_L 0.1 0.1. Elements not listed use the two values below.

    - default: `""`

: - __influence__ (*double*) - Influence of the HAADF image (others). 0 ignores it, 1 is its statistical weight. Too much gives elements signal from material that has no map (their total rises).

    - default: `0.1`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __smoothing__ (*double*) - Smoothing strength (others; 1 = noise level). Larger is smoother

    - default: `0.5`
    - minimum: `0.0`
    - maximum: `100.0`
    - precision: 3 decimal places

: - __gamma__ (*double*) - Power of the HAADF model (-1 = automatic). The HAADF image is taken as a weighted sum of map ^ power. 1 for thin samples; the original papers use about 1.6.

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `3.0`
    - precision: 2 decimal places

: - __blur__ (*double*) - Blur of the maps in pixels (-1 = automatic). Gaussian sigma by which the maps are blurrier than the HAADF image.

    - default: `-1.0`
    - minimum: `-1.0`
    - maximum: `10.0`
    - precision: 2 decimal places

: - __iterations__ (*int*) - Iterations. More fit the data more closely, noise included

    - default: `40`
    - minimum: `1`
    - maximum: `2000`

: - __max_shift__ (*double*) - Largest shift (pixels). The HAADF image is moved onto the maps by at most this much.

    - default: `5.0`
    - minimum: `0.0`
    - maximum: `50.0`
    - precision: 1 decimal places

: - __fuse_maps__ (*bool*) - Fuse the maps. Off: the maps stay as measured, and only the HAADF image is added on their pixels ("HAADF_on_maps"). Use this before inpainting.

    - default: `True`

: - __all_scanned__ (*bool*) - Every pixel was scanned. Tick this for weak maps with many pixels without a count. Otherwise a map with gaps in its bright areas is taken for a sparse scan.

    - default: `False`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `FuseHAADF.py`

: - **JSON descriptor:** `FuseHAADF.json`

: - **Runs in:** Tomviz's own Python, or `tomobar` (GPU, faster) if it is installed

**Sources**

- J. Schwartz et al. Imaging atomic-scale chemistry from fused multi-modal electron microscopy. npj Computational Materials 8, 16 (2022). [10.1038/s41524-021-00692-5](https://doi.org/10.1038/s41524-021-00692-5)
- J. Schwartz et al. Imaging 3D chemistry at 1 nm resolution with fused multi-modal electron tomography. Nature Communications 15, 3555 (2024). [10.1038/s41467-024-47558-0](https://doi.org/10.1038/s41467-024-47558-0)

:::
:::{class} SparseInpainting
__1.9a Pre-processing: Sparse Inpainting (dictionary learning)__

Fills in maps of which only some pixels were scanned, and denoises them, by learning small patterns from the data itself (BPFA, as used for sub-sampled electron microscopy). Nothing is trained in advance.
![Test on a chip: 75% of the pixels of a full copper scan were removed and then filled in. The result is smoother than the full scan.](../images/SparseInpainting.webp)

*Test on a chip: 75% of the pixels of a full copper scan were removed and then filled in. The result is smoother than the full scan.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

If the beam visits only some of the pixels, the scan is faster and the dose lower. The missing pixels can be calculated because images are not random: every small patch *y* of the image is close to a sum of a few patterns *d* from a list that is learned from the same data.

$$y_i = \sum_{k=1}^{K}\, z_{ik}\, s_{ik}\, d_k + \varepsilon_i, \qquad z_{ik} \in \{0,\,1\}$$

Patterns, their choice *z*, their weights *s* and the noise *ε* are drawn again and again from their probability given the measured pixels (Gibbs sampling), and the last draws are averaged. All maps share the choice of patterns, so a strong element helps a weak one.

**How to use**

Mark pixels that were not scanned as NaN, or name an array that is 1 where the beam was. Compare with and without the guide.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Elements. The arrays to process; the others are passed on


: - __use_guide__ (*bool*) - Use the phase or HAADF image as guide. Uses the array "Phase_on_maps" or "HAADF_on_maps", which the fusion operators add, or one with phase or HAADF in its name.

    - default: `True`

: - __patch_size__ (*int*) - Patch size (pixels). Larger patches bridge larger gaps and are slower.

    - default: `12`
    - minimum: `4`
    - maximum: `32`

: - __patterns__ (*int*) - Number of patterns

    - default: `96`
    - minimum: `8`
    - maximum: `512`

: - __sweeps__ (*int*) - Learning sweeps

    - default: `40`
    - minimum: `8`
    - maximum: `1000`

: - __keep_measured__ (*bool*) - Leave measured pixels as they are. Off: they are denoised as well.

    - default: `False`

: - __mask_array__ (*string*) - Array with the measured pixels (blank = automatic). Above 0 where a pixel was measured; "all" = every pixel. Automatic: pixels that are not a number, or, if there are gaps in the bright parts, those that are zero in all elements.

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `SparseInpainting.py`

: - **JSON descriptor:** `SparseInpainting.json`

: - **Runs in:** Tomviz's own Python, or `tomobar` (GPU, faster) if it is installed

**Sources**

- M. Zhou et al. Nonparametric Bayesian dictionary learning for analysis of noisy and incomplete images. IEEE Transactions on Image Processing 21, 130-144 (2012). [10.1109/TIP.2011.2160072](https://doi.org/10.1109/TIP.2011.2160072)
- A. Stevens, H. Yang, L. Carin, I. Arslan, N. D. Browning. The potential for Bayesian compressive sensing to significantly reduce electron dose in high-resolution STEM images. Microscopy 63, 41-51 (2014). [10.1093/jmicro/dft042](https://doi.org/10.1093/jmicro/dft042)

:::
:::{class} DiffusionFusion
__1.9b Pre-processing: Diffusion Inpainting and Fusion (AI, experimental)__

EXPERIMENTAL. Restores and sharpens sparse or noisy element maps with a diffusion model that uses the phase or HAADF image. It draws several possible maps: their mean is the result, their spread the uncertainty. What it adds between measured pixels is an educated guess: check it against the uncertainty and the trial of a sparse scan.
![The same test with the diffusion model. The uncertainty is high at edges that the measured pixels do not fix.](../images/DiffusionFusion.webp)

*The same test with the diffusion model. The uncertainty is high at edges that the measured pixels do not fix.*

:::{method} transform(self, inputs, code_dir='', **parameters)
:::

**How it works**

A diffusion model learned to remove noise from simulated element maps. To fill in a map it starts from pure noise and removes a little of it in every step, while it sees the measured pixels and the phase or HAADF image. *D* is the network and *σ* the noise that is left:

$$\dfrac{dx}{d\sigma} = \dfrac{x - D(x;\, \sigma,\; \mathrm{measured\;data})}{\sigma}$$

Different starting noise gives different maps. Their mean is the result, and their spread shows where the model is guessing.

**How to use**

Experimental and slow (hours for a full series). The result is the mean of several proposals; do not measure anything in a gap that the uncertainty does not support.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Elements. The arrays to process; the others are passed on


: - __use_guide__ (*bool*) - Use the phase or HAADF image as guide. Uses the array "Phase_on_maps" or "HAADF_on_maps", which the fusion operators add, or one with phase or HAADF in its name.

    - default: `True`

: - __samples__ (*int*) - Maps to average. More are less random and give a better uncertainty, but take longer.

    - default: `32`
    - minimum: `1`
    - maximum: `64`

: - __steps__ (*int*) - Diffusion steps

    - default: `12`
    - minimum: `4`
    - maximum: `100`

: - __keep_measured__ (*bool*) - Leave measured pixels as they are. Off: they are denoised as well.

    - default: `False`

: - __save_uncertainty__ (*bool*) - Add the uncertainty maps

    - default: `True`

: - __mask_array__ (*string*) - Array with the measured pixels (blank = automatic). Above 0 where a pixel was measured; "all" = every pixel. Automatic: pixels that are not a number, or, if there are gaps in the bright parts, those that are zero in all elements.

    - default: `""`

: - __model_dir__ (*directory*) - Folder with fusion_diffusion.pth

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `DiffusionFusion.py`

: - **JSON descriptor:** `DiffusionFusion.json`

: - **Runs in:** `pfitre`

**Sources**

- T. Karras, M. Aittala, T. Aila, S. Laine. Elucidating the design space of diffusion-based generative models. NeurIPS 35, 26565-26577 (2022). [arXiv:2206.00364](https://arxiv.org/abs/2206.00364)
- J. Schwartz et al. Imaging atomic-scale chemistry from fused multi-modal electron microscopy. npj Computational Materials 8, 16 (2022). [10.1038/s41524-021-00692-5](https://doi.org/10.1038/s41524-021-00692-5)

:::
