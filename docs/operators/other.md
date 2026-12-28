# Other

This category contains 6 operator(s).

:::{class} SinogramMetrics
__5.1 Other: Sinogram Smoothness Metrics__

Print angular first/second-difference metrics of the tilt series to the Python console (data unchanged). Run on the original and aligned stacks with the same settings to compare.
:::{method} transform(self, inputs, rotation_axis=1, edge_margin=10, sigma=1.0, code_dir='', save_report='')
:::
How to use
: Run on the original and on the aligned series with the same settings; the aligned one should score lower.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __rotation_axis__ (*enumeration*) - Rotation axis lies along. Direction of the tilt (rotation) axis in the array. A TIFF-loaded stack with a vertical axis is Array Y; tomviz's own tilt-series convention is Array X.

    - default: `1`
    - options:
      - `0` - Array Y (vertical axis, TIFF-loaded stack)
      - `1` - Array X (tomviz convention)

: - __edge_margin__ (*int*) - Edge margin to exclude (px)

    - default: `10`
    - minimum: `0`
    - maximum: `1000`

: - __sigma__ (*double*) - Smoothing sigma (px)

    - default: `1.0`
    - minimum: `0.1`
    - maximum: `20.0`
    - precision: 2 decimal places

: - __code_dir__ (*directory*) - Code folder (has align_tomography_normalized.py). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

: - __save_report__ (*save_file*) - Save JSON report (optional)

    - default: `""`

Results
: - __volume__ - the data, unchanged; the result is printed

Implementation

: - **Python script:** `SinogramMetrics.py`

: - **JSON descriptor:** `SinogramMetrics.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} BrisqueScore
__5.2 Other: BRISQUE Image Quality (image or stack)__

Score each image with BRISQUE, a no-reference quality measure. Lower is better. It was trained on photographs, and on chip reconstructions it scored clean slices worse than noisy ones, so do not use it alone to choose a processing method. The result is a table of scores; the data is not changed.
:::{method} transform(self, inputs, axis=2, image_index=-1, scaling=0, save_csv='')
:::
How to use
: Compare only images of the same kind, and check by eye.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __axis__ (*enumeration*) - Images are stacked along. Array axis along which the images are stacked

    - default: `2`
    - options:
      - `0` - X
      - `1` - Y
      - `2` - Z (tilt series, image stack, single image)

: - __image_index__ (*int*) - Only this image (-1 = all). To try the settings on one image

    - default: `-1`
    - minimum: `-1`

: - __scaling__ (*enumeration*) - Brightness scaling. BRISQUE needs 8-bit images. Whole stack keeps images comparable; each image ignores brightness differences.

    - default: `0`
    - options:
      - `0` - Whole stack
      - `1` - Each image

: - __save_csv__ (*save_file*) - Save scores CSV (optional)

    - default: `""`

Results
: - __scores__ - table with one score per image

Implementation

: - **Python script:** `BrisqueScore.py`

: - **JSON descriptor:** `BrisqueScore.json`

: - **Runs in:** `pfitre`

:::
:::{class} OpenOperatorTester
__5.3 Other: Open in Operator Tester__

Opens a separate window with a copy of this data, to try operators and parameter values and compare the results. The data in Tomviz is not changed.
:::{method} transform(self, inputs, code_dir='')
:::
How to use
: Opens the window described in the README under "Trying an operator and its parameters".

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the data, unchanged

Implementation

: - **Python script:** `OpenOperatorTester.py`

: - **JSON descriptor:** `OpenOperatorTester.json`

: - **Runs in:** `tomobar`

:::
:::{class} OpenAssistant
__5.5 Other: Tomography Assistant (opens Claude Code)__

Opens Claude Code in a new window with a copy of this data and your question. It can inspect the data, run the operators of this collection, and save results and a pipeline to open here. You need Claude Code and a Claude account that includes it; you sign in there, not in Tomviz. What Claude reads of your data (numbers, pictures) is sent to Anthropic. The data in Tomviz is not changed.
:::{method} transform(self, inputs, code_dir='', question='', work_dir='', claude_file='')
:::
How to use
: Type the question, choose a folder for results, and continue in the window that opens. Open the pipeline it saves with File > Load State. See "Assistant" in the README.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __question__ (*string*) - What do you want to do?. For example: find the rotation axis and reconstruct Au_L. You can also type it in the new window.

    - default: `""`

: - __work_dir__ (*directory*) - Folder for results (empty = tomography-assistant in your home folder)

    - default: `""`

: - __claude_file__ (*file*) - Claude Code program (empty = find it)

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (has the tomo_recon .py files). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the data, unchanged

Implementation

: - **Python script:** `OpenAssistant.py`

: - **JSON descriptor:** `OpenAssistant.json`

: - **Runs in:** `tomobar`

:::
:::{class} ResolutionFSC
__5.6 Other: Resolution in nm (Fourier Shell Correlation)__

Plots how well two halves of a reconstructed volume agree at each size of detail, in nm. The legend gives the resolution of each array: the size where its curve falls below the 1/2-bit limit.
:::{method} transform(self, inputs, selected_scalars=None, voxel_size=0.0, x_axis=0)
:::
How to use
: Use it instead of Tomviz's own Fourier Shell Correlation, whose scale is a factor of two too fine. It compares the volume with itself, so a smooth reconstruction can look perfect: use it to compare similar volumes. Nothing finer than four voxels can be seen.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays. The arrays to process; the others are passed on


: - __voxel_size__ (*double*) - Voxel size in nm (0 = from the data). Only needed if the file has no voxel size, such as many TIFF files.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `1000000.0`
    - precision: 4 decimal places

: - __x_axis__ (*enumeration*) - Horizontal axis

    - default: `0`
    - options:
      - `0` - Finer detail to the right (1/nm; the title gives nm)
      - `1` - Finer detail to the left (nm)

Results
: - __plot__ - one curve per array, its resolution in the legend, and the two limits

Implementation

: - **Python script:** `ResolutionFSC.py`

: - **JSON descriptor:** `ResolutionFSC.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} PowerSpectrumNm
__5.7 Other: Power Spectrum in nm (PSD)__

Plots how much structure a reconstructed volume holds at each size of detail, in nm. A regular lattice gives a peak at its spacing; where the curve becomes flat, noise takes over.
:::{method} transform(self, inputs, selected_scalars=None, voxel_size=0.0, x_axis=0, same_total=True, soft_edges=True)
:::
How to use
: Use it instead of Tomviz's own Power Spectrum Density, which uses the voxel size of x for every direction. More power at fine detail can be sharpness or noise: only a peak, or a second measurement, tells which.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __selected_scalars__ (*select_scalars*) - Arrays. The arrays to process; the others are passed on


: - __voxel_size__ (*double*) - Voxel size in nm (0 = from the data). Only needed if the file has no voxel size, such as many TIFF files.

    - default: `0.0`
    - minimum: `0.0`
    - maximum: `1000000.0`
    - precision: 4 decimal places

: - __x_axis__ (*enumeration*) - Horizontal axis

    - default: `0`
    - options:
      - `0` - Finer detail to the right (1/nm; the title gives nm)
      - `1` - Finer detail to the left (nm)

: - __same_total__ (*bool*) - Scale every array to the same average power. Makes the shapes of the curves comparable between elements with different signal.

    - default: `True`

: - __soft_edges__ (*bool*) - Fade out the edges of the volume. Without it, a sample cut off by the edge of the volume adds false fine detail.

    - default: `True`

Results
: - __plot__ - one curve per array, power on a logarithmic scale

Implementation

: - **Python script:** `PowerSpectrumNm.py`

: - **JSON descriptor:** `PowerSpectrumNm.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
