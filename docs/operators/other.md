# Other

This category contains 5 operator(s).

:::{class} SinogramMetrics
__5.1 Other: Sinogram Smoothness Metrics__

Print angular first/second-difference metrics of the tilt series to the Python console (data unchanged). Run on the original and aligned stacks with the same settings to compare.
:::{method} transform(self, inputs, rotation_axis=1, edge_margin=10, sigma=1.0, code_dir='', save_report='')
:::
How to use
: Run on the original and on the aligned series with the same settings; the aligned one should score lower.

Inputs
: - __volume__ (*TiltSeries*)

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

: - **Environment:** tomobar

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

: - **Environment:** pfitre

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

: - **Environment:** tomobar

:::
:::{class} xrf_stack_classic
__5.4 Other: Stack Fluor Source__

Load an XRF element stack from tomo.h5, or fall back to TIFF globbing when tomo.h5 is unavailable.
```{note}
For the beamline. `setup_operators.py` does not add it to the menu.
```

:::{method} transform()
:::
How to use
: A data source for the beamline: load an element from `tomo.h5`, or from the TIFF files of a list of scan IDs. Not set up by `setup_operators.py`.

Inputs
: - __volume__ (*volume*)

Parameters
: - __element__ (*string*) - Element

    - default: `""`

: - __sidlist_file__ (*file*) - SID List

    - default: `""`

: - __fluor_dir__ (*directory*) - Fluor Directory

    - default: `""`

: - __tomo_file__ (*file*) - tomo.h5 File

    - default: `""`

: - __flags__ (*bool*) - Print Diagnostics

    - default: `False`

: - __flip__ (*bool*) - Flip Projections

    - default: `False`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `xrf_stack_classic.py`

: - **JSON descriptor:** `xrf_stack_classic.json`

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

: - **Environment:** tomobar

:::
