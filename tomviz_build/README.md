# Building Tomviz on Windows

Only needed on Windows, or to change Tomviz itself.

`windows-external-env-path.patch` is against OpenChemistry/tomviz commit
`0e8ada56a6ac53d03f9138adb4ffbd6b6e5cbb51`. Without it, external pixi and conda
environments crash on Windows when numpy loads, because Tomviz starts them without
their DLL folders on `PATH`. Tests are included.

`hxn-widgets.patch` (any platform) goes on after `stage-scaling-widget.patch` and adds:

- `MLLStageFixWidget`: the panel for the MLL Stage Scaling Fix operator. Its
  Scan button plots the mismatch across the +/-45 deg piezo switch against the angle
  offset and scaling_Z, and "Use minimum" fills in the best values. Without the patch
  the operator still works, with plain parameter fields.
- The slice viewer's slider counts slices from 1, like the rest of Tomviz.

`operator-preview-widget.patch` (any platform) goes on next and adds
`OperatorPreviewWidget`: a gallery of previews next to the parameters, used by Probe
Deconvolution and ToMoBAR Compare and Run. Any operator with an external environment can use
it: add `"widget"` and `"preview"` to its json and a `preview()` function to its script
(described in `OperatorPreviewWorker.py`). Without the patch those operators still work,
with plain parameter fields.

`operator-messages.patch` (any platform) goes on after `operator-preview-widget.patch`.
Without it Tomviz starts each operator of this collection twice, one inside the other, and
what the operator prints, including why it failed, never reaches the Messages panel. It also
opens the preview panels wide enough to show the whole form.

`stage-scaling-widget.patch`, against the same commit, adds the interactive dialog used by
MLL Stage Scale and Angle Correction, with tests.

Needs Visual Studio 2022 Build Tools (C++ workload) and Miniforge. Run in a Miniforge
prompt from this folder:

    set TOMVIZ_DEV=D:\tomviz-dev
    git clone --recursive https://github.com/OpenChemistry/tomviz %TOMVIZ_DEV%\tomviz
    git -C %TOMVIZ_DEV%\tomviz checkout 0e8ada56a6ac53d03f9138adb4ffbd6b6e5cbb51
    git -C %TOMVIZ_DEV%\tomviz submodule update --init --recursive
    git -C %TOMVIZ_DEV%\tomviz apply "%CD%\windows-external-env-path.patch"
    git -C %TOMVIZ_DEV%\tomviz apply "%CD%\stage-scaling-widget.patch"
    git -C %TOMVIZ_DEV%\tomviz apply "%CD%\hxn-widgets.patch"
    git -C %TOMVIZ_DEV%\tomviz apply "%CD%\operator-preview-widget.patch"
    git -C %TOMVIZ_DEV%\tomviz apply "%CD%\operator-messages.patch"
    conda env create -f environment.yml
    conda activate tomviz-dev
    pip install tomviz-pipeline==3.2.2
    pip install -e %TOMVIZ_DEV%\tomviz\tomviz\python
    build.bat

Then start it with `run.bat`, optionally followed by a data file. Both scripts need
`tomviz-dev` active and `TOMVIZ_DEV` set. `run.bat` forces the light theme and loads
`local-operators`. Rerun `build.bat` after changing C++ code.
