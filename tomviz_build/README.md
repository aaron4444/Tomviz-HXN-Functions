# Building Tomviz on Windows

Only needed on Windows, or to change Tomviz itself.

`windows-external-env-path.patch` is against OpenChemistry/tomviz commit
`0e8ada56a6ac53d03f9138adb4ffbd6b6e5cbb51`. Without it, external pixi and conda
environments crash on Windows when numpy loads, because Tomviz starts them without
their DLL folders on `PATH`. Tests are included.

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
    conda env create -f environment.yml
    conda activate tomviz-dev
    pip install tomviz-pipeline==3.2.2
    pip install -e %TOMVIZ_DEV%\tomviz\tomviz\python
    build.bat

Then start it with `run.bat`, optionally followed by a data file. Both scripts need
`tomviz-dev` active and `TOMVIZ_DEV` set. `run.bat` forces the light theme and loads
`local-operators`. Rerun `build.bat` after changing C++ code.
