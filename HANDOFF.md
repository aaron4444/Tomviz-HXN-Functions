# Handoff, 2026-12-21

State of the work on branch `tomviz-workspace`, for picking it up on another machine
(or giving to a coding assistant as context). Setup steps are in [README.md](README.md).

## Tested, on Windows 11 with an RTX 4060 Ti

- Both pixi environments install and see the GPU. `envs/tomobar/test_gpu.py` passes,
  including the CCPi PD_TV regulariser.
- `test_operators.py` passes for 12 operators in the ToMoBAR environment. It shows they
  run and return finite data on a small phantom, not that the results are good.
- `tomobar_slab2` on a jitter-free phantom, after Transpose Data `[1,0,2]`: 0.999
  correlation with the true slice.
- In the Tomviz GUI, `tomobar_slab2` ran through the external environment on a real
  ptychography stack. That input was neither normalized nor transposed, so its output
  is not a valid reconstruction.
- Tomviz builds from source with the patch, and its environment tests pass. The full
  Tomviz test suite was not run.

## Not tested

- Any `hxn_functions` operator on real data or in the Tomviz GUI.
- `ReconstructPFITRE`, `PFITRE_150`, `PFITRE_2d_centers` and `mask_above_threshold`
  through this setup.
- Anything on Linux. The lock files include linux-64, but it was never installed there.
- `hxn_functions/README.md` mentions a `tests/` folder that was not supplied.

## Next steps

1. Copy the test datasets over separately. They are not in this repository.
2. Chip dataset: get a matching set. The phase stack, the Cu stack and the angle list had
   different lengths, so frames could not be matched to angles. It needs one angle per
   frame for each stack.
3. Compare the alignment operators on both datasets, XRF and ptychography, using
   Sinogram Metrics before and after.
4. Reconstruct with Tilted TV, ToMoBAR and PFITRE from the same aligned stack.
5. Merge this branch once the operators have been checked on real data.
6. Decide whether to submit the Windows patch to OpenChemistry/tomviz.
