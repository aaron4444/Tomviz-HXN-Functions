# Handoff, 2026-12-22

State of the work on branch `tomviz-workspace`, for picking it up on another machine
(or giving to a coding assistant as context). Setup steps are in [README.md](README.md).

## Tested, on Windows 11 with an RTX 4060 Ti

- Both pixi environments install and see the GPU. `envs/tomobar/test_gpu.py` passes,
  including the CCPi PD_TV regulariser.
- `test_operators.py` passes for 14 operators in the ToMoBAR environment. It shows they
  run and return finite data on a small phantom, not that the results are good.
- `tomobar_slab2` on a jitter-free phantom, whose axis is along y, after Transpose Data
  `[1,0,2]`: 0.999 correlation with the true slice.
- On the real chip dataset (Cu XRF and ptychography phase), outside the GUI: the
  tilted-axis operators in `OPERATORS.md` except `ReconstructPFITRE`, plus `tomobar_slab2`,
  `transpose` and `mask_above_threshold`, all ran, and the aligned reconstructions
  resolve the wiring. The rotation axis is along array x.
- In the Tomviz GUI, `tomobar_slab2` ran through the external environment on a real
  ptychography stack. That input was not normalized, so its output is not a valid
  reconstruction.
- RESIRE on phantoms (0.986 correlation with 181 clean projections) and on the aligned AuAg
  gold XRF stack: mean relative mismatch 0.10 after 150 iterations, 0.15 for SART + TV
  after 15. On the unaligned AuAg phase stack both fit badly (0.85 or worse).
- RESIRE's CUDA projector against the earlier sparse-matrix one: same result to 1e-5, and
  150 iterations on the 250 x 240 x 181 gold stack take 10 s instead of 64 s.
- `operator_tester.py`: 6 operators in 3 environments on real data, with parts, sweeps
  and cancel, driven by a script. The launcher ran through the external process.
- Tomviz builds from source with the patch, and its environment tests pass. The full
  Tomviz test suite was not run.

## Not tested

- The tilted-axis operators in the Tomviz GUI. On the AuAg dataset all but
  `ReconstructPFITRE` ran outside it. MLL Stage Correction ran in the GUI.
- Starting the operator tester from the Tomviz menu, and clicking through it by hand.
- Cancelling from the Tomviz GUI. It was tested through the same external process.
- PFITRE, SAM 3, NAFNet, SCUNet and BRISQUE operators in the Tomviz GUI. They ran on the
  chip dataset outside it.
- Anything on Linux. The lock files include linux-64, but it was never installed there.
- `OPERATORS.md` mentions a `tests/` folder that was not supplied.

## Next steps

1. Copy the test datasets over separately. They are not in this repository.
2. Chip phase: the automatic rotation axis fit was unreliable. Applying the Cu alignment,
   rescaled for pixel size, worked; make that an operator. Drop the last ptychography
   frame (+90 degrees), which is bad.
3. AuAg: remove frame 155 (scan 450013), a failed ptychography reconstruction, then run
   the same alignment comparison.
4. Reconstruct with Tilted TV, ToMoBAR and PFITRE from the same aligned stack.
5. Merge this branch once the operators have been checked on real data.
6. Decide whether to submit the Windows patch to OpenChemistry/tomviz.
