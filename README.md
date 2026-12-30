# Tomviz HXN functions

This repository has the operators that work in [Tomviz 3.1.1](https://github.com/OpenChemistry/tomviz/releases)
as released, without patches or access to the beamline. Our own Tomviz, built from source
with interactive panels for the operators, is in [Tomviz-HXN-Local](https://github.com/aaron4444/Tomviz-HXN-Local).

Tomviz operators for HXN tomography (XRF and ptychography): alignment, rotation
axis finding, and reconstruction with tilted-axis TV, ToMoBAR, PFITRE and DOLCE.

## Quick start

1. Get Tomviz 3.1.1 and this repository:

       git clone https://github.com/aaron4444/Tomviz-HXN-Functions

2. In that folder, with any Python 3:

       python setup_operators.py

3. Start Tomviz. The operators are under **Custom Transforms**. They were put in `tomviz` in your home
   folder, which Tomviz always reads.

This gives you the operators of the first row, with nothing else to install. The others appear once their
environment is installed (Setup). All were run in the released Tomviz 3.1.1 on Windows, on small
simulated data. Linux and macOS were not tested.

| Needs | Operators |
|---|---|
| Nothing | Normalize Projections, Normalize Frame Sums, Clean Tilt Series, Transpose, MLL Stage Scaling Fix, Pre-alignment, Apply Saved Transforms, GENFIRE Refinement, Find Rotation Center, Find Rotation Axis, Threshold Mask, Sinogram Metrics, Resolution in nm, Power Spectrum in nm |
| Nothing, but much faster with `tomobar` | Tilted SART/SIRT + TV, RESIRE, Fuse XRF, Phase and Probe, Fuse EDS with HAADF, Sparse Inpainting |
| `tomobar` environment, NVIDIA GPU | Align Tomography Stack, Projection Matching, Probe Deconvolution, Self-absorption, ToMoBAR (3.3 and 3.8), 3D Fusion (3.9a, 3.9b), Separate Particles, Lattice Peaks, Bond Order q4/q6, Operator Tester, Tomography Assistant |
| `pfitre` environment, NVIDIA GPU | PFITRE (3 operators; PFITRE code and weights), DOLCE (its code and weights), Diffusion Inpainting (weights included), BRISQUE Score |
| `segment` environment, NVIDIA GPU | Random Forest and Paint and Train (nothing else needed), FastSAM (weights, downloaded by `install.py`) |
| `sam`, `nafnet` or `scunet` environment | SAM 3, NAFNet, SCUNet (each needs its code or weights) |

Good to know in Tomviz 3.1.1:

- When an operator that runs in an environment fails, Tomviz shows only that no output came back. The
  reason is visible in the operator tester (5.3), or with `tomo.py run` (see "Assistant").
- Scan IDs do not reach operators in environments. Images are then matched by tilt angle, so set the angles of
  all inputs of 1.6, 1.7 and 1.8.

## Contents

| Path | What it is |
|---|---|
| `preprocessing/` | Normalization, denoising (NAFNet, SCUNet), deconvolution, fusion, inpainting, transpose |
| `alignment/` | Stage correction, projection alignment, rotation center and axis |
| `reconstruction/` | Tilted TV, RESIRE, ToMoBAR, PFITRE, DOLCE |
| `segmentation/` | Particle separation, painting window (like Weka), random forest, FastSAM, lattice peaks and domains, SAM 3, threshold mask |
| `other/` | BRISQUE and sinogram quality scores, operator tester, assistant |
| `tomo_recon/` | Python modules the operators import |
| `docs/` | Reference of all operators: what each does (picture, equations, sources) and its parameters, in the format of the Tomviz documentation. Open `docs/operators.html` in a browser. New to tomography? Start with [docs/background.md](docs/background.md). `make_docs.py` writes it from the `.json` files and `docs/operator_*.py` |
| `OPERATORS.md` | Notes on the tilted-axis operators |
| `envs/` | GPU pixi environments, Linux and Windows: `tomobar`, `pfitre`, `sam`, `segment`, `nafnet`, `scunet` |
| `install.bat`, `install.sh` | Set up a new machine (both start `install.py`) |
| `setup_operators.py` | Fills in this machine's paths and puts the operators in Tomviz's folder |
| `operator_tester.py` | Window for trying an operator and its parameters outside Tomviz |
| `test_operators.py` | Smoke test on synthetic data |
| `.claude/skills/tomography/` | Tomography assistant for Claude Code (see "Assistant"). Its `tomo.py` inspects files and runs operators without the Tomviz window |

## Assistant

`.claude/skills/tomography` teaches Claude Code to align, reconstruct and segment with the
operators here. Two ways to use it:

- **From Tomviz**: "5.5 Other: Tomography Assistant (opens Claude Code)" saves a copy of the current data
  with your question and opens Claude Code in a new window. Results come back as files:
  open the `.tvsm` pipeline it saves with File > Load State.
- **Without Tomviz**: open Claude Code in this folder, in a terminal or in the Code tab of the Claude
  desktop app, and ask, or type `/tomography`.

You need [Claude Code](https://code.claude.com/docs/en/setup) and your own Claude account
with a plan that includes it. The first start opens Anthropic's sign-in page in the browser; no API key is needed,
and Tomviz never sees the account. Claude Code asks before it runs commands. What it reads of your
data is sent to Anthropic, so check that this is allowed for unpublished data.
This project is not made or endorsed by Anthropic.

## Setup

For the operators that need an environment: [pixi](https://pixi.sh) 0.87 or newer (older versions can't
read the lock files) and an NVIDIA GPU. Without them, see Quick start.

**On a new machine**, `install.bat` (Windows) or `sh install.sh` (Linux) does steps 1 and 2:
it installs the environments with the exact tested versions, gets the model code, sets up
the operators and tests the GPU. It keeps what is already there and lists what you must
download yourself (most model weights). `--envs tomobar` installs only what most operators
need, `--weights FOLDER` uses weights you have, `--check` only lists what is missing.

By hand:

1. Install the environments. Skip any you already have.

       cd envs/tomobar
       pixi install
       pixi run python test_gpu.py
       cd ../pfitre
       pixi install
       cd ../..

2. Generate the operators for this machine, with any Python 3.

       python setup_operators.py

   To use an existing environment, pass its root folder:
   `--tomobar-env PATH` or `--pfitre-env PATH`. It must contain
   `tomviz-pipeline` 3.1.3 or newer, below 4.

   PFITRE, DOLCE, SAM 3, FastSAM, NAFNet and SCUNet also need code or weights that are not in this
   repository. Install the matching environment from `envs/`, then pass the folders:

       python setup_operators.py --weights-dir WEIGHTS --pfitre-dir PFITRE --dolce-dir DOLCE --nafnet-dir NAFNet --scunet-dir SCUNet

   | In WEIGHTS | Files | From |
   |---|---|---|
   | `pfitre/` | `ckpt_PFITRE.pth` | [PFITRE README](https://github.com/chonghangzhao/PFITRE) |
   | `dolce/` | `model512_all.pt` (1.0 GB; 3.4b runs in the `pfitre` environment) | [DOLCE README](https://github.com/wustl-cig/DOLCE) |
   | `sam3/` | `sam3.pt`, or a fine-tuned checkpoint (`.pt`) | [facebook/sam3](https://huggingface.co/facebook/sam3) (access must be granted) |
   | `fastsam/` | `FastSAM-x.pt`, `FastSAM-s.pt` (4.8 only; `install.py` downloads them) | [Ultralytics assets](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |
   | `nafnet/` | `NAFNet-SIDD-width64.pth` and the other SIDD and GoPro models | [NAFNet README](https://github.com/megvii-research/NAFNet) |
   | `scunet/` | `scunet_gray_15.pth`, `_25`, `_50`, `scunet_color_real_psnr.pth` | [KAIR release](https://github.com/cszn/KAIR/releases/tag/v1.0) |
   | none needed | `weights/fusion/fusion_diffusion.pth` | comes with this repository, trained on simulated maps. To train it again, run `python tomo_recon/fusion_diffusion.py --out weights/fusion` in the `pfitre` environment (the weights used here took about 4 hours in total, on one GPU) |

   The code folders are clones of [PFITRE](https://github.com/chonghangzhao/PFITRE),
   [DOLCE](https://github.com/wustl-cig/DOLCE),
   [NAFNet](https://github.com/megvii-research/NAFNet) and
   [SCUNet](https://github.com/cszn/SCUNet).

3. Check them.

       cd envs/tomobar
       pixi run python ../../test_operators.py

4. Start Tomviz. The operators appear under **Custom Transforms**.

   `setup_operators.py` puts the operators in `tomviz` in your home folder, for example
   `/home/NAME/tomviz` or `C:\Users\NAME\tomviz`. Tomviz always reads that folder, so nothing has to be set.
   If `TOMVIZ_CUSTOM_TRANSFORMS_PATH` still points to an old `local-operators`, remove it, or every
   operator is listed twice. `--out FOLDER` writes them somewhere else.

   On Windows, Tomviz 3.1.1 starts environments without their DLL folders, and Python crashes.
   `setup_operators.py` prevents this with a small file, `tomviz_dll_path.pth`, in each environment.

Tomviz sorts that menu by label, so each label starts with a number and a section, such as
`2.3 Alignment: Pre-alignment`. To move an operator, change the number in the
`label` of its `.json`. The names in this file leave the prefix out.

Rerun step 2 after a pull or after editing an operator. Edit the originals, not
the copies in Tomviz's folder. A copy that you did edit there is kept once in its subfolder `replaced`.

## Trying an operator and its parameters

    cd envs/tomobar
    pixi run python ../../operator_tester.py

Or, in Tomviz, run **Open in Operator Tester** on the loaded data. In the window:

1. Open an EMD, Data Exchange HDF5 or 3D TIFF file and choose the active channel. **Use
   only part of the data** cuts X, Y or the number of projections for quick tests;
   `rotation_axis.json` is adjusted to the cut, manual axis values are not.
2. Choose an operator and change its parameters. Changed ones turn bold.
3. **Run**, or tick **Try several values of** and list values for one parameter.

Every run stays in the table for comparison, side by side or as a difference. **Use result
as input** chains operators. Results stay in memory until you remove or save them.
The operators are read again for every run, but from Tomviz's folder: rerun step 2
above after editing an original.

## Using them

- **Rotation axis: check it for every dataset.** Compare the -90 and +90 degree frames.
  If one is the other flipped up-down, the axis is along array x; if flipped
  left-right, it is along array y. The HXN `.emd` stacks tested so far have it along x.
  - Operators with a **Rotation axis lies along** setting default to **Array X**.
    If the axis is along y, as in a TIFF stack with a vertical axis, set it to
    **Array Y** in every one.
  - A wrong axis gives no error, only a wrong result.
- **A complete run from raw maps**, as used for the AuAg samples: Clean Tilt Series (1.2b), MLL
  Stage Scaling Fix (2.2), Pre-alignment (2.3),
  Refine by Projection Matching (2.9), then 3.1 with "Accelerated SIRT" and the
  `rotation_axis.json` and transforms that 2.9 saved.
- **Which alignment to use.** On simulated data with the MLL stretch, 2.2 + 2.3 + 2.9 was wrong by
  0.9 nm (10 nm pixels), 2.2 + 2.3 + 2.8 by 1.7 nm, and nothing without 2.2 by less than 14 nm.
  Operators marked "(secondary)" are for special cases:
  - Align Tomography Stack (2.4), when the sample leaves the scan at some tilts. On MLL data it
    can give a sharp volume of the wrong size.
  - Find Rotation Center (2.6), a quick check. It does not measure the tilt of the axis.
  - GENFIRE (2.8), faster than 2.9 and a little less accurate.
- **Separating touching particles** (4.4) works for dense lattices with a known or measurable
  spacing. Compare the methods on a small part first. On simulated
  data (34 nm resolution, 50 nm lattice) the particle fit with lattice seeds scored 0.92
  (F1), with blob seeds 0.83, the watersheds 0.2 to 0.89 and thresholds at most 0.69. Blob seeds are for
  samples without a regular lattice.
  Trust positions and numbers; the outlines do not measure the size or shape of a particle.
- **Lattice peaks and domains** (4.6) labels the peaks in k-space with hkl and domain, and gives a
  volume with only the lattice and a domain map. Its second output, `kspace`, can be shown like
  any volume (axes in 1/um). Run it once, then enter the number of a
  domain to keep only that one. If the peaks fit no lattice, choose "Single peaks".
- **Bond order q4/q6 and domains** (4.7) finds the particles as 4.4 does, or reads the table
  that 4.4 saved. It gives each particle q4 and q6, and sorts particles into crystals by the directions to their neighbors, after Logan, Michelson
  et al. (J. Chem. Phys. 2023, [arXiv:2309.15939](https://arxiv.org/abs/2309.15939)). Written from
  the paper, not from the authors' program. A perfect simple cubic lattice has q4 0.76 and q6 0.35;
  disorder is not 0, so use the domains and "match" to decide what is a crystal. Touching crystals
  turned by less than about twice the tolerance can come out as one: compare with 4.6.
- **Projection matching** (2.9) reports a misfit before and after; it should fall clearly. It
  corrects positions, not wrong sizes, so do the stage fix first. Start from the center of mass
  only if the whole sample is in the image at every tilt.
- **MLL stage fit:** the ratio of XRF maps and ptychography differs (about 1.04 and 0.99 for the
  AuAg samples of December 2026), so fit and correct them separately.
- **Self-absorption** (1.6b) matters for Ag_L or Au_M in micrometers of gold: up to 60% was lost.
  Correct aligned maps before comparing amounts. Check it on a second line of the absorber
  (Au_M against Au_L) and enter that strength for maps too weak to fit.
- **Accelerated SIRT** (in 3.1) fitted the AuAg maps better than SART with its defaults, and
  faster. "Relaxation", "TV iterations" and "TV step" have no effect on it. A TV weight of 0.0003
  suited strong maps and 0.003 weak ones; 0.01 was too much.
- **Comparing reconstructions.** ToMoBAR Compare and Run (3.8) has all methods and
  regularizers. Try them on a few rows in the operator tester, which shows results side by side. Align first and set the axis. For phase with
  negative values untick "Keep values positive".
- **Probe Deconvolution** (1.6) needs the maps and the ptychography probe. Enter the pixel
  size of the ptychography image, because probe files do not contain it.
  Compare a few strengths. The default strength of 1 blurred the lattice of the AuAg samples; 0.15 kept it. "Misfit" near 1 is right, above it is too smooth, below it fits noise.
- **Fusion** (1.7) needs the maps, the ptychography object and the probe, before alignment.
  It includes Probe Deconvolution, so use one of them. The log says what was
  chosen for each element. Compare the sum of each map before and after: if it rises, material
  without a map of its own is being put into that element.
- **Fusion for electron microscopy** (1.8) takes EDS or EELS maps and HAADF images instead.
  The images may have finer pixels and more tilts than the maps; each map uses the image at
  its own tilt angle. The whole HAADF signal is used, not only its fine detail,
  because its brightness follows the material. The power of the intensities is found from the data.
- **3D fusion** (3.9a X-ray, 3.9b EM) reconstructs all elements at once and requires that
  they also explain the phase or HAADF projections. It is meant for few or weak map tilts
  with many image tilts; with 181 good tilts of both it changes next to nothing.
  1. Run 1.7 or 1.8 with "Fuse the maps" unticked. This only adds the image, on the grid of
     the maps, as the array `Phase_on_maps` or `HAADF_on_maps`.
  2. Align (2.3, all channels together) and find the axis (2.7).
  3. Run 3.9a with that axis file. For 3.9b the HAADF tilt series is a second input, already
     aligned to the maps and on the same pixels.
- **Sparse inpainting** (1.9a) completes maps of which only some pixels were scanned. It
  learns small patterns from the data itself (BPFA dictionary learning, Zhou et al. 2012,
  used for electron microscopy by Stevens et al. 2014). Run 1.7 or 1.8 as above first and
  the phase or HAADF guides it. Below about 10% weak elements are no better than a local
  mean. The guide can harm an element that the phase does not show: compare without it.
  Mark pixels that were not scanned as NaN, or name an array that is 1 where the beam was.
  A scanned pixel without a count is not a gap.
- **Diffusion inpainting** (1.9b, experimental) does the same with a neural network that was
  trained only on simulated maps. Unlike 1.9a it also sharpens: it tries to remove the blur of
  the probe. On a phantom it came closer to the sharp truth than 1.9a. On real maps the
  sharpening cannot be checked; blurred again, it was level with 1.9a on the chip and slightly
  behind on most AuAg elements. Do not run Probe Deconvolution as well.
  It is slow: 181 tilts with 4 or 5 elements take about 1.5 to 4 hours at 32 maps.
  It proposes several complete maps; the result is their mean, and their
  spread is saved as an uncertainty. What it draws in a gap is an educated guess, so do not
  measure anything there that the uncertainty does not support.
- **ToMoBAR centre.** (`tomobar_slab2` only) Set `CenterRotOffset` to (detector size - 1) / 2 minus the centre
  from Find Rotation Axis.
- **Tilted TV weight.** Keep it at about 0.001 or below; 0.01 was unstable in testing.
- **ToMoBAR input** must be positive and normalized. Run **Normalize Projections** first.
- **TIFF files** have no tilt angles, pixel size or scan IDs. Add the angles with Tomviz's *Set Tilt
  Angles* first. Fusion and deconvolution then match images by angle; without angles, by order,
  and one probe is used for every map. Weak maps with many empty pixels look like a sparse scan:
  tick "Every pixel was scanned" in 1.7 or 1.8, or enter `all` as the mask in 1.9a or 1.9b.
- **Order:** normalize, align, Find Rotation Axis (set its output folder), then
  Reconstruct Tilted TV with the `rotation_axis.json` it wrote.
- **ReconstructPFITRE:** rho defaults to 300, which gave clean results on the chip Cu stack;
  25 did not converge there. Lower it for few angles. **PFITRE, slice by slice**
  and **PFITRE center test** use the same rho. The first does the whole dataset unless
  you set the first and last slice, counted from 0. Its projector needs CuPy,
  now part of `envs/pfitre` (rerun `pixi install` there after a pull). The 140 x 200 pixel
  chip Cu stack takes about a minute with it and took 19 minutes on the CPU.
- **DOLCE** (3.4b; [Liu et al., ICCV 2023](https://github.com/wustl-cig/DOLCE)) is for tilt series
  with a large missing range. Its diffusion model was trained on CT of patients and luggage, so
  what it adds is a guess. The authors' network and weights are used; the sampler is repeated
  with our projector for a tilted axis. Three things had to change for our samples: the volume is
  turned so that the missing range lies where the training had it, the first reconstruction has
  TV, and the network counts about 30 times less. On simulated solid shapes over 60, 90 or 120
  degrees the error was then 3 to 28% below the best TV. On real tilt series cut to 110 or 120
  degrees, against the volume from all tilts, coarse shapes were 5 to 25% closer than the best TV
  in three of four cases and 11% worse in the fourth, but fine detail was worse in all. So use it for
  outlines, not to resolve a particle lattice. With a full tilt range use 3.1.
- **Denoising:** the networks were trained on photographs. Compare against the original
  before trusting fine detail, and avoid the NAFNet deblur models for measurements.
- **All channels:** the alignment operators measure the shift on the active channel and
  apply it to every channel. Turn off "Apply to all channels" to change only the active one.
  Reconstructions run on every channel, one after the other, with the same settings. 3.1, 3.2,
  3.4 and 3.8 let you choose which ("Arrays to reconstruct"); before the others, use Remove Arrays.
- **Mean-subtracted phase** sums to about zero, so center-of-mass alignment and frame-sum
  normalization cannot use it. Run Normalize Projections first.
- **Ptychography phase and amplitude.** Normalize Projections warns when over 25% of the
  signal lies below the background. The AuAg phase does: it has lost its smooth
  content, and reconstructions from it are poor. Amplitude is darker in the sample, so take
  -log of it first.
- **Scale changes found by Align Tomography Stack** must stand out from the noise and last
  for more than one frame. The log lists those it ignored.
- **Axis tilt:** Find Rotation Axis uses 0 when its rows cannot tell the tilt from 0, and says so.
- **MLL Stage Scaling Fix** (2.2) matches projection sizes where the scan changes from the X to
  the Z stage at +-45 degrees. Run it before alignment. Raw amplitude may give no match. Fit the two
  values for your data with the `tomobar` environment:

      cd envs/tomobar
      pixi run python ../../.claude/skills/tomography/tomo.py stage maps.emd Au_L

- **RESIRE** ([Pham et al., 2023](https://doi.org/10.1038/s41598-023-31124-7)) is written
  from the paper, not from the authors' MATLAB code. It uses the same projector and
  `rotation_axis.json` as Tilted TV instead of the paper's Fourier or sub-voxel projector.
  With an NVIDIA GPU it runs as CUDA kernels (`tomo_recon/gpu_projector.py`).
  It sharpens slowly; compare saved iterations to choose when to stop.
- **Intermediate results:** in Tilted TV, RESIRE, ReconstructPFITRE and `tomobar_slab2`,
  set **Save every N iterations** and a save folder. Each run writes float32 TIFFs into a
  new time-stamped folder, one full volume per file.
- **Cancel** stops the alignment, rotation axis, GENFIRE and reconstruction operators,
  usually within about a second. The data stays as it was. Intermediate files already
  saved are kept.
- **BRISQUE** scored clean chip slices worse than noisy ones. Do not use it alone to
  choose a method.

This repository is public. Data, archives and weights are ignored by git; keep them out. The
only exception is `weights/fusion/fusion_diffusion.pth`, which was trained here on simulated maps.

End every commit message with the computer the work was done on: `Computer: Aaron-Desktop` or
`Computer: BNL computer`.
