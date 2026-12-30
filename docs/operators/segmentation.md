# Segmentation

This category contains 10 operator(s).

:::{class} ElementOverlap
__4.0 Segmentation: Check and Remove Element Overlap__

Shows which element maps are copies of a stronger element, because its line leaks into their window, and removes the copy. Only signal that lies clearly above the copy is kept and labeled, so a weak element is not segmented where only the strong one is. Needs all element maps in one reconstructed volume.
![Cobalt (left) follows copper everywhere: the chip has no cobalt that this map could show. Titanium has a copy of copper and, above the line, a signal of its own. The white line is the copied share.](../images/ElementOverlap.webp)

*Cobalt (left) follows copper everywhere: the chip has no cobalt that this map could show. Titanium has a copy of copper and, above the line, a signal of its own. The white line is the copied share.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

A detector cannot separate all X-ray lines perfectly. A part of a strong element is counted in the window of a weak one and looks like that element. This false signal is a fixed share *r* of the strong element, so in a plot of one against the other it lies on a straight line. Real signal of the weak element lies above that line.

$$r = \mathrm{median}_{\,\mathrm{deep\;inside\;strong}}\left(\dfrac{\mathrm{weak}}{\mathrm{strong}}\right), \qquad \mathrm{own} = \mathrm{weak} - r \cdot \mathrm{strong}$$

What falls below 0 after the subtraction can only be error. Its size *σ*, at each brightness of the strong element, tells how large the own signal must be to count: own > *N σ*.

**How to use**

Run it on the reconstruction with all element maps, before you segment any weak element. Read the table it prints: for each map the correlation with the strong element, how much of it is a copy, and whether it can be used. Then compare the "... own signal" arrays with the maps. If pieces of the strong element stay visible, set the share of that element by hand, a little higher. A copy and an element spread evenly through the strong one look the same: if you expect an alloy, check the spectrum. The label array is a first segmentation; for sharper borders continue with 4.9c.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __strong__ (*string*) - Strong element (empty = brightest). The element that leaks into the others, for example Cu_K. Several with commas.

    - default: `""`

: - __elements__ (*string*) - Elements to clean (empty = all others). Names of arrays, with commas.

    - default: `""`

: - __certainty__ (*double*) - Certainty (multiples of the error). Own signal must be this many times larger than the usual error at that brightness of the strong element. Higher is safer and keeps less.

    - default: `3.0`
    - minimum: `0`
    - maximum: `20`
    - step: `0.5`
    - precision: 3 decimal places

: - __only_certain__ (*bool*) - Set uncertain voxels to 0. Untick for the plain difference, without negative values.

    - default: `True`

: - __own_level__ (*double*) - Label own signal above. Share of the brightest own signal of that element, for the label array.

    - default: `0.35`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 3 decimal places

: - __keep_copies__ (*bool*) - Keep elements that are only a copy. Otherwise they are left out of the result.

    - default: `False`

: - __shares__ (*string*) - Shares set by hand (optional). For example  Ti_K = 0.001; Ni_K = 0.02 . "Compare shares" sets it. Empty = measured.

    - default: `""`

: - __percentile__ (*double*) - Percentile for the share. 50 is the median inside the strong element. Lower it if the weak element is really present in parts of the strong one.

    - default: `50.0`
    - minimum: `1`
    - maximum: `99`
    - step: `5`
    - precision: 3 decimal places

: - __solid__ (*double*) - Solid above. Voxels of the strong element brighter than this share of its brightest parts count as solid.

    - default: `0.35`
    - minimum: `0.01`
    - maximum: `0.99`
    - step: `0.05`
    - precision: 3 decimal places

: - __depth__ (*int*) - Depth inside (voxels). The share is read this far inside solid pieces, away from blurred borders. Reduced by itself for thin pieces.

    - default: `4`
    - minimum: `0`
    - maximum: `50`

: - __table_file__ (*save_file*) - Save the table (.csv, optional). Correlation, share and result for each element.

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the strong element, "... own signal" for each element that has one, and a label array of where each has it

: - __table__ - optional CSV: correlation, share and result for each element

Implementation

: - **Python script:** `ElementOverlap.py`

: - **JSON descriptor:** `ElementOverlap.json`

: - **Runs in:** `tomobar`

:::
:::{class} mask_above_threshold
__4.1 Segmentation: Mask Above Threshold__

Mask pixels above a given threshold
![Copper map of a chip with a low threshold, to show the effect. Normally only hot spots are above it.](../images/mask_above_threshold.webp)

*Copper map of a chip with a low threshold, to show the effect. Normally only hot spots are above it.*

:::{method} transform(dataset, threshold)
:::

**How it works**

$$x^{\prime} = 0 \;\;\mathrm{where}\;\; x > t, \qquad x^{\prime} = x \;\;\mathrm{elsewhere}$$

**How to use**

Sets every value above the threshold to 0, for example to remove hot spots. It does not make a label map.

Inputs
: - __volume__ (*volume*)

Parameters
: - __threshold__ (*double*) - Threshold

    - default: `1.1`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `mask_above_threshold.py`

: - **JSON descriptor:** `mask_above_threshold.json`

: - **Runs in:** Tomviz's own Python, nothing to install

:::
:::{class} sam3v0
__4.2 Segmentation: SAM 3__

Finds the objects named in the text prompt in the active array. Slow: every slice along all three axes.
![A part of the copper volume of a chip with two prompts.](../images/sam3v0.webp)

*A part of the copper volume of a chip with two prompts.*

:::{method} transform(self, inputs, ckpt, threshold, min_size, text_prompt, confidence=CONF_THRESH)
:::

**How it works**

SAM 3 is a neural network that finds objects described in words. It works on images, so the volume is cut into slices along all three axes, and the results are combined into one label map.

**How to use**

Name the objects in the prompt. Good for separate objects; it found none of the particles in a dense lattice, for which 4.4 is meant. Needs the SAM 3 weights (README, Setup).

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __ckpt__ (*file*) - ckpt path

    - default: a path at the beamline

: - __threshold__ (*enumeration*) - Slice directions that must agree

    - default: `1`
    - options:
      - `1` - 1
      - `2` - 2
      - `3` - 3

: - __min_size__ (*int*) - minimum size

    - default: `50`
    - minimum: `10`

: - __text_prompt__ (*string*) - text prompt

    - default: `particles`

: - __confidence__ (*double*) - Lowest confidence

    - default: `0.3`
    - minimum: `0.0`
    - maximum: `1.0`
    - step: `0.05`
    - precision: 2 decimal places

Results
: - __labels__ - label map of the objects that were found

Implementation

: - **Python script:** `sam3v0.py`

: - **JSON descriptor:** `sam3v0.json`

: - **Runs in:** `sam`

**Sources**

- N. Carion et al. SAM 3: Segment Anything with Concepts (2025). [arXiv:2511.16719](https://arxiv.org/abs/2511.16719)
- Code. [SAM 3](https://huggingface.co/facebook/sam3)

:::
:::{class} SeparateParticles
__4.4 Segmentation: Separate Particles__

Finds every particle of a dense particle lattice in the active array, also when they touch in the reconstruction, and gives each its own number. Particles must be at least 3 voxels apart. The outlines follow the gaps between the particles; they are not a measurement of the particle size.
![One slice. Simulated data: two crystals of particles with different orientations, blurred and noisy, because the chip has no particle lattice.](../images/SeparateParticles.webp)

*One slice. Simulated data: two crystals of particles with different orientations, blurred and noisy, because the chip has no particle lattice.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

In a dense lattice the particles touch after reconstruction, and a threshold gives one large piece. This operator uses that all particles are alike and about one lattice spacing *a* apart. It predicts the positions from the lattice, and then fits all particles together as Gaussian spots:

$$V(r) \approx \sum_j\, c_j \exp\left(-\dfrac{|r - r_j|^2}{2\,(0.27\,a)^2}\right)$$

Each voxel goes to the particle that contributes most to it. The watershed methods are simpler and flood the volume from one seed per particle.

**How to use**

Use the reconstruction of the element that marks the particles. Leave the spacing at 0 to measure it, and compare the methods on a small part. Lattice seeds suit regular lattices, blob seeds disordered ones. Trust positions and numbers, not outlines.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __method__ (*enumeration*) - Method. Lattice seeds were best on blurred simulated maps (F1 0.92, blob seeds 0.83, thresholds at most 0.7). Blob seeds assume no regular order: use them for disordered samples.

    - default: `0`
    - options:
      - `0` - Particle fit, lattice seeds
      - `1` - Particle fit, blob seeds
      - `2` - Watershed, curvature seeds
      - `3` - Watershed, blob seeds
      - `4` - Watershed, distance seeds
      - `5` - Local threshold only

: - __spacing__ (*double*) - Lattice spacing (0 = measure). Distance between neighboring particles, in the unit of the voxels (nm).

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __spacing_min__ (*double*) - Smallest spacing to look for. In the unit of the voxels (nm). Range in which the spacing is measured

    - default: `40.0`
    - minimum: `0.001`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __spacing_max__ (*double*) - Largest spacing to look for. In the unit of the voxels (nm)

    - default: `70.0`
    - minimum: `0.001`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __weakest__ (*double*) - Weakest particle (share of the median). Only for the particle fits.

    - default: `0.3`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 2 decimal places

: - __table_file__ (*save_file*) - Save a table (CSV, optional). Position, brightness and lattice order of each particle.

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - array "Particle number" (0 is background) and the input array

: - __table__ - optional CSV: number, position, brightness and order of the lattice around each particle

Implementation

: - **Python script:** `SeparateParticles.py`

: - **JSON descriptor:** `SeparateParticles.json`

: - **Runs in:** `tomobar`

**Sources**

- L. Vincent, P. Soille. Watersheds in digital spaces: an efficient algorithm based on immersion simulations. IEEE Transactions on Pattern Analysis and Machine Intelligence 13, 583-598 (1991). [10.1109/34.87344](https://doi.org/10.1109/34.87344)

:::
:::{class} LatticePeaks
__4.6 Segmentation: Lattice Peaks and Domains (k-space)__

Finds the lattice peaks of the active array in k-space, sorts them into crystals (domains) with Miller indices, and transforms them back: a volume with only the lattice, and a map of the domains. The second output is k-space with the labeled peaks. Enter the number of a crystal to keep only that one.
![From left: one slice, its Fourier transform, the peaks sorted into two crystals, and where each crystal is. Simulated data: two crystals of particles with different orientations, blurred and noisy, because the chip has no particle lattice.](../images/LatticePeaks.webp)

*From left: one slice, its Fourier transform, the peaks sorted into two crystals, and where each crystal is. Simulated data: two crystals of particles with different orientations, blurred and noisy, because the chip has no particle lattice.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

The Fourier transform of a lattice has sharp peaks. Their positions are sums of three basic vectors with whole numbers *hkl* (Miller indices), and the distance of a peak from 0 gives the spacing of the planes:

$$G = h\,b_1 + k\,b_2 + l\,b_3, \qquad d = \dfrac{1}{|G|}$$

Peaks that share one set of basic vectors belong to one crystal (domain). Keeping only the peaks of a crystal and transforming back shows where it is in the volume.

**How to use**

Run it once, look at the domain map and the table, then enter the domains to keep. Choose "Single peaks" if the peaks fit no lattice. Peaks on rings or at the detector frequency, the same in every sample, are artifacts.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __lattice__ (*enumeration*) - Lattice. Single peaks labels every strong peak on its own; for samples whose peaks fit no lattice.

    - default: `0`
    - options:
      - `0` - simple cubic
      - `1` - fcc
      - `2` - bcc
      - `3` - single peaks (no lattice)

: - __cell__ (*double*) - Cell edge (0 = find). In the unit of the voxels (nm).

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __spacing_min__ (*double*) - Smallest cell (or peak spacing) to look for. In the unit of the voxels (nm). Range in which the spacing is measured

    - default: `40.0`
    - minimum: `0.001`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __spacing_max__ (*double*) - Largest cell (or peak spacing) to look for. In the unit of the voxels (nm)

    - default: `70.0`
    - minimum: `0.001`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __count__ (*int*) - Most domains. Stops after this many

    - default: `12`
    - minimum: `1`
    - maximum: `40`

: - __minimum__ (*double*) - Weakest domain (share of the strongest). Weaker ones are left out

    - default: `0.5`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 2 decimal places

: - __merge__ (*double*) - Same domain (or peak) if turned less than (degrees). A bent crystal has smeared peaks.

    - default: `12.0`
    - minimum: `0`
    - maximum: `45`
    - precision: 1 decimal places

: - __radius__ (*double*) - Window around each peak (1/um). Small: cleaner lattice, coarser domain borders (about 500 / this value, in nm).

    - default: `4.0`
    - minimum: `0.01`
    - maximum: `10000.0`
    - precision: 2 decimal places

: - __threshold__ (*double*) - Weakest lattice in the domain map. Share of the strongest lattice contrast; weaker places get domain 0.

    - default: `0.2`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 2 decimal places

: - __keep__ (*string*) - Keep only these domains. Numbers such as 1, 3. Empty keeps all.

    - default: `""`

: - __table_file__ (*save_file*) - Save a table (CSV, optional). hkl, position, spacing and strength of each peak.

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - only the lattice, the domain of each voxel, and the strength of the lattice there

: - __kspace__ - k-space with labeled peaks and domains; axes in 1/um for voxels in nm

: - __table__ - optional CSV: every peak with domain, hkl, position, spacing and strength

Implementation

: - **Python script:** `LatticePeaks.py`

: - **JSON descriptor:** `LatticePeaks.json`

: - **Runs in:** `tomobar`

:::
:::{class} BondOrder
__4.7 Segmentation: Bond Order q4/q6 and Domains__

Finds how regular the neighbors of each particle are (q4, q6), and which particles belong to the same crystal, from the directions to their neighbors. Method of Logan, Michelson et al., J. Chem. Phys. 2023. Finds the particles as 4.4 Separate Particles does; to use the ones found before, give the table that 4.4 saved.
![Both crystals are simple cubic, so q4 and q6 are the same in both, and only the direction of the bonds tells them apart. Simulated data: two crystals of particles with different orientations, blurred and noisy, because the chip has no particle lattice.](../images/BondOrder.webp)

*Both crystals are simple cubic, so q4 and q6 are the same in both, and only the direction of the bonds tells them apart. Simulated data: two crystals of particles with different orientations, blurred and noisy, because the chip has no particle lattice.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

A bond is the line from a particle to a neighbor. The arrangement of the *N* bonds around a particle is described by spherical harmonics *Y*, and the Steinhardt parameters do not depend on how the crystal is turned:

$$q_l = \sqrt{\dfrac{4\pi}{2l+1} \sum_{m=-l}^{l}\, \left|\dfrac{1}{N} \sum_{j=1}^{N}\, Y_{lm}(r_j)\right|^2}$$

Known values: simple cubic *q*₄ = 0.76, *q*₆ = 0.35; face-centered cubic 0.19 and 0.57; body-centered cubic with 8 neighbors 0.51 and 0.63.

To find the crystals, the operator uses the directions as well: it looks for the orientation of a cube that fits the bonds of many particles. The match is 1 when all bonds point along its axes. This follows the symmetry-specific analysis of Logan et al.

**How to use**

Run it on the reconstruction of the element that marks the particles, with the settings that worked in 4.4. Compare tolerances of 8 to 15 degrees: too small loses particles, too large joins crystals. Judge crystals by the domains and the match, not by q4 and q6 alone: those are not 0 in disorder (about 0.4 to 0.5 with six neighbors), and noise in the positions moves them.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __lattice__ (*enumeration*) - Lattice of the particles. Used for the domains and the match. q4 and q6 do not depend on it, except through the longest bond.

    - default: `0`
    - options:
      - `0` - Simple cubic
      - `1` - Face-centered cubic
      - `2` - Body-centered cubic
      - `3` - Cubic diamond

: - __longest__ (*double*) - Longest bond (0 = measure). Particles closer than this are neighbors, in the unit of the voxels (nm). 0 takes the middle between the first and the second shell of the lattice.

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __tolerance__ (*double*) - Tolerance (degrees). How far a bond may point away from the direction of the lattice. Touching crystals turned by less than about twice this can come out as one.

    - default: `10.0`
    - minimum: `1`
    - maximum: `20`
    - step: `1`
    - precision: 1 decimal places

: - __smallest__ (*int*) - Smallest domain (particles)

    - default: `50`
    - minimum: `5`
    - maximum: `1000000`

: - __count__ (*int*) - Most domains. Stops after this many

    - default: `20`
    - minimum: `1`
    - maximum: `200`

: - __method__ (*enumeration*) - How to find the particles. Lattice seeds were best on blurred simulated maps (F1 0.92, blob seeds 0.83, thresholds at most 0.7). Blob seeds assume no regular order: use them for disordered samples.

    - default: `0`
    - options:
      - `0` - Particle fit, lattice seeds
      - `1` - Particle fit, blob seeds
      - `2` - Watershed, curvature seeds
      - `3` - Watershed, blob seeds
      - `4` - Watershed, distance seeds
      - `5` - Local threshold only

: - __spacing__ (*double*) - Particle spacing (0 = measure). Distance between neighboring particles, in the unit of the voxels (nm).

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __spacing_min__ (*double*) - Smallest spacing to look for. In the unit of the voxels (nm). Range in which the spacing is measured

    - default: `40.0`
    - minimum: `0.001`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __spacing_max__ (*double*) - Largest spacing to look for. In the unit of the voxels (nm)

    - default: `70.0`
    - minimum: `0.001`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __weakest__ (*double*) - Weakest particle (share of the median). Only for the particle fits.

    - default: `0.3`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 2 decimal places

: - __positions_file__ (*file*) - Particles from a table (CSV, optional). Columns x, y, z from the middle of the volume, as saved by 4.4. Then nothing is searched, and the settings for finding particles are not used.

    - default: `""`

: - __table_file__ (*save_file*) - Save a table (CSV, optional). Position, neighbors, q4, q6, symmetrized s4 and s6, match and domain of each particle.

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - the input arrays, and for each particle its domain (0 is none), match to the lattice (1 is perfect), q4 and q6

: - __particles__ - table with position, number of neighbors, q4, q6, symmetrized s4 and s6, match and domain of each particle; also as an optional CSV

Implementation

: - **Python script:** `BondOrder.py`

: - **JSON descriptor:** `BondOrder.json`

: - **Runs in:** `tomobar`

**Sources**

- J. A. Logan, A. Michelson, A. Pattammattel, H. Yan, O. Gang, A. V. Tkachenko. Symmetry-specific characterization of bond orientation order in DNA-assembled nanoparticle lattices. Journal of Chemical Physics 159, 154905 (2023). [10.1063/5.0168604](https://doi.org/10.1063/5.0168604)
- P. J. Steinhardt, D. R. Nelson, M. Ronchetti. Bond-orientational order in liquids and glasses. Physical Review B 28, 784-805 (1983). [10.1103/PhysRevB.28.784](https://doi.org/10.1103/PhysRevB.28.784)

:::
:::{class} FastSAMSegmentation
__4.8 Segmentation: FastSAM, three directions__

Outlines the objects in the active array on every slice along all three axes with FastSAM, keeps what at least two directions agree on, and gives each object its own number. For separate objects at least 8 voxels wide. No training and no text prompt.
![Copper in a chip. FastSAM finds separate blocks well and misses the thin, dense lines at the top.](../images/FastSAMSegmentation.webp)

*Copper in a chip. FastSAM finds separate blocks well and misses the thin, dense lines at the top.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

FastSAM is a fast network that outlines every object in an image without a prompt. It misses objects of a few pixels, so slices are enlarged according to the object size you enter.

Slices along all three axes are segmented. A voxel counts if enough directions see an object there, and outlines from neighboring slices that overlap become one object with one number.

**How to use**

Enter the object size first; it sets the zoom, because FastSAM misses objects of a few pixels. For separate particles or grains. On a dense lattice of particles 4 voxels wide, and on the wires of a chip, it missed most of them: use 4.9 there. Needs the FastSAM weights (README, Setup). Its result can start 4.9: choose "Labels in another array", the array "Object number", and tick "The labels are object numbers".

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __object_size__ (*double*) - Object size (nm). About how wide one object is: the diameter of a particle, the width of a wire. In the unit of the voxels, normally nm. Must be entered.

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __largest_size__ (*double*) - Largest object (nm, 0 = no limit). Wider outlines are ignored, such as the whole sample.

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __views__ (*enumeration*) - Directions that must agree. Fewer finds more, but also more that is not there.

    - default: `2`
    - options:
      - `1` - 1 of 3
      - `2` - 2 of 3
      - `3` - 3 of 3

: - __model__ (*enumeration*) - Model. The large one was better on simulated particles and wires.

    - default: `0`
    - options:
      - `0` - Large
      - `1` - Small, faster

: - __confidence__ (*double*) - Confidence. Lower finds more objects, and more wrong ones.

    - default: `0.2`
    - minimum: `0.01`
    - maximum: `1`
    - step: `0.05`
    - precision: 2 decimal places

: - __contrast__ (*double*) - Smallest contrast. An object must be brighter than its surroundings by this share of the full brightness. Removes outlines of noise and background.

    - default: `0.12`
    - minimum: `0`
    - maximum: `1`
    - step: `0.02`
    - precision: 2 decimal places

: - __smoothing__ (*double*) - Smoothing (share of the object size). Smooths the volume in 3D first. Try 0.1 to 0.2 for noisy data.

    - default: `0.0`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 2 decimal places

: - __split__ (*bool*) - Split touching objects. Divides connected objects at the object size. Turn off for wires and networks.

    - default: `True`

: - __smallest__ (*double*) - Smallest object (share of the usual volume). Smaller specks are removed. 1 is a sphere of the object size.

    - default: `0.15`
    - minimum: `0`
    - maximum: `10`
    - step: `0.05`
    - precision: 2 decimal places

: - __dark_objects__ (*bool*) - Objects are darker than their surroundings. For pores, or phase with the opposite sign.

    - default: `False`

: - __fastsam_weights__ (*directory*) - Folder with FastSAM-x.pt and FastSAM-s.pt

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - arrays "Object number" (0 is background), "FastSAM views" (how many directions see an object) and the input array

Implementation

: - **Python script:** `FastSAMSegmentation.py`

: - **JSON descriptor:** `FastSAMSegmentation.json`

: - **Runs in:** `segment`

**Sources**

- X. Zhao et al. Fast Segment Anything (2023). [arXiv:2306.12156](https://arxiv.org/abs/2306.12156)
- Code. [FastSAM in Ultralytics](https://github.com/ultralytics/ultralytics)

:::
:::{class} RandomForestSegmentation
__4.9 Segmentation: Random Forest, 3D__

Segments the active array with a random forest that looks at brightness, edges and curvature in 3D around each voxel, at scales that follow the object size. It is trained in seconds from a local threshold, your own level, labels in another array, or taken from a file. Good for lattices, wires and other dense or small structures.
![Copper in a chip, trained from a local threshold. It also follows the thin lines, but touching lines get one number.](../images/RandomForestSegmentation.webp)

*Copper in a chip, trained from a local threshold. It also follows the thin lines, but touching lines get one number.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

A random forest is a large group of decision trees. Each tree asks simple questions about a voxel, such as "is it brighter than ...?", and the trees vote. The questions are about the smoothed brightness, the edge strength and the curvature (eigenvalues of the matrix of second derivatives) at four scales, from 0.12 to 1 times the object size.

It needs examples to learn from. By default they come from a local threshold: Otsu's method chooses, in cubes four objects wide, the level *t* that separates the two groups of brightness best:

$$t = \mathrm{arg\,max}_t\;\; w_0(t)\, w_1(t)\, \left(\mu_0(t) - \mu_1(t)\right)^2$$

with *w* the size and *μ* the mean of the groups below and above *t*. Only voxels that are clearly on one side are used. Touching objects are split by a watershed.

**How to use**

Enter the object size and run it. If the objects come out too thin or too thick, change the threshold factor, or enter your own level. Trained from a threshold, the forest mostly repeats that threshold with cleaner edges, so the start matters most; it learns more from labels painted by hand (paint every class, also close to the borders). Untick "Split touching objects" for wires. For the exact positions in a regular particle lattice use 4.4.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __object_size__ (*double*) - Object size (nm). About how wide one object is: the diameter of a particle, the width of a wire. In the unit of the voxels, normally nm. Must be entered.

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __start__ (*enumeration*) - Train from. The local threshold follows brightness that changes over the sample.

    - default: `0`
    - options:
      - `0` - Local threshold (Otsu in small cubes)
      - `1` - One threshold for the volume (Otsu)
      - `2` - My own level
      - `3` - Labels in another array
      - `4` - Saved forest (no training)

: - __factor__ (*double*) - Threshold factor. For the two Otsu thresholds: below 1 takes in more, above 1 less.

    - default: `1.0`
    - minimum: `0.05`
    - maximum: `10`
    - step: `0.1`
    - precision: 2 decimal places

: - __level__ (*double*) - My own level. Brightness in the unit of the data. Look it up in the histogram.

    - default: `0.0`
    - minimum: `-1000000000.0`
    - maximum: `1000000000.0`
    - precision: 6 decimal places

: - __labels_array__ (*string*) - Array with the labels. Name of an array of this data, for example painted labels: 0 = not labeled, 1 = background, 2 and up = classes.

    - default: `""`

: - __labels_are_objects__ (*bool*) - The labels are object numbers. Tick for the result of 4.2, 4.4 or 4.8: every number is then the same class, and 0 is background.

    - default: `False`

: - __object_class__ (*int*) - Class to number (0 = the highest). With more than two classes: the one whose objects are counted.

    - default: `0`
    - minimum: `0`
    - maximum: `255`

: - __certainty__ (*double*) - Certainty. Share of the trees that must agree. Higher gives smaller, safer objects.

    - default: `0.5`
    - minimum: `0.05`
    - maximum: `0.99`
    - step: `0.05`
    - precision: 2 decimal places

: - __split__ (*bool*) - Split touching objects. Divides connected objects at the object size. Turn off for wires and networks.

    - default: `True`

: - __smallest__ (*double*) - Smallest object (share of the usual volume). Smaller specks are removed. 1 is a sphere of the object size.

    - default: `0.15`
    - minimum: `0`
    - maximum: `10`
    - step: `0.05`
    - precision: 2 decimal places

: - __dark_objects__ (*bool*) - Objects are darker than their surroundings. For pores, or phase with the opposite sign.

    - default: `False`

: - __trees__ (*int*) - Trees. More are slower and slightly steadier.

    - default: `60`
    - minimum: `5`
    - maximum: `500`

: - __save_forest__ (*save_file*) - Save the forest (.npz, optional). To use the same forest on other samples.

    - default: `""`

: - __forest_file__ (*file*) - Saved forest (.npz)

    - default: `""`

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - arrays "Object number" (0 is background), "Class", "Certainty" (share of the trees) and the input array

: - __forest__ - optional .npz file with the trained forest

Implementation

: - **Python script:** `RandomForestSegmentation.py`

: - **JSON descriptor:** `RandomForestSegmentation.json`

: - **Runs in:** `segment`

**Sources**

- L. Breiman. Random forests. Machine Learning 45, 5-32 (2001). [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
- N. Otsu. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics 9, 62-66 (1979). [10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
- I. Arganda-Carreras et al. Trainable Weka Segmentation: a machine learning tool for microscopy pixel classification. Bioinformatics 33, 2424-2426 (2017). [10.1093/bioinformatics/btx180](https://doi.org/10.1093/bioinformatics/btx180)
- L. Vincent, P. Soille. Watersheds in digital spaces: an efficient algorithm based on immersion simulations. IEEE Transactions on Pattern Analysis and Machine Intelligence 13, 583-598 (1991). [10.1109/34.87344](https://doi.org/10.1109/34.87344)

:::
:::{class} PaintSegmentation
__4.9b Segmentation: Paint and Train (like Weka)__

Opens a window in which you paint classes on slices in three directions. A random forest with 3D features learns from it and shows its result after every stroke. "Use in Tomviz" in that window brings the segmented volume back; this operator waits until then.
![The window with the copper volume of a chip. Blue and orange strokes were painted, the yellow areas are the result.](../images/PaintSegmentation.webp)

*The window with the copper volume of a chip. Blue and orange strokes were painted, the yellow areas are the result.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

The same random forest and features as in 4.9, but you paint the examples. After every stroke the forest is trained again and the three views are updated, so you see at once where another stroke is needed. This way of working is that of Trainable Weka Segmentation in ImageJ; the program is separate and works in 3D.

**Line up with lattice** finds the strongest peaks in the Fourier transform of the window and tilts the views so that lattice planes stand straight.

**How to use**

In the window: choose a class (keys 1, 2, ...), paint a few short strokes on the background and on objects, and look at all three views. Paint only where the result is wrong, also close to the borders. "Segment the whole volume", then "Go to the most uncertain place", shows where a stroke helps most. Add classes for other materials. For a particle lattice, tilt the views (sliders below them, or Ctrl + drag in a view) until its rows follow the lines: then every view shows a lattice plane, and single particles are easier to tell apart. "Line up with lattice" does it for you, from the Fourier peaks of the data inside the dashed circle. With several domains, Shift + drag from the middle of one of them to set that circle. Key 0 removes the tilt. "Use in Tomviz" ends the operator; closing the window cancels it. When the pipeline runs again, the window opens again: save the session and untick "Open the window" to avoid that. If Tomviz is closed or crashes meanwhile, the window closes too and saves what you painted in the folder "Tomviz painted labels" in your user folder.

Inputs
: - __volume__ (*ImageData*)

Parameters
: - __object_size__ (*double*) - Object size (nm). About how wide one object is: the diameter of a particle, the width of a wire. In the unit of the voxels, normally nm. Must be entered.

    - default: `0.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - precision: 2 decimal places

: - __start__ (*enumeration*) - Start from. A threshold gives a first result to correct by painting. It can be changed in the window.

    - default: `0`
    - options:
      - `0` - Nothing: only what I paint
      - `1` - Local threshold (Otsu in small cubes)
      - `2` - One threshold (Otsu)

: - __dark_objects__ (*bool*) - Objects are darker than their surroundings. For pores, or phase with the opposite sign.

    - default: `False`

: - __session_file__ (*file*) - Continue a saved session (.npz). Painted labels, settings and forest, saved before. On data of another size only the forest and the settings are used.

    - default: `""`

: - __open_window__ (*bool*) - Open the window. Untick to apply the forest of the saved session without the window, for example to other samples.

    - default: `True`

: - __save_session__ (*save_file*) - Save the session (.npz, optional). Saved when you press "Use in Tomviz".

    - default: `""`

: - __object_class__ (*int*) - Class to number (0 = the highest). With more than two classes: the one whose objects are counted.

    - default: `0`
    - minimum: `0`
    - maximum: `255`

: - __split__ (*bool*) - Split touching objects. Divides connected objects at the object size. Turn off for wires and networks.

    - default: `True`

: - __smallest__ (*double*) - Smallest object (share of the usual volume). Smaller specks are removed. 1 is a sphere of the object size.

    - default: `0.15`
    - minimum: `0`
    - maximum: `10`
    - step: `0.05`
    - precision: 2 decimal places

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - arrays "Class" (1 is background), "Object number" (of one class; 0 is the rest), "Certainty" (share of the trees), "Painted labels" and the input array. With "Painted labels" in the data, the window starts from them

: - __session__ - optional .npz file with the painted labels, the settings and the forest

Implementation

: - **Python script:** `PaintSegmentation.py`

: - **JSON descriptor:** `PaintSegmentation.json`

: - **Runs in:** `segment`

**Sources**

- I. Arganda-Carreras et al. Trainable Weka Segmentation: a machine learning tool for microscopy pixel classification. Bioinformatics 33, 2424-2426 (2017). [10.1093/bioinformatics/btx180](https://doi.org/10.1093/bioinformatics/btx180)
- L. Breiman. Random forests. Machine Learning 45, 5-32 (2001). [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)

:::
:::{class} MaterialsFromXRFAndPhase
__4.9c Segmentation: Materials from XRF and Phase__

Labels every voxel with its material. XRF says which element it is; the border of the main metal follows the sharper phase. First input: the element maps, cleaned with 4.0. Second input: the phase volume, which may have smaller voxels. The first axis must be the rotation axis.
![The copper map tells where copper is, the phase gives the sharper border. Together they give one label for each voxel of the chip.](../images/MaterialsFromXRFAndPhase.webp)

*The copper map tells where copper is, the phase gives the sharper border. Together they give one label for each voxel of the chip.*

:::{method} transform(self, inputs, code_dir='', **p)
:::

**How it works**

Fluorescence says which element is there, phase says where the material ends. Voxels that are bright in both are surely the main metal, and dark ones surely are not. From these two starts the regions grow until they meet at the strongest edge of the phase (a watershed on the slope of the phase).

The other elements are thresholded in their own maps, which must first be cleaned with 4.0.

**How to use**

Connect the result of 4.0 and the phase volume. Enter the main metal and, for the other elements, the arrays "... own signal" with a level each. Compare a few threshold factors. Only the main metal gets its border from the phase; the others keep the resolution of the XRF, so volumes of layers thinner than that are upper limits.

Inputs
: - __volume__ (*ImageData*)

: - __phase__ (*ImageData*)

Parameters
: - __main__ (*string*) - Main metal. Array in the first input that is bright in XRF and in phase.

    - default: `Cu_K`

: - __others__ (*string*) - Other elements: level. Array and level from 0 to 1, for example  Ni_K own signal: 0.35; Si_K own signal: 0.12-0.35 . With two levels, weaker parts count if they touch a part above the second. Where materials overlap, the first in the list wins; the main metal always wins.

    - default: `""`

: - __phase_array__ (*string*) - Array with the phase (empty = active). In the second input.

    - default: `""`

: - __align__ (*bool*) - Find the offset between XRF and phase. From the edges in both. Untick if they already lie on the same grid.

    - default: `True`

: - __factor__ (*double*) - Threshold factor. For the main metal in XRF. Below 1 takes in more, above 1 less.

    - default: `1.0`
    - minimum: `0.1`
    - maximum: `5`
    - step: `0.05`
    - precision: 3 decimal places

: - __phase_metal__ (*double*) - Phase of sure metal. 1 is the phase of the bright metal. Growing starts only where the phase is above this.

    - default: `0.35`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 3 decimal places

: - __phase_empty__ (*double*) - Phase of sure background. Places below this are never metal.

    - default: `0.18`
    - minimum: `0`
    - maximum: `1`
    - step: `0.05`
    - precision: 3 decimal places

: - __smallest__ (*double*) - Smallest piece (nm). Pieces smaller than a cube of this size get no number. In the unit of the voxels.

    - default: `150.0`
    - minimum: `0`
    - maximum: `1000000.0`
    - step: `10`
    - precision: 3 decimal places

: - __field__ (*double*) - Round field used (share). Outside this circle around the rotation axis nothing is labeled. 1.5 uses everything.

    - default: `0.961`
    - minimum: `0.1`
    - maximum: `1.5`
    - step: `0.05`
    - precision: 3 decimal places

: - __code_dir__ (*directory*) - Code folder (tomo_recon). Folder with the Python modules of this repository. `setup_operators.py` fills it in

    - default: `""`

Results
: - __volume__ - on the voxels of the phase: "Material" (the key is in its name, 0 is nothing), "Piece number" of the main metal, and the phase and main metal scaled to 1

Implementation

: - **Python script:** `MaterialsFromXRFAndPhase.py`

: - **JSON descriptor:** `MaterialsFromXRFAndPhase.json`

: - **Runs in:** `tomobar`

**Sources**

- L. Vincent, P. Soille. Watersheds in digital spaces: an efficient algorithm based on immersion simulations. IEEE Transactions on Pattern Analysis and Machine Intelligence 13, 583-598 (1991). [10.1109/34.87344](https://doi.org/10.1109/34.87344)

:::
