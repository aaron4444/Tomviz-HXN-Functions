# Segmentation

This category contains 6 operator(s).

:::{class} mask_above_threshold
__4.1 Segmentation: Mask Above Threshold__

Mask pixels above a given threshold
:::{method} transform(dataset, threshold)
:::
How to use
: Sets every value above the threshold to 0, for example to remove hot spots. It does not make a label map.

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

: - **Environment:** pfitre

:::
:::{class} sam3v0
__4.2 Segmentation: SAM 3__

Finds the objects named in the text prompt in the active array. Slow: every slice along all three axes.
:::{method} transform(self, inputs, ckpt, threshold, min_size, text_prompt, confidence=CONF_THRESH)
:::
How to use
: Name the objects in the prompt. Good for separate objects; it found none of the particles in a dense lattice, for which 4.4 is meant. Needs the SAM 3 weights (README, Setup).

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

: - **Environment:** sam

:::
:::{class} TiledSegmentation
__4.3 Segmentation: Tiled segmentation operator__

Writes the volume to Tiled and polls for a segmentation result from an external process
```{note}
For the beamline. `setup_operators.py` does not add it to the menu.
```

:::{method} transform(self, dataset: Dataset, vote_threshold: int=2, min_component_voxels: int=50, text_prompt: str='IC feature')
:::
How to use
: Only at the beamline: needs access to the Tiled server and `receiver_3d.py` running on the other computer. Not set up by `setup_operators.py`.

Inputs
: - __volume__ (*volume*)

Parameters
: - __vote_threshold__ (*int*) - Vote Threshold

    - default: `2`
    - minimum: `1`
    - maximum: `3`

: - __min_component_voxels__ (*int*) - Min Component Voxels

    - default: `50`
    - minimum: `1`

: - __text_prompt__ (*string*) - Text Prompt

    - default: `IC feature`

Results
: - __volume__ - the changed data

Implementation

: - **Python script:** `TiledSegmentation.py`

: - **JSON descriptor:** `TiledSegmentation.json`

:::
:::{class} SeparateParticles
__4.4 Segmentation: Separate Particles__

Finds every particle of a dense particle lattice in the active array, also when they touch in the reconstruction, and gives each its own number. Particles must be at least 3 voxels apart. The outlines follow the gaps between the particles; they are not a measurement of the particle size.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Use the reconstruction of the element that marks the particles. Leave the spacing at 0 to measure it, or press "Compare all methods" in the panel. Lattice seeds suit regular lattices, blob seeds disordered ones. Trust positions and numbers, not outlines.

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

: - **Environment:** tomobar

: - **Panel:** Preview current settings, Compare all methods, Compare spacings

:::
:::{class} LatticePeaks
__4.6 Segmentation: Lattice Peaks and Domains (k-space)__

Finds the lattice peaks of the active array in k-space, sorts them into crystals (domains) with Miller indices, and transforms them back: a volume with only the lattice, and a map of the domains. The second output is k-space with the labeled peaks. In the panel, click a crystal to keep only that one.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: In the panel: "Find peaks", "Show each domain", then click a domain to keep only that one. Choose "Single peaks" if the peaks fit no lattice. Peaks on rings or at the detector frequency, the same in every sample, are artifacts.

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

: - __keep__ (*string*) - Keep only these domains. Numbers such as 1, 3. Empty keeps all. Clicking a domain in the panel fills it in.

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

: - **Environment:** tomobar

: - **Panel:** Find peaks, Show each domain, Domain map

:::
:::{class} BondOrder
__4.7 Segmentation: Bond Order q4/q6 and Domains__

Finds how regular the neighbors of each particle are (q4, q6), and which particles belong to the same crystal, from the directions to their neighbors. Method of Logan, Michelson et al., J. Chem. Phys. 2023. Finds the particles as 4.4 Separate Particles does; to use the ones found before, give the table that 4.4 saved.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Run it on the reconstruction of the element that marks the particles, with the settings that worked in 4.4. Press "Compare tolerances" and click the best one, then "q4/q6 map": the bonds of a crystal gather at the cross. Judge crystals by the domains and the match, not by q4 and q6 alone: those are not 0 in disorder (about 0.4 to 0.5 with six neighbors), and noise in the positions moves them.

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

: - **Environment:** tomobar

: - **Panel:** q4/q6 map, Crystal axes, Domains in a slice, Compare tolerances

:::
