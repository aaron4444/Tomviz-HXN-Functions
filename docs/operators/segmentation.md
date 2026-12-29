# Segmentation

This category contains 8 operator(s).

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

: - **Runs in:** Tomviz's own Python, nothing to install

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

: - **Runs in:** `sam`

:::
:::{class} SeparateParticles
__4.4 Segmentation: Separate Particles__

Finds every particle of a dense particle lattice in the active array, also when they touch in the reconstruction, and gives each its own number. Particles must be at least 3 voxels apart. The outlines follow the gaps between the particles; they are not a measurement of the particle size.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Use the reconstruction of the element that marks the particles. Leave the spacing at 0 to measure it, and compare the methods on a small part. Lattice seeds suit regular lattices, blob seeds disordered ones. Trust positions and numbers, not outlines.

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

:::
:::{class} LatticePeaks
__4.6 Segmentation: Lattice Peaks and Domains (k-space)__

Finds the lattice peaks of the active array in k-space, sorts them into crystals (domains) with Miller indices, and transforms them back: a volume with only the lattice, and a map of the domains. The second output is k-space with the labeled peaks. Enter the number of a crystal to keep only that one.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Run it once, look at the domain map and the table, then enter the domains to keep. Choose "Single peaks" if the peaks fit no lattice. Peaks on rings or at the detector frequency, the same in every sample, are artifacts.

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
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Run it on the reconstruction of the element that marks the particles, with the settings that worked in 4.4. Compare tolerances of 8 to 15 degrees: too small loses particles, too large joins crystals. Judge crystals by the domains and the match, not by q4 and q6 alone: those are not 0 in disorder (about 0.4 to 0.5 with six neighbors), and noise in the positions moves them.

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

:::
:::{class} FastSAMSegmentation
__4.8 Segmentation: FastSAM, three directions__

Outlines the objects in the active array on every slice along all three axes with FastSAM, keeps what at least two directions agree on, and gives each object its own number. For separate objects at least 8 voxels wide. No training and no text prompt.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Enter the object size first; it sets the zoom, because FastSAM misses objects of a few pixels. For separate particles or grains. On a dense lattice of particles 4 voxels wide, and on the wires of a chip, it missed most of them: use 4.9 there. Needs the FastSAM weights (README, Setup). Its result can start 4.9: choose "Labels in another array", the array "Object number", and tick "The labels are object numbers".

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

:::
:::{class} RandomForestSegmentation
__4.9 Segmentation: Random Forest, 3D__

Segments the active array with a random forest that looks at brightness, edges and curvature in 3D around each voxel, at scales that follow the object size. It is trained in seconds from a local threshold, your own level, labels in another array, or taken from a file. Good for lattices, wires and other dense or small structures.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: Enter the object size and run it. If the objects come out too thin or too thick, change the threshold factor, or enter your own level. Trained from a threshold, the forest mostly repeats that threshold with cleaner edges, so the start matters most; it learns more from labels painted by hand (paint every class, also close to the borders). Untick "Split touching objects" for wires. For the exact positions in a regular particle lattice use 4.4.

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

:::
:::{class} PaintSegmentation
__4.9b Segmentation: Paint and Train (like Weka)__

Opens a window in which you paint classes on slices in three directions. A random forest with 3D features learns from it and shows its result after every stroke. "Use in Tomviz" in that window brings the segmented volume back; this operator waits until then.
:::{method} transform(self, inputs, code_dir='', **p)
:::
How to use
: In the window: choose a class (keys 1, 2, ...), paint a few short strokes on the background and on objects, and look at all three views. Paint only where the result is wrong, also close to the borders. "Segment the whole volume", then "Go to the most uncertain place", shows where a stroke helps most. Add classes for other materials. For a particle lattice, tilt the views (sliders below them, or Ctrl + drag in a view) until its rows follow the lines: then every view shows a lattice plane, and single particles are easier to tell apart. "Line up with lattice" does it for you, from the Fourier peaks of the data inside the dashed circle. With several domains, Shift + drag from the middle of one of them to set that circle. Key 0 removes the tilt. "Use in Tomviz" ends the operator; closing the window cancels it. When the pipeline runs again, the window opens again: save the session and untick "Open the window" to avoid that.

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

:::
