# How tomography works

## From projections to a volume

A tomogram starts with images of the same sample at many tilt angles. Each image is a *projection*: every pixel holds the sum of the material *f* along the beam. This sum is called the Radon transform.

$$p_\theta(u) = \int\;\, f(u\,\cos\theta - s\,\sin\theta,\;\, u\,\sin\theta + s\,\cos\theta)\; ds$$

![Copper in a chip. Left: one slice of the volume and the beam at one tilt. Middle: the projections at three tilts. Right: all projections of the slice below each other in a picture, the sinogram. Every point of the sample draws a sine curve.](images/background_projection.webp)

*Copper in a chip. Left: one slice of the volume and the beam at one tilt. Middle: the projections at three tilts. Right: all projections of the slice below each other in a picture, the sinogram. Every point of the sample draws a sine curve.*

Reconstruction turns this around: which volume gives all the measured projections?

The usual order of the operators follows from it: clean the images (1.x), put the rotation axis in the same place in every image (2.x), reconstruct (3.x), then decide which voxel belongs to what (4.x).

## What is measured

**X-ray fluorescence (XRF).** A small beam is scanned over the sample. The atoms it hits send out X-rays with energies that are typical for the element. Each scan gives one map for each element. The signal grows with the amount of the element, apart from absorption (1.6b) and lines of other elements in the same window (4.0).

**Ptychography.** The same scan records how the sample scatters the beam. Overlapping beam positions make it possible to calculate the phase of the wave behind the sample, sharper than the beam itself. The phase is the sum of the refraction along the beam, so it can be used for tomography just like a map:

$$\varphi(u) = \dfrac{2\pi}{\lambda} \int\;\, \delta(u, s)\; ds$$

It shows all materials at once and does not say which element is where. That is why XRF and phase are combined in 1.7, 3.9a and 4.9c.

**HAADF and EDS** are the partners of phase and XRF in the electron microscope.

## The missing wedge

The Fourier slice theorem says: the Fourier transform of a projection is a line through the middle of the Fourier transform *F* of the slice, at the same angle.

$$\hat{p}_\theta(q) = F(q\,\cos\theta,\; q\,\sin\theta)$$

Every tilt therefore fills one line. If the sample can only be tilted from -65 to 65 degrees, two wedges stay empty. Nothing was measured there.

![A test object. Left: the lines in Fourier space that were measured, for 180 degrees and for -65 to 65 degrees. Right: the reconstructions. With the wedge missing, shapes get longer along the beam at 0 degrees, and edges that lie across that beam fade.](images/background_wedge.webp)

*A test object. Left: the lines in Fourier space that were measured, for 180 degrees and for -65 to 65 degrees. Right: the reconstructions. With the wedge missing, shapes get longer along the beam at 0 degrees, and edges that lie across that beam fade.*

No method can measure what is missing. Methods with prior knowledge (positivity, TV, trained networks) replace it with something plausible.

## Direct methods

**Backprojection** spreads each projection back over the volume. The middle of Fourier space is then counted too often, which blurs the image. **Filtered backprojection (FBP)** corrects this with a filter |*q*| first:

$$f(x, y) = \int_0^{\pi}\, \left[\int\;\, |q|\; \hat{p}_\theta(q)\; e^{\,2\pi i q u}\, dq\right]_{u = x\cos\theta + y\sin\theta} d\theta$$

It is fast and exact for many clean projections. The filter also makes noise stronger, and few or missing tilts give streaks.

## Iterative methods

Projection is linear, so the problem can be written as *A x = b*: *x* is the volume, *b* are all measured pixels, and *A* says how much each voxel adds to each pixel. The matrix is far too large to invert, but the volume can be improved step by step.

![The loop that all iterative methods share.](images/background_loop.webp)

*The loop that all iterative methods share.*

$$x_{k+1} = x_k + \lambda\, A^T (b - A x_k)$$

This simplest form is the Landweber method. The others improve it:

- **ART and SART** correct after each ray or each projection.
- **SIRT** corrects with all projections and divides by the length of the rays.
- **CGLS** chooses the best direction and length for each step (conjugate gradients).
- **Momentum** (Nesterov, FISTA) goes a little further in the direction of the last step.
- **RESIRE** is gradient descent with positivity and a step size for which convergence is proven.

Coarse shapes appear first and noise last. Stopping early is the simplest way to avoid noise.

## Prior knowledge: regularizers

With noise or few tilts many volumes fit the data about equally well. A regularizer *R* tells which one to prefer, and *λ* how strongly:

$$\min_x\;\; \dfrac{1}{2}\,\|A x - b\|^2 + \lambda\, R(x)$$

The most used one is total variation: *R* is the sum of all brightness steps between neighbors. Flat pieces with sharp edges are cheap, noise is expensive. Too much of it removes thin lines and makes everything look like patches.

![Copper in a chip: no smoothing, a good strength, and too much.](images/background_tv.webp)

*Copper in a chip: no smoothing, a good strength, and too much.*

**ADMM** splits such a problem in two that take turns: fit the data, then improve the image. In *plug-and-play* methods the second half is any good denoiser, also a neural network (PFITRE). **Diffusion models** (DOLCE, 1.10) start from noise and alternate between a network and the data.

The stronger the prior, the better the picture looks, and the less of it was measured. Compare with a simple method before you believe a detail.

## Why alignment matters

The stage moves a little between two images. If the images do not share one rotation axis, a point is spread back to different places, and fine detail is lost, whatever the reconstruction method.

![The same copper slice of a chip, reconstructed from the series before and after alignment.](images/background_alignment.webp)

*The same copper slice of a chip, reconstructed from the series before and after alignment.*

Good signs are smooth curves in the sinogram, straight edges in the slice, and a low difference between the measured images and the projections of the volume.

## Resolution

The voxel size is not the resolution. A usual estimate is the Fourier shell correlation: two independent reconstructions, for example from the even and the odd tilts, are compared for each size of detail. The resolution is where they stop to agree (5.6).

For evenly spaced tilts over 180 degrees the Crowther criterion gives a limit. For a sample of size *D* and *n* projections, the finest detail is about

$$d \approx \dfrac{\pi D}{n}$$

In the direction of the missing wedge the resolution is always worse.

## Segmentation

Segmentation gives every voxel a label: which material, or which object.

- **Threshold**: brighter than a level. Otsu's method chooses the level that separates two groups best. A local threshold adapts to slow changes of brightness.
- **Watershed**: the image is flooded from seeds, and where two floods meet there is a border. This separates touching objects.
- **Random forest**: learns from examples which brightness, edges and curvature belong to which class.
- **SAM 3 and FastSAM**: networks that were trained on millions of photographs and outline objects without training on your data.

All of them can be wrong in the same place, for example where the missing wedge blurs an edge. Project the labels and compare them with the measured images, or compare two methods.

## Further reading

- J. Radon. On the determination of functions from their integral values along certain manifolds (translation of the paper of 1917). IEEE Transactions on Medical Imaging 5, 170-176 (1986). [10.1109/TMI.1986.4307775](https://doi.org/10.1109/TMI.1986.4307775)
- A. C. Kak, M. Slaney. Principles of Computerized Tomographic Imaging. SIAM (2001). [10.1137/1.9780898719277](https://doi.org/10.1137/1.9780898719277)
- R. Gordon, R. Bender, G. T. Herman. Algebraic Reconstruction Techniques (ART) for three-dimensional electron microscopy and X-ray photography. Journal of Theoretical Biology 29, 471-481 (1970). [10.1016/0022-5193(70)90109-8](https://doi.org/10.1016/0022-5193(70)90109-8)
- P. Gilbert. Iterative methods for the three-dimensional reconstruction of an object from projections (SIRT). Journal of Theoretical Biology 36, 105-117 (1972). [10.1016/0022-5193(72)90180-4](https://doi.org/10.1016/0022-5193(72)90180-4)
- A. H. Andersen, A. C. Kak. Simultaneous Algebraic Reconstruction Technique (SART): a superior implementation of the ART algorithm. Ultrasonic Imaging 6, 81-94 (1984). [10.1177/016173468400600107](https://doi.org/10.1177/016173468400600107)
- L. Landweber. An iteration formula for Fredholm integral equations of the first kind. American Journal of Mathematics 73, 615 (1951). [10.2307/2372313](https://doi.org/10.2307/2372313)
- M. R. Hestenes, E. Stiefel. Methods of conjugate gradients for solving linear systems. Journal of Research of the National Bureau of Standards 49, 409 (1952). [10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
- A. Beck, M. Teboulle. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. SIAM Journal on Imaging Sciences 2, 183-202 (2009). [10.1137/080716542](https://doi.org/10.1137/080716542)
- M. Pham, Y. Yuan, A. Rana, S. Osher, J. Miao. Accurate real space iterative reconstruction (RESIRE) algorithm for tomography. Scientific Reports 13, 5624 (2023). [10.1038/s41598-023-31124-7](https://doi.org/10.1038/s41598-023-31124-7)
- L. I. Rudin, S. Osher, E. Fatemi. Nonlinear total variation based noise removal algorithms. Physica D 60, 259-268 (1992). [10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- S. Boyd et al. Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends in Machine Learning 3, 1-122 (2011). [10.1561/2200000016](https://doi.org/10.1561/2200000016)
- S. V. Venkatakrishnan, C. A. Bouman, B. Wohlberg. Plug-and-play priors for model based reconstruction. IEEE GlobalSIP 2013, 945-948. [10.1109/GlobalSIP.2013.6737048](https://doi.org/10.1109/GlobalSIP.2013.6737048)
- C. Zhao, M. Ge, X. Yang et al. Limited-angle x-ray nano-tomography with machine-learning enabled iterative reconstruction engine (PFITRE). npj Computational Materials 11, 240 (2025). [10.1038/s41524-025-01724-0](https://doi.org/10.1038/s41524-025-01724-0)
- J. Liu et al. DOLCE: a model-based probabilistic diffusion framework for limited-angle CT reconstruction. ICCV 2023, 10464-10474. [10.1109/ICCV51070.2023.00963](https://doi.org/10.1109/ICCV51070.2023.00963)
- J. M. Rodenburg, H. M. L. Faulkner. A phase retrieval algorithm for shifting illumination. Applied Physics Letters 85, 4795-4797 (2004). [10.1063/1.1823034](https://doi.org/10.1063/1.1823034)
- P. Thibault et al. High-resolution scanning X-ray diffraction microscopy. Science 321, 379-382 (2008). [10.1126/science.1158573](https://doi.org/10.1126/science.1158573)
- M. van Heel. Similarity measures between images. Ultramicroscopy 21, 95-100 (1987). [10.1016/0304-3991(87)90010-6](https://doi.org/10.1016/0304-3991(87)90010-6)
- M. van Heel, M. Schatz. Fourier shell correlation threshold criteria. Journal of Structural Biology 151, 250-262 (2005). [10.1016/j.jsb.2005.05.009](https://doi.org/10.1016/j.jsb.2005.05.009)
- N. Otsu. A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics 9, 62-66 (1979). [10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
- L. Vincent, P. Soille. Watersheds in digital spaces: an efficient algorithm based on immersion simulations. IEEE Transactions on Pattern Analysis and Machine Intelligence 13, 583-598 (1991). [10.1109/34.87344](https://doi.org/10.1109/34.87344)
- L. Breiman. Random forests. Machine Learning 45, 5-32 (2001). [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
- N. Carion et al. SAM 3: Segment Anything with Concepts (2025). [arXiv:2511.16719](https://arxiv.org/abs/2511.16719)
- X. Zhao et al. Fast Segment Anything (2023). [arXiv:2306.12156](https://arxiv.org/abs/2306.12156)
- J. Schwartz et al. Real-time 3D analysis during electron tomography using tomviz. Nature Communications 13, 4458 (2022). [10.1038/s41467-022-32046-0](https://doi.org/10.1038/s41467-022-32046-0)
- D. Gürsoy, F. De Carlo, X. Xiao, C. Jacobsen. TomoPy: a framework for the analysis of synchrotron tomographic data. Journal of Synchrotron Radiation 21, 1188-1193 (2014). [10.1107/S1600577514013939](https://doi.org/10.1107/S1600577514013939)
- W. van Aarle et al. Fast and flexible X-ray tomography using the ASTRA toolbox. Optics Express 24, 25129 (2016). [10.1364/OE.24.025129](https://doi.org/10.1364/OE.24.025129)
