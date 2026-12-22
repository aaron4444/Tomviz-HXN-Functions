import numpy as np
from scipy.ndimage import rotate
from concurrent.futures import ThreadPoolExecutor
import os


# ============================================================
# GPU detection
# ============================================================

def detect_gpu():
    """
    Return True if a CUDA-capable GPU is available through CuPy.
    """
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


# ============================================================
# CPU forward projection: one angle
# ============================================================

def _forward_project_one_cpu(
    volume,
    angle,
    order=1,
    mode="constant",
):
    rotated = rotate(
        volume,
        angle=float(angle),
        axes=(1, 2),
        reshape=False,
        order=order,
        mode=mode,
        cval=0.0,
        prefilter=(order > 1),
    )

    return np.sum(rotated, axis=1).astype(
        np.float32,
        copy=False,
    )


# ============================================================
# CPU backprojection: one angle
# ============================================================

def _back_project_one_cpu(
    projection,
    angle,
    output_size,
    order=1,
    mode="constant",
):
    nz = projection.shape[0]

    tmp = np.repeat(
        projection[:, None, :],
        output_size,
        axis=1,
    )

    rotated = rotate(
        tmp,
        angle=-float(angle),
        axes=(1, 2),
        reshape=False,
        order=order,
        mode=mode,
        cval=0.0,
        prefilter=(order > 1),
    )

    return rotated.astype(
        np.float32,
        copy=False,
    )


# ============================================================
# CPU forward projection: all angles
# ============================================================

def forward_project_cpu(
    volume,
    angles,
    n_jobs=None,
    order=1,
    mode="constant",
):
    if n_jobs is None:
        n_jobs = os.cpu_count()

    n_jobs = max(
        1,
        min(int(n_jobs), len(angles)),
    )

    def worker(angle):
        return _forward_project_one_cpu(
            volume,
            angle,
            order=order,
            mode=mode,
        )

    with ThreadPoolExecutor(
        max_workers=n_jobs
    ) as executor:

        result = list(
            executor.map(
                worker,
                angles,
            )
        )

    return np.stack(
        result,
        axis=0,
    )


# ============================================================
# CPU backprojection: all angles
# ============================================================

def back_project_cpu(
    projections,
    angles,
    output_size,
    n_jobs=None,
    order=1,
    mode="constant",
):
    if n_jobs is None:
        n_jobs = os.cpu_count()

    n_jobs = max(
        1,
        min(int(n_jobs), len(angles)),
    )

    def worker(i):
        return _back_project_one_cpu(
            projections[i],
            angles[i],
            output_size,
            order=order,
            mode=mode,
        )

    with ThreadPoolExecutor(
        max_workers=n_jobs
    ) as executor:

        result = list(
            executor.map(
                worker,
                range(len(angles)),
            )
        )

    volume = np.zeros_like(
        result[0],
        dtype=np.float32,
    )

    for x in result:
        volume += x

    return volume


# ============================================================
# GPU forward projection
# ============================================================

def _forward_project_one_gpu(
    volume,
    angle,
    order=1,
    mode="constant",
):
    import cupy as cp
    import cupyx.scipy.ndimage as cndi

    rotated = cndi.rotate(
        volume,
        angle=float(angle),
        axes=(1, 2),
        reshape=False,
        order=order,
        mode=mode,
        cval=0.0,
        prefilter=(order > 1),
    )

    return cp.sum(
        rotated,
        axis=1,
    )


def forward_project_gpu(
    volume,
    angles,
    order=1,
    mode="constant",
):
    import cupy as cp

    results = []

    for angle in angles:

        results.append(
            _forward_project_one_gpu(
                volume,
                angle,
                order=order,
                mode=mode,
            )
        )

    return cp.stack(
        results,
        axis=0,
    )


# ============================================================
# GPU backprojection
# ============================================================

def _back_project_one_gpu(
    projection,
    angle,
    output_size,
    order=1,
    mode="constant",
):
    import cupy as cp
    import cupyx.scipy.ndimage as cndi

    tmp = cp.repeat(
        projection[:, None, :],
        output_size,
        axis=1,
    )

    return cndi.rotate(
        tmp,
        angle=-float(angle),
        axes=(1, 2),
        reshape=False,
        order=order,
        mode=mode,
        cval=0.0,
        prefilter=(order > 1),
    )


def back_project_gpu(
    projections,
    angles,
    output_size,
    order=1,
    mode="constant",
):
    import cupy as cp

    volume = cp.zeros(
        (
            projections.shape[1],
            output_size,
            output_size,
        ),
        dtype=cp.float32,
    )

    for i, angle in enumerate(angles):

        volume += _back_project_one_gpu(
            projections[i],
            angle,
            output_size,
            order=order,
            mode=mode,
        )

    return volume


# ============================================================
# 3D TV gradient
# ============================================================

def tv_gradient(volume, eps=1e-6):
    """
    Compute the gradient of isotropic 3D total variation.

    TV(x) = sum sqrt(
        dx^2 + dy^2 + dz^2 + eps^2
    )

    Parameters
    ----------
    volume : ndarray
        3D image.

    eps : float
        Small number for numerical stability.

    Returns
    -------
    gradient : ndarray
        Gradient of the TV functional.
    """

    dx = np.zeros_like(volume)
    dy = np.zeros_like(volume)
    dz = np.zeros_like(volume)

    dx[:, :, :-1] = (
        volume[:, :, 1:]
        - volume[:, :, :-1]
    )

    dy[:, :-1, :] = (
        volume[:, 1:, :]
        - volume[:, :-1, :]
    )

    dz[:-1, :, :] = (
        volume[1:, :, :]
        - volume[:-1, :, :]
    )

    magnitude = np.sqrt(
        dx * dx
        + dy * dy
        + dz * dz
        + eps * eps
    )

    px = dx / magnitude
    py = dy / magnitude
    pz = dz / magnitude

    # Divergence of the normalized gradient
    div = np.zeros_like(volume)

    div[:, :, :-1] += px[:, :, :-1]
    div[:, :, 1:] -= px[:, :, :-1]

    div[:, :-1, :] += py[:, :-1, :]
    div[:, 1:, :] -= py[:, :-1, :]

    div[:-1, :, :] += pz[:-1, :, :]
    div[1:, :, :] -= pz[:-1, :, :]

    return -div


# ============================================================
# TV regularization
# ============================================================

def tv_regularize(
    volume,
    weight=0.01,
    iterations=5,
    step=0.1,
    positivity=True,
):
    """
    Apply 3D TV regularization.

    Parameters
    ----------
    volume : ndarray
        3D reconstruction.

    weight : float
        TV regularization strength.

    iterations : int
        Number of TV iterations.

    step : float
        Gradient-descent step size.

    positivity : bool
        Enforce non-negativity.

    Returns
    -------
    volume : ndarray
        TV-regularized reconstruction.
    """

    for _ in range(iterations):

        gradient = tv_gradient(
            volume
        )

        volume -= (
            weight
            * step
            * gradient
        )

        if positivity:
            volume = np.maximum(
                volume,
                0.0,
            )

    return volume


# ============================================================
# GPU TV regularization
# ============================================================

def tv_gradient_gpu(
    volume,
    eps=1e-6,
):
    """
    GPU version of the 3D TV gradient.
    """

    import cupy as cp

    dx = cp.zeros_like(volume)
    dy = cp.zeros_like(volume)
    dz = cp.zeros_like(volume)

    dx[:, :, :-1] = (
        volume[:, :, 1:]
        - volume[:, :, :-1]
    )

    dy[:, :-1, :] = (
        volume[:, 1:, :]
        - volume[:, :-1, :]
    )

    dz[:-1, :, :] = (
        volume[1:, :, :]
        - volume[:-1, :, :]
    )

    magnitude = cp.sqrt(
        dx * dx
        + dy * dy
        + dz * dz
        + eps * eps
    )

    px = dx / magnitude
    py = dy / magnitude
    pz = dz / magnitude

    div = cp.zeros_like(volume)

    div[:, :, :-1] += px[:, :, :-1]
    div[:, :, 1:] -= px[:, :, :-1]

    div[:, :-1, :] += py[:, :-1, :]
    div[:, 1:, :] -= py[:, :-1, :]

    div[:-1, :, :] += pz[:-1, :, :]
    div[1:, :, :] -= pz[:-1, :, :]

    return -div


def tv_regularize_gpu(
    volume,
    weight=0.01,
    iterations=5,
    step=0.1,
    positivity=True,
):
    """
    GPU 3D TV regularization.
    """

    import cupy as cp

    for _ in range(iterations):

        gradient = tv_gradient_gpu(
            volume
        )

        volume -= (
            weight
            * step
            * gradient
        )

        if positivity:
            volume = cp.maximum(
                volume,
                0.0,
            )

    return volume


# ============================================================
# Main reconstruction function
# ============================================================

def tomography_reconstruction(
    projections,
    angles,
    algorithm="sirt",
    n_iter=50,
    relaxation=0.5,
    output_size=None,
    positivity=True,
    order=1,
    mode="constant",
    n_jobs=None,
    use_gpu="auto",
    tv_weight=0.0,
    tv_iterations=5,
    tv_step=0.1,
    verbose=True,
    rotation_center=None,
    axis_tilt_deg=0.0,
    axis_reference_row=None,
    valid_mask=None,
    return_info=False,
    check=None,
    on_iteration=None,
):
    """
    Multi-CPU / optional-GPU 3D iterative tomography
    reconstruction with optional 3D TV regularization.

    Parameters
    ----------
    projections : ndarray
        Shape:

            (n_angles, detector_y, detector_x)

    angles : ndarray
        Projection angles in degrees.

    algorithm : str
        "sirt"
        "sart"
        "art"
        "landweber"

    n_iter : int
        Number of reconstruction iterations.

    relaxation : float
        Data-fidelity update strength.

    output_size : int or None
        Reconstructed x/y size.

    positivity : bool
        Enforce non-negative values.

    order : int
        Interpolation order.

    mode : str
        Boundary mode.

    n_jobs : int or None
        CPU threads.

    use_gpu : bool or str
        "auto" -> automatically detect GPU.
        True  -> require GPU.
        False -> CPU only.

    tv_weight : float
        Strength of TV regularization.

        0.0 = disabled.

    tv_iterations : int
        Number of TV updates after each
        reconstruction iteration.

    tv_step : float
        TV gradient step size.

    rotation_center : float or None
        Zero-based detector column at axis_reference_row. Providing it
        activates the matched geometry-aware SIRT/SART path.
    axis_tilt_deg : float
        Detector-plane axis tilt in degrees; positive means the axis
        moves right as detector row increases. Assumes square pixels.
    axis_reference_row : float or None
        Row where rotation_center is defined; defaults to (nz-1)/2.
        Do not pre-shift or pre-rotate projections in this geometry path.
        valid_mask: optional Boolean array of measured detector pixels (same
        shape as projections); missing pixels do not enter the loss or norms.
        return_info: if True, return (volume, diagnostics) in geometry mode.
        The geometry path supports order=1, mode='constant' only;
        n_jobs is used only by the legacy backend.

    Returns
    -------
    volume : ndarray
        Reconstructed volume.
    """

    # Optional geometry-aware path; original code remains the default.
    # In this path, interpolation is linear and boundaries are zero.
    if (rotation_center is not None or axis_tilt_deg != 0 or axis_reference_row is not None
            or valid_mask is not None or return_info or check is not None
            or on_iteration is not None):
        if order != 1 or mode != "constant":
            raise ValueError("Tilted geometry requires order=1 and mode='constant'")
        return _reconstruct_tilted(
            projections, angles, algorithm=algorithm, n_iter=n_iter,
            relaxation=relaxation, output_size=output_size, positivity=positivity,
            use_gpu=use_gpu, tv_weight=tv_weight, tv_iterations=tv_iterations,
            tv_step=tv_step, verbose=verbose, rotation_center=rotation_center,
            axis_tilt_deg=axis_tilt_deg, axis_reference_row=axis_reference_row,
            valid_mask=valid_mask, return_info=return_info, check=check,
            on_iteration=on_iteration,
        )

    projections = np.asarray(
        projections,
        dtype=np.float32,
    )

    angles = np.asarray(
        angles,
        dtype=np.float32,
    )

    if projections.ndim != 3:
        raise ValueError(
            "projections must be a 3D array with "
            "shape (angles, detector_y, detector_x)"
        )

    n_angles, nz, n_det = projections.shape

    if len(angles) != n_angles:
        raise ValueError(
            "Number of angles must equal "
            "projections.shape[0]"
        )

    if output_size is None:
        output_size = n_det

    algorithm = algorithm.lower()

    if algorithm not in {
        "sirt",
        "sart",
        "art",
        "landweber",
    }:
        raise ValueError(
            "algorithm must be "
            "'sirt', 'sart', 'art', or 'landweber'"
        )

    if tv_weight < 0:
        raise ValueError(
            "tv_weight must be >= 0"
        )

    # --------------------------------------------------------
    # Backend
    # --------------------------------------------------------

    gpu_available = detect_gpu()

    if use_gpu == "auto":
        gpu = gpu_available

    elif use_gpu is True:
        if not gpu_available:
            raise RuntimeError(
                "GPU requested but no CUDA GPU "
                "was detected."
            )
        gpu = True

    else:
        gpu = False

    # --------------------------------------------------------
    # CPU backend
    # --------------------------------------------------------

    if not gpu:

        xp = np

        data = projections

        def forward(volume):
            return forward_project_cpu(
                volume,
                angles,
                n_jobs=n_jobs,
                order=order,
                mode=mode,
            )

        def backproject(data):
            return back_project_cpu(
                data,
                angles,
                output_size,
                n_jobs=n_jobs,
                order=order,
                mode=mode,
            )

    # --------------------------------------------------------
    # GPU backend
    # --------------------------------------------------------

    else:

        import cupy as cp

        xp = cp

        data = cp.asarray(
            projections,
            dtype=cp.float32,
        )

        def forward(volume):
            return forward_project_gpu(
                volume,
                angles,
                order=order,
                mode=mode,
            )

        def backproject(data):
            return back_project_gpu(
                data,
                angles,
                output_size,
                order=order,
                mode=mode,
            )

    # --------------------------------------------------------
    # Initial volume
    # --------------------------------------------------------

    volume = xp.zeros(
        (
            nz,
            output_size,
            output_size,
        ),
        dtype=xp.float32,
    )

    # --------------------------------------------------------
    # Normalization
    # --------------------------------------------------------

    if verbose:
        print("Calculating normalization...")

    ones_volume = xp.ones_like(
        volume
    )

    projection_norm = forward(
        ones_volume
    )

    projection_norm = xp.maximum(
        projection_norm,
        1e-6,
    )

    back_norm = backproject(
        xp.ones_like(data)
    )

    back_norm = xp.maximum(
        back_norm,
        1e-6,
    )

    # --------------------------------------------------------
    # Iterations
    # --------------------------------------------------------

    for iteration in range(n_iter):

        # ====================================================
        # SIRT
        # ====================================================

        if algorithm == "sirt":

            calculated = forward(
                volume
            )

            residual = (
                data - calculated
            )

            residual /= projection_norm

            correction = backproject(
                residual
            )

            correction /= back_norm
            correction /= float(n_angles)

            volume += (
                relaxation
                * correction
            )

        # ====================================================
        # Landweber
        # ====================================================

        elif algorithm == "landweber":

            calculated = forward(
                volume
            )

            residual = (
                data - calculated
            )

            correction = backproject(
                residual
            )

            correction /= back_norm
            correction /= float(n_angles)

            volume += (
                relaxation
                * correction
            )

        # ====================================================
        # SART
        # ====================================================

        elif algorithm == "sart":

            # Calculate projections once
            calculated = forward(
                volume
            )

            for ia, angle in enumerate(
                angles
            ):

                residual = (
                    data[ia]
                    - calculated[ia]
                )

                residual /= (
                    projection_norm[ia]
                )

                if gpu:

                    correction = (
                        _back_project_one_gpu(
                            residual,
                            angle,
                            output_size,
                            order=order,
                            mode=mode,
                        )
                    )

                else:

                    correction = (
                        _back_project_one_cpu(
                            residual,
                            angle,
                            output_size,
                            order=order,
                            mode=mode,
                        )
                    )

                correction /= back_norm

                volume += (
                    relaxation
                    * correction
                )

                if positivity:
                    volume = xp.maximum(
                        volume,
                        0.0,
                    )

        # ====================================================
        # ART
        # ====================================================

        elif algorithm == "art":

            calculated = forward(
                volume
            )

            for ia, angle in enumerate(
                angles
            ):

                residual = (
                    data[ia]
                    - calculated[ia]
                )

                if gpu:

                    correction = (
                        _back_project_one_gpu(
                            residual,
                            angle,
                            output_size,
                            order=order,
                            mode=mode,
                        )
                    )

                else:

                    correction = (
                        _back_project_one_cpu(
                            residual,
                            angle,
                            output_size,
                            order=order,
                            mode=mode,
                        )
                    )

                correction /= back_norm

                volume += (
                    relaxation
                    * correction
                )

                if positivity:
                    volume = xp.maximum(
                        volume,
                        0.0,
                    )

        # ====================================================
        # Positivity
        # ====================================================

        if positivity:
            volume = xp.maximum(
                volume,
                0.0,
            )

        # ====================================================
        # TV regularization
        # ====================================================

        if tv_weight > 0:

            if gpu:

                volume = tv_regularize_gpu(
                    volume,
                    weight=tv_weight,
                    iterations=tv_iterations,
                    step=tv_step,
                    positivity=positivity,
                )

            else:

                volume = tv_regularize(
                    volume,
                    weight=tv_weight,
                    iterations=tv_iterations,
                    step=tv_step,
                    positivity=positivity,
                )

        # ====================================================
        # Progress
        # ====================================================

        if verbose:

            calculated = forward(
                volume
            )

            residual = (
                calculated - data
            )

            rmse = xp.sqrt(
                xp.mean(
                    residual * residual
                )
            )

            if gpu:
                rmse = float(
                    rmse.get()
                )
            else:
                rmse = float(
                    rmse
                )

            print(
                f"Iteration "
                f"{iteration + 1:4d}/{n_iter} "
                f"RMSE = {rmse:.6g}"
            )

    # --------------------------------------------------------
    # Move GPU result back to CPU
    # --------------------------------------------------------

    if gpu:
        volume = cp.asnumpy(
            volume
        )

    return volume

# ============================================================
# Detector-plane tilted axis: matched sparse forward/adjoint
# ============================================================

class TiltedAxisProjector:
    """Parallel-beam projector in an axis-aligned reconstruction volume.

    Detector arrays are (row, column); volume is (z, y, x). Angles are
    degrees, with the same sign as scipy.ndimage.rotate(..., axes=(1,2)).
    rotation_center is the zero-based detector column at axis_reference_row.
    Positive axis_tilt_deg means the axis moves right as row increases.
    Assumes square pixels/voxels, no beam-direction component of axis tilt.
    Linear voxel-to-detector splatting is a discrete approximation to the
    ray integral; the transpose is its exact discrete adjoint.
    """
    def __init__(self, detector_shape, angles, output_size=None,
                 rotation_center=None, axis_tilt_deg=0.,
                 axis_reference_row=None, use_gpu=False, check=None):
        from scipy.sparse import coo_matrix
        # check() is called before every angle; it may raise to stop.
        self.check = check if check is not None else lambda: None
        self.nz, self.nd = map(int, detector_shape)
        self.n = self.nd if output_size is None else int(output_size)
        if min(self.nz, self.nd, self.n) < 1:
            raise ValueError('Invalid detector or volume size')
        self.angles = np.asarray(angles, dtype=np.float64)
        if self.angles.ndim != 1 or not len(self.angles) or not np.isfinite(self.angles).all():
            raise ValueError('angles must be a finite nonempty 1D array')
        self.gpu = bool(use_gpu)
        if self.gpu:
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix
            self.xp = cp
            def to_backend(mat):
                mat = mat.tocsr()
                return csr_matrix((cp.asarray(mat.data), cp.asarray(mat.indices),
                                   cp.asarray(mat.indptr)), shape=mat.shape)
        else:
            self.xp = np
            def to_backend(mat):
                return mat.tocsr()
        if rotation_center is None:
            rotation_center = (self.nd - 1) / 2
        midrow = (self.nz - 1) / 2
        if axis_reference_row is None:
            axis_reference_row = midrow
        phi = np.deg2rad(float(axis_tilt_deg))
        if not np.isfinite([rotation_center, axis_reference_row, phi]).all() or abs(phi) >= np.pi / 2:
            raise ValueError('Invalid rotation center or tilt (must be less than 90 degrees)')
        self.center_mid = float(rotation_center) + np.tan(phi) * (midrow - float(axis_reference_row))
        self.volume_shape = (self.nz, self.n, self.n)
        self.detector_shape = (self.nz, self.nd)
        # Wide ideal detector avoids clipping corners before detector rotation.
        self.nu = int(np.ceil(np.sqrt(2) * (self.n - 1))) + 3
        # Keep ideal detector and volume on the same integer/half-integer grid.
        if (self.nu - self.n) % 2:
            self.nu += 1
        uc = (self.nu - 1) / 2
        z, u = np.meshgrid(np.arange(self.nz)-midrow,
                           np.arange(self.nu)-uc, indexing='ij')
        rr = (midrow + np.cos(phi)*z - np.sin(phi)*u).ravel()
        xx = (self.center_mid + np.sin(phi)*z + np.cos(phi)*u).ravel()
        r0, x0 = np.floor(rr).astype(np.int64), np.floor(xx).astype(np.int64)
        dr, dx = rr-r0, xx-x0
        src = np.arange(rr.size)
        rows, cols, vals = [], [], []
        for j, wy in ((0,1-dr),(1,dr)):
            for k, wx in ((0,1-dx),(1,dx)):
                r, x, w = r0+j, x0+k, wy*wx
                good = (r>=0)&(r<self.nz)&(x>=0)&(x<self.nd)&(w>0)
                rows.append(r[good]*self.nd+x[good]); cols.append(src[good]); vals.append(w[good])
        D = coo_matrix((np.concatenate(vals).astype(np.float32),
                        (np.concatenate(rows), np.concatenate(cols))),
                       shape=(self.nz*self.nd, self.nz*self.nu)).tocsr()
        self.D, self.DT = to_backend(D), to_backend(D.T)
        # Per-angle horizontal projection; same matrix for all z slices.
        y, x = np.meshgrid(np.arange(self.n)-(self.n-1)/2,
                           np.arange(self.n)-(self.n-1)/2, indexing='ij')
        x, y = x.ravel(), y.ravel()
        src = np.arange(x.size)
        self.P, self.PT = [], []
        for theta in np.deg2rad(self.angles):
            self.check()
            q = uc + np.cos(theta)*x + np.sin(theta)*y
            i = np.floor(q).astype(np.int64); f = q-i
            rows, cols, vals = [], [], []
            for j, w in ((0,1-f),(1,f)):
                dest = i+j
                good = (dest>=0)&(dest<self.nu)&(w>0)
                rows.append(dest[good]); cols.append(src[good]); vals.append(w[good])
            P = coo_matrix((np.concatenate(vals).astype(np.float32),
                            (np.concatenate(rows),np.concatenate(cols))),
                           shape=(self.nu,self.n*self.n)).tocsr()
            self.P.append(to_backend(P)); self.PT.append(to_backend(P.T))

    def forward_one(self, volume, i):
        self.check()
        ideal = (self.P[i] @ volume.reshape(self.nz,-1).T).T
        return (self.D @ ideal.reshape(-1)).reshape(self.detector_shape)

    def back_one(self, projection, i):
        self.check()
        ideal = (self.DT @ projection.reshape(-1)).reshape(self.nz,self.nu)
        return (self.PT[i] @ ideal.T).T.reshape(self.volume_shape)

    def forward(self, volume):
        return self.xp.stack([self.forward_one(volume,i) for i in range(len(self.angles))])

    def adjoint(self, projections):
        result = self.xp.zeros(self.volume_shape,dtype=self.xp.float32)
        for i in range(len(self.angles)):
            result += self.back_one(projections[i],i)
        return result


def _reconstruct_tilted(projections, angles, *, algorithm, n_iter, relaxation,
                        output_size, positivity, use_gpu, tv_weight, tv_iterations,
                        tv_step, verbose, rotation_center, axis_tilt_deg,
                        axis_reference_row, valid_mask=None, return_info=False,
                        check=None, on_iteration=None):
    """SIRT or sequential SART with a matched tilted-axis geometry.

    check() is called before every projected angle and may raise to stop.
    on_iteration(k, volume) is called after every iteration k = 1, 2, ...
    """
    data = np.asarray(projections,dtype=np.float32)
    if data.ndim != 3 or data.shape[0] != len(angles) or not np.isfinite(data).all():
        raise ValueError('Expected finite projections (angle,row,column) matching angles')
    algorithm = algorithm.lower()
    if algorithm not in ('sirt','sart'):
        raise ValueError('Tilted geometry currently supports sirt and sart; legacy geometry supports all original algorithms')
    if not 0 < relaxation <= 1 or tv_weight < 0:
        raise ValueError('Tilted geometry requires 0 < relaxation <= 1 and nonnegative TV weight')
    gpu = detect_gpu() if use_gpu == 'auto' else bool(use_gpu)
    if gpu and not detect_gpu():
        raise RuntimeError('GPU requested but unavailable')
    if verbose: print(f'Preparing matched projector on {"GPU" if gpu else "CPU"} for {len(angles)} angles...', flush=True)
    A = TiltedAxisProjector(data.shape[1:],angles,output_size,rotation_center,
                            axis_tilt_deg,axis_reference_row,gpu,check=check)
    xp = A.xp
    data = xp.asarray(data)
    volume = xp.zeros(A.volume_shape,dtype=xp.float32)
    one = xp.ones_like(volume)
    if verbose: print('Computing valid-ray normalization...', flush=True)
    row_norm = A.forward(one)
    valid = row_norm > 1e-6
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != tuple(data.shape):
            raise ValueError('valid_mask must match projections.shape')
        valid &= xp.asarray(mask)
    if not bool(xp.any(valid)):
        raise ValueError('No valid detector rays overlap the reconstruction volume')
    history = []
    row_norm = xp.maximum(row_norm,1e-6)
    if algorithm == 'sirt':
        col_norm = xp.maximum(A.adjoint(valid.astype(xp.float32)),1e-6)
    for it in range(int(n_iter)):
        if algorithm == 'sirt':
            r = xp.where(valid,(data-A.forward(volume))/row_norm,0.)
            volume += relaxation*A.adjoint(r)/col_norm
        else:
            for i in range(len(A.angles)):
                if verbose and len(A.angles)>=60 and i % 45 == 0:
                    print(f'Iteration {it+1}/{n_iter}: angle {i+1}/{len(A.angles)}',flush=True)
                r = xp.where(valid[i],(data[i]-A.forward_one(volume,i))/row_norm[i],0.)
                col = xp.maximum(A.back_one(valid[i].astype(xp.float32),i),1e-6)
                volume += relaxation*A.back_one(r,i)/col
                if positivity:
                    xp.maximum(volume,0,out=volume)
        if positivity:
            xp.maximum(volume,0,out=volume)
        if tv_weight > 0:
            tv = tv_regularize_gpu if gpu else tv_regularize
            volume = tv(volume,weight=tv_weight,iterations=tv_iterations,
                        step=tv_step,positivity=positivity)
        if verbose or return_info:
            res = xp.where(valid,A.forward(volume)-data,0.)
            rmse = xp.sqrt(xp.sum(res*res)/xp.maximum(xp.sum(valid),1))
            value = float(rmse)
            history.append(value)
            if verbose:
                print(f'Iteration {it+1:4d}/{n_iter} RMSE = {value:.6g}', flush=True)
        if on_iteration is not None:
            on_iteration(it+1,volume)
    if return_info:
        predicted = A.forward(volume)
        residual = xp.where(valid, predicted-data, 0.)
        relative = float(xp.sqrt(xp.sum(residual*residual) /
                         xp.maximum(xp.sum(xp.where(valid,data,0.)**2),1e-30)))
        to_cpu = xp.asnumpy if gpu else np.asarray
        info = dict(rmse_history=history, relative_residual=relative,
                    predicted=to_cpu(predicted), valid_mask=to_cpu(valid),
                    used_gpu=gpu)
        return to_cpu(volume), info
    return xp.asnumpy(volume) if gpu else volume

'''
from recon_tomo_tv import tomography_reconstruction
projections = io.imread('./tomo_xrf_Ti_aligned.tif')
n_angles, detector_y, detector_x = np.shape(projections)
angles = np.linspace(80,-80,81)
center = 117
shift = detector_x // 2 - center
projections = np.roll(projections,shift,axis=2)
volume = tomography_reconstruction(
     projections,
     angles,
     algorithm="sart",
     n_iter=50,
     relaxation=0.5,
     tv_weight=0.0001,
     tv_iterations=5,
     tv_step=0.05,
     n_jobs=8,
     use_gpu="auto",
)
'''

