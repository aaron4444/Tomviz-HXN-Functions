"""ToMoBAR reconstructions behind one function, with extra regularizers.

ToMoBAR's GPU code has two regularizers (ROF and primal-dual total variation). The
others here are plain CuPy and are used at the same place in FISTA. The projections are
scaled so that the image is about 1 before reconstruction and scaled back afterwards, so
`strength` means the same for every data set.
"""
import numpy as np

METHODS = ['FBP', 'Fourier', 'Landweber', 'SIRT', 'CGLS', 'FISTA']
REGULARIZERS = ['None', 'TV', 'TV (ROF)', 'Huber TV', 'TGV', 'Wavelet', 'Non-local means',
                'Smooth gradient']


# --- proximal steps: argmin_u 1/2 |u - f|^2 + strength * R(u) -----------------------------

def _d(u, axis):
    """Forward difference, zero at the far edge."""
    import cupy as cp
    out = cp.zeros_like(u)
    n = u.shape[axis]
    a, b = [slice(None)] * u.ndim, [slice(None)] * u.ndim
    a[axis], b[axis] = slice(0, n - 1), slice(1, n)
    out[tuple(a)] = u[tuple(b)] - u[tuple(a)]
    return out


def _dt(p, axis):
    """Negative transpose of _d (a backward difference)."""
    import cupy as cp
    n = p.shape[axis]
    a, b = [slice(None)] * p.ndim, [slice(None)] * p.ndim
    a[axis], b[axis] = slice(0, n - 1), slice(1, n)
    out = cp.zeros_like(p)
    out[tuple(a)] += p[tuple(a)]
    out[tuple(b)] -= p[tuple(a)]
    return out


def _axes(u):
    return [a for a in range(u.ndim) if u.shape[a] > 1]


def _project(ps, limit):
    import cupy as cp
    norm = cp.sqrt(sum(p * p for p in ps))
    scale = 1 / cp.maximum(1, norm / limit)
    return [p * scale for p in ps]


def huber_tv(f, strength, iterations, corner=0.02):
    """TV that treats gradients below `corner` as smooth: less staircase effect."""
    axes = _axes(f)
    tau = sigma = float(1 / np.sqrt(4.0 * len(axes)))   # a NumPy scalar would give float64
    u = f.copy()
    bar = u
    ps = [f * 0 for _ in axes]
    for _ in range(iterations):
        ps = [(p + sigma * _d(bar, a)) / (1 + sigma * corner / strength)
              for p, a in zip(ps, axes)]
        ps = _project(ps, strength)
        new = (u + tau * sum(_dt(p, a) for p, a in zip(ps, axes)) + tau * f) / (1 + tau)
        bar = 2 * new - u
        u = new
    return u


def tgv(f, strength, iterations, second=2.0):
    """Second-order total generalized variation: keeps edges and smooth ramps."""
    axes = _axes(f)
    n = len(axes)
    tau = sigma = float(1 / np.sqrt(4.0 * n + 4.0))
    u = f.copy()
    ubar = u
    w = [f * 0 for _ in axes]
    wbar = w
    p = [f * 0 for _ in axes]
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    q = [f * 0 for _ in pairs]
    root = 2.0 ** 0.5                          # off-diagonal terms count twice
    for _ in range(iterations):
        p = _project([p[i] + sigma * (_d(ubar, a) - wbar[i]) for i, a in enumerate(axes)],
                     strength)
        q = _project([q[k] + sigma * (_d(wbar[i], axes[i]) if i == j else
                                      (_d(wbar[i], axes[j]) + _d(wbar[j], axes[i])) / root)
                      for k, (i, j) in enumerate(pairs)], strength * second)
        new = (u + tau * sum(_dt(p[i], a) for i, a in enumerate(axes)) + tau * f) / (1 + tau)
        neww = [w[i] + tau * p[i] for i in range(n)]
        for k, (i, j) in enumerate(pairs):
            if i == j:
                neww[i] = neww[i] + tau * _dt(q[k], axes[i])
            else:
                neww[i] = neww[i] + tau * _dt(q[k], axes[j]) / root
                neww[j] = neww[j] + tau * _dt(q[k], axes[i]) / root
        ubar = 2 * new - u
        wbar = [2 * a - b for a, b in zip(neww, w)]
        u, w = new, neww
    return u


def wavelet(f, strength, levels=3):
    """Soft threshold of an undecimated (shift-invariant) spline wavelet transform."""
    import cupy as cp
    from cupyx.scipy.ndimage import convolve1d
    taps = np.array([1, 4, 6, 4, 1], np.float32) / 16
    out, smooth = cp.zeros_like(f), f
    for level in range(levels):
        step = 2 ** level
        kernel = np.zeros(4 * step + 1, np.float32)
        kernel[::step] = taps
        kernel = cp.asarray(kernel)
        low = smooth
        for a in _axes(f):
            low = convolve1d(low, kernel, axis=a, mode='nearest')
        detail = smooth - low
        out += cp.sign(detail) * cp.maximum(cp.abs(detail) - strength / 2 ** level, 0)
        smooth = low
    return out + smooth


def nonlocal_means(f, strength, search=3, patch=3):
    """Average of similar patches in the same slice."""
    import cupy as cp
    from cupyx.scipy.ndimage import uniform_filter
    h2 = max(float(strength), 1e-8) ** 2 * 2
    total, weights = f.copy(), cp.ones_like(f)
    size = (1,) * (f.ndim - 2) + (patch, patch)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            if (dy, dx) == (0, 0):
                continue
            other = cp.roll(f, (dy, dx), (-2, -1))
            w = cp.exp(-uniform_filter((f - other) ** 2, size) / h2)
            total += w * other
            weights += w
    return total / weights


def smooth_gradient(f, strength, iterations):
    """Quadratic (Tikhonov) smoothing: blurs edges, a reference for the others."""
    axes = _axes(f)
    k = strength * 10
    u = f.copy()
    for _ in range(iterations):
        u = u + (f - u + k * sum(_dt(_d(u, a), a) for a in axes)) / (1 + 4 * k * len(axes))
    return u


# Makes the same strength smooth about equally in all of them (measured on a phantom).
EQUAL = {'TV (ROF)': 3.0, 'Non-local means': 3.0}


def _regularize(tomobar_prox, tools, x, settings):
    name, strength, n = settings['name'], settings['strength'], settings['inner']
    if name in ('TV', 'TV (ROF)'):
        return tomobar_prox(tools, x, settings)
    if name == 'Huber TV':
        return huber_tv(x, strength, n)
    if name == 'TGV':
        return tgv(x, strength, n)
    if name == 'Wavelet':
        return wavelet(x, strength)
    if name == 'Non-local means':
        return nonlocal_means(x, strength)
    return smooth_gradient(x, strength, n)


# --- geometry -----------------------------------------------------------------------------

def straighten(stack, center, tilt_deg, reference_row):
    """Rotate the frames (angles, rows, columns) so the axis is vertical, at `center`."""
    if abs(tilt_deg) < 1e-6:
        return np.asarray(stack, np.float32)
    import cupy as cp
    from cupyx.scipy.ndimage import affine_transform
    t = np.deg2rad(tilt_deg)
    # The axis direction is (cos t, sin t) in (rows, columns).
    matrix = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    pivot = np.array([reference_row, center], float)
    offset = pivot - matrix @ pivot
    out = np.empty(stack.shape, np.float32)
    for i, frame in enumerate(stack):
        out[i] = cp.asnumpy(affine_transform(cp.asarray(frame, cp.float32), cp.asarray(matrix),
                                             cp.asarray(offset), order=3, mode='nearest'))
    return out


def _tools(kind, shape, angles_deg, center, pad=0, **extra):
    from tomobar.methodsDIR_CuPy import RecToolsDIRCuPy
    from tomobar.methodsIR_CuPy import RecToolsIRCuPy
    n, rows, width = shape
    cls = RecToolsIRCuPy if kind == 'iterative' else RecToolsDIRCuPy
    return cls(DetectorsDimH=width, DetectorsDimH_pad=int(pad), DetectorsDimV=rows,
               CenterRotOffset=float((width - 1) / 2 - center),
               AnglesVec=np.deg2rad(np.asarray(angles_deg, np.float32)), ObjSize=width, **extra)


ORDER = ['detY', 'angles', 'detX']


def reproject(volume, angles_deg, center, width=None):
    """(angles, rows, columns) projections of a (rows, y, x) volume."""
    import cupy as cp
    volume = cp.asarray(volume, cp.float32)
    shape = (len(angles_deg), volume.shape[0], volume.shape[2])
    tools = _tools('direct', shape, angles_deg, center)
    return cp.asnumpy(tools.FORWPROJ(volume, data_axes_labels_order=ORDER)).transpose(1, 0, 2)


def reconstruct(stack, angles_deg, center, method='FISTA', regularizer='TV', strength=1e-3,
                iterations=30, inner=50, subsets=1, nonnegative=True, mask=0.0,
                pad=0, check=None, on_iteration=None):
    """Reconstruct (angles, rows, columns) projections into a float32 (rows, y, x) volume.

    `nonnegative` only applies to Landweber, SIRT and FISTA: the other methods cannot keep
    values positive while they work, and clipping afterwards would bias the brightness.
    """
    import cupy as cp
    from tomobar import methodsIR_CuPy
    if method not in METHODS:
        raise ValueError('Unknown method %r' % method)
    if regularizer not in REGULARIZERS:
        raise ValueError('Unknown regularizer %r' % regularizer)
    check = check or (lambda: None)
    stack = np.asarray(stack, np.float32)
    n, rows, width = stack.shape
    if n != len(angles_deg):
        raise ValueError('%d projections but %d angles' % (n, len(angles_deg)))
    # Mean image brightness inside the object, so that the image is about 1.
    row_sums = stack.sum(2)
    scale = float(np.percentile(stack, 99)) / (width / 2)
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(row_sums).all():
        raise ValueError('The projections are empty or contain nonfinite values')
    data = cp.asarray(np.ascontiguousarray((stack / scale).transpose(1, 0, 2)))
    check()
    if method in ('FBP', 'Fourier'):
        tools = _tools('direct', stack.shape, angles_deg, center, pad)
        run = tools.FBP if method == 'FBP' else tools.FOURIER_INV
        out = run(data, data_axes_labels_order=ORDER,
                  recon_mask_radius=mask if mask > 0 else None)
        # Their absolute brightness depends on filter and angle conventions: match the data.
        fit = tools.FORWPROJ(cp.ascontiguousarray(out.astype(cp.float32)),
                             data_axes_labels_order=ORDER)
        out = out * float((fit * data).sum() / (fit * fit).sum())
        return cp.asnumpy(out).astype(np.float32) * scale

    subsets = int(subsets) if method == 'FISTA' else 1
    tools = _tools('iterative', stack.shape, angles_deg, center, pad)
    bundle = {'projection_norm_data': data, 'data_axes_labels_order': ORDER}
    if subsets > 1:
        bundle['OS_number'] = subsets
    algorithm = {'iterations': int(iterations), 'nonnegativity': bool(nonnegative),
                 'recon_mask_radius': mask if mask > 0 else None}
    if method != 'FISTA':
        if method == 'Landweber':
            lipschitz = float(tools.powermethod(dict(bundle)))
            algorithm['tau_step_lanweber'] = 1 / lipschitz
        if method == 'CGLS':     # clipping inside the iterations breaks its search directions
            algorithm['nonnegativity'] = False
        out = getattr(tools, method)(bundle, algorithm)
        return cp.asnumpy(out).astype(np.float32) * scale

    # powermethod changes the dictionary and the tools' geometry, so it gets its own.
    helper = _tools('iterative', stack.shape, angles_deg, center, pad)
    algorithm['lipschitz_const'] = float(helper.powermethod(dict(bundle))) * 1.05
    strength = float(strength) * EQUAL.get(regularizer, 1.0)
    settings = {'method': 'ROF_TV' if regularizer == 'TV (ROF)' else 'PD_TV',
                'regul_param': strength, 'iterations': int(inner),
                'time_marching_step': 0.005, 'device_regulariser': 'gpu',
                'name': regularizer, 'strength': strength, 'inner': int(inner)}
    original = methodsIR_CuPy.prox_regul
    calls = 0

    def step(tools_, x, given):
        # Called once per iteration and subset: the place to regularize, save and cancel.
        nonlocal calls
        check()
        if regularizer != 'None' and strength > 0:
            x = _regularize(original, tools_, x, {**given, **settings})
            assert x.dtype == np.float32       # the GPU projector reads float32 only
        calls += 1
        if on_iteration is not None and calls % max(subsets, 1) == 0:
            crop = methodsIR_CuPy.perform_recon_crop(x, tools.objsize_user_given) \
                if tools.objsize_user_given is not None else x
            on_iteration(calls // max(subsets, 1), cp.asnumpy(crop) * scale)
        return x

    methodsIR_CuPy.prox_regul = step
    try:
        out = tools.FISTA(bundle, algorithm, settings)
    finally:
        methodsIR_CuPy.prox_regul = original
    return cp.asnumpy(out).astype(np.float32) * scale


def score(stack, volume, angles_deg, center):
    """Relative error of the reprojected volume, 0 = perfect."""
    fit = reproject(volume, angles_deg, center)
    return float(np.linalg.norm(fit - stack) / np.linalg.norm(stack))
