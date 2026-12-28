"""MLL stage scaling fix for HXN tilt series.

The X and Z scanning piezos sit on top of the rotation stage. Near 0 deg the X piezo
scans across the beam; for |angle| >= 45 deg the scan switches to the Z piezo. The
scan width is set as 1/cos (or 1/sin) of the nominal angle, so the projected pixel
is constant only if the angle and both piezo calibrations are right. This rescales
each projection along the scan direction by

    |angle| <  45 (X piezo):  cos(angle - angle_shift) / cos(angle) * scaling_X
    |angle| >= 45 (Z piezo):  |sin(angle - angle_shift) / sin(angle)| * scaling_Z

Only the ratio scaling_Z / scaling_X is measurable from the data; keep scaling_X at 1.
The values change between beamtime cycles: refit them for each cycle.

Every frame is scaled by exactly its factor about the frame centre (cubic spline) on
one common grid, centred, wide enough for the largest factor; the added border is 0.
Based on MLLstagefix_t.py.
"""
import numpy as np
import tomviz.nodes

SCAN_AXIS_FOR_ROTATION_AXIS = {0: 0, 1: 1}  # rotation axis along y -> scan along x, etc.


def scale_factors(angles, angle_shift=0.0, scaling_X=1.0, scaling_Z=1.0):
    angles = np.asarray(angles, float)
    true_angles = np.radians(angles - angle_shift)
    nominal = np.radians(angles)
    factors = np.ones(angles.shape)
    x_piezo = np.abs(angles) < 45
    factors[x_piezo] = np.cos(true_angles[x_piezo]) / np.cos(nominal[x_piezo]) * scaling_X
    z_piezo = ~x_piezo
    factors[z_piezo] = (np.abs(np.sin(true_angles[z_piezo]) / np.sin(nominal[z_piezo]))
                        * scaling_Z)
    return factors


def rescale_stack(array, factors, scan_axis=1, order=3):
    """array: tomviz (x, y, tilt). Scale each frame along scan_axis (0 = x, 1 = y)
    by exactly its factor about the frame centre, on a common centred grid."""
    from scipy.ndimage import affine_transform

    moved = np.moveaxis(np.asarray(array), scan_axis, 1)  # (other, scan, tilt)
    rows, n, tilts = moved.shape
    width = int(np.ceil(n * max(float(np.max(factors)), 1.0)))
    width += (width - n) % 2  # keep the padding symmetric
    c_in, c_out = (n - 1) / 2.0, (width - 1) / 2.0
    out = np.zeros((rows, width, tilts), dtype=np.float32)
    for i, f in enumerate(factors):
        out[:, :, i] = affine_transform(
            np.asarray(moved[:, :, i], dtype=np.float64), matrix=[1.0, 1.0 / f],
            offset=[0.0, c_in - c_out / f], output_shape=(rows, width),
            order=order, mode="constant", cval=0.0)
    if moved.size and np.nanmin(moved) >= 0:
        np.maximum(out, 0, out=out)          # interpolation overshoot; counts have no negatives
    return np.asfortranarray(np.moveaxis(out, 1, scan_axis))


def _scan_scale(frame, factor, shift_scan=0.0, shift_other=0.0):
    """Linear-interpolation version of rescale_stack for one (other, scan) frame,
    output on the input grid, plus a translation. NaN outside the frame."""
    rows, n = frame.shape
    c = (n - 1) / 2.0
    src = c + (np.arange(n) - c) / factor - shift_scan
    out = np.full(frame.shape, np.nan)
    k = np.floor(src).astype(int)
    w = src - k
    ok = (k >= 0) & (k < n - 1)
    out[:, ok] = frame[:, k[ok]] * (1 - w[ok]) + frame[:, k[ok] + 1] * w[ok]
    if shift_other:
        r = np.arange(rows) - shift_other
        kr = np.floor(r).astype(int)
        wr = (r - kr)[:, None]
        okr = (kr >= 0) & (kr < rows - 1)
        moved = np.full(out.shape, np.nan)
        moved[okr] = out[kr[okr]] * (1 - wr[okr]) + out[kr[okr] + 1] * wr[okr]
        out = moved
    return out


def _translation(a, b):
    """Sub-pixel shift t with a(p) ~ b(p - t), at most 20% of the frame.

    Plain, not phase, correlation, and tapered: otherwise it can lock on the frame border."""
    taper = np.outer(*(np.clip(4 * np.sin(np.pi * (np.arange(n) + 0.5) / n), 0, 1)
                       for n in a.shape))
    fa, fb = (np.fft.fft2((f - f.mean()) * taper) for f in (a, b))
    corr = np.fft.ifft2(fa * np.conj(fb)).real
    lag = [np.abs(np.fft.fftfreq(n)) <= 0.2 for n in corr.shape]
    peak = np.unravel_index(np.argmax(np.where(np.outer(*lag), corr, -np.inf)), corr.shape)
    t = []
    for ax, p in enumerate(peak):
        n = corr.shape[ax]
        idx = [peak[0], peak[1]]
        vals = []
        for d in (-1, 0, 1):
            idx[ax] = (p + d) % n
            vals.append(corr[tuple(idx)])
        den = vals[0] - 2 * vals[1] + vals[2]
        sub = 0.5 * (vals[0] - vals[2]) / den if den != 0 else 0.0
        q = p + sub
        t.append(q - n if q > n / 2 else q)
    return t  # [other, scan]


def _nmse(a, b, margin):
    """MSE between a and b after each is normalized to zero mean, unit std,
    over the pixels valid in both, away from the frame edge."""
    sl = (slice(margin[0], a.shape[0] - margin[0]), slice(margin[1], a.shape[1] - margin[1]))
    a, b = a[sl], b[sl]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 100:
        return np.nan
    a, b = a[ok], b[ok]
    a = (a - a.mean()) / (a.std() or 1.0)
    b = (b - b.mean()) / (b.std() or 1.0)
    return float(np.mean((a - b) ** 2))


def scan_stage_parameters(dataset, rotation_axis=1, shift_min=-5.0, shift_max=5.0,
                          shift_steps=41, scaling_min=0.95, scaling_max=1.05,
                          scaling_steps=41, window=2, smoothing=None, highpass=0.0,
                          border=0.0, max_size=200, gradient=True, progress=None):
    """Score each (angle_shift, scaling_Z) on a grid, with scaling_X = 1.

    Only the projections next to the piezo switch are used, never the whole stack.
    The score is the mean normalized MSE between pairs of projections on opposite
    sides of the switch (one X-piezo frame, one Z-piezo frame, at most `window`
    degrees apart, at both +45 and -45), after the stage fix and after removing the
    translation between them. The right parameters make the two sides match, so the
    score is lowest there. +45 and -45 react to the angle offset in opposite
    directions, which separates the offset from the Z/X ratio.

    By default the frames are binned to about `max_size` pixels, smoothed, and
    compared as their gradient along the scan direction: that ignores slow
    background (ptychography phase) and weights the edges that a scale error moves.
    On the Dec 2026 chip data the plain-intensity MSE (gradient=False) found XRF
    but not ptychography; with gradients both gave -0.27 deg, Z/X 1.020-1.021.

    Returns lists: angle_shifts, scalings_Z, mse (shift-major grid), the profiles
    mse_vs_shift (best scaling_Z for each shift) and mse_vs_scaling (best shift for
    each scaling_Z), the per-switch profiles, best_angle_shift, best_scaling_Z, pairs.
    """
    from scipy.ndimage import gaussian_filter

    angles = np.asarray(getattr(dataset, "tilt_angles", None), float)
    arr = dataset.active_scalars
    if angles is None or arr is None or arr.ndim != 3 or arr.shape[2] != len(angles):
        raise ValueError("Needs a (x, y, tilt) tilt series with tilt angles")
    scan_axis = SCAN_AXIS_FOR_ROTATION_AXIS[int(rotation_axis)]

    big = max(arr.shape[0], arr.shape[1])
    binning = max(1, int(round(big / float(max_size)))) if max_size else 1

    # A fine lattice also matches one row off, which gives a wrong scaling, unless it is
    # smoothed a little; too much smoothing makes the scaling too small.
    if smoothing is None:
        smoothing = big / binning / 125.0

    def frame(i):  # (other, scan), float64, binned, smoothed, nonfinite -> 0
        f = np.moveaxis(np.asarray(arr[:, :, i], dtype=np.float64), scan_axis, 1)
        f = np.where(np.isfinite(f), f, 0.0)
        if binning > 1:
            r, c = (f.shape[0] // binning) * binning, (f.shape[1] // binning) * binning
            f = f[:r, :c].reshape(r // binning, binning, c // binning, binning).mean((1, 3))
        if smoothing > 0:
            f = gaussian_filter(f, smoothing)
        if highpass > 0:
            f = f - gaussian_filter(f, highpass / binning)
        if gradient:
            f = np.gradient(f, axis=1)
        return f

    pairs = []
    for sign in (1, -1):
        x_side = [i for i, a in enumerate(angles) if abs(a) < 45 and 0 < sign * a and
                  45 - sign * a <= window]
        z_side = [i for i, a in enumerate(angles) if abs(a) >= 45 and 0 < sign * a and
                  sign * a - 45 < window]
        pairs += [(z, x, sign) for z in z_side for x in x_side
                  if abs(angles[z] - angles[x]) <= window]
    if not any(p[2] > 0 for p in pairs) or not any(p[2] < 0 for p in pairs):
        raise ValueError("Need projections on both sides of +45 and -45 deg "
                         "(within %g deg) to separate offset from scaling" % window)

    frames = {i: frame(i) for p in pairs for i in p[:2]}
    shape = next(iter(frames.values())).shape
    def measure_shifts(s, rz):  # translation of each Z frame relative to its X frame
        f = scale_factors(angles, s, 1.0, rz)
        scaled = {i: np.nan_to_num(_scan_scale(frames[i], f[i])) for i in frames}
        moves = {}
        for z, x, _ in pairs:
            to, ts = _translation(scaled[x], scaled[z])
            moves[(z, x)] = (to, ts / f[z])   # _scan_scale shifts before it scales
        return moves

    grow = max(abs(scaling_max - 1), abs(scaling_min - 1)) + 0.1
    shift_grid = np.linspace(shift_min, shift_max, int(shift_steps))
    scaling_grid = np.linspace(scaling_min, scaling_max, int(scaling_steps))

    def evaluate(shifts_px, shift_values, scaling_values, report=None):
        """Mean mismatch at +45 and at -45 for all given parameters."""
        # Each direction has its own margin, at most 30% of the frame: a narrow frame that
        # moved far the other way would otherwise have nothing left to compare.
        reach = [max(abs(t[k]) for t in shifts_px.values()) for k in (0, 1)]
        margin = [reach[0] + 2 + border * shape[0],
                  reach[1] + 2 + (grow / 2 + border) * shape[1]]
        margin = tuple(int(min(np.ceil(m), 0.3 * n)) for m, n in zip(margin, shape))
        mse = np.full((len(shift_values), len(scaling_values), 2), np.nan)
        for si, s in enumerate(shift_values):
            fx = scale_factors(angles, s, 1.0, 1.0)  # X-piezo frames do not depend on Z
            x_cache = {}
            for zi, rz in enumerate(scaling_values):
                f = scale_factors(angles, s, 1.0, rz)
                acc = {1: [], -1: []}
                for z, x, sign in pairs:
                    if x not in x_cache:
                        x_cache[x] = _scan_scale(frames[x], fx[x])
                    to, ts = shifts_px[(z, x)]
                    zc = _scan_scale(frames[z], f[z], ts, to)
                    acc[sign].append(_nmse(x_cache[x], zc, margin))
                for k, sign in enumerate((1, -1)):
                    values = [v for v in acc[sign] if np.isfinite(v)]
                    if values:
                        mse[si, zi, k] = np.mean(values)
            if report is not None:
                report(si)
        return mse

    # The shift between two frames depends on their scaling, and a periodic sample (a
    # nanoparticle lattice) also matches when shifted by one row, which gives a wrong scaling
    # that looks settled. So measure the shifts for many parameters, compare at exactly those,
    # and start from the best.
    starts = [(s, rz) for s in np.unique(np.clip([-0.5, 0.0, 0.5], shift_min, shift_max))
              for rz in np.linspace(scaling_min, scaling_max, 13)]
    scores = [evaluate(measure_shifts(s, rz), [s], [rz]).mean() for s, rz in starts]
    if not np.isfinite(scores).any():
        raise ValueError('The projections at +-45 deg hardly overlap. Align the series '
                         'first (translation only), then fit the stage scaling.')
    start = starts[int(np.nanargmin(scores))]

    # Measure the shifts again at the best parameters until they settle.
    bi, bj, best = None, None, None
    for _ in range(6):
        previous = (bi, bj)
        shifts_px = measure_shifts(*(start if bi is None else (shift_grid[bi], scaling_grid[bj])))
        total = len(shift_grid)
        mse = evaluate(shifts_px, shift_grid, scaling_grid,
                       None if progress is None else lambda si: progress(si + 1, total))
        both = mse.mean(axis=2)
        bi, bj = np.unravel_index(np.nanargmin(both), both.shape)
        if best is None or both[bi, bj] < best[0]:
            best = (both[bi, bj], mse, both, bi, bj)
        if (bi, bj) == previous:
            break
    _, mse, both, bi, bj = best

    def refine(values, grid, i):  # parabola through the minimum and its neighbours
        if 0 < i < len(grid) - 1 and np.all(np.isfinite(values[i - 1:i + 2])):
            y0, y1, y2 = values[i - 1:i + 2]
            den = y0 - 2 * y1 + y2
            if den > 0:
                return float(grid[i] + 0.5 * (y0 - y2) / den * (grid[1] - grid[0]))
        return float(grid[i])

    tolist = lambda a: [None if not np.isfinite(v) else float(v) for v in np.ravel(a)]
    return {
        "angle_shifts": shift_grid.tolist(),
        "scalings_Z": scaling_grid.tolist(),
        "mse": tolist(both),
        "mse_vs_shift": tolist(np.nanmin(both, axis=1)),
        "mse_vs_scaling": tolist(np.nanmin(both, axis=0)),
        "mse_vs_shift_plus45": tolist(np.nanmin(mse[:, :, 0], axis=1)),
        "mse_vs_shift_minus45": tolist(np.nanmin(mse[:, :, 1], axis=1)),
        "best_angle_shift": refine(both[:, bj], shift_grid, bi),
        "best_scaling_Z": refine(both[bi, :], scaling_grid, bj),
        "pairs": [(float(angles[z]), float(angles[x])) for z, x, _ in pairs],
    }


class MLLStageFix(tomviz.nodes.TransformNode):
    def transform(self, inputs, rotation_axis=1, angle_shift=0.0, scaling_X=1.0,
                  scaling_Z=1.0):
        dataset = inputs["volume"]
        angles = getattr(dataset, "tilt_angles", None)
        if angles is None or len(angles) == 0:
            raise ValueError("MLL Stage Fix needs tilt angles; set them first")
        arr = dataset.active_scalars
        if arr is None or arr.ndim != 3 or arr.shape[2] != len(angles):
            raise ValueError("Expected a (x, y, tilt) series with one angle per projection")
        if scaling_X <= 0 or scaling_Z <= 0:
            raise ValueError("scaling_X and scaling_Z must be positive")

        factors = scale_factors(angles, angle_shift, scaling_X, scaling_Z)
        scan_axis = SCAN_AXIS_FOR_ROTATION_AXIS[int(rotation_axis)]
        print("MLLStageFix: scan axis %s, scale factors %.4f to %.4f"
              % ("xy"[scan_axis], factors.min(), factors.max()))

        self.progress.maximum = max(1, dataset.num_scalars)

        def one_array(scalars):
            if self.canceled:
                return None
            self.progress.value += 1
            return rescale_stack(scalars, factors, scan_axis)

        output = dataset.apply_to_each_scalar_array(one_array)
        if self.canceled:
            return
        output.tilt_angles = np.asarray(angles, float)
        return {"volume": output}
