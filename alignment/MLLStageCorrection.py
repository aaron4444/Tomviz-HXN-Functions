"""Correct the scan-stage scale and angle offset of an MLL tilt series.

At HXN the MLL instrument scans with the X stage near 0 degrees and with the Z
stage beyond +-45 degrees. If the two stages are calibrated differently, or the
angle has an offset, the projections change size where the stages hand over.
With t the nominal angle and d the angle shift, each projection is stretched
perpendicular to the rotation axis by

    X stage, |t| <  switch angle:   scale_x * cos(t - d) / cos(t)
    Z stage, |t| >= switch angle:   scale_z * |sin(t - d) / sin(t)|

test_stage_scaling() and estimate_stage_scaling() are called by the Tomviz widget.
They compare the two projections on either side of each handover.
"""
import numpy as np
import tomviz.operators


def stage_scales(angles, angle_shift, scale_x, scale_z, switch_angle=45.0):
    """Stretch factor of every projection, and which ones the Z stage scanned."""
    nominal = np.deg2rad(np.asarray(angles, float))
    true = nominal - np.deg2rad(angle_shift)
    z_stage = np.abs(np.asarray(angles, float)) >= switch_angle - 1e-6
    scales = np.empty(nominal.shape)
    x = ~z_stage
    scales[x] = scale_x * np.cos(true[x]) / np.cos(nominal[x])
    scales[z_stage] = scale_z * np.abs(np.sin(true[z_stage]) / np.sin(nominal[z_stage]))
    if not (np.isfinite(scales).all() and (scales > 0.1).all() and (scales < 10).all()):
        raise ValueError('Scale factors %.3g..%.3g are not usable; check the angle shift, '
                         'scales and switch angle' % (scales.min(), scales.max()))
    return scales, z_stage


def _angles(dataset):
    angles = dataset.tilt_angles
    data = dataset.active_scalars
    if data is None or data.ndim != 3:
        raise ValueError('Expected a 3D tilt series (x, y, tilt)')
    if angles is None or len(angles) != data.shape[2]:
        raise ValueError('The tilt series needs one tilt angle per projection')
    return np.asarray(angles, float)


def _stretch(image, scale, width, order, shift=(0.0, 0.0), fill=0.0):
    """Stretch axis 1 of (rows, columns) about its middle, onto `width` columns.

    Every image keeps the same center whatever its scale."""
    from scipy.ndimage import affine_transform
    middle_in, middle_out = (image.shape[1] - 1) / 2, (width - 1) / 2
    return affine_transform(image, [1.0, 1.0 / scale],
                            offset=[-shift[0], middle_in - (middle_out + shift[1]) / scale],
                            output_shape=(image.shape[0], width), order=order,
                            mode='constant', cval=fill)


class MLLStageCorrection(tomviz.operators.CancelableOperator):
    def transform(self, dataset, angle_shift=0.0, scale_x=1.0, scale_z=1.0, rotation_axis=1,
                  switch_angle=45.0, interpolation=1):
        angles = _angles(dataset)
        scales, z_stage = stage_scales(angles, angle_shift, scale_x, scale_z, switch_angle)
        order = 3 if int(interpolation) == 1 else 1
        # Array axis that is stretched: the detector axis perpendicular to the rotation axis.
        stretched = 1 if int(rotation_axis) == 1 else 0

        old_width = dataset.active_scalars.shape[stretched]
        width = max(old_width, int(np.ceil(old_width * scales.max() - 1e-6)))
        width += (width - old_width) % 2     # keep the middle on the same pixel position
        results = {}
        for name in dataset.scalars_names:
            data = np.nan_to_num(np.asarray(dataset.scalars(name), dtype=np.float32),
                                 nan=0.0, posinf=0.0, neginf=0.0)
            data = np.moveaxis(data, stretched, 1)
            out = np.empty((data.shape[0], width, data.shape[2]), np.float32)
            for i, scale in enumerate(scales):
                if self.canceled:
                    print('MLLStageCorrection: canceled')
                    return              # nothing has been changed yet
                out[:, :, i] = _stretch(data[:, :, i], scale, width, order)
            if data.min() >= 0:
                np.maximum(out, 0, out=out)      # interpolation overshoot
            results[name] = np.asfortranarray(np.moveaxis(out, 1, stretched))
        active = dataset.active_name
        for name, out in results.items():
            dataset.set_scalars(name, out)
        dataset.active_name = active
        dataset.tilt_angles = angles

        print('MLLStageCorrection: stretched array %s by %.4f..%.4f (X stage, %d projections) '
              'and %.4f..%.4f (Z stage, %d); size %d -> %d px; %d channel(s)'
              % ('XY'[stretched], *_span(scales[~z_stage]), (~z_stage).sum(),
                 *_span(scales[z_stage]), z_stage.sum(), old_width, width, len(results)))


def _span(values):
    return (values.min(), values.max()) if len(values) else (np.nan, np.nan)


# ---- Comparison across the handovers, used by the widget ----

def _handovers(dataset, rotation_axis, switch_angle, smoothing=1.5):
    """The projection pairs on either side of each handover, prepared for comparison.

    Images are (along axis, perpendicular), smoothed, zero mean and unit variance."""
    from scipy.ndimage import gaussian_filter
    angles = _angles(dataset)
    order = np.argsort(angles, kind='stable')
    z = np.abs(angles) >= switch_angle - 1e-6
    pairs = [(order[i], order[i + 1]) for i in range(len(order) - 1)
             if z[order[i]] != z[order[i + 1]]]
    if not pairs:
        raise ValueError('The tilt series never crosses +-%g degrees, so there is nothing '
                         'to compare' % switch_angle)
    data = dataset.active_scalars

    def prepare(i):
        image = np.nan_to_num(np.asarray(data[:, :, i], dtype=np.float64))
        image = gaussian_filter(image if int(rotation_axis) == 1 else image.T, smoothing)
        deviation = image.std()
        if deviation == 0:
            raise ValueError('Projection %d is blank' % i)
        return (image - image.mean()) / deviation

    return angles, z, pairs, prepare


def _register(fixed, moving, scale_fixed, scale_moving, margin=0.12):
    """Remove the shift between two stretched images. Returns both and the region compared."""
    width = fixed.shape[1]

    def stretched(image, scale, shift=(0.0, 0.0)):
        return _stretch(image, scale, width, 1, shift, fill=image.min())

    a, b = stretched(fixed, scale_fixed), stretched(moving, scale_moving)
    # Correlate tapered edges: a bright border or background would otherwise fix the shift.
    taper = np.outer(*(np.clip(4 * np.sin(np.pi * (np.arange(n) + 0.5) / n), 0, 1)
                       for n in a.shape))
    ea, eb = (np.gradient(image, axis=1) * taper for image in (a, b))
    correlation = np.fft.irfft2(np.fft.rfft2(ea) * np.conj(np.fft.rfft2(eb)), a.shape)
    limit = [max(2, int(margin * n)) for n in a.shape]
    lags = [np.r_[0:m + 1, -m:0] for m in limit]
    best = np.unravel_index(np.argmax(correlation[np.ix_(*lags)]), (len(lags[0]), len(lags[1])))
    shift = np.array([lags[0][best[0]], lags[1][best[1]]], float)
    inner = tuple(slice(m, n - m) for m, n in zip(limit, a.shape))
    b = stretched(moving, scale_moving, shift)
    error = _mse(a, b, inner)
    for _ in range(12):                      # sub-pixel refinement, downhill only
        ea, eb = np.gradient(a, axis=1), np.gradient(b, axis=1)
        g0, g1 = np.gradient(eb)
        jac = np.stack([-g0[inner].ravel(), -g1[inner].ravel()], 1)
        step = np.linalg.lstsq(jac, (ea - eb)[inner].ravel(), rcond=None)[0]
        if not np.isfinite(step).all() or np.abs(step).max() < 0.01:
            break
        trial = np.clip(shift + np.clip(step, -2, 2), [-m for m in limit], limit)
        moved = stretched(moving, scale_moving, trial)
        trial_error = _mse(a, moved, inner)
        if trial_error >= error:
            break
        shift, b, error = trial, moved, trial_error
    return a, b, inner


def _mse(a, b, inner):
    """Mismatch of the edges along the stretched axis, not of the intensities: the slow
    background of ptychography phase outweighs a 2% change in size."""
    a, b = (np.gradient(image, axis=1)[inner] for image in (a, b))
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    return float(np.mean((a - b) ** 2))


def _checkerboard(a, b, tiles=8):
    size = max(8, min(a.shape) // tiles)
    row, column = np.indices(a.shape) // size
    return np.where((row + column) % 2 == 0, a, b)


def test_stage_scaling(dataset, sweep='angle_shift', start=-2.0, stop=2.0, steps=41,
                       angle_shift=0.0, scale_x=1.0, scale_z=1.0, rotation_axis=1,
                       switch_angle=45.0):
    """MSE between the projections across each handover, while one parameter is swept."""
    angles, _, pairs, prepare = _handovers(dataset, rotation_axis, switch_angle)
    images = [(prepare(i), prepare(j)) for i, j in pairs]
    values = np.linspace(float(start), float(stop), int(steps))
    curves = [[] for _ in pairs]
    difference, checkerboard = [], []
    for value in values:
        settings = dict(angle_shift=angle_shift, scale_x=scale_x, scale_z=scale_z)
        settings[sweep] = value
        scales, _ = stage_scales(angles, switch_angle=switch_angle, **settings)
        panels = [], []
        for curve, (i, j), (first, second) in zip(curves, pairs, images):
            a, b, inner = _register(first, second, scales[i], scales[j])
            curve.append(_mse(a, b, inner))
            for panel, image in zip(panels, (a - b, _checkerboard(a, b))):
                panel.append(image if int(rotation_axis) == 1 else image.T)
        # First handover on top: Tomviz draws y upwards.
        difference.append(np.concatenate(panels[0][::-1], axis=1))
        checkerboard.append(np.concatenate(panels[1][::-1], axis=1))

    def volume(stack):
        array = np.asfortranarray(np.stack(stack, axis=2).astype(np.float32))
        if not hasattr(dataset, 'create_child_dataset'):     # outside the Tomviz window
            return type(dataset)({'comparison': array}, 'comparison')
        child = dataset.create_child_dataset()
        child.active_scalars = array
        return child

    return {
        'values': values.tolist(),
        'mse': curves,
        'labels': ['%g / %g deg' % (angles[i], angles[j]) for i, j in pairs],
        'best': float(values[np.argmin(np.sum(curves, axis=0))]),
        'difference': volume(difference),
        'checkerboard': volume(checkerboard),
    }


def _best_ratio(first, second, low=0.7, high=1.4):
    """Stretch of `second` relative to `first` with the smallest MSE."""
    from scipy.optimize import minimize_scalar

    def cost(log_ratio):
        a, b, inner = _register(first, second, np.exp(-log_ratio / 2), np.exp(log_ratio / 2))
        return _mse(a, b, inner)

    grid = np.linspace(np.log(low), np.log(high), 29)
    costs = [cost(g) for g in grid]
    k = int(np.argmin(costs))
    if k in (0, len(grid) - 1) or costs[k] > 1.5:        # 2 = unrelated images
        raise ValueError('No clear match between the projections across the handover')
    found = minimize_scalar(cost, bounds=(grid[k - 1], grid[k + 1]), method='bounded',
                            options=dict(xatol=1e-4))
    return float(found.x)


def estimate_stage_scaling(dataset, scale_x=1.0, angle_shift=0.0, rotation_axis=1,
                           switch_angle=45.0):
    """Angle shift and Z scale that match the projections across both handovers.

    A wrong Z scale changes the size the same way at -45 and +45 degrees; an angle
    shift changes it in opposite ways. Two handovers therefore give both values.
    Only the ratio of the two scales can be measured, so scale_x is kept.
    """
    from scipy.optimize import fsolve
    angles, z, pairs, prepare = _handovers(dataset, rotation_axis, switch_angle)
    measured = []                            # log(Z stretch / X stretch) needed
    for i, j in pairs:
        ratio = _best_ratio(prepare(i), prepare(j))
        measured.append(ratio if z[j] else -ratio)

    def needed(shift, log_scale_z):
        scales, _ = stage_scales(angles, shift, scale_x, np.exp(log_scale_z), switch_angle)
        return [np.log(scales[j] / scales[i]) * (1 if z[j] else -1) for i, j in pairs]

    signs = {np.sign(angles[i]) for i, _ in pairs}
    if len(pairs) == 2 and len(signs) == 2:
        shift, log_z = fsolve(lambda p: np.subtract(needed(*p), measured), [0.0, 0.0])
        note = 'Angle shift and Z scale from both handovers.'
    else:
        shift = float(angle_shift)
        log_z = np.mean(np.subtract(measured, needed(shift, 0.0)))
        note = 'Only one usable handover: Z scale estimated, angle shift kept.'
    return {'angle_shift': float(shift), 'scale_z': float(np.exp(log_z)), 'note': note,
            'size_steps': [float(np.exp(-m)) for m in measured]}
