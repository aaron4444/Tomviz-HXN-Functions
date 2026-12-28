"""Power spectrum with a scale in nm: how much structure there is at each size of detail.

Differs from Tomviz's own Power Spectrum Density in three ways: the voxel size of every
direction is used, not only that of x; a shell gives the mean power of its points, so pure
noise is a flat line; and the edges are faded out, because a sample that is cut off by the
edge of the volume otherwise adds false fine detail.
"""
import numpy as np
import tomviz.nodes
import tomviz.utils

X_AXES = ['frequency', 'resolution']


def frequency_title(highest, unit):
    """Axis title that says what the numbers on the axis are in nm."""
    step = max(m * 10.0 ** e for e in range(-9, 6) for m in (1, 2, 5) if m * 10.0 ** e <= highest / 2)
    marks = ['%g = %.3g %s' % (f, 1 / f, unit) for f in (step / 2, step, 2 * step)]
    return 'Spatial frequency (1/%s): %s' % (unit, ', '.join(marks))


def power_spectrum(volume, spacing, soft_edges=True):
    """Spatial frequency and mean power of each shell."""
    v = np.nan_to_num(np.asarray(volume, np.float32), nan=0, posinf=0, neginf=0)
    n = v.shape
    if soft_edges:
        window = [np.hanning(m + 2)[1:-1].astype(np.float32) for m in n]
        window = window[0][:, None, None] * window[1][None, :, None] * window[2][None, None, :]
        v = (v - (v * window).sum() / window.sum()) * window
        size = float((window ** 2).sum())
    else:
        v = v - v.mean()
        size = float(v.size)
    power = np.abs(np.fft.rfftn(v)) ** 2 / size
    fx, fy = np.fft.fftfreq(n[0], spacing[0]), np.fft.fftfreq(n[1], spacing[1])
    fz = np.fft.rfftfreq(n[2], spacing[2])
    f = np.sqrt(fx[:, None, None] ** 2 + fy[None, :, None] ** 2 + fz[None, None, :] ** 2)
    twice = np.full(fz.shape, 2.0)                        # rfftn leaves out the mirrored half
    twice[0] = 1
    if n[2] % 2 == 0:
        twice[-1] = 1
    width = 1 / max(m * s for m, s in zip(n, spacing))
    shells = int(round(0.5 / max(spacing) / width))       # up to two of the largest voxels
    index = np.rint(f / width).astype(int).ravel()
    weight = np.broadcast_to(twice, f.shape).ravel()
    count = np.bincount(index, weight, shells + 1)[1:shells + 1]
    total = np.bincount(index, power.ravel() * weight, shells + 1)[1:shells + 1]
    return np.arange(1, shells + 1) * width, total / np.maximum(count, 1), count


class PowerSpectrumNm(tomviz.nodes.TransformNode):
    def transform(self, inputs, selected_scalars=None, voxel_size=0.0, x_axis=0,
                  same_total=True, soft_edges=True):
        data = inputs['volume']
        if data.tilt_angles is not None:
            raise ValueError('This is a tilt series. Run it on a reconstructed volume.')
        if data.active_scalars.ndim != 3 or min(data.active_scalars.shape) < 8:
            raise ValueError('Expected a volume of at least 8 voxels along every side')
        names = [n for n in data.scalars_names if not selected_scalars or n in selected_scalars]
        if not names:
            raise ValueError('Select at least one array')
        spacing = [abs(float(s)) for s in (data.spacing or (1, 1, 1))]
        unit = 'nm'
        if float(voxel_size) > 0:                         # keeps the proportions of the voxel
            spacing = [s / spacing[0] * float(voxel_size) for s in spacing]
        elif np.allclose(spacing, 1):
            unit = 'voxels'
            print('The data has no voxel size (it is 1), so the scale is in voxels. Enter the '
                  'voxel size to get nm.')
        print('Voxel size: %s %s. Finest detail shown: %.3g %s (two voxels)'
              % (' x '.join('%.4g' % s for s in spacing), unit, 2 * max(spacing), unit))

        curves, titles = [], []
        for name in names:
            frequency, power, count = power_spectrum(data.scalars(name), spacing, soft_edges)
            total = (power * count).sum()
            if not total > 0:
                print('%s is constant and is left out' % name)
                continue
            curves.append(power / total * count.sum() if same_total else power)
            titles.append(name)
        if not curves:
            raise ValueError('The selected arrays are constant')

        use_frequency = (x_axis if isinstance(x_axis, str) else X_AXES[int(x_axis)]) == 'frequency'
        x = frequency if use_frequency else 1 / frequency
        label = frequency_title(frequency[-1], unit) if use_frequency else \
            'Size of detail, full period (%s): finer detail to the left' % unit
        # A logarithmic axis cannot show 0.
        curves = [np.maximum(c, c[c > 0].min()) for c in curves]
        rows = np.column_stack([x] + curves)[::1 if use_frequency else -1]
        table = tomviz.utils.make_spreadsheet(
            [label] + titles, rows,
            (label, 'Power (1 = average)' if same_total else 'Power'), (not use_frequency, True))
        return {'plot': table}
