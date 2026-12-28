"""Fourier shell correlation with a scale in nm, and the resolution of each array.

The volume is split into two halves of alternating voxels, as in Tomviz's own Fourier Shell
Correlation. Two things differ: the halves have twice the voxel size, which that operator
leaves out, so its scale is a factor of two too fine; and shells are made in 1/nm, so the
volume does not have to be a cube.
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


def shell_correlation(volume, spacing):
    """Spatial frequency, correlation, and the 1-bit and 1/2-bit limits per shell."""
    volume = np.nan_to_num(np.asarray(volume, np.float32), nan=0, posinf=0, neginf=0)
    v = volume[tuple(slice(0, n // 2 * 2) for n in volume.shape)]
    first = v[0::2, 0::2, 0::2] + v[1::2, 0::2, 0::2]
    second = v[0::2, 1::2, 1::2] + v[1::2, 1::2, 1::2]
    a, b = np.fft.rfftn(first - first.mean()), np.fft.rfftn(second - second.mean())

    step = [2 * s for s in spacing]                       # of the voxels in each half
    n = first.shape
    fx, fy = np.fft.fftfreq(n[0], step[0]), np.fft.fftfreq(n[1], step[1])
    fz = np.fft.rfftfreq(n[2], step[2])
    fx, fy, fz = fx[:, None, None], fy[None, :, None], fz[None, None, :]
    # The second half lies one voxel further along y and z.
    b = b * np.exp(-2j * np.pi * (fy * spacing[1] + fz * spacing[2]))
    twice = np.full(fz.shape, 2.0)                        # rfftn leaves out the mirrored half
    twice[..., 0] = 1
    if n[2] % 2 == 0:
        twice[..., -1] = 1

    width = 1 / max(m * s for m, s in zip(n, step))
    shells = int(round(0.5 / max(step) / width))          # up to the finest detail of a half
    index = np.rint(np.sqrt(fx ** 2 + fy ** 2 + fz ** 2) / width).astype(int).ravel()
    weight = np.broadcast_to(twice, a.shape).ravel()

    def total(values):
        return np.bincount(index, values.ravel() * weight, shells + 1)[1:shells + 1]
    power = np.sqrt(total(np.abs(a) ** 2) * total(np.abs(b) ** 2))
    fsc = total((a * b.conj()).real) / np.maximum(power, 1e-30)
    root = np.sqrt(np.maximum(total(np.ones(a.shape)), 1))
    one = (0.5 + 2.4142 / root) / (1.5 + 1.4142 / root)
    half = (0.2071 + 1.9102 / root) / (1.2071 + 0.9102 / root)
    return np.arange(1, shells + 1) * width, fsc, one, half


def crossing(frequency, fsc, limit):
    """Where the curve first falls below the limit: (resolution, status)."""
    below = np.flatnonzero(fsc < limit)
    if not len(below):
        return 1 / frequency[-1], 'finer'
    i = below[0]
    if i == 0:
        return 1 / frequency[0], 'coarser'
    d0, d1 = fsc[i - 1] - limit[i - 1], fsc[i] - limit[i]
    return 1 / (frequency[i - 1] + (frequency[i] - frequency[i - 1]) * d0 / (d0 - d1)), ''


class ResolutionFSC(tomviz.nodes.TransformNode):
    def transform(self, inputs, selected_scalars=None, voxel_size=0.0, x_axis=0):
        data = inputs['volume']
        if data.tilt_angles is not None:
            raise ValueError('This is a tilt series. Run it on a reconstructed volume.')
        if data.active_scalars.ndim != 3 or min(data.active_scalars.shape) < 16:
            raise ValueError('Expected a volume of at least 16 voxels along every side')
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
        print('Voxel size: %s %s' % (' x '.join('%.4g' % s for s in spacing), unit))

        curves, titles = [], []
        for name in names:
            frequency, fsc, one, half = shell_correlation(data.scalars(name), spacing)
            text = {}
            for key, limit in (('1/2-bit', half), ('1-bit', one)):
                value, status = crossing(frequency, fsc, limit)
                text[key] = {'finer': 'limit not reached (tested to %.3g %s)',
                             'coarser': 'worse than %.3g %s',
                             '': '%.3g %s'}[status] % (value, unit)
            print('%s: resolution %s (1/2-bit), %s (1-bit)' % (name, text['1/2-bit'], text['1-bit']))
            curves.append(fsc)
            titles.append('%s: %s' % (name, text['1/2-bit']))
        print('Full period: a line and its gap together. Splitting one volume cannot show '
              'anything finer than %.3g %s, and a smooth reconstruction agrees with itself: to '
              'measure the real resolution, compare reconstructions of two halves of the tilts.'
              % (1 / frequency[-1], unit))

        use_frequency = (x_axis if isinstance(x_axis, str) else X_AXES[int(x_axis)]) == 'frequency'
        x = frequency if use_frequency else 1 / frequency
        label = frequency_title(frequency[-1], unit) if use_frequency else \
            'Resolution, full period (%s): finer detail to the left' % unit
        rows = np.column_stack([x] + curves + [half, one])[::1 if use_frequency else -1]
        table = tomviz.utils.make_spreadsheet(
            [label] + titles + ['1/2-bit limit', '1-bit limit'], rows,
            (label, 'Fourier shell correlation'), (not use_frequency, False))
        return {'plot': table}
