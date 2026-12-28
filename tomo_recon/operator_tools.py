"""Small helpers for operators: arrays in and out of Tomviz, and cancel."""
import numpy as np

import scan_ids


class Canceled(Exception):
    """Raised inside a calculation when the user cancels."""


def stack_of(data, name, rotation_axis):
    """(tilt, row along the axis, column across it), float32, without invalid values."""
    array = data.scalars(name)
    if array is None or array.ndim != 3:
        raise ValueError('Expected a 3D tilt series (x, y, tilt)')
    order = (2, 1, 0) if int(rotation_axis) == 0 else (2, 0, 1)
    return np.nan_to_num(np.array(array.transpose(order), np.float32, order='C'),
                         nan=0, posinf=0, neginf=0)


def array_of(stack, rotation_axis):
    """Inverse of stack_of, in Tomviz's memory order."""
    return np.asfortranarray(stack.transpose((2, 1, 0) if int(rotation_axis) == 0 else (1, 2, 0)))


def tilt_angles(data):
    """Angles in degrees. Tomviz can only add them to a TIFF by hand, so say how."""
    n = data.active_scalars.shape[2]
    if data.tilt_angles is None or len(data.tilt_angles) != n:
        raise ValueError('Tilt angles for all %d projections are needed. A TIFF has none: add '
                         'them with Tomviz\'s Set Tilt Angles.' % n)
    angles = np.asarray(data.tilt_angles, float)
    if not np.isfinite(angles).all() or np.unique(np.round(angles, 7)).size < 6:
        raise ValueError('Need at least six distinct finite tilt angles')
    return angles


def new_series(data, arrays, keep=None):
    """Tilt series like data with other arrays, and only the tilts in keep."""
    scan_ids.restore({'volume': data})
    out = data.empty_copy()
    keep = slice(None) if keep is None else np.asarray(keep)
    for name, array in arrays.items():
        out.set_scalars(name, np.asfortranarray(array[:, :, keep]))
    out.active_name = data.active_name if data.active_name in arrays else next(iter(arrays))
    if data.tilt_angles is not None:
        out.tilt_angles = np.asarray(data.tilt_angles, float)[keep]
    if data.scan_ids is not None:
        out.scan_ids = np.asarray(data.scan_ids)[keep]
    if data.spacing is not None:
        out.spacing = data.spacing
    return out
