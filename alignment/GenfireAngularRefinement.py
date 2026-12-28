"""GENFIRE-style angular and translational refinement of a tilt series.

GENFIRE (Pryor et al., Sci. Rep. 7, 10409, 2017) refines each projection by
(1) reconstructing from the current angles, (2) computing reprojections of that
reconstruction at angles around the current best-fit angle, (3) scoring each
against the measured projection with normalized cross-correlation, which also
searches the translation, (4) keeping the angle (and shift) with the largest
correlation, then (5) reconstructing again, repeated until no further improvement.

Here the reconstruction and reprojection use the same tilted-axis SART projector
as "Reconstruct", so the geometry (rotation_axis.json) is identical. The single
tilt angle is refined (GENFIRE refines three Euler angles); translations are found
simultaneously from the correlation peak. Run on the ALIGNED series. The output is
the series resampled ONCE from the input with the refined translations, and the
refined tilt angles are written back to the dataset. Like GENFIRE, this can get
trapped in local minima: keep the search range modest.

Tested on synthetic consistent data: angle-only refinement cut a 0.85 deg rms
error to 0.24 deg; translation-only cut 1.2 px to 0.45 px; refining both at once
did NOT improve the angles (angle and shift errors are partly degenerate), so
angle refinement is off by default. On dense series (about 1 deg spacing) the angle
objective is very flat; it is most useful for sparse or suspect angle lists.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import tomviz.nodes


def _load(code_dir, module):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    try:
        return __import__(module)
    except ImportError as exc:
        raise ImportError(
            'Could not import %s. Set "Code folder" to the folder holding '
            'tomography_workflow.py, find_rotation_center.py, '
            'recon_tomo_tv_tilted.py and align_tomography_normalized.py '
            '(needs numpy, scipy, scikit-image, tifffile, opencv-python). '
            'Original error: %s' % (module, exc))


def _choice(value, names):
    if isinstance(value, str) and value in names:
        return value
    return names[int(value)]


def _first_input(inputs):
    if 'volume' in inputs:
        return 'volume', inputs['volume']
    key = next(iter(inputs))
    return key, inputs[key]


def _view(arr, rotation_axis=0):
    """tomviz (x, y, tilt) array -> (tilt, rows, columns); rows run ALONG the
    rotation axis. rotation_axis 0: axis along array y; 1: along array x."""
    return arr.transpose(2, 1, 0) if int(rotation_axis) == 0 else arr.transpose(2, 0, 1)


def _from_stack(stack, rotation_axis=0):
    """Inverse of _view: (tilt, rows, columns) -> tomviz (x, y, tilt)."""
    return stack.transpose(2, 1, 0) if int(rotation_axis) == 0 else stack.transpose(1, 2, 0)


def _replace_active(ds, array, tilt_angles=None):
    """New dataset (the input is never modified) with the active array replaced."""
    out = ds.empty_copy()
    for name in ds.scalars_names:
        out.set_scalars(name, ds.scalars(name))
    out.active_name = ds.active_name
    out.set_scalars(ds.active_name, array)
    if tilt_angles is not None:
        out.tilt_angles = np.asarray(tilt_angles, float)
    return out


def _tilt_series(ds, replace_nonfinite=True, rotation_axis=0):
    """float32 (tilt, y, x) copy and unwrapped angles in degrees."""
    arr = ds.active_scalars
    if arr is None or arr.ndim != 3:
        raise ValueError('Expected a 3D tilt series (x, y, tilt)')
    stack = np.array(_view(arr, rotation_axis), dtype=np.float32, order='C')
    angles = getattr(ds, 'tilt_angles', None)
    if angles is None or len(angles) != stack.shape[0]:
        raise ValueError('Tilt angles for all %d projections are needed. A TIFF has none: '
                         'add them with Tomviz\'s Set Tilt Angles.' % stack.shape[0])
    a = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(angles, float))))
    if not np.isfinite(a).all() or np.unique(np.round(a, 7)).size < 6:
        raise ValueError('Need at least six distinct finite tilt angles')
    bad = ~np.isfinite(stack)
    if bad.any():
        if not replace_nonfinite:
            raise ValueError('%d nonfinite pixels in the tilt series' % bad.sum())
        stack[bad] = 0
    return stack, a


def _valid_mask(shape, transforms, margin=2.0):
    """True where output pixels map inside the original measured field of view."""
    n, h, w = shape
    m = np.asarray(transforms, float)
    if m.shape != (n, 3, 3) or not np.isfinite(m).all():
        raise ValueError('Transforms must have shape (%d, 3, 3)' % n)
    yy, xx = np.indices((h, w), dtype=float)
    mask = np.empty(shape, bool)
    for i, t in enumerate(m):
        x = t[0, 0] * xx + t[0, 1] * yy + t[0, 2]
        y = t[1, 0] * xx + t[1, 1] * yy + t[1, 2]
        mask[i] = ((x >= margin - 1e-8) & (x <= w - 1 - margin + 1e-8) &
                   (y >= margin - 1e-8) & (y <= h - 1 - margin + 1e-8))
    return mask


def _mask_from_file(path, shape, margin):
    if not path:
        return None
    if not os.path.isfile(path):
        raise ValueError('Transforms file not found: %s' % path)
    return _valid_mask(shape, np.load(path, allow_pickle=False), margin)


INTERPS = ['linear', 'cubic', 'spline5']
DEVICES = ['auto', 'cpu', 'gpu']


def _bin(stack, b):
    if b == 1:
        return np.asarray(stack, np.float32)
    n, h, w = stack.shape
    hb, wb = h // b, w // b
    return stack[:, :hb * b, :wb * b].reshape(n, hb, b, wb, b).mean((2, 4), dtype=np.float32)


class _Reprojector:
    """Reprojection of a (z,y,x) volume at ANY angle with the recon projector."""

    def __init__(self, rec, detector_shape, center, tilt, ref_row):
        from scipy.sparse import coo_matrix
        self.coo = coo_matrix
        self.A = rec.TiltedAxisProjector(detector_shape, [0.0], None, center, tilt, ref_row, False)
        A = self.A
        c = (A.n - 1) / 2
        y, x = np.meshgrid(np.arange(A.n) - c, np.arange(A.n) - c, indexing='ij')
        self.x, self.y = x.ravel(), y.ravel()
        self.uc = (A.nu - 1) / 2

    def matrix(self, theta_deg):
        A, t = self.A, np.deg2rad(theta_deg)
        q = self.uc + np.cos(t) * self.x + np.sin(t) * self.y
        i = np.floor(q).astype(np.int64)
        f = q - i
        src = np.arange(self.x.size)
        rows, cols, vals = [], [], []
        for j, wgt in ((0, 1 - f), (1, f)):
            dest = i + j
            good = (dest >= 0) & (dest < A.nu) & (wgt > 0)
            rows.append(dest[good]); cols.append(src[good]); vals.append(wgt[good])
        return self.coo((np.concatenate(vals).astype(np.float32),
                         (np.concatenate(rows), np.concatenate(cols))),
                        shape=(A.nu, A.n * A.n)).tocsr()

    def project(self, volume2d, theta_deg):
        """volume2d: (nz, n*n) float32."""
        ideal = (self.matrix(theta_deg) @ volume2d.T).T
        return (self.A.D @ ideal.reshape(-1)).reshape(self.A.detector_shape)


def _peak(cc, m):
    """Integer + subpixel peak of a circular correlation within +-m px."""
    H, W = cc.shape
    iy = np.r_[0:m + 1, H - m:H]
    ix = np.r_[0:m + 1, W - m:W]
    win = cc[np.ix_(iy, ix)]
    a, b = np.unravel_index(int(np.argmax(win)), win.shape)
    y0, x0 = int(iy[a]), int(ix[b])
    val = float(win[a, b])
    sy = sx = 0.0
    for axis in (0, 1):
        pos = (y0, x0)
        lo = list(pos); hi = list(pos)
        lo[axis] = (pos[axis] - 1) % cc.shape[axis]
        hi[axis] = (pos[axis] + 1) % cc.shape[axis]
        cm, c0, cp = cc[tuple(lo)], cc[pos], cc[tuple(hi)]
        if min(cm, c0, cp) > 0:                       # log-parabola: broad smooth peaks
            cm, c0, cp = np.log(cm), np.log(c0), np.log(cp)
        den = cm - 2 * c0 + cp
        sub = float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5)) if den < 0 else 0.0
        if axis == 0: sy = sub
        else: sx = sub
    wy = y0 if y0 <= m else y0 - H
    wx = x0 if x0 <= m else x0 - W
    return val, wy + sy, wx + sx


def ncc_shift(measured, candidate, max_shift):
    """Normalized cross-correlation peak and the (dy, dx) to apply to `measured`
    so that it matches `candidate` (background floor removed, zero-padded, subpixel)."""
    m = int(np.ceil(max_shift))
    s = (measured.shape[0] + 2 * m, measured.shape[1] + 2 * m)
    # Subtract only a background floor (not the mean): a mean-subtracted frame has
    # a constant offset over the zero-padded area that biases the peak toward 0.
    a = measured - np.percentile(measured, 5)
    b = candidate - np.percentile(candidate, 5)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0, 0.0, 0.0
    cc = np.fft.irfft2(np.fft.rfft2(b, s) * np.conj(np.fft.rfft2(a, s)), s)
    val, dy, dx = _peak(cc, m)
    return val / (na * nb), dy, dx


def genfire_refine(rec, stack, angles, center, tilt, ref_row, *, binning=2, rounds=5,
                   search_deg=3.0, step_deg=0.25, max_shift=6.0, n_iter=5,
                   relaxation=0.5, tv_weight=1e-4, tv_iterations=3, tv_step=0.05,
                   refine_angles=True, refine_shifts=True, shift_only_rounds=0,
                   use_gpu='auto', progress=None, verbose=True, check=None):
    """Return (angles, shifts_yx_fullres, history). shifts apply to the input."""
    from scipy.ndimage import shift as nd_shift
    n, h, w = stack.shape
    b = int(binning)
    sb = _bin(stack, b)
    hb, wb = sb.shape[1:]
    cb, rb = (center + 0.5) / b - 0.5, (ref_row + 0.5) / b - 0.5
    rp = _Reprojector(rec, (hb, wb), cb, tilt, rb)
    theta = np.asarray(angles, float).copy()
    shifts = np.zeros((n, 2))
    full_deltas = (np.arange(-search_deg, search_deg + 1e-9, step_deg)
                   if refine_angles else np.array([0.0]))
    history = []
    ones = np.ones((hb, wb), np.float32)
    for r in range(int(rounds)):
        # Angle and translation errors are partly degenerate, so (optionally) settle
        # translations first and open the angle search only in later rounds.
        deltas = full_deltas if r >= int(shift_only_rounds) or not refine_shifts \
            else np.array([0.0])
        cur = np.empty_like(sb)
        mask = np.empty(sb.shape, bool)
        for j in range(n):
            sh = shifts[j] / b
            cur[j] = nd_shift(sb[j], sh, order=1, mode='constant', cval=0.0)
            mask[j] = nd_shift(ones, sh, order=1, mode='constant', cval=0.0) > 0.999
        vol, _ = rec.tomography_reconstruction(
            cur, theta, algorithm='sart', n_iter=int(n_iter), relaxation=relaxation,
            positivity=True, order=1, mode='constant', use_gpu=use_gpu,
            tv_weight=tv_weight, tv_iterations=tv_iterations, tv_step=tv_step,
            verbose=False, rotation_center=cb, axis_tilt_deg=tilt,
            axis_reference_row=rb, valid_mask=mask, return_info=True, check=check)
        v2 = np.asarray(vol, np.float32).reshape(vol.shape[0], -1)
        d_theta = np.zeros(n)
        d_shift = np.zeros((n, 2))
        score = np.zeros(n)
        base = np.zeros(n)
        for j in range(n):
            best = (-2.0, 0.0, 0.0, 0.0)
            for d in deltas:
                if check is not None: check()
                proj = rp.project(v2, theta[j] + d)
                val, dy, dx = ncc_shift(cur[j], proj, max_shift / b if refine_shifts else 0)
                if abs(d) < 1e-9: base[j] = val
                if val > best[0]: best = (val, d, dy, dx)
            score[j] = best[0]
            d_theta[j] = best[1]
            if refine_shifts: d_shift[j] = (best[2] * b, best[3] * b)
            if progress is not None: progress(r, j)
        # Gauge: a common angle offset or common shift is not determined.
        if refine_angles: d_theta -= np.median(d_theta)
        if refine_shifts: d_shift -= np.median(d_shift, axis=0)
        theta += d_theta
        shifts += d_shift
        rec_info = dict(round=r + 1, mean_ncc=float(score.mean()),
                        mean_ncc_before=float(base.mean()),
                        rms_dtheta=float(np.sqrt(np.mean(d_theta ** 2))),
                        rms_dshift=float(np.sqrt(np.mean(d_shift ** 2))),
                        angle_search=bool(len(deltas) > 1))
        history.append(rec_info)
        if verbose:
            print('  round %d: NCC %.4f -> %.4f | rms d_theta %.3f deg | rms d_shift %.2f px'
                  % (r + 1, rec_info['mean_ncc_before'], rec_info['mean_ncc'],
                     rec_info['rms_dtheta'], rec_info['rms_dshift']), flush=True)
        if r >= int(shift_only_rounds) and r > 0 and \
                rec_info['rms_dtheta'] < 0.5 * step_deg and \
                (not refine_shifts or rec_info['rms_dshift'] < 0.1):
            if verbose: print('  converged')
            break
    return theta, shifts, history


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class GenfireAngularRefinement(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('GenfireAngularRefinement: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, binning=2, rounds=5, search_deg=3.0, step_deg=0.25,
             max_shift=6.0, n_iter=5, relaxation=0.5, tv_weight=0.0001,
             tv_iterations=3, tv_step=0.05, refine_angles=False,
             refine_shifts=True, shift_only_rounds=2, device=0, axis_file='', manual_axis=False,
             rotation_center=-1.0, axis_tilt_deg=0.0, axis_reference_row=-1.0,
             interpolation=2, clip_nonnegative=True, replace_nonfinite=True,
             threads=2, code_dir='', save_report='', align_all_channels=True):
        rec = _load(code_dir, 'recon_tomo_tv_tilted')
        atn = _load(code_dir, 'align_tomography_normalized')
        importlib.import_module('scan_ids').restore(inputs)
        channels = importlib.import_module('tomviz_channels')
        interpolation = _choice(interpolation, INTERPS)
        use_gpu = {'auto': 'auto', 'cpu': False, 'gpu': True}[_choice(device, DEVICES)]
        if atn.cv2 is not None:
            atn.cv2.setNumThreads(int(threads))
        key, ds = _first_input(inputs)
        stack, angles = _tilt_series(ds, replace_nonfinite, rotation_axis)
        n, h, w = stack.shape
        if manual_axis:
            c, t = float(rotation_center), float(axis_tilt_deg)
            r = (h // 2) if float(axis_reference_row) < 0 else float(axis_reference_row)
            if c < 0:
                raise ValueError('Manual axis needs a rotation center >= 0')
        else:
            if not axis_file or not os.path.isfile(axis_file):
                raise ValueError('Select the rotation_axis.json from Find Rotation Axis (run it '
                                 'with "Save calibration to folder" set), '
                                 'or tick "Use manual axis values"')
            with open(axis_file) as f:
                axis = json.load(f)
            c, t, r = (float(axis[k]) for k in
                       ('rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
        if not (np.isfinite([c, t, r]).all() and 0 <= c <= w - 1 and 0 <= r <= h - 1
                and abs(t) < 90):
            raise ValueError('Invalid axis geometry: center %s, tilt %s, row %s' % (c, t, r))
        if int(binning) < 1 or min(h, w) // int(binning) < 16:
            raise ValueError('Binning too large for this detector')
        if not (refine_angles or refine_shifts):
            raise ValueError('Select angles and/or shifts to refine')
        print('GenfireAngularRefinement: %d projections, bin %d, angle search +-%.2f deg '
              'step %.2f, shift +-%.1f px' % (n, int(binning), float(search_deg),
                                              float(step_deg), float(max_shift)))
        self.progress.maximum = int(rounds) * n
        theta, shifts, history = genfire_refine(
            rec, stack, angles, c, t, r, binning=int(binning), rounds=int(rounds),
            search_deg=float(search_deg), step_deg=float(step_deg),
            max_shift=float(max_shift), n_iter=int(n_iter), relaxation=float(relaxation),
            tv_weight=float(tv_weight), tv_iterations=int(tv_iterations),
            tv_step=float(tv_step), refine_angles=bool(refine_angles),
            refine_shifts=bool(refine_shifts), shift_only_rounds=int(shift_only_rounds),
            use_gpu=use_gpu, check=self._check,
            progress=lambda rr, jj: setattr(self.progress, 'value', rr * n + jj + 1))
        d_angle = theta - angles
        print('  total angle change: rms %.3f deg, max %.3f deg | shift: rms %.2f px, '
              'max %.2f px' % (np.sqrt(np.mean(d_angle ** 2)), np.abs(d_angle).max(),
                               np.sqrt(np.mean(shifts ** 2)), np.abs(shifts).max()))
        M = np.tile(np.eye(3), (n, 1, 1))
        M[:, 0, 2] = -shifts[:, 1]          # output -> input (x, y)
        M[:, 1, 2] = -shifts[:, 0]
        aligned = atn.resample_aligned_stack(stack, M, interpolation=interpolation,
                                             clip_nonnegative=channels.clip_is_safe(
                                                 stack, clip_nonnegative),
                                             check=self._check)
        if save_report:
            with open(str(save_report), 'w') as f:
                json.dump(dict(angles_in=angles.tolist(), angles_refined=theta.tolist(),
                               shifts_yx_px=shifts.tolist(), history=history,
                               axis=dict(center=c, tilt_deg=t, reference_row=r)),
                          f, indent=2)
        out = _replace_active(ds, _from_stack(aligned, rotation_axis), theta)
        if align_all_channels:
            channels.align_other_channels(out, ds, M, atn.resample_aligned_stack,
                                          _view, _from_stack, rotation_axis,
                                          interpolation, clip_nonnegative, self._check)
        return {'volume': out}
