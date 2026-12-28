"""Tilted-axis ADMM reconstruction with the PFITRE network as regularizer.

PFITRE (Zhao et al., npj Comput. Mater. 11, 240 (2025); github.com/chonghangzhao/PFITRE)
is a plug-and-play ADMM: each iteration solves a quadratic data-fidelity problem and
then passes the current estimate through a pretrained CNN that removes limited-angle
artifacts. This node keeps that loop but uses the tilted-axis projector from
recon_tomo_tv_tilted.py as the forward model, so the rotation-axis tilt, the rotation
center and the valid-pixel mask are all honored and the whole 3D volume is solved at
once (the original repo runs a 2D ASTRA parallel-beam model one slice at a time).

    x-update   (A^T W A + rho I) x = A^T W b + rho (z - u)      conjugate gradients
    x          clipped to >= 0
    z-update   z = CNN(max(x + u, 0)), applied to every axial slice, then clipped
    u-update   u = u + x - z
    result     x (data-consistent, as the original code returns) or z

Needs the PFITRE repo folder (PFITRE_Net.py) and the pretrained ckpt_PFITRE.pth from
the repo README, plus torch and torchvision. The repo's utils.py is NOT imported (it
pulls in astra, tomopy, ...). Choose "None" as the regularizer to run the same ADMM
without a network (a plain Tikhonov/nonnegative baseline).

Input is the ALIGNED tilt series; output is a Volume, z along detector rows.
"""
import json
import math
import os
import sys

import numpy as np
import tomviz.nodes


# ----------------------------------------------------------------------------
# helpers shared with the other nodes
# ----------------------------------------------------------------------------
def _add_path(folder, what):
    folder = (folder or '').strip()
    if folder:
        if not os.path.isdir(folder):
            raise ValueError('%s folder not found: %s' % (what, folder))
        if folder not in sys.path:
            sys.path.insert(0, folder)


def _load(code_dir, module):
    _add_path(code_dir, 'Code')
    try:
        return __import__(module)
    except ImportError as exc:
        raise ImportError(
            'Could not import %s. Set "Code folder" to the folder holding '
            'recon_tomo_tv_tilted.py (needs numpy, scipy). Original error: %s'
            % (module, exc))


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


def _tilt_series(ds, replace_nonfinite=True, rotation_axis=0):
    """float32 (tilt, rows, columns) copy and unwrapped angles in degrees."""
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


# ----------------------------------------------------------------------------
# PFITRE network as a proximal operator
# ----------------------------------------------------------------------------
def _circular_mask(n, ratio):
    """Same disc as the PFITRE repo's create_circular_mask (centre n//2)."""
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.sqrt((yy - n // 2) ** 2 + (xx - n // 2) ** 2)
    return r < int(n / 2 * ratio)


def load_pfitre_net(pfitre_dir, weights_file, device):
    """PFITRE_net with the published weights, in eval mode on `device`."""
    _add_path(pfitre_dir, 'PFITRE')
    try:
        import torch
        from PFITRE_Net import PFITRE_net
    except ImportError as exc:
        raise ImportError(
            'Could not import the PFITRE network. Set "PFITRE folder" to the clone of '
            'github.com/chonghangzhao/PFITRE (it holds PFITRE_Net.py) and install '
            'torch and torchvision in the Python that tomviz uses. Original '
            'error: %s' % exc)
    if not weights_file or not os.path.isfile(weights_file):
        raise ValueError('Select the PFITRE weights file (ckpt_PFITRE.pth; link in the '
                         'PFITRE README)')
    net = PFITRE_net(pretrained=False)     # weights come from the checkpoint
    ckpt = torch.load(weights_file, map_location=device)
    state = ckpt['net_state_dict'] if isinstance(ckpt, dict) and 'net_state_dict' in ckpt \
        else ckpt
    net.load_state_dict(state)
    return net.to(device).eval()


def make_net_prox(net, device, norm='self', norm_quantile=0.02, mask_boundary=False,
                  mask_ratio=0.95, batch_size=4, check=None):
    """Return prox(volume (rows, n, n) -> same shape) running `net` on every slice.

    Per slice this follows the PFITRE repo: rescale to 0-1, copy to three channels,
    standardize with the slice's own mean/std, run the network, undo the
    standardization, average the three output channels and undo the rescale. Slices
    are zero-padded to a multiple of 4 (the network pools twice) and cropped back.
    norm 'self' rescales by the slice min/max; 'quantile' by the [q, 1-q] quantiles
    and takes mean/std from the pixels in that range (the repo's outlier option).
    """
    import torch

    @torch.no_grad()
    def prox(vol):
        vol = np.asarray(vol, dtype=np.float32)
        nz, n = vol.shape[0], vol.shape[1]
        if vol.shape[1] != vol.shape[2]:
            raise ValueError('Network regularizer needs square axial slices')
        pad = (-n) % 4
        lo_pad = pad // 2
        disc = _circular_mask(n, mask_ratio) if mask_boundary else None
        out = np.empty_like(vol)
        for s in range(0, nz, int(batch_size)):
            if check is not None:
                check()                             # raises if the user canceled
            sl = vol[s:s + int(batch_size)].copy()
            if disc is not None:
                sl[:, ~disc] = 0.0
            flat = sl.reshape(len(sl), -1)
            if norm == 'quantile':
                q = float(norm_quantile)
                lo = np.quantile(flat, q, axis=1)
                hi = np.quantile(flat, 1 - q, axis=1)
            else:
                lo, hi = flat.min(1), flat.max(1)
            span = hi - lo
            ok = span > 0
            if not ok.any():
                out[s:s + len(sl)] = sl
                continue
            span_safe = np.where(ok, span, 1.0).astype(np.float32)
            lo = lo.astype(np.float32)
            scaled = (sl - lo[:, None, None]) / span_safe[:, None, None]
            if norm == 'quantile':
                stats = []
                for k in range(len(sl)):
                    v = sl[k].ravel()
                    keep = v[(v >= lo[k]) & (v <= lo[k] + span[k])]
                    keep = (keep - lo[k]) / span_safe[k]
                    stats.append((keep.mean(), keep.std()) if keep.size > 1
                                 else (0.0, 1.0))
                mean = np.array([m for m, _ in stats], np.float32)
                std = np.array([sd for _, sd in stats], np.float32)
            else:
                mean = scaled.reshape(len(sl), -1).mean(1)
                std = scaled.reshape(len(sl), -1).std(1)
            ok &= std > 0
            std = np.where(std > 0, std, 1.0).astype(np.float32)
            if pad:
                scaled = np.pad(scaled, ((0, 0), (lo_pad, pad - lo_pad),
                                         (lo_pad, pad - lo_pad)))
            x = torch.from_numpy(scaled).to(device)[:, None].repeat(1, 3, 1, 1)
            m = torch.from_numpy(mean).to(device)[:, None, None, None]
            sd = torch.from_numpy(std).to(device)[:, None, None, None]
            y = net((x - m) / sd) * sd + m
            y = y.mean(1).cpu().numpy()
            if pad:
                y = y[:, lo_pad:lo_pad + n, lo_pad:lo_pad + n]
            res = y * span_safe[:, None, None] + lo[:, None, None]
            res[~ok] = sl[~ok]                      # flat slices pass through
            out[s:s + len(sl)] = res
        return out
    return prox


# ----------------------------------------------------------------------------
# ADMM engine (operator-based, so it is testable without a network)
# ----------------------------------------------------------------------------
def _sumsq(a, xp):
    return float(xp.sum(a * a, dtype=xp.float64))


def _cg(op, b, x0, maxiter, tol, xp):
    """Conjugate gradients for an SPD operator; returns (x, iterations, rel. residual)."""
    x = x0.copy()
    r = b - op(x)
    p = r.copy()
    rs = _sumsq(r, xp)
    bn = math.sqrt(_sumsq(b, xp)) + 1e-30
    it = 0
    while it < maxiter and math.sqrt(rs) > tol * bn:
        Ap = op(p)
        denom = float(xp.sum(p * Ap, dtype=xp.float64))
        if denom <= 0:
            break
        alpha = rs / denom
        x += alpha * p
        r -= alpha * Ap
        rs_new = _sumsq(r, xp)
        p = r + (rs_new / rs) * p
        rs = rs_new
        it += 1
    return x, it, math.sqrt(rs) / bn


def pfitre_admm(A, data, valid, prox, *, n_iter=10, rho=300.0, cg_iterations=15,
                cg_tol=1e-5, positivity=True, post=None, initial=None, verbose=True,
                on_iteration=None):
    """ADMM with a plug-in proximal operator.

    A      projector with .forward(volume)/.adjoint(projections)/.volume_shape/.xp
    data   projections (angle, row, column), valid a 0/1 weight of the same shape
    prox   callable volume -> volume (the learned regularizer), or None for identity
    on_iteration  optional, called as on_iteration(k, x, z) after iteration k = 1, 2, ...
    post   optional extra callable applied to z after the prox (e.g. TV)
    Returns (x, z, history); x is the data-fidelity output, z the regularized one.
    """
    xp = A.xp
    W = valid.astype(xp.float32)
    rho = float(rho)
    if rho <= 0:
        raise ValueError('rho must be positive')

    def normal(v):
        return A.adjoint(W * A.forward(v)) + rho * v

    atb = A.adjoint(W * data)
    z = xp.zeros(A.volume_shape, dtype=xp.float32) if initial is None \
        else xp.asarray(initial, dtype=xp.float32).copy()
    u = xp.zeros_like(z)
    x = z.copy()
    history = []
    for k in range(int(n_iter)):
        x, cg_it, cg_res = _cg(normal, atb + rho * (z - u), z, int(cg_iterations),
                               float(cg_tol), xp)
        if positivity:
            xp.maximum(x, 0, out=x)
        v = x + u
        if positivity:
            v = xp.maximum(v, 0)
        if prox is None:
            z_new = v
        else:
            host = xp.asnumpy(v) if xp is not np else v
            z_new = prox(host)
            z_new = xp.asarray(z_new, dtype=xp.float32)
        if positivity:
            z_new = xp.maximum(z_new, 0)
        if post is not None:
            host = xp.asnumpy(z_new) if xp is not np else z_new
            z_new = xp.asarray(post(host), dtype=xp.float32)
        z = z_new
        u = u + x - z
        res = W * A.forward(x) - W * data
        rmse = math.sqrt(_sumsq(res, xp) / max(float(xp.sum(W, dtype=xp.float64)), 1.0))
        primal = math.sqrt(_sumsq(x - z, xp) / (_sumsq(x, xp) + 1e-30))
        history.append(dict(iteration=k + 1, rmse=rmse, primal_residual=primal,
                            cg_iterations=cg_it, cg_residual=cg_res))
        if verbose:
            print('  ADMM %2d/%d: data RMSE %.5g | |x-z|/|x| %.4g | CG %d it (res %.2g)'
                  % (k + 1, n_iter, rmse, primal, cg_it, cg_res), flush=True)
        if on_iteration is not None:
            on_iteration(k + 1, x, z)
    return x, z, history


def _tv_post(weight, check=None):
    from skimage.restoration import denoise_tv_bregman

    def post(vol):
        out = np.empty_like(vol)
        for i in range(vol.shape[0]):
            if check is not None:
                check()
            out[i] = denoise_tv_bregman(vol[i], weight=float(weight), eps=0.05)
        return out
    return post


REGULARIZERS = ['pfitre', 'none']
NORMS = ['self', 'quantile']
OUTPUTS = ['x', 'z']
DEVICES = ['auto', 'cpu', 'gpu']


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class ReconstructPFITRE(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            channels = _load(parameters.get('code_dir'), 'tomviz_channels')
            return channels.for_each_channel(self._run, inputs, **parameters)
        except Canceled:
            print('ReconstructPFITRE: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, rotation_axis=1, regularizer=0, pfitre_dir='',
             weights_file='', n_iter=10, rho=300.0, cg_iterations=15, cg_tol=1e-5,
             normalization=0, norm_quantile=0.02, mask_boundary=False,
             mask_ratio=0.95, apply_tv=False, tv_weight=200.0, positivity=True,
             output=0, batch_size=4, output_size=0, device=0, axis_file='',
             manual_axis=False, rotation_center=-1.0, axis_tilt_deg=0.0,
             axis_reference_row=-1.0, transforms_file='', mask_margin=2.0,
             replace_nonfinite=True, save_every=0, save_dir='', code_dir=''):
        rec = _load(code_dir, 'recon_tomo_tv_tilted')
        regularizer = _choice(regularizer, REGULARIZERS)
        norm = _choice(normalization, NORMS)
        which = _choice(output, OUTPUTS)
        dev = _choice(device, DEVICES)
        key, ds = _first_input(inputs)
        stack, angles = _tilt_series(ds, replace_nonfinite, rotation_axis)
        n, h, w = stack.shape

        if manual_axis:
            c, t = float(rotation_center), float(axis_tilt_deg)
            r = (h // 2) if float(axis_reference_row) < 0 else float(axis_reference_row)
            c = (w - 1) / 2 if c < 0 else c
        elif not (axis_file or '').strip():
            c, t, r = (w - 1) / 2, 0.0, h // 2
            print('ReconstructPFITRE: no rotation_axis.json selected, so the axis is taken to be in the middle '
                  'of the image (%g) and not tilted' % c)
        else:
            if not os.path.isfile(axis_file):
                raise ValueError('File not found: %s. Select the rotation_axis.json that Find '
                                 'Rotation Axis saved, or leave it blank to use the middle of '
                                 'the image' % axis_file)
            with open(axis_file) as f:
                axis = json.load(f)
            c, t, r = (float(axis[k]) for k in
                       ('rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
            if axis.get('status') == 'provisional':
                print('ReconstructPFITRE: WARNING axis calibration is provisional')
        if not (np.isfinite([c, t, r]).all() and 0 <= c <= w - 1 and 0 <= r <= h - 1
                and abs(t) < 90):
            raise ValueError('Invalid axis geometry: center %s, tilt %s, row %s '
                             '(detector is %d rows x %d columns)' % (c, t, r, h, w))
        mask = _mask_from_file(transforms_file, stack.shape, float(mask_margin))
        if mask is not None and not mask.reshape(n, -1).any(1).all():
            raise RuntimeError('A frame has no valid detector pixels')

        # Build the network first so a bad path fails before the slow projector setup.
        prox = None
        if regularizer == 'pfitre':
            import torch
            tdev = 'cuda' if (dev == 'gpu' or (dev == 'auto' and torch.cuda.is_available())) \
                else 'cpu'
            if tdev == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('GPU requested but CUDA is not available to torch')
            net = load_pfitre_net(pfitre_dir, weights_file, tdev)
            prox = make_net_prox(net, tdev, norm=norm, norm_quantile=float(norm_quantile),
                                 mask_boundary=bool(mask_boundary),
                                 mask_ratio=float(mask_ratio), batch_size=int(batch_size),
                                 check=self._check)
            print('ReconstructPFITRE: network on %s' % tdev)
        post = _tv_post(tv_weight, self._check) if apply_tv else None

        use_gpu = {'auto': 'auto', 'cpu': False, 'gpu': True}[dev]
        gpu = rec.detect_gpu() if use_gpu == 'auto' else bool(use_gpu)
        if gpu and not rec.detect_gpu():
            raise RuntimeError('GPU requested but CuPy/CUDA is unavailable')
        size = int(output_size) if int(output_size) > 0 else None
        print('ReconstructPFITRE: %s regularizer, %d ADMM it, rho %g, %d CG it, '
              'center %.3f, tilt %.3f deg, row %.1f, %s, projector on %s'
              % (regularizer, int(n_iter), float(rho), int(cg_iterations), c, t, r,
                 'masked' if mask is not None else 'no mask', 'GPU' if gpu else 'CPU'),
              flush=True)
        if not gpu and dev != 'cpu':
            print('ReconstructPFITRE: WARNING CuPy is not installed in this environment, so '
                  'the projector runs on the CPU. A whole stack can take from 20 minutes to '
                  'hours; try a few slices first.', flush=True)

        A = rec.TiltedAxisProjector(stack.shape[1:], angles, size, c, t, r, gpu,
                                    check=self._check)
        xp = A.xp
        data = xp.asarray(stack)
        valid = A.forward(xp.ones(A.volume_shape, dtype=xp.float32)) > 1e-6
        if mask is not None:
            valid &= xp.asarray(mask)
        if not bool(xp.any(valid)):
            raise ValueError('No valid detector rays overlap the reconstruction volume')
        if prox is not None and A.volume_shape[1] != A.volume_shape[2]:
            raise ValueError('Network regularizer needs square axial slices')

        saver = _load(code_dir, 'intermediate').make_saver(save_dir, save_every,
                                                           'ReconstructPFITRE', ds.active_name)
        save = None if saver is None else \
            (lambda k, x, z: saver(k, x if which == 'x' else z))
        x, z, history = pfitre_admm(
            A, data, valid, prox, n_iter=int(n_iter), rho=float(rho),
            cg_iterations=int(cg_iterations), cg_tol=float(cg_tol),
            positivity=bool(positivity), post=post, verbose=True, on_iteration=save)
        volume = x if which == 'x' else z
        volume = xp.asnumpy(volume) if gpu else np.asarray(volume)
        if not np.isfinite(volume).all():
            raise RuntimeError('Reconstruction contains nonfinite values')
        print('  final data RMSE %.5g, |x-z|/|x| %.4g'
              % (history[-1]['rmse'], history[-1]['primal_residual']))

        vol = np.asarray(volume, dtype=np.float32)       # (rows, depth, columns)
        arr = vol.transpose(2, 0, 1) if int(rotation_axis) == 0 else vol
        out = ds.empty_copy()
        out.set_scalars(ds.active_name, np.ascontiguousarray(arr))
        out.active_name = ds.active_name
        out.tilt_angles = None
        out.tilt_axis = None
        if ds.spacing is not None:       # depth has the detector's column spacing, not the tilt step
            sx, sy = ds.spacing[:2]
            out.spacing = (sx, sy, sx if int(rotation_axis) == 0 else sy)
        return {'volume': out}
