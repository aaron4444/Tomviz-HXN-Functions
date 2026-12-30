"""Smoke test: run the generated operators on a small synthetic tilt series.

Run setup_operators.py first, then use the ToMoBAR env's Python, from envs/tomobar:
    pixi run python ../../test_operators.py
The diffusion operators run in the PFITRE env, and are tested from envs/pfitre:
    pixi run python ../../test_operators.py diffusion
and FastSAM and the random forest from envs/segment:
    pixi run python ../../test_operators.py segment
It shows that each operator loads and runs with default parameters and returns
finite data. It does not judge alignment or reconstruction quality.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import rotate, shift
from tomviz_pipeline._internal import ExecutionContext
from tomviz_pipeline._compat import install_script_module_aliases
from tomviz_pipeline.dataset import Dataset

install_script_module_aliases()
REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from setup_operators import tomviz_folder  # noqa: E402

OPERATORS = tomviz_folder()

# Operators that must move every channel the same way.
ALL_CHANNELS = ('AlignCoMCrossCorrelation', 'AlignTomographyStack', 'ResampleSavedTransforms',
                'GenfireAngularRefinement', 'MLLStageFix')


def ours():
    """The operators of this repository; the folder can hold others as well."""
    import setup_operators
    names = {n for group in setup_operators.OPERATORS.values() for n in group}
    return sorted(p for p in OPERATORS.glob('*.json') if p.stem in names)


def tilt_series(size=64, rows=48, jitter=1.0, angles=np.arange(-90., 91., 3.)):
    """(x, y, tilt) projections of a few blobs, with random frame shifts.
    The rotation axis is along array x, the operators' default."""
    z, y, x = np.mgrid[:rows, :size, :size].astype(np.float32)
    volume = np.zeros((rows, size, size), np.float32)
    for cz, cy, cx, r in ((16, 24, 38, 6), (30, 40, 28, 5), (24, 30, 24, 4)):
        volume += np.exp(-((z - cz)**2 + (y - cy)**2 + (x - cx)**2) / (r * r))
    rng = np.random.default_rng(0)
    frames = [shift(rotate(volume, a, axes=(1, 2), reshape=False, order=1).sum(1),
                    rng.normal(0, jitter, 2), order=1) for a in angles]
    series = np.asfortranarray(np.stack(frames).transpose(1, 2, 0))
    # 'copy' must stay identical to the active channel through every alignment.
    data = Dataset({'intensity': series, 'copy': series.copy(order='F')}, 'intensity')
    data.tilt_angles = angles
    data.spacing = (10., 10., 1.)
    return data


class CanceledAfter(ExecutionContext):
    """Behaves as if the user pressed cancel after a number of checks."""
    def __init__(self, checks):
        super().__init__()
        self.checks = checks

    @property
    def canceled(self):
        self.checks -= 1
        return self.checks < 0


def run(name, data, context=None, **overrides):
    spec = json.loads((OPERATORS / (name + '.json')).read_text(encoding='utf-8'))
    module_spec = importlib.util.spec_from_file_location(name, OPERATORS / (name + '.py'))
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    values = {p['name']: p['default'] for p in spec['parameters'] if 'default' in p}
    values.update(overrides)
    cls = next((c for c in vars(module).values()
                if isinstance(c, type) and hasattr(c, 'transform')), None)
    node = cls() if cls else module              # v1 operators may be a plain function
    if cls:
        node._execution_context = context or ExecutionContext()
    if spec.get('schemaVersion') != 2:
        node.transform(data, **values)
        return data
    result = node.transform({spec['inputs'][0]['name']: data}, **values)
    if result is None:                           # canceled
        return None
    return next(v for v in result.values() if hasattr(v, 'active_scalars'))


def check_gpu_projector():
    """The CUDA projector must match the sparse-matrix one, with a tilted axis."""
    sys.path.insert(0, str(REPO / 'tomo_recon'))
    from gpu_projector import GpuTiltedAxisProjector
    from recon_tomo_tv_tilted import TiltedAxisProjector
    rng = np.random.default_rng(0)
    geometry = ((17, 65), np.arange(-90., 91., 7.), 80, 30.1, -7., 3.)
    gpu, cpu = GpuTiltedAxisProjector(*geometry), TiltedAxisProjector(*geometry)
    volume = rng.random(cpu.volume_shape, dtype=np.float32)
    frames = rng.random((len(cpu.angles), 17, 65), dtype=np.float32)
    for name, x in (('forward', volume), ('adjoint', frames)):
        a = getattr(gpu, name)(gpu.xp.asarray(x)).get()
        assert np.allclose(a, getattr(cpu, name)(x), rtol=1e-4, atol=1e-4 * a.max()), name


def check_as_wide_as_angles():
    """ToMoBAR must find the tilt axis when the detector has as many columns as angles."""
    data = tilt_series(size=61)
    assert data.active_scalars.shape[1:] == (61, 61)
    out = run('tomobar_slab2', data)
    assert out.active_scalars.shape[1:] == (61, 61)


def check_nonfinite_pixels():
    """A few bad pixels must not spoil the whole normalized stack."""
    data = tilt_series()
    data.active_scalars[20, 30, 5], data.active_scalars[2, 1, 7] = np.nan, np.inf
    assert np.isfinite(run('NormalizeProjections', data).active_scalars).all()


def check_voxel_spacing():
    """The tilt step must not be left as the depth of a voxel."""
    axis = dict(manual_axis=True, rotation_center=31.5)
    for name, values in (('ReconstructTiltedTV', dict(axis, n_iter=2)),
                         ('ReconstructRESIRE', dict(axis, n_iter=2)), ('tomobar_slab2', {}),
                         ('ReconstructToMoBAR', dict(iterations=2))):
        out = run(name, tilt_series(), **values)
        assert tuple(out.spacing) == (10., 10., 10.), (name, out.spacing)


def check_stage_scale():
    """A known size step at +-45 degrees must be found; a series without one has none."""
    import contextlib
    import io

    def events(data):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            run('AlignTomographyStack', data, method=1)
        return [line for line in log.getvalue().splitlines() if 'geometry events' in line][0]

    def series():
        return tilt_series(angles=np.arange(-52., 53.), jitter=0.3)

    assert events(series()).endswith('none'), events(series())
    scaled = run('MLLStageFix', series(), angle_shift=0., scaling_Z=1 / 1.04)
    found = events(scaled)
    assert found.count("'frame'") == 2, found
    result = load_script('MLLStageFix').scan_stage_parameters(scaled)
    shift_found, scale_found = result['best_angle_shift'], result['best_scaling_Z']
    print('  MLLStageFix: angle shift %.3f deg, Z scale %.4f (true 0, 1.04)'
          % (shift_found, scale_found))
    assert abs(scale_found - 1.04) < 0.01 and abs(shift_found) < 0.5


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, OPERATORS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_tomobar_methods():
    """All methods and regularizers must agree with the other reconstruction, also with a
    tilted, off-center axis."""
    sys.path.insert(0, str(REPO / 'tomo_recon'))
    import tomobar_methods as T
    data = tilt_series(jitter=0)
    frames = [rotate(shift(f, (0, 2), order=1), 4, reshape=False, order=1)
              for f in data.active_scalars.transpose(2, 0, 1)]
    data.active_scalars = np.asfortranarray(np.stack(frames).transpose(1, 2, 0))
    for tilt in (-4., 4.):
        axis = dict(rotation_center=33.5, axis_tilt_deg=tilt, axis_reference_row=23.5)
        other = run('ReconstructTiltedTV', data, manual_axis=True, tv_weight=0., **axis)
        same = run('ReconstructToMoBAR', data, method=3, iterations=60, **axis)
        wrong = run('ReconstructToMoBAR', data, method=3, iterations=60,
                    **{**axis, 'axis_tilt_deg': -tilt})
        a, b, c = (v.active_scalars[8:40].ravel() for v in (other, same, wrong))
        match, opposite = np.corrcoef(a, b)[0, 1], np.corrcoef(a, c)[0, 1]
        print('  axis tilt %+.0f: match with ReconstructTiltedTV %.3f, opposite tilt %.3f'
              % (tilt, match, opposite))
        assert match > 0.98 and match > opposite + 0.02, (match, opposite)
    data = tilt_series(jitter=0)
    reference = run('ReconstructToMoBAR', data, method=3, iterations=60).active_scalars
    inside = reference > 0.3 * reference.max()       # FBP is negative around the object
    cases = [(m, 0) for m in range(6)] + [(5, r) for r in range(1, len(T.REGULARIZERS))]
    for m, r in cases:
        out = run('ReconstructToMoBAR', data, method=m, regularizer=r,
                  iterations=5 if m == 4 else 30).active_scalars
        name = T.METHODS[m] if r == 0 else T.REGULARIZERS[r]
        match = np.corrcoef(out.ravel(), reference.ravel())[0, 1]
        brightness = out[inside].mean() / reference[inside].mean()
        print('  %-16s match %.3f brightness %.3f' % (name, match, brightness))
        assert out.dtype == np.float32 and match > 0.9 and abs(brightness - 1) < 0.1, name


def check_rotation_axis_along_y():
    """A TIFF-loaded stack (axis along array y) must give the same result as the usual one."""
    usual = tilt_series()
    turned = Dataset({n: np.asfortranarray(usual.scalars(n).transpose(1, 0, 2))
                      for n in usual.scalars_names}, usual.active_name)
    turned.tilt_angles, turned.spacing = usual.tilt_angles, usual.spacing
    for name, order in (('NormalizeProjections', (1, 0, 2)), ('tomobar_slab2', (2, 0, 1))):
        a = run(name, usual).active_scalars
        b = run(name, turned, rotation_axis=0).active_scalars
        assert np.allclose(a.transpose(order), b, atol=1e-3 * np.abs(a).max()), name


def check_transforms_of_other_size():
    """Saved shifts must not be applied to images of another size."""
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / 'transforms.npy')
        run('AlignTomographyStack', tilt_series(), save_transforms=path)
        run('ResampleSavedTransforms', tilt_series(), transforms_file=path)
        try:
            run('ResampleSavedTransforms', tilt_series(size=80), transforms_file=path)
            raise AssertionError('transforms of another size were accepted')
        except ValueError as exc:
            assert 'pixels' in str(exc)


def check_transpose():
    """Pixel sizes move with their axes; the tilt angles go when the frames do."""
    data = tilt_series()
    data.spacing = (10., 20., 1.)
    out = run('transpose', data, axes='[1,0,2]')
    assert tuple(out.spacing) == (20., 10., 1.) and len(out.tilt_angles) == len(data.tilt_angles)
    out = run('transpose', data, axes='[2,1,0]')
    assert tuple(out.spacing) == (1., 20., 10.) and out.tilt_angles is None


def check_counts_stay_positive():
    """Interpolation must not make negative counts: later steps would then not clip either."""
    data = tilt_series()
    data.active_scalars = np.asfortranarray(np.float32(data.active_scalars > 1))
    assert run('MLLStageFix', data, scaling_Z=1.03).active_scalars.min() >= 0


def check_sam_checkpoint():
    """setup_operators must offer the checkpoint that is there."""
    sys.path.insert(0, str(REPO))
    from setup_operators import sam_checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        assert sam_checkpoint(folder).name == 'sam3.pt'
        (folder / 'tuned.pt').touch()
        assert sam_checkpoint(folder).name == 'tuned.pt'
        (folder / 'sam3.pt').touch()
        assert sam_checkpoint(folder).name == 'sam3.pt'


def check_array_names():
    """The only array of a TIFF file has no element name; it is still the map."""
    import fusion_common as C
    a = np.zeros((2, 2, 2), np.float32)
    names = lambda *n, **k: C.element_names(Dataset({i: a for i in n}, n[0]), k.get('pick'))
    assert names('Tiff Scalars', 'Phase_on_maps') == ['Tiff Scalars']
    assert names('Tiff Scalars', pick=['Tiff Scalars']) == ['Tiff Scalars']
    assert names('Cu_K', 'total_cnt', 'other') == ['Cu_K']


def deconvolution_inputs():
    """Sharp squares blurred by a known, off-center probe on a finer grid, with noise."""
    rng = np.random.default_rng(0)
    truth = np.zeros((3, 60, 80), np.float32)
    for x, y, a, value in ((15, 20, 6, 60), (40, 30, 4, 90), (30, 60, 9, 40), (44, 62, 2, 80)):
        truth[:, x - a:x + a, y - a:y + a] += value
    yy, xx = np.mgrid[:64, :64]
    amplitude = np.exp(-((yy - 36)**2 + (xx - 29)**2) / (4 * 4.0**2))     # sigma 4 = 2 pixels
    from scipy.ndimage import gaussian_filter
    noisy = rng.poisson([gaussian_filter(t, 2) for t in truth]).astype(np.float32)
    maps = Dataset({'Au': np.asfortranarray(noisy.transpose(1, 2, 0))}, 'Au')
    maps.tilt_angles, maps.scan_ids = np.array([-1., 0., 1.]), np.array([7, 8, 9])
    maps.spacing = (10., 10., 1.)
    # Frames in another order, and one scan missing.
    probe = Dataset({'Amplitude': np.asfortranarray(np.stack([amplitude] * 2, 2))}, 'Amplitude')
    probe.scan_ids = np.array([9, 7])
    probe.spacing = (1., 1., 1.)
    return truth, noisy, {'volume': maps, 'probe': probe}


def check_scan_ids():
    """Frames are matched by the scan IDs in Tomviz's file."""
    import tempfile
    import h5py
    import scan_ids

    def series(ids, angles):
        data = Dataset({'a': np.zeros((2, 2, len(ids)), np.float32, order='F')}, 'a')
        data.tilt_angles = None if angles is None else np.array(angles, float)
        return data

    ids = {'volume': [7, 8, 9], 'probe': [9, 7, 5]}
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / 'shim.tvh5')
        state = {'pipeline': {
            'nodes': [{'id': 1, 'outputPorts': {p: {'dataRef': {'path': '/data/1/' + p}}
                                                for p in ids}}, {'id': 2}],
            'links': [{'from': {'node': 1, 'port': p}, 'to': {'node': 2, 'port': p}}
                      for p in ids]}}
        with h5py.File(path, 'w') as f:
            f['tomviz_state'] = np.frombuffer(json.dumps(state).encode(), np.uint8)
            for p, v in ids.items():
                f['data/1/%s/scan_ids' % p] = np.array(v, np.int32)
        inputs = {p: series(v, None) for p, v in ids.items()}
        scan_ids.restore(inputs, path)
        assert scan_ids.by_id(list(inputs.values())) == [(0, 1), (2, 0)]
        other = {'volume': series([1, 2], None)}          # as many IDs as frames, or none
        scan_ids.restore(other, path)
        assert other['volume'].scan_ids is None


def check_probe_deconvolution():
    """Every method must recover sharp squares, at the right place and scan."""
    truth, noisy, inputs = deconvolution_inputs()
    module = load_script('ProbeDeconvolution')
    code = json.loads((OPERATORS / 'ProbeDeconvolution.json').read_text(encoding='utf-8'))
    code_dir = next(p['default'] for p in code['parameters'] if p['name'] == 'code_dir')

    def deconvolve(**values):
        node = module.ProbeDeconvolution()
        node._execution_context = ExecutionContext()
        return node.transform(inputs, code_dir=code_dir, **values)['volume']

    try:
        deconvolve()
        raise AssertionError('a missing probe pixel size was accepted')
    except ValueError as exc:
        assert 'Probe pixel size' in str(exc)
    before = np.linalg.norm(noisy[0] - truth[0])
    for method in range(3):
        out = deconvolve(method=method, probe_pixel_size=5., iterations=8 if method == 2 else 40)
        assert list(out.scan_ids) == [7, 9] and list(out.tilt_angles) == [-1, 1]
        after = np.linalg.norm(out.active_scalars[:, :, 0] - truth[0])
        print('  method %d: error %.2f of the measured map' % (method, after / before))
        assert after < 0.8 * before, method
    fine = deconvolve(probe_pixel_size=5., upsampling=2)
    assert fine.active_scalars.shape == (120, 160, 2) and fine.spacing == (5., 5., 1.)
    small = fine.active_scalars[:, :, 0].reshape(60, 2, 80, 2).mean((1, 3))
    assert np.linalg.norm(small - truth[0]) < 0.8 * before


def fusion_inputs():
    """A strong and a weak element, blurred by the probe, and a phase that has both, on a
    finer grid, shifted, with the opposite sign and some material that has no map."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(1)
    truth = np.zeros((2, 5, 90, 110), np.float32)                   # element, scan, y, x
    hidden = np.zeros((5, 90, 110), np.float32)
    for image, value, count in [(t, v, 8) for e, v in zip(truth, (40, 2)) for t in e] + [
            (h, .04, 2) for h in hidden]:
        for _ in range(count):
            y, x, a, b = rng.integers(14, 76), rng.integers(14, 96), *rng.integers(3, 10, 2)
            image[y - a:y + a, x - b:x + b] += value
    noisy = rng.poisson([[gaussian_filter(t, 2) for t in e] for e in truth]).astype(np.float32)
    maps = Dataset({n: np.asfortranarray(m.transpose(2, 1, 0))
                    for n, m in zip(('Au_L', 'Ag_L'), noisy)}, 'Au_L')
    maps.tilt_angles, maps.scan_ids = np.arange(-2., 3.), np.arange(5) + 10
    maps.spacing = (10., 10., 1.)
    phase = .002 * truth[0] + .02 * truth[1] + hidden + rng.normal(0, .005, hidden.shape)
    phase = -np.roll(phase, (2, -1), (1, 2)).repeat(2, 1).repeat(2, 2)
    order = [3, 0, 1, 4]                                            # scan 12 is missing
    phase = Dataset({'Phase': np.asfortranarray(phase[order].transpose(2, 1, 0))}, 'Phase')
    yy, xx = np.mgrid[:64, :64]
    amplitude = np.exp(-((yy - 32)**2 + (xx - 32)**2) / (4 * 4.0**2))
    probe = Dataset({'Amplitude': np.asfortranarray(np.stack([amplitude] * 4, 2))}, 'Amplitude')
    for data, spacing in ((phase, 5.), (probe, 1.)):
        data.scan_ids, data.spacing = np.array(order) + 10, (spacing, spacing, 1.)
    return truth[:, [0, 1, 3, 4]], noisy[:, [0, 1, 3, 4]], dict(volume=maps, phase=phase, probe=probe)


def check_fusion():
    """The phase must improve both elements beyond deconvolution alone, keep the amount of
    each, and settings per element must act on that element only."""
    truth, noisy, inputs = fusion_inputs()
    module = load_script('FuseModalities')
    code_dir = str(Path(__file__).resolve().parent / 'tomo_recon')

    def fuse(settings, context=None):
        node = module.FuseModalities()
        node._execution_context = context or ExecutionContext()
        out = node.transform(inputs, element_settings=settings, code_dir=code_dir)
        if out is None:
            return None
        out = out['volume']
        assert list(out.scan_ids) == [10, 11, 13, 14] and list(out.tilt_angles) == [-2, -1, 1, 2]
        return np.stack([out.scalars(n).transpose(2, 1, 0) for n in ('Au_L', 'Ag_L')])

    def error(x):
        return np.array([np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(x, truth)])

    alone, fused = fuse('Au_L 0 0.5; Ag_L 0 0.5'), fuse('Au_L 0.1 0.5; Ag_L 0.1 0.5')
    print('  error measured %s, deconvolved %s, fused %s' % tuple(
        np.round(error(x), 2) for x in (noisy, alone, fused)))
    assert (error(alone) < 0.8 * error(noisy)).all()
    assert (error(fused) < 0.9 * error(alone)).all()
    assert np.allclose(fused.sum((1, 2, 3)) / truth.sum((1, 2, 3)), 1, atol=0.08)
    mixed = fuse('Au_L 0.1 0.5; Ag_L 0 0.5')
    assert np.allclose(mixed[0], fused[0], atol=1e-3) and np.allclose(mixed[1], alone[1], atol=1e-3)
    assert fuse('', CanceledAfter(20)) is None, 'cancel'
    good = inputs['phase'].scalars('Phase').copy()
    bad = good.copy()                                        # a failed frame, of scan 11
    bad[:, :, 2] = np.random.default_rng(2).normal(0, .05, bad.shape[:2])
    inputs['phase'].set_scalars('Phase', bad)
    broken = fuse('Au_L 0.1 0.5; Ag_L 0.1 0.5')
    inputs['phase'].set_scalars('Phase', good)
    assert np.allclose(broken[:, 1], alone[:, 1], atol=0.02 * truth.max()), 'failed frame used'
    assert (error(broken) < error(alone)).all()
    try:
        fuse('Ag_L strong')
        raise AssertionError('wrong settings were accepted')
    except ValueError as exc:
        assert 'Settings per element' in str(exc)


def em_inputs():
    """Three elements in 3D; EDS at 13 tilts with few counts, HAADF at 47 tilts."""
    from gpu_projector import GpuTiltedAxisProjector
    rng = np.random.default_rng(3)
    nz, n = 32, 64
    z, y, x = np.mgrid[:nz, :n, :n]
    truth = np.zeros((3, nz, n, n), np.float32)
    for t, value, count in zip(truth, (1., .35, .12), (6, 5, 5)):
        for _ in range(count):
            c, r = rng.uniform(.28, .72, 3) * (nz, n, n), rng.uniform(4, 9)
            t[(z - c[0])**2 + (y - c[1])**2 + (x - c[2])**2 < r * r] = value
    names, data = ('Au', 'Cu', 'Si'), []
    for angles, volumes in ((np.linspace(-72, 72, 13), truth),
                            (np.linspace(-69, 69, 47), [(truth.T * (.2, .9, 2.)).T.sum(0)])):
        A = GpuTiltedAxisProjector((nz, n), angles)
        images = [A.forward(A.xp.asarray(v, np.float32)).get() for v in volumes]
        images = [rng.poisson(3 * i) / 3 if len(volumes) == 3 else
                  5 + i + rng.normal(0, .02 * i.std(), i.shape) for i in images]
        d = Dataset({k: np.asfortranarray(np.float32(i).transpose(1, 2, 0))
                     for k, i in zip(names if len(volumes) == 3 else ('Intensity',), images)},
                    'Au' if len(volumes) == 3 else 'Intensity')
        d.tilt_angles, d.spacing = angles, (2., 2., 1.)
        data.append(d)
    return truth, dict(volume=data[0], haadf=data[1])


def _node(name, inputs, **values):
    module = load_script(name)
    spec = json.loads((OPERATORS / (name + '.json')).read_text(encoding='utf-8'))
    cls = next(c for c in vars(module).values() if isinstance(c, type) and hasattr(c, 'transform'))
    node = cls()
    node._execution_context = values.pop('context', None) or ExecutionContext()
    defaults = {p['name']: p['default'] for p in spec['parameters'] if 'default' in p}
    out = node.transform(inputs, **{**defaults, **values})
    return out and out['volume']


def check_fusion_haadf():
    """HAADF must improve EDS maps in 2D and EDS volumes in 3D, and keep the amounts."""
    truth, inputs = em_inputs()
    error = lambda d, t: np.array([np.linalg.norm(d.scalars(n) - v) / np.linalg.norm(v)
                                   for n, v in zip(('Au', 'Cu', 'Si'), t)])
    fused = _node('FuseTomographyHAADF', inputs, iterations=90)
    alone = _node('FuseTomographyHAADF', inputs, iterations=90, influence=0.)
    print('  3D error: EDS alone %s, fused %s' % (error(alone, truth).round(2),
                                                  error(fused, truth).round(2)))
    assert (error(fused, truth) < 0.92 * error(alone, truth)).all()
    total = [fused.scalars(n).sum() / t.sum() for n, t in zip(('Au', 'Cu', 'Si'), truth)]
    assert np.allclose(total, 1, atol=0.08), total
    assert _node('FuseTomographyHAADF', inputs, context=CanceledAfter(20)) is None, 'cancel'

    # 2D: a HAADF image on the grid of the maps, found by its tilt angle.
    from gpu_projector import GpuTiltedAxisProjector
    A = GpuTiltedAxisProjector(truth.shape[1:3], inputs['volume'].tilt_angles)
    ideal = [A.forward(A.xp.asarray(t)).get().transpose(1, 2, 0) for t in truth]
    haadf = 5 + sum(w * i for w, i in zip((.2, .9, 2.), ideal))
    image = Dataset({'HAADF': np.asfortranarray(np.float32(haadf[:, :, ::-1]))}, 'HAADF')
    image.tilt_angles, image.spacing = inputs['volume'].tilt_angles[::-1] + .2, (2., 2., 1.)
    out = _node('FuseHAADF', dict(volume=inputs['volume'], haadf=image))
    sharp = _node('FuseHAADF', dict(volume=inputs['volume'], haadf=image), influence=0.)
    print('  2D error: measured %s, deconvolved %s, fused %s' % tuple(
        error(d, ideal).round(2) for d in (inputs['volume'], sharp, out)))
    assert (error(out, ideal) < 0.85 * error(sharp, ideal)).all()
    assert 'HAADF_on_maps' in out.scalars_names
    only = _node('FuseHAADF', dict(volume=inputs['volume'], haadf=image), fuse_maps=False)
    assert np.allclose(only.scalars('Cu'), inputs['volume'].scalars('Cu'))


def sparse_inputs():
    """Maps of which 20% of the pixels were scanned, with a complete phase image."""
    from sparse_inpainting import sampling_mask
    truth, noisy, inputs = fusion_inputs()
    data = inputs['volume'].empty_copy()
    keep = np.stack([sampling_mask(noisy.shape[2:], .2, k % 3, k) for k in range(4)])
    phase = .002 * truth[0] + .02 * truth[1]
    for n, a in (('Au_L', noisy[0] * keep), ('Ag_L', noisy[1] * keep), ('Phase_on_maps', phase),
                 ('Scanned', keep)):
        data.set_scalars(n, np.asfortranarray(np.float32(a).transpose(2, 1, 0)))
    data.active_name = 'Au_L'
    data.tilt_angles, data.scan_ids = np.arange(4.), np.arange(4)
    return truth, noisy, keep, data


def check_inpainting():
    """Dictionary learning must beat a local mean, and the guide must help."""
    from scipy.ndimage import gaussian_filter
    from sparse_inpainting import PATTERNS, fill, find_mask, inpaint, sampling_mask
    for k in range(len(PATTERNS)):
        assert abs(sampling_mask((200, 180), .25, k).mean() - .25) < .02, PATTERNS[k]
    truth, noisy, keep, data = sparse_inputs()
    assert find_mask(noisy).all()
    goal = np.stack([gaussian_filter(t, (0, 2, 2)) for t in truth])
    maps = noisy * keep

    def error(x):
        return [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(x, goal)]
    get = lambda d: np.stack([d.scalars(n).transpose(2, 1, 0) for n in ('Au_L', 'Ag_L')])
    mean, alone, guided = error(fill(maps, keep)), error(get(_node(
        'SparseInpainting', {'volume': data}, mask_array='Scanned', use_guide=False))), error(get(_node(
            'SparseInpainting', {'volume': data}, mask_array='Scanned')))
    print('  error: local mean %s, no guide %s, guided %s' % tuple(
        np.round(e, 2) for e in (mean, alone, guided)))
    assert guided[0] < 0.8 * mean[0] and guided[1] < mean[1] and guided[0] < alone[0]
    # More frames than the patterns are learned from.
    many = [np.tile(a, r) for a, r in ((maps, (1, 2, 1, 1)), (keep, (2, 1, 1)))]
    some = inpaint(*many, sweeps=8)
    assert some.shape == many[0].shape and np.isfinite(some).all()
    # A regular scan and a very sparse one: patterns must not be invented in the gaps.
    for fraction, pattern in ((.5, 2), (.25, 2), (.04, 0)):
        m = np.stack([sampling_mask(noisy.shape[2:], fraction, pattern, k) for k in range(4)])
        some = error(inpaint(noisy * m, m, data.scalars('Phase_on_maps').transpose(2, 1, 0)))
        rough = error(fill(noisy * m, m))
        print('  %g%% %s: local mean %s, guided %s' % (
            100 * fraction, PATTERNS[pattern], np.round(rough, 2), np.round(some, 2)))
        # 4% of the pixels is too little for a weak element: there the mean is as good.
        n = 1 if fraction < .1 else 2
        assert (np.array(some) < 1.02 * np.array(rough))[:n].all(), PATTERNS[pattern]
    # More frames than the patterns are learned from, each with its own brightness.
    level = np.arange(1, 9, dtype=np.float32)[:, None, None]
    many = inpaint((noisy * keep)[:, [0, 1, 2, 3] * 2] * level, keep[[0, 1, 2, 3] * 2], sweeps=12)
    rate = many.mean((2, 3)) / (truth[:, [0, 1, 2, 3] * 2] * level).mean((2, 3))
    print('  8 frames: amount against the truth %.2f to %.2f' % (rate.min(), rate.max()))
    assert many.shape[1] == 8 and np.abs(rate - 1).max() < 0.25, rate
    kept = _node('SparseInpainting', {'volume': data}, mask_array='Scanned',
                 keep_measured=True, sweeps=8)
    assert np.allclose(get(kept)[0][keep], maps[0][keep]) and 'Phase_on_maps' in kept.scalars_names
    assert _node('SparseInpainting', {'volume': data}, mask_array='Scanned',
                 context=CanceledAfter(5)) is None, 'cancel'
    # Scanned pixels without a count look like gaps: that must not be guessed.
    try:
        _node('SparseInpainting', {'volume': data})
        raise AssertionError('a doubtful mask was accepted')
    except ValueError as exc:
        assert 'not clear which pixels' in str(exc)


def check_diffusion():
    """The diffusion model must beat the local mean, keep amounts, and know where it guesses.
    It also removes the probe's blur, so it is compared with the sharp maps, and with the
    blurred ones after blurring it.
    Needs the PFITRE environment: pixi run python ../../test_operators.py diffusion"""
    from scipy.ndimage import gaussian_filter
    from sparse_inpainting import fill
    truth, noisy, keep, data = sparse_inputs()
    goal = np.stack([gaussian_filter(t, (0, 2, 2)) for t in truth])
    names = ('Au_L', 'Ag_L')

    def error(x, goal=truth):
        return np.array([np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(x, goal)])
    out = _node('DiffusionFusion', {'volume': data}, mask_array='Scanned')
    get = lambda suffix='': np.stack([out.scalars(n + suffix).transpose(2, 1, 0) for n in names])
    result, spread = get(), get('_uncertainty')
    rough = fill(noisy * keep, keep)
    print('  error: local mean %s, diffusion %s' % (error(rough).round(2), error(result).round(2)))
    assert (error(result) < 0.8 * error(rough)).all()
    blurred = error([gaussian_filter(r, (0, 1.5, 1.5)) for r in result], goal)
    print('  against blurred maps: local mean %s, diffusion blurred %s' % (
        error(rough, goal).round(2), blurred.round(2)))
    assert (blurred < error(rough, goal)).all()
    total = result.sum((1, 2, 3)) / goal.sum((1, 2, 3))
    assert np.allclose(total, 1, atol=0.1), total
    off = np.abs(result - truth)
    sure = spread < np.median(spread)
    assert off[sure].mean() < 0.7 * off[~sure].mean(), 'the uncertainty says nothing'
    # A guide that has nothing to do with the maps must do no harm.
    wrong = data.scalars('Phase_on_maps')[::-1, ::-1].copy(order='F')
    data.set_scalars('Phase_on_maps', wrong)
    misled = _node('DiffusionFusion', {'volume': data}, mask_array='Scanned')
    misled = error([misled.scalars(n).transpose(2, 1, 0) for n in names])
    print('  with a wrong guide %s' % misled.round(2))
    assert (misled < 1.1 * error(rough)).all()
    assert _node('DiffusionFusion', {'volume': data}, mask_array='Scanned',
                 context=CanceledAfter(5)) is None, 'cancel'


def check_dolce():
    """With 60 to 120 degrees DOLCE must beat every strength of TV on solid shapes, with the
    axis tilted and off center, and keep the amounts. Needs the DOLCE code and weights and the
    PFITRE environment: pixi run python ../../test_operators.py dolce"""
    import cupy
    from gpu_projector import GpuTiltedAxisProjector
    from projection_matching import reconstruct
    from dolce import tilt_range
    assert tilt_range(np.arange(-60, 61)) == (120, 120)
    assert tilt_range([170, 175, 0, 10, 80]) == (170, 90)
    n, rows = 200, 12
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    for seed, first, last in ((2, -60, 60), (3, -30, 60)):
        rng, truth = np.random.default_rng(seed), np.zeros((n, n))
        for _ in range(22):
            (cy, cx), size, t = rng.uniform(-55, 55, 2), rng.uniform(4, 25, 2), rng.uniform(0, np.pi)
            u, v = (x - cx) * np.cos(t) + (y - cy) * np.sin(t), (y - cy) * np.cos(t) - (x - cx) * np.sin(t)
            truth[(abs(u) < size[0]) & (abs(v) < size[1])] = rng.uniform(0.2, 1)
        truth = np.repeat(truth[None], rows, 0).astype(np.float32) * 7
        angles = np.arange(first, last + 1.)
        axis = dict(rotation_center=103.3, axis_tilt_deg=1.0, axis_reference_row=2.0)
        p = GpuTiltedAxisProjector((rows, n), angles, **axis).forward(cupy.asarray(truth)).get()
        p = rng.poisson(p * 400 / p.max()).astype(np.float32) * p.max() / 400
        inner = slice(3, 9)
        error = lambda v: np.linalg.norm(v[inner] - truth[inner]) / np.linalg.norm(truth[inner])
        tv = [error(reconstruct(p, angles, np.ones(p.shape, bool), 60, tv=q, **axis)[0])
              for q in (0.001, 0.003, 0.006)]
        found = {}
        for along in (0, 1):
            data = Dataset({'Cu': np.asfortranarray(p.transpose((2, 1, 0) if along == 0 else (1, 2, 0)))}, 'Cu')
            data.tilt_angles, data.tilt_axis, data.spacing = angles, 2, (10., 10., 1.)
            values = dict(rotation_axis=along, manual_axis=True, **axis)
            out = _node('ReconstructDOLCE', {'volume': data}, **values)
            v = out.scalars('Cu')
            found[along] = v.transpose(1, 2, 0) if along == 0 else v
            assert out.scalars_names == ['Cu'] and tuple(out.spacing) == (10., 10., 10.)
            assert out.tilt_angles is None
        assert np.allclose(found[0], found[1], atol=1e-3 * found[1].max())
        result = found[1]
        print('  %d to %d degrees: error TV %s, DOLCE %.3f, amount %.3f' % (
            first, last, np.round(tv, 3), error(result), result[inner].sum() / truth[inner].sum()))
        assert error(result) < 0.95 * min(tv)
        assert abs(result[inner].sum() / truth[inner].sum() - 1) < 0.05
    part = _node('ReconstructDOLCE', {'volume': data}, samples=3, steps=20, first_slice=4,
                 last_slice=7, **values)
    v, spread = part.scalars('Cu'), part.scalars('Cu_uncertainty')
    assert v.shape == (4, n, n) == spread.shape
    off, sure = abs(v - truth[4:8]), spread < np.percentile(spread, 80)
    print('  part of the slices: error %.3f, off by %.2f where sure, %.2f elsewhere' % (
        np.linalg.norm(v - truth[4:8]) / np.linalg.norm(truth[4:8]), off[sure].mean(), off[~sure].mean()))
    assert np.linalg.norm(v - truth[4:8]) < 0.95 * min(tv) * np.linalg.norm(truth[4:8])
    assert off[sure].mean() < 0.5 * off[~sure].mean(), 'the uncertainty says nothing'
    assert _node('ReconstructDOLCE', {'volume': data}, context=CanceledAfter(200), **values) is None
    for wrong, text in ((dict(dolce_weights=''), 'weights'), (dict(dolce_dir='nowhere'), 'folder'),
                        (dict(last_slice=99), 'slice'), (dict(manual_axis=False, axis_file='nowhere.json'), 'File not found')):
        try:
            _node('ReconstructDOLCE', {'volume': data}, **{**values, **wrong})
            raise AssertionError('accepted %s' % wrong)
        except ValueError as exc:
            assert text in str(exc), exc


def check_fast_segmentation():
    """FastSAM and the random forest must find separate, touching and tiny objects, sized in nm.
    Needs the segment environment: pixi run python ../../test_operators.py segment"""
    from scipy.ndimage import center_of_mass, gaussian_filter
    from scipy.spatial import cKDTree

    def scene(centers, radius, n, noise, seed=0):
        rng = np.random.default_rng(seed)
        d, i = cKDTree(centers).query(np.stack(np.mgrid[:n, :n, :n], -1).reshape(-1, 3))
        truth = np.where(d < radius, i + 1, 0).reshape(n, n, n)
        v = gaussian_filter(np.r_[0, rng.uniform(.6, 1, len(centers))][truth], 1.0)
        speckle = gaussian_filter(rng.normal(size=v.shape), .7)
        v = 50 + 200 * (v + noise * speckle / speckle.std())
        data = Dataset({'Au_L': np.asfortranarray(v.astype(np.float32))}, 'Au_L')
        data.spacing = (10., 10., 10.)
        return truth, data

    def found(out, centers, reach):
        labels = out.scalars('Object number').astype(int)
        places = np.array(center_of_mass(labels > 0, labels, np.arange(1, labels.max() + 1)))
        d, i = cKDTree(places).query(centers, distance_upper_bound=reach)
        hits = len(set(i[np.isfinite(d)]))
        return 2 * hits / (len(centers) + len(places))

    # As Tomviz starts it: without the folders of the environment on the path.
    bare = {**os.environ, 'PATH': os.pathsep.join(
        p for p in os.environ['PATH'].split(os.pathsep) if '.pixi' not in p.lower())}
    code = 'import sys; sys.path.insert(0, sys.argv[1]); import fast_segmentation as G, torch; ' \
           'print(G.gauss(torch.rand(20, 20, 20, device=G.DEVICE), 2.).shape)'
    subprocess.run([sys.executable, '-c', code, str(REPO / 'tomo_recon')], env=bare, check=True)

    rng, large = np.random.default_rng(1), []
    while len(large) < 60:                             # spheres of 140 nm, many touching
        c = rng.uniform(8, 88, 3)
        if all(np.linalg.norm(c - q) > 13 for q in large):
            large.append(c)
    large = np.array(large)
    small = np.stack(np.mgrid[:12, :12, :12], -1).reshape(-1, 3) * 5. + 10   # 40 nm, 50 nm apart
    overlap = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())
    truth, data = scene(large, 7, 96, .15)
    cubes, fine = scene(small, 2, 76, .04)
    forest, sam = 'RandomForestSegmentation', 'FastSAMSegmentation'

    for model in (0, 1):
        out = _node(sam, {'volume': data}, object_size=140., model=model)
        score, share = found(out, large, 4), overlap(out.scalars('FastSAM views') >= 2, truth > 0)
        print('  FastSAM model %d: objects %.2f, volume %.2f' % (model, score, share))
        assert score > 0.85 and share > 0.8
    # FastSAM's result starts the forest, which is saved and used again.
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / 'trained')
        first = _node(forest, {'volume': out_with(out, 'Au_L')}, object_size=140., start=3,
                      labels_array='Object number', labels_are_objects=True, save_forest=path)
        again = _node(forest, {'volume': data}, object_size=140., start=4, forest_file=path + '.npz')
        assert np.array_equal(first.scalars('Certainty'), again.scalars('Certainty'))
        print('  forest from FastSAM: objects %.2f' % found(first, large, 4))
        assert found(first, large, 4) > 0.85
    dark = Dataset({'Au_L': np.asfortranarray(-data.active_scalars)}, 'Au_L')
    dark.spacing = data.spacing
    for name, source, values in (('local', data, {}), ('one', data, dict(start=1)),
                                 ('level', data, dict(start=2, level=130.)),
                                 ('dark', dark, dict(dark_objects=True)),
                                 ('dark level', dark, dict(dark_objects=True, start=2, level=-130.))):
        out = _node(forest, {'volume': source}, object_size=140., **values)
        score, share = found(out, large, 4), overlap(out.scalars('Class') == 2, truth > 0)
        print('  forest, %s: objects %.2f, volume %.2f' % (name, score, share))
        assert score > 0.9 and share > 0.88, name
        assert out.scalars_names[-1] == 'Au_L' and tuple(out.spacing) == (10., 10., 10.)
    out = _node(forest, {'volume': fine}, object_size=40.)
    print('  forest, lattice of 40 nm particles: %.2f' % found(out, small, 2))
    assert found(out, small, 2) > 0.95
    # Painted labels with three classes: background, dim and bright.
    three = np.zeros((64, 64, 64), np.float32)
    three[8:28, 8:56, 8:56], three[36:56, 8:56, 8:56] = 1, 2
    noisy = three + 0.2 * np.random.default_rng(0).normal(size=three.shape).astype(np.float32)
    paint = np.zeros_like(three)
    paint[:, 30, 28:34] = three[:, 30, 28:34] + 1          # strokes that cross the borders
    paint[18, :, 28:34], paint[46, :, 28:34] = three[18, :, 28:34] + 1, three[46, :, 28:34] + 1
    data3 = Dataset({'Cu': np.asfortranarray(noisy), 'paint': np.asfortranarray(paint)}, 'Cu')
    data3.spacing = (10., 10., 10.)
    out = _node(forest, {'volume': data3}, object_size=100., start=3, labels_array='paint', split=False)
    right = (out.scalars('Class') == three + 1).mean()
    print('  forest, three painted classes: %.3f right, %d object' % (right, out.scalars('Object number').max()))
    assert right > 0.95 and out.scalars('Object number').max() == 1

    for name in (sam, forest):
        for values, word in ((dict(), 'object size'), (dict(object_size=1.), 'voxels wide'),
                             (dict(object_size=1e5), 'larger')):
            try:
                _node(name, {'volume': data}, **values)
                raise AssertionError('accepted %s' % values)
            except ValueError as e:
                assert word in str(e), e
        assert _node(name, {'volume': data}, object_size=140., context=CanceledAfter(3)) is None
        spec = json.loads((OPERATORS / (name + '.json')).read_text(encoding='utf-8'))
        values = {**{p['name']: p.get('default') for p in spec['parameters']}, 'object_size': 140.}
        spec = json.loads((REPO / 'segmentation' / (name + '.json')).read_text(encoding='utf-8'))  # with its panel
        controls = {p['name']: p['default'] for p in spec['preview']['controls']}
        for action in (a['name'] for a in spec['preview']['actions']):
            shown = []

            def show(image, label, facts='', parameters=None, reference=False, progress=None):
                assert image.ndim == 2 and np.isfinite(image).all(), label
                assert set(parameters or {}) <= set(values), parameters
                shown.append(label)
            result = load_script(name).preview(action, {'volume': data}, values, controls, show, lambda: None)
            assert len(shown) > 1 and len(set(shown)) == len(shown) and result['message'], shown
            print('  %s, %s: %d images' % (name, action, len(shown)))


def check_lattice_view():
    """The painting window turns onto the lattice planes of the crystal inside its window."""
    import paint_window as Q
    from PySide6.QtTest import QTest
    from scipy.spatial.transform import Rotation
    data, sites = lattice_volumes()[:2]
    window = Q.PaintWindow(Q.Session(data.active_scalars, 5, 10.))
    window.show()
    xy = window.views[0]
    for place, angles in (((22, 43, 43), (10, 20, 5)), ((64, 43, 43), (40, -15, 30))):
        window.set_tilt({0: 0, 1: 0, 2: 0})
        window.go({2: place[2]})
        zoom, x0, y0 = xy.layout_()
        at = [Q.QtCore.QPoint(round(x0 + (place[0] + d + .5) * zoom), round(y0 - (place[1] + .5) * zoom))
              for d in (0, 20)]
        QTest.mousePress(xy, Q.Qt.LeftButton, Q.Qt.ShiftModifier, at[0])
        QTest.mouseMove(xy, at[1])
        QTest.mouseRelease(xy, Q.Qt.LeftButton, Q.Qt.ShiftModifier, at[1])
        assert np.abs(np.array(window.place) - place).max() <= 1 and not window.session.painted.any()
        assert abs(window.window_size.value() - 400) < 20, window.window_size.value()
        window.line_up()
        true = Rotation.from_euler('xyz', angles, degrees=True)
        off = np.degrees(min((Rotation.from_matrix(window.matrix()).inv() * true * s).magnitude()
                             for s in Rotation.create_group('O')))
        near = np.linalg.norm(sites - window.focus, axis=1).min()
        print('  lattice: tilt %s, %.2f degrees off, %.2f voxels from a particle; %s'
              % (window.session.tilt, off, near, window.message.text()))
        assert off < 0.5 and near <= 0.9
    noise = np.random.default_rng(0).normal(size=(60,) * 3).astype(np.float32)
    empty = Q.PaintWindow(Q.Session(noise, 5, 10.))
    empty.line_up()
    assert 'no lattice' in empty.message.text() and not empty.tilted
    for w in (window, empty):
        w.used = True
        w.close()


def check_paint_window():
    """Paint in the window with the mouse, without showing it, and use its result in the operator."""
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import paint_window as Q
    from PySide6.QtTest import QTest
    truth = np.zeros((48, 60, 54), bool)
    for c in ((12, 15, 14), (34, 20, 30), (20, 44, 38), (36, 46, 14)):
        truth |= sum((g - q) ** 2 for g, q in zip(np.mgrid[:48, :60, :54], c)) < 49
    noise = np.random.default_rng(0).normal(size=truth.shape)
    data = Dataset({'Cu': np.asfortranarray((20 + 100 * truth + 15 * noise).astype(np.float32))}, 'Cu')
    data.spacing = (10., 10., 10.)
    app = Q.W.QApplication.instance() or Q.W.QApplication([])
    window = Q.PaintWindow(Q.Session(data.active_scalars, 14, 10.))
    window.show()
    check_lattice_view()

    def settle(done=lambda: not window.wait.isActive() and not window.worker.busy):
        end = time.time() + 60
        for _ in range(2):
            while not done() and time.time() < end:
                app.processEvents()
                time.sleep(0.005)
            app.processEvents()
        assert done(), window.message.text()

    def paint(view, row, a, b):
        def at(u, v):
            zoom, x0, y0 = view.layout_()
            return Q.QtCore.QPoint(round(x0 + (u + .5) * zoom), round(y0 - (v + .5) * zoom))
        window.pick(row)
        QTest.mousePress(view, Q.Qt.LeftButton, pos=at(*a))
        QTest.mouseMove(view, at(*b))
        QTest.mouseRelease(view, Q.Qt.LeftButton, pos=at(*b))
    settle()
    assert window.session.forest is None and 'two classes' in window.message.text()
    xy, xz, yz = window.views
    window.brush.setValue(3)
    window.go({2: 14})
    paint(xy, 1, (10, 15), (14, 15))                       # in the first ball
    painted = window.session.painted
    assert set(np.unique(painted)) == {0, 2} and painted[10:15, 15, 14].all()
    assert not painted[:, :, :14].any() and truth[painted == 2].all()
    paint(xy, 0, (20, 3), (30, 30))
    settle()
    assert len(window.planes) == 3, window.message.text()
    # The other two planes show the same voxels.
    window.go({1: 44, 0: 34})
    paint(xz, 0, (30, 5), (40, 5))
    assert (painted[30:41, 44, 5] == 1).all()
    paint(yz, 0, (30, 50), (40, 50))
    assert (painted[34, 30:41, 50] == 1).all()
    settle()
    # Correct it at the borders of one ball: a stroke inside the edge, and one outside.
    window.brush.setValue(1)
    window.go({2: 30})
    for row, r in ((1, 5), (0, 9)):
        for a, b in (((-r, -2), (-r, 2)), ((r, -2), (r, 2)), ((-2, r), (2, r)), ((-2, -r), (2, -r))):
            paint(xy, row, (34 + a[0], 20 + a[1]), (34 + b[0], 20 + b[1]))
    assert truth[painted == 2].all() and not truth[painted == 1].any()
    window.brush.setValue(3)
    before = painted.copy()
    window.add_class()
    window.ball.setChecked(True)
    paint(yz, 2, (20, 30), (20, 30))
    assert (painted[33:36, 20, 30] == 3).all() and not (painted[30:32] == 3).any()
    window.undo()
    assert np.array_equal(painted, before)
    settle()
    window.segment()
    settle(lambda: window.full is not None)
    score = 2 * ((window.full[0] == 2) & truth).sum() / ((window.full[0] == 2).sum() + truth.sum())
    print('  painted: dice %.3f' % score)
    assert score > 0.93
    whole = window.full[0]
    window.go_to_doubt()
    for axis in range(3):                                   # the quick planes are the same
        assert np.array_equal(window.session.plane(window.session.forest, axis, 20, lambda: None)[0],
                              np.take(whole, 20, axis))
    # Tilted views: the lines keep crossing at the same voxel, and all of them show the same data.
    window.go({0: 34, 1: 20, 2: 30})
    window.set_tilt({0: 12, 1: -7, 2: 20})
    assert np.abs(window.spot() - window.place).max() <= 0.5
    for view in window.views:
        x, flat = window.points(view.axis)
        inside = flat >= 0
        x = x[:, inside]
        assert np.abs(np.stack(np.unravel_index(flat[inside], truth.shape)) - x).max() <= 0.5001
        ball = sum((q - c) ** 2 for q, c in zip(x, (34, 20, 30))) < 16
        assert ball.sum() > 40 and truth.reshape(-1)[flat[inside]][ball].all()
        assert view.gray()[::-1].T[inside][ball].mean() > 150
        shown = window.shown_plane(view.axis)[0]
        assert np.array_equal(shown[inside], whole.reshape(-1)[flat[inside]]) and not shown[~inside].any()
    window.ball.setChecked(False)
    a, b = (window.place[xy.right], window.place[xy.up] - 3), (window.place[xy.right], window.place[xy.up] + 3)
    paint(xy, 2, a, b)
    new = np.argwhere(painted == 3)
    m = window.matrix()
    off = (new - window.middle) @ m[:, 2] + window.middle[2] - window.place[2]
    assert len(new) >= 15 and np.abs(off).max() <= 0.87 and np.ptp(new[:, 2]) >= 1
    assert (window.take(painted, 2)[a[0] + window.margin[0], a[1] + window.margin[1]:][:7] == 3).all()
    window.undo()
    assert np.array_equal(painted, before)
    window.ball.setChecked(True)
    paint(xy, 2, a, a)
    x = window.middle + m @ (np.array([a[0], a[1], window.place[2]]) - window.middle)
    near = sum((g - q) ** 2 for g, q in zip(np.mgrid[:48, :60, :54], x)) <= 1.4 ** 2
    assert (painted[near] == 3).all()
    window.undo()
    settle()
    forest = window.session.forest                          # tilted planes from the forest itself
    full = window.session.everything(forest, lambda: None, lambda x: None)[0]
    assert window.full is None
    for axis in range(3):
        flat = window.points(axis)[1]
        assert np.array_equal(window.shown_plane(axis)[0][flat >= 0], full.reshape(-1)[flat[flat >= 0]])
    window.set_tilt({0: 0, 1: 0, 2: 0})
    assert window.place == [34, 20, 30] and window.margin == [0, 0, 0]
    # Ctrl + drag by a quarter of a right angle turns this view and tilts the other two.
    zoom, x0, y0 = xy.layout_()
    middle = (x0 + (window.middle[0] + .5) * zoom, y0 - (window.middle[1] + .5) * zoom)
    turned = [Q.QtCore.QPoint(round(middle[0] + 100 * np.cos(r)), round(middle[1] - 100 * np.sin(r)))
              for r in np.radians((10, 32.5))]
    QTest.mousePress(xy, Q.Qt.LeftButton, Q.Qt.ControlModifier, turned[0])
    QTest.mouseMove(xy, turned[1])
    QTest.mouseRelease(xy, Q.Qt.LeftButton, Q.Qt.ControlModifier, turned[1])
    print('  turned by the mouse:', window.session.tilt)
    assert np.allclose(np.abs(window.session.tilt), (0, 0, 22.5), atol=1) and np.array_equal(painted, before)
    x, flat = window.points(2)
    corner = window.middle + window.matrix() @ np.array([10., 0, window.place[2] - window.middle[2]])
    here = window.middle[:2] + np.array([10, 0])          # the voxel to the right was below before
    assert corner[1] < window.middle[1] and np.allclose(
        x[:2, int(here[0] + .5) + window.margin[0], int(here[1] + .5) + window.margin[1]], corner[:2], atol=1)
    window.segment()
    settle(lambda: window.full is not None)
    with tempfile.TemporaryDirectory() as tmp:
        saved, other = str(Path(tmp) / 'session.npz'), str(Path(tmp) / 'other.npz')
        window.session.save(saved)
        window.start.setCurrentIndex(1)
        settle()
        assert window.session.forest is not None and window.start_labels.max() == 2
        window.open_session(saved)
        settle()
        assert window.start.currentIndex() == 0 and np.array_equal(window.session.painted, before)
        assert window.session.tilt[2] and window.tilts[2][1].value() == window.session.tilt[2]
        window.used = True
        window.close()
        run = lambda d=data, **v: _node('PaintSegmentation', {'volume': d}, object_size=140., **v)
        out = run(open_window=False, session_file=saved)
        assert np.array_equal(out.scalars('Class'), whole) and out.scalars('Object number').max() == 4
        assert np.array_equal(out.scalars('Painted labels'), before)
        # Through the real window, which takes its first result and closes.
        os.environ['PAINT_WINDOW_TEST'] = '1'
        try:
            again = run(session_file=saved, save_session=other)
            assert np.array_equal(again.scalars('Class'), whole) and Path(other).is_file()
            fresh = run(start=1)
            assert fresh.scalars('Object number').max() == 4
            kept = run(out_with(out, 'Cu'))                 # the painted labels came along
            assert np.array_equal(kept.scalars('Painted labels'), before)
        finally:
            del os.environ['PAINT_WINDOW_TEST']
        assert run(context=CanceledAfter(8)) is None
        # A cancel closes the window and keeps what was painted. The same happens when Tomviz
        # is gone, which the window and the operator notice by themselves.
        os.environ.update(PAINT_WINDOW_TEST='painted', PAINT_WINDOW_RESCUE=tmp)
        try:
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                assert run(out_with(out, 'Cu'), context=CanceledAfter(60)) is None
            kept = list(Path(tmp).glob('Cu 20*.npz'))
            assert len(kept) == 1 and 'Painted labels saved in' in text.getvalue(), text.getvalue()
            with np.load(kept[0]) as d:
                assert np.array_equal(d['painted'], before)
        finally:
            del os.environ['PAINT_WINDOW_TEST'], os.environ['PAINT_WINDOW_RESCUE']
        import operator_tools
        run_folder = os.path.join(tmp, 'tomviz-test')
        os.makedirs(os.path.join(run_folder, 'progress'))
        os.makedirs(os.path.join(run_folder, 'out', '1'))
        kept = operator_tools.keep_folders(['x', '-o', os.path.join(run_folder, 'out'), '-u',
                                            os.path.join(run_folder, 'progress')])
        assert len(kept) == 3 and all(os.listdir(k) for k in kept)
        assert not operator_tools.keep_folders(['x', '-o', tmp, '-u'])
        short = subprocess.Popen([sys.executable, '-c', 'input()'], stdin=subprocess.PIPE)
        family = operator_tools.Family()
        import psutil
        assert family.members and not family.gone()
        family.members.append(psutil.Process(short.pid))
        assert not family.gone()
        short.communicate(b'\n')
        assert family.gone()
        for values in (dict(open_window=False), dict(session_file='nowhere.npz')):
            try:
                run(**values)
                raise AssertionError('accepted %s' % values)
            except ValueError:
                pass


def out_with(data, active):
    data.active_name = active
    return data


def lattice_volumes(size=88, a=8.0):
    """Two crystals of particles: volume, true positions, and the crystal of each."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial.transform import Rotation
    turns = [Rotation.from_euler('xyz', q, degrees=True).as_matrix()
             for q in ((10, 20, 5), (40, -15, 30))]
    n = np.arange(-9, 10)
    n = np.stack(np.meshgrid(n, n, n, indexing='ij'), -1).reshape(-1, 3)
    sites, grains = [], []
    for g, turn in enumerate(turns):
        x = a * n @ turn.T
        keep = (np.linalg.norm(x, axis=1) < size / 2 - 7) & ((x[:, 0] < -3, x[:, 0] > 3)[g])
        sites.append(x[keep] + (size - 1) / 2)
        grains += [g] * keep.sum()
    sites, grains = np.concatenate(sites), np.array(grains)
    v = np.zeros((size,) * 3, np.float32)
    for i in np.ndindex(2, 2, 2):
        j = np.floor(sites).astype(int)
        np.add.at(v, tuple((j + i).T), np.abs(1 - np.array(i) - (sites - j)).prod(1))
    v = gaussian_filter(v, 1.7)
    v += np.random.default_rng(0).normal(0, 0.03 * v.max(), v.shape)
    volume = Dataset({'Au_L': np.asfortranarray(np.maximum(v / v.max(), 0).astype(np.float32))},
                     'Au_L')
    volume.spacing = (6., 6., 6.)
    return volume, sites, grains


def check_inputs_link():
    """Tomviz labels the output of its older operators, such as Remove Arrays, ImageData. An
    operator that asks for TiltSeries is then skipped with only "volume not linked"."""
    for file in ours():
        spec = json.loads(file.read_text(encoding='utf-8'))
        for port in spec.get('inputs', []):
            assert port['type'] == 'ImageData', '%s: %s' % (file.name, port)


def check_every_channel():
    """A reconstruction must hold every channel, each made from its own data, or the selected."""
    data = tilt_series(jitter=0)
    data.set_scalars('other', np.asfortranarray(data.scalars('copy')[::-1] * 2))
    settings = {'ReconstructTiltedTV': dict(manual_axis=True, rotation_center=31.5, n_iter=3),
                'ReconstructRESIRE': dict(manual_axis=True, rotation_center=31.5, n_iter=10),
                'ReconstructToMoBAR': dict(method=3, iterations=5)}
    for name, values in settings.items():
        out = run(name, data, **values)
        assert out.scalars_names == data.scalars_names and out.active_name == 'intensity', name
        first, other = out.scalars('intensity'), out.scalars('other')
        near = 1e-3 * np.abs(other).max()       # sums on a GPU are not exactly repeatable
        assert np.allclose(first, out.scalars('copy'), atol=near), name
        score = np.corrcoef(first[::-1].ravel(), other.ravel())[0, 1]
        assert score > 0.98 and 1.8 < other.sum() / first.sum() < 2.2, (name, score)
        out = run(name, data, selected_scalars=['other'], **values)
        assert out.scalars_names == ['other'] and out.active_name == 'other', name
        assert np.allclose(out.scalars('other'), other, atol=near), name
    try:
        run(name, data, selected_scalars=['missing'], **values)
    except ValueError as e:
        assert 'missing' in str(e), e
    else:
        raise AssertionError('a channel that is not there was accepted')


def check_axis_in_the_middle():
    """Without a rotation_axis.json the axis is in the middle; a wrong path is an error."""
    data = tilt_series(jitter=0)
    for name in ('ReconstructTiltedTV', 'ReconstructRESIRE'):
        manual = run(name, data, n_iter=5, manual_axis=True, rotation_center=31.5).active_scalars
        for values in ({}, dict(manual_axis=True)):
            found = run(name, data, n_iter=5, **values).active_scalars
            assert np.allclose(found, manual, atol=1e-3 * manual.max()), (name, values)
        try:
            run(name, data, n_iter=5, axis_file='missing.json')
        except ValueError as e:
            assert 'not found' in str(e), e
        else:
            raise AssertionError('%s accepted a missing file' % name)


def check_resolution():
    """The scale must be right in nm, also for a volume that is not a cube."""
    rng = np.random.default_rng(0)
    for shape, spacing, limit in (((96, 96, 96), (10., 10., 10.), 60.),
                                  ((48, 96, 80), (10., 10., 10.), 100.),
                                  ((64, 64, 64), (5., 10., 8.), 100.)):
        grid = np.meshgrid(*[np.fft.fftfreq(n, s) for n, s in zip(shape, spacing)], indexing='ij')
        keep = np.sqrt(sum(g ** 2 for g in grid)) < 1 / limit      # no detail finer than this
        volume = np.fft.ifftn(np.fft.fftn(rng.normal(size=shape)) * keep).real
        volume = volume / volume.std() + 0.3 * rng.normal(size=shape)
        data = Dataset({'Au_L': np.asfortranarray(volume.astype(np.float32))}, 'Au_L')
        data.spacing = spacing
        module = importlib.util.spec_from_file_location('fsc', OPERATORS / 'ResolutionFSC.py')
        fsc = importlib.util.module_from_spec(module)
        module.loader.exec_module(fsc)
        node = fsc.ResolutionFSC()
        table = node.transform({'volume': data}, x_axis=1)['plot']
        title = table.column_names[1]
        found = float(title.split(': ')[1].split()[0])
        print('  finest detail %g nm: %s' % (limit, title))
        assert title.endswith(' nm') and abs(found / limit - 1) < 0.15, title
        assert '(nm)' in table.axes_labels[0] and (np.diff(table.column(table.column_names[0])) > 0).all()
        table = node.transform({'volume': data})['plot']
        assert '(1/nm)' in table.axes_labels[0]
        assert (np.diff(table.column(table.column_names[0])) > 0).all()
    assert fsc.frequency_title(0.05, 'nm').endswith('0.01 = 100 nm, 0.02 = 50 nm, 0.04 = 25 nm')
    data.spacing = (1., 1., 1.)
    assert 'voxels' in node.transform({'volume': data})['plot'].axes_labels[0]
    assert 'nm' in node.transform({'volume': data}, voxel_size=10.)['plot'].column_names[1]


def check_power_spectrum():
    """A pattern must give a peak at its size in nm along every direction, and noise a flat line."""
    shape, spacing = (64, 96, 80), (5., 10., 8.)
    noise = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    places = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, spacing)], indexing='ij')
    for along in range(3):
        waves = np.sin(2 * np.pi * places[along] / 40.).astype(np.float32) + 0.1 * noise
        data = Dataset({'Au_L': np.asfortranarray(waves), 'noise': np.asfortranarray(noise)}, 'Au_L')
        data.spacing = spacing
        module = importlib.util.spec_from_file_location('psd', OPERATORS / 'PowerSpectrumNm.py')
        psd = importlib.util.module_from_spec(module)
        module.loader.exec_module(psd)
        node = psd.PowerSpectrumNm()
        table = node.transform({'volume': data}, x_axis=1)['plot']
        size, power, flat = (table.column(n) for n in table.column_names)
        peak = size[power.argmax()]
        print('  pattern of 40 nm along %s: peak at %.1f nm' % ('xyz'[along], peak))
        assert '(nm)' in table.axes_labels[0] and abs(peak / 40 - 1) < 0.06, peak
        fine = flat[size < 100]
        assert 0.8 < fine.min() and fine.max() < 1.25, (fine.min(), fine.max())
    assert '(1/nm)' in node.transform({'volume': data})['plot'].axes_labels[0]


def check_no_lattice():
    """A sample without a particle lattice must say so."""
    sys.path.insert(0, str(REPO / 'tomo_recon'))
    import particle_lattice
    block = np.zeros((40, 40, 40), np.float32)
    block[8:32, 8:32, 8:32] = 1
    noise = np.random.default_rng(0).random((64, 64, 64)).astype(np.float32)
    for volume in (block, noise):
        try:
            found = particle_lattice.measure_spacing(volume, (10., 10., 10.), 40., 70.)
        except ValueError as e:
            assert 'No particle lattice' in str(e), e
        else:
            raise AssertionError('a lattice of %g where there is none' % found)


def check_segmentation():
    """Particles and domains must be the ones that were put in."""
    from scipy.spatial import cKDTree
    maps, gold, grains = lattice_volumes()
    script = load_script('SeparateParticles')
    sys.path.insert(0, str(REPO / 'tomo_recon'))
    import particle_lattice as L
    volume = L.norm(maps.scalars('Au_L'))
    for method, least in zip(L.METHODS[:5], (0.97, 0.97, 0.95, 0.95, 0.9)):
        labels, points, _ = L.find_particles(volume, 8.0, method)
        found = (cKDTree(points).query(gold)[0] < 2).mean()
        print('  %s: %.3f of the particles, %d found, %d true' % (method, found, len(points),
                                                                 len(gold)))
        assert found > least and len(points) < 1.1 * len(gold), method
        assert labels.max() == len(points)
    with tempfile.TemporaryDirectory() as tmp:
        table = str(Path(tmp) / 'particles.csv')
        out = run('SeparateParticles', maps, table_file=table)
        assert abs(out.active_scalars.max() - len(gold)) < 0.05 * len(gold)
        assert len(Path(table).read_text().splitlines()) == out.active_scalars.max() + 1

    script = load_script('LatticePeaks')
    spec = json.loads((OPERATORS / 'LatticePeaks.json').read_text('utf-8'))
    values = {p['name']: p['default'] for p in spec['parameters'] if 'default' in p}
    for extra in ({}, dict(lattice=3, spacing_min=30., spacing_max=60., count=3), dict(keep='2')):
        node = script.LatticePeaks()
        node._execution_context = ExecutionContext()
        out = node.transform({'volume': maps}, **{**values, 'radius': 6.0, **extra})
        assert set(out) == {'volume', 'kspace'}
        assert np.isfinite(out['volume'].active_scalars).all()
        if not extra:
            j = np.round(gold).astype(int)
            here = out['volume'].scalars('Domain')[tuple(j.T)].astype(int)
            table = np.array([[(here[grains == g] == d).mean() for d in (1, 2)]
                              for g in (0, 1)])
            print('  domains: share of each crystal in domain 1 and 2:', table.round(2).tolist())
            assert max(table[0, 0] + table[1, 1], table[0, 1] + table[1, 0]) > 1.6
            assert out['kspace'].scalars('Peak number').max() >= 26
        if extra.get('keep'):
            assert set(np.unique(out['volume'].scalars('Domain'))) <= {0, 2}


def check_bond_order():
    """q4 and q6 must be those of the textbook, domains the crystals that were put in, and
    disorder must have none."""
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(REPO / 'tomo_recon'))
    import bond_order as B
    grid = np.stack(np.meshgrid(*[np.arange(7)] * 3, indexing='ij'), -1).reshape(-1, 3)
    faces = [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)]
    cells = {'simple cubic': ([(0, 0, 0)], 0.764, 0.354),
             'face-centered cubic': (faces, 0.191, 0.575),
             'body-centered cubic': ([(0, 0, 0), (.5, .5, .5)], 0.509, 0.629),
             'cubic diamond': (faces + [tuple(q + .25 for q in f) for f in faces], 0.509, 0.629)}
    turn = Rotation.from_euler('xyz', (17, 31, 52), degrees=True).as_matrix()
    for lattice, (cell, q4, q6) in cells.items():
        x = 50. * np.concatenate([grid + np.array(c) for c in cell]) @ turn.T
        r = B.analyze(x, lattice)
        full = r['neighbors'] == r['neighbors'].max()
        assert np.allclose(r['q4'][full], q4, atol=1e-3), lattice
        assert np.allclose(r['q6'][full], q6, atol=1e-3), lattice
        assert np.allclose(np.abs(r['s4'][full]), q4, atol=1e-3), lattice
        assert np.allclose(np.abs(r['s6'][full]), q6, atol=1e-3), lattice
        assert (r['domain'] == 1).all() and r['match'].min() > 0.99, lattice
        assert B.misorientation(turn, r['domains'][0]['turn']) < 0.1, lattice
    m = B.axis_map(r['directions'], lattice)
    i, j = np.unravel_index(m.argmax(), m.shape)
    t, f = np.radians(2 * i), np.radians(2 * j - 180)
    axis = np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)])
    assert np.abs(axis @ turn).max() > np.cos(np.radians(3)), 'the map points elsewhere'
    _, gold, grains = lattice_volumes()
    for tolerance in (4, 8, 12, 16):
        found = B.analyze(gold, tolerance=tolerance)['domain']
        right = max((found == grains + 1).mean(), (found == 2 - grains).mean())
        assert right > 0.98, (tolerance, right)
    rng = np.random.default_rng(0)
    r = B.analyze(1000 * rng.random((8000, 3)))
    assert not r['domains'] and (r['match'] == 0).all(), 'domains in disorder'

    maps, gold, grains = lattice_volumes()
    numbered = run('SeparateParticles', maps)
    script = load_script('BondOrder')
    spec = json.loads((OPERATORS / 'BondOrder.json').read_text('utf-8'))
    values = {p['name']: p['default'] for p in spec['parameters'] if 'default' in p}
    with tempfile.TemporaryDirectory() as tmp:
        first, second = str(Path(tmp) / 'a.csv'), str(Path(tmp) / 'b.csv')
        run('SeparateParticles', maps, table_file=first)
        results = []
        for data, extra in ((numbered, dict(table_file=second)), (maps, dict(positions_file=first))):
            node = script.BondOrder()
            node._execution_context = ExecutionContext()
            out = node.transform({'volume': data}, **{**values, **extra})
            assert set(out) == {'volume', 'particles'}
            assert set(data.scalars_names) < set(out['volume'].scalars_names)
            here = out['volume'].scalars('Crystal domain')[tuple(np.round(gold).astype(int).T)]
            right = max((here == grains + 1).mean(), (here == 2 - grains).mean())
            print('  domains right for %.3f of the particles' % right)
            assert right > 0.95
            results.append(here)
        a, b = (np.genfromtxt(q, delimiter=',', names=True) for q in (first, second))
        off = np.sqrt(sum((a[c] - b[c])**2 for c in 'xyz'))
        print('  particles are those of 4.4: %d, at most %.3f nm away' % (len(a), off.max()))
        assert (a['number'] == b['number']).all() and off.max() < 1e-3
    node._execution_context = CanceledAfter(1)
    assert node.transform({'volume': numbered}, **values) is None, 'cancel'
    try:
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / 'wrong.csv'
            wrong.write_text('a,b\n1,2\n3,4\n')
            run('BondOrder', maps, positions_file=str(wrong))
        raise AssertionError('a table without positions was accepted')
    except ValueError as exc:
        assert 'x, y and z' in str(exc)


def check_public_tomviz():
    """The generated operators must need nothing that Tomviz 3.1.1 does not have."""
    import setup_operators
    for path in ours():
        spec = json.loads(path.read_text(encoding='utf-8'))
        assert not {'widget', 'preview'} & set(spec), path.name
        env = spec.get('tomviz_pipeline_env')
        assert env is None or Path(env).is_dir(), path.name
        if os.name == 'nt' and env:
            assert (Path(env) / 'Lib/site-packages/tomviz_dll_path.pth').is_file(), env
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, setup_operators.__file__, '--no-envs', '--out', tmp],
                       check=True, capture_output=True)
        plain = [json.loads(p.read_text(encoding='utf-8')) for p in Path(tmp).glob('*.json')]
        assert len(plain) == 19 and not any('tomviz_pipeline_env' in d for d in plain)


def check_clean_and_matching():
    """Brightness steps, a phase background and wrong positions must be taken out again."""
    angles = np.arange(-90., 90., 3.)
    truth = tilt_series(jitter=0, angles=angles).active_scalars
    rng = np.random.default_rng(1)
    steps = np.where(np.abs(angles) < 45, 1.0, 1.3)
    x = np.arange(truth.shape[1])[None, :, None]
    data = Dataset({'Au_L': np.asfortranarray(truth * steps),
                    'Phase': np.asfortranarray(truth + 0.5 + 0.01 * x)}, 'Au_L')
    data.tilt_angles, data.spacing = angles, (10., 10., 3.)
    clean = run('CleanTiltSeries', data, smooth_along=2.)
    total = clean.scalars('Au_L').sum((0, 1))
    assert total.std() / total.mean() < 0.02, total
    inside = truth > 0.2 * truth.max()
    ratio = clean.scalars('Phase')[inside] / truth[inside]
    print('  phase after flattening: %.2f of the truth, %.2f of the air level left'
          % (np.median(ratio), clean.scalars('Phase')[:, :4].max()))
    assert abs(np.median(ratio) - 1) < 0.1 and clean.scalars('Phase')[:, :4].max() < 0.05

    moved = np.stack([shift(f, rng.normal(0, 1.2, 2), order=1)
                      for f in truth.transpose(2, 0, 1)]).transpose(1, 2, 0)
    data = Dataset({'a': np.asfortranarray(moved), 'copy': np.asfortranarray(moved)}, 'a')
    data.tilt_angles, data.spacing = angles, (10., 10., 3.)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        out = run('ProjectionMatching', data, rounds=6, tilt_range=2.)
    before, after = (float(v) for v in re.search(r'misfit (\d+\.\d+) -> (\d+\.\d+)',
                                                 log.getvalue()).groups())
    print('  projection matching: misfit %.3f -> %.3f' % (before, after))
    assert after < 0.5 * before and np.allclose(out.scalars('copy'), out.scalars('a'))
    assert run('ProjectionMatching', data, CanceledAfter(5)) is None, 'cancel'

    fast = run('ReconstructTiltedTV', tilt_series(jitter=0), algorithm=2, manual_axis=True,
               rotation_center=31.5)
    slow = run('ReconstructTiltedTV', tilt_series(jitter=0), manual_axis=True,
               rotation_center=31.5)
    same = np.corrcoef(fast.active_scalars.ravel(), slow.active_scalars.ravel())[0, 1]
    print('  accelerated SIRT against SART: correlation %.3f' % same)
    assert same > 0.95


def check_self_absorption():
    """A map weakened by a known absorption must come back, with the side and strength."""
    import self_absorption as A
    angles = np.arange(-90., 90., 4.)
    z, y, x = np.mgrid[:12, :48, :48] - np.array([5.5, 23.5, 23.5])[:, None, None, None]
    volume = ((y / 14) ** 2 + (x / 9) ** 2 < 1).astype(np.float32)
    gold = A.escape(volume, angles, [0.0])          # only to check that nothing is lost
    assert np.allclose(gold, 1)
    from gpu_projector import GpuTiltedAxisProjector
    import cupy as cp
    gold = GpuTiltedAxisProjector((12, 48), angles).forward(cp.asarray(volume)).get()
    unit = np.percentile(gold, 99)
    for side, choice in ((1, 1), (-1, 2)):
        weak = 0.1 * gold * A.escape(volume, angles, [0.8 / unit], side)[0]
        data = Dataset({n: np.asfortranarray(v.transpose(1, 2, 0))
                        for n, v in (('Au_L', gold), ('Ag_L', weak))}, 'Ag_L')
        data.tilt_angles, data.spacing = angles, (10., 10., 4.)
        out = run('SelfAbsorption', data).scalars('Ag_L').transpose(2, 0, 1)
        use = gold > 0.3 * unit
        old, new = (float(np.abs(v[use] / (0.1 * gold[use]) - 1).mean()) for v in (weak, out))
        print('  self-absorption, side %+d: error %.1f%% -> %.1f%%' % (side, 100 * old, 100 * new))
        assert new < 0.35 * old, (old, new)


def check_tiff_inputs():
    """A TIFF has one array called "Tiff Scalars", no scan IDs, and angles only if added."""
    def tiff(array, angles=None):
        d = Dataset({'Tiff Scalars': np.asfortranarray(array)}, 'Tiff Scalars')
        d.spacing = (1., 1., 1.)
        if angles is not None:
            d.tilt_angles = angles
        return d

    _, _, inputs = fusion_inputs()
    maps = inputs['volume']
    name = next(n for n in maps.scalars_names if '_' in n)
    probe = inputs['probe']
    amplitude = next(n for n in probe.scalars_names if 'ampl' in n.lower())
    phase = next(n for n in inputs['phase'].scalars_names if 'phase' in n.lower())
    n = min(maps.active_scalars.shape[2], inputs['phase'].scalars(phase).shape[2])
    maps = maps.scalars(name)[:, :, :n]
    frames = np.repeat(probe.scalars(amplitude)[:, :, :1], n + 3, axis=2)
    out = _node('ProbeDeconvolution', {'volume': tiff(maps), 'probe': tiff(frames)},
                probe_pixel_size=0.5, iterations=3)
    assert out.active_scalars.shape == maps.shape
    image = inputs['phase'].scalars(phase)[:, :, :n]
    two = dict(volume=tiff(maps), phase=tiff(image), probe=tiff(frames))
    out = _node('FuseModalities', two, all_scanned=True, iterations=3, measured_probe=False)
    assert 'Phase_on_maps' in out.scalars_names
    series = tilt_series()
    em = {k: tiff(series.active_scalars, series.tilt_angles) for k in ('volume', 'haadf')}
    out = _node('FuseTomographyHAADF', em, iterations=3)
    assert np.isfinite(out.active_scalars).all()
    fused = tiff(series.active_scalars, series.tilt_angles)          # as FuseModalities leaves it
    fused.set_scalars('Phase_on_maps', np.asfortranarray(series.active_scalars.copy()))
    out = _node('FuseTomography', {'volume': fused}, iterations=3)
    assert 'Tiff Scalars' in out.scalars_names and np.isfinite(out.active_scalars).all()
    try:
        run('FindRotationCenter', tiff(series.active_scalars))
        raise AssertionError('no angles, no error')
    except ValueError as e:
        assert 'Set Tilt Angles' in str(e), e


def overlap_volumes(size=72):
    """Strong metal blocks, and weak maps that are a copy, partly a copy, or clean. The phase
    has half the voxel size, shows metal, layer and body, and is moved by a known amount."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(3)
    z, y, x = np.mgrid[:2 * size, :2 * size, :2 * size] / 2.          # fine grid, in coarse voxels
    metal = np.zeros(z.shape, bool)
    for a, b, c in ((16, 26, 24), (16, 26, 48), (46, 26, 24), (46, 26, 48)):
        metal |= (abs(z - a) < 9) & (abs(y - b) < 7) & (abs(x - c) < 8)
    body = (abs(y - 36) < 22) & (abs(x - 36) < 22) & (abs(z - 34) < 30)
    layer = (abs(y - 44) < 2.5) & (abs(x - 36) < 18) & (abs(z - 34) < 22)
    coat = body & (y > 52)

    def coarse(v, blur=1.):
        v = v.astype(np.float32).reshape(size, 2, size, 2, size, 2).mean((1, 3, 5))
        return gaussian_filter(v, blur)
    strong = 1000 * coarse(metal)
    clean = {'Cu_K': strong, 'Co_K': .01 * strong, 'Ti_K': .02 * strong + 40 * coarse(layer),
             'P_K': .001 * strong + 30 * coarse(coat)}
    maps = Dataset({n: np.asfortranarray((v + rng.normal(0, .02 * v.max(), v.shape))
                                         .astype(np.float32)) for n, v in clean.items()}, 'Cu_K')
    maps.spacing = (20., 20., 20.)
    phase = gaussian_filter((.12 * body + .88 * metal + .3 * layer).astype(np.float32), .8)
    phase = np.roll(phase, (0, 3, -2), (0, 1, 2)) + rng.normal(0, .02, phase.shape)
    fine = Dataset({'Phase': np.asfortranarray(phase.astype(np.float32))}, 'Phase')
    fine.spacing = (10., 10., 10.)
    truth = [np.roll(m, (0, 3, -2), (0, 1, 2)) for m in (metal, layer & ~metal, coat & ~metal)]
    return maps, fine, truth


def check_element_overlap():
    maps, phase, (metal, layer, coat) = overlap_volumes()
    dice = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / 'overlap.csv'
        out = _node('ElementOverlap', {'volume': maps}, table_file=str(table))
        rows = {r.split(',')[0]: r for r in table.read_text().splitlines()}
    assert 'only a copy' in rows['Co_K'] and 'partly' in rows['Ti_K'], rows
    assert 'its own' in rows['P_K'], rows
    for name, share in (('Co_K', .01), ('Ti_K', .02), ('P_K', .001)):
        measured = float(rows[name].split(',')[-1])
        print('  %s: share %.4f, truth %.4f' % (name, measured, share))
        assert abs(measured - share) < .0005
    # The copy is left out, and nothing is labeled inside the strong element.
    assert 'Co_K own signal' not in out.scalars_names and out.active_name == 'Own signal (1 Ti_K, 2 P_K)'
    solid = maps.scalars('Cu_K') > 500
    wrong = (out.active_scalars > 0) & solid
    print('  labeled inside the strong element: %.3f%%' % (100 * wrong.sum() / solid.sum()))
    assert wrong.sum() < .005 * solid.sum()
    kept = _node('ElementOverlap', {'volume': maps}, keep_copies=True, shares='Ti_K = 0.03')
    assert 'Co_K own signal' in kept.scalars_names
    # Several strong elements at once: the shares are solved together.
    two = Dataset(dict(A=maps.scalars('Cu_K'), B=np.asfortranarray(25 * maps.scalars('P_K')),
                       C=np.asfortranarray(.02 * maps.scalars('Cu_K') + maps.scalars('P_K'))), 'A')
    two.spacing = maps.spacing
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        _node('ElementOverlap', {'volume': two}, strong='A, B', elements='C')
    assert '0.02 of A' in text.getvalue() and '0.04 of B' in text.getvalue(), text.getvalue()

    rules = dict(others='Ti_K own signal: 0.4; P_K own signal: 0.4', smallest=60., field=1.5)
    made = _node('MaterialsFromXRFAndPhase', {'volume': out, 'phase': phase}, **rules)
    label = made.active_scalars
    scores = [dice(label == i, m) for i, m in enumerate((metal, layer, coat), 1)]
    print('  materials against the truth: metal %.2f, layer %.2f, coating %.2f; %d pieces'
          % (*scores, made.scalars('Piece number').max()))
    assert scores[0] > .95 and min(scores[1:]) > .8 and made.scalars('Piece number').max() == 4
    assert tuple(made.spacing) == (10., 10., 10.) and made.active_name == 'Material (1 Cu_K, 2 Ti_K, 3 P_K)'
    unaligned = _node('MaterialsFromXRFAndPhase', {'volume': out, 'phase': phase}, align=False, **rules)
    assert dice(unaligned.active_scalars == 1, metal) < scores[0]
    for name, inputs, values in (('ElementOverlap', {'volume': maps}, dict(strong='Au_L')),
                                 ('MaterialsFromXRFAndPhase', {'volume': out, 'phase': phase},
                                  dict(others='Fe_K: 0.3')),
                                 ('MaterialsFromXRFAndPhase', {'volume': out, 'phase': phase},
                                  dict(others='Ti_K own signal'))):
        try:
            _node(name, inputs, **values)
        except ValueError as error:
            print('  refused:', str(error)[:90])
        else:
            raise AssertionError('accepted ' + str(values))


def check_setup_folder():
    """Operators go to the folder that Tomviz reads, and nothing there is lost."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'tomviz'
        folder.mkdir()
        (folder / 'mine.py').write_text('mine', encoding='utf-8')
        (folder / 'transpose.py').write_text('edited', encoding='utf-8')
        env = dict(os.environ, TOMVIZ_USER_DIRECTORY=str(folder))
        for _ in range(2):                      # the second run changes nothing
            subprocess.run([sys.executable, str(REPO / 'setup_operators.py')], env=env,
                           check=True, capture_output=True)
        assert (folder / 'mine.py').read_text(encoding='utf-8') == 'mine'
        assert [p.name for p in (folder / 'replaced').iterdir()] == ['transpose.py']
        assert (folder / 'replaced/transpose.py').read_text(encoding='utf-8') == 'edited'
        assert (folder / 'transpose.py').read_text(encoding='utf-8') != 'edited'
        # An operator of ours without its environment is left out, unless it was set up by hand.
        (folder / 'sam3v0.json').write_text(json.dumps({'tomviz_pipeline_env': tmp}), encoding='utf-8')
        (folder / 'BondOrder.json').write_text('{}', encoding='utf-8')
        subprocess.run([sys.executable, str(REPO / 'setup_operators.py'), '--no-envs'], env=env,
                       check=True, capture_output=True)
        assert json.loads((folder / 'sam3v0.json').read_text(encoding='utf-8')) == {'tomviz_pipeline_env': tmp}
        assert not (folder / 'BondOrder.json').exists() and (folder / 'replaced/BondOrder.json').exists()


def check_docs():
    """The operator reference must describe the operators as they are now."""
    done = subprocess.run([sys.executable, str(REPO / 'make_docs.py'), '--check'],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def check_assistant():
    """The assistant must get the data and the question, and its program must run steps."""
    module = load_script('OpenAssistant')
    opened = []
    module.open_terminal = lambda command, folder: opened.append((command, folder))
    data = tilt_series()
    with tempfile.TemporaryDirectory() as tmp:
        node = module.OpenAssistant()
        node._execution_context = ExecutionContext()
        values = dict(code_dir=str(REPO / 'tomo_recon'), work_dir=tmp,
                      question='Where is the "axis" & why?')
        out = node.transform({'volume': data}, claude_file=sys.executable, **values)['volume']
        assert np.array_equal(out.active_scalars, data.active_scalars)
        folder, = Path(tmp).iterdir()
        assert values['question'] in (folder / 'request.md').read_text(encoding='utf-8')
        (command, where), = opened
        assert command[0] == sys.executable and folder.as_posix() in command[-1]
        assert Path(where) == REPO
        steps = Path(tmp) / 'steps.json'
        steps.write_text(json.dumps([{'file': str(folder / 'data.emd')}, {
            'operator': 'ReconstructTiltedTV',
            'parameters': dict(manual_axis=True, rotation_center=31.5, n_iter=3)}]))
        tool = [sys.executable, str(REPO / '.claude/skills/tomography/tomo.py')]
        done = subprocess.run(tool + ['run', str(steps), str(Path(tmp) / 'out')],
                              capture_output=True, text=True)
        assert done.returncode == 0 and list((Path(tmp) / 'out').glob('*.emd')), done.stderr
        done = subprocess.run(tool + ['inspect', str(folder / 'data.emd')],
                              capture_output=True, text=True)
        assert 'tilt series' in done.stdout, done.stderr


def check_tester_window():
    """Run one operator over two values in the tester window, without showing it."""
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import operator_tester
    operator_tester.register_builtins()
    app = operator_tester.W.QApplication.instance() or operator_tester.W.QApplication([])
    window = operator_tester.Tester(OPERATORS)
    window.set_data(tilt_series(), 'test')
    window.operator_box.setCurrentIndex(
        window.operator_box.findData(str(OPERATORS / 'ReconstructRESIRE.json')))
    window.form.set_values(dict(manual_axis=True, rotation_center=31.5))
    window.partial.setChecked(True)
    window.ranges[0].setValue(16)
    window.sweep.setChecked(True)
    window.sweep_name.setCurrentIndex(window.sweep_name.findData('n_iter'))
    window.sweep_values.setText('2, 4')
    window.start()
    end = time.time() + 120
    while window.thread is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert [r.status for r in window.runs] == ['done', 'done'], [r.log for r in window.runs]
    assert all(r.data.active_scalars.shape == (32, 64, 64) for r in window.runs)


def main():
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        transforms = str(Path(tmp) / 'transforms.npy')
        axis = str(Path(tmp) / 'rotation_axis.json')
        cases = [
            ('NormalizeProjections', dict(edge_rows=2)),
            ('NormalizeFrameSums', {}),
            ('MLLStageFix', dict(angle_shift=-0.16, scaling_Z=1.02)),
            ('SinogramMetrics', {}),
            ('AlignCoMCrossCorrelation', {}),
            ('AlignTomographyStack', dict(save_transforms=transforms)),
            ('ResampleSavedTransforms', dict(transforms_file=transforms)),
            ('FindRotationCenter', {}),
            ('FindRotationAxis', dict(output_dir=tmp)),
            ('GenfireAngularRefinement', dict(axis_file=axis)),
            ('ReconstructTiltedTV', dict(axis_file=axis, save_every=10, save_dir=tmp)),
            ('ReconstructRESIRE', dict(axis_file=axis, n_iter=20, save_every=10, save_dir=tmp)),
            ('transpose', dict(axes='[1,0,2]')),
            ('tomobar_slab2', dict(slice_index=24, save_every=5, save_dir=tmp)),
            ('ReconstructToMoBAR', dict(axis_file=axis, save_every=10, save_dir=tmp)),
        ]
        for name, overrides in cases:
            print('\n=====', name, flush=True)
            try:
                data = tilt_series()
                result = run(name, data, **overrides)
                out = result.active_scalars
                if name in ALL_CHANNELS:
                    assert np.allclose(result.scalars('copy'), out), 'channels differ'
                assert np.isfinite(out).all(), 'output has nonfinite values'
                print('PASS', name, out.shape)
            except Exception:
                traceback.print_exc(file=sys.stdout)
                failed.append(name)
                continue
            if 'save_every' in overrides:
                files = list(Path(tmp).glob(name + '_*/iteration_*.tif'))
                print('PASS' if files else 'FAIL', 'saved', len(files), 'files', flush=True)
                if not files:
                    failed.append('saving from ' + name)

        cancelable = ('AlignCoMCrossCorrelation', 'AlignTomographyStack',
                      'ResampleSavedTransforms', 'GenfireAngularRefinement',
                      'FindRotationCenter', 'FindRotationAxis',
                      'ReconstructTiltedTV', 'ReconstructRESIRE', 'tomobar_slab2',
                      'ReconstructToMoBAR')
        for name in cancelable:
            data = tilt_series()
            before = data.active_scalars.copy()
            out = run(name, data, CanceledAfter(5), **dict(cases)[name])
            # v2 operators return nothing; v1 operators must leave the data as it was.
            stopped = out is None or np.array_equal(out.active_scalars, before)
            print('PASS' if stopped else 'FAIL', 'cancel', name, flush=True)
            if not stopped:
                failed.append('cancel ' + name)
    for check in (check_gpu_projector, check_as_wide_as_angles, check_nonfinite_pixels,
                  check_voxel_spacing, check_stage_scale, check_tomobar_methods,
                  check_rotation_axis_along_y, check_transforms_of_other_size,
                  check_transpose, check_counts_stay_positive,
                  check_sam_checkpoint, check_array_names,
                  check_scan_ids,
                  check_probe_deconvolution, check_fusion, check_fusion_haadf,
                  check_inpainting, check_clean_and_matching, check_self_absorption,
                  check_inputs_link, check_every_channel, check_axis_in_the_middle, check_resolution, check_power_spectrum, check_no_lattice, check_segmentation, check_bond_order, check_element_overlap, check_tiff_inputs, check_public_tomviz, check_setup_folder, check_docs, check_assistant,
                  check_tester_window):
        try:
            check()
            print('PASS', check.__name__, flush=True)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            failed.append(check.__name__)
    print('\nFAILED: ' + ', '.join(failed) if failed else '\nALL PASSED')
    return bool(failed)


if __name__ == '__main__':
    special = {'diffusion': check_diffusion, 'dolce': check_dolce, 'segment': check_fast_segmentation,
               'paint': check_paint_window, 'overlap': check_element_overlap}
    if len(sys.argv) == 2 and sys.argv[1] in special:
        sys.path.insert(0, str(REPO / 'tomo_recon'))
        special[sys.argv[1]]()
        sys.exit(print('PASS', sys.argv[1]))
    sys.exit(main())
