"""Smoke test: run the generated operators on a small synthetic tilt series.

Run setup_operators.py first, then use the ToMoBAR env's Python, from envs/tomobar:
    pixi run python ../../test_operators.py
It shows that each operator loads and runs with default parameters and returns
finite data. It does not judge alignment or reconstruction quality.
"""
import importlib.util
import json
import os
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
OPERATORS = Path(__file__).resolve().parent / 'local-operators'

# Operators that must move every channel the same way.
ALL_CHANNELS = ('AlignCoMCrossCorrelation', 'AlignTomographyStack', 'ResampleSavedTransforms',
                'GenfireAngularRefinement', 'MLLStageCorrection', 'MLLStageFix')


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
    sys.path.insert(0, str(OPERATORS.parent / 'tomo_recon'))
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
                         ('ReconstructRESIRE', dict(axis, n_iter=2)), ('tomobar_slab2', {})):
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
    for name, function, keys in (
            ('MLLStageCorrection', 'estimate_stage_scaling', ('angle_shift', 'scale_z')),
            ('MLLStageFix', 'scan_stage_parameters', ('best_angle_shift', 'best_scaling_Z'))):
        scaled = run('MLLStageFix', series(), angle_shift=0., scaling_Z=1 / 1.04)
        spec = importlib.util.spec_from_file_location(name, OPERATORS / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = getattr(module, function)(scaled)
        shift_found, scale_found = (result[k] for k in keys)
        print('  %s: angle shift %.3f deg, Z scale %.4f (true 0, 1.04)'
              % (name, shift_found, scale_found))
        assert abs(scale_found - 1.04) < 0.01 and abs(shift_found) < 0.5, name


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
            ('MLLStageCorrection', dict(angle_shift=0.5, scale_z=1.05)),
            ('transpose', dict(axes='[1,0,2]')),
            ('tomobar_slab2', dict(slice_index=24, save_every=5, save_dir=tmp)),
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
                      'MLLStageCorrection', 'FindRotationCenter', 'FindRotationAxis',
                      'ReconstructTiltedTV', 'ReconstructRESIRE', 'tomobar_slab2')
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
                  check_voxel_spacing, check_stage_scale, check_tester_window):
        try:
            check()
            print('PASS', check.__name__, flush=True)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            failed.append(check.__name__)
    print('\nFAILED: ' + ', '.join(failed) if failed else '\nALL PASSED')
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
