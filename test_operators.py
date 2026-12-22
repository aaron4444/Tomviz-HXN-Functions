"""Smoke test: run the generated operators on a small synthetic tilt series.

Run setup_operators.py first, then use the ToMoBAR env's Python, from envs/tomobar:
    pixi run python ../../test_operators.py
It shows that each operator loads and runs with default parameters and returns
finite data. It does not judge alignment or reconstruction quality.
"""
import importlib.util
import json
import sys
import tempfile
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


def tilt_series(size=64, rows=48, jitter=1.0):
    """(x, y, tilt) projections of a few blobs, with random frame shifts."""
    z, y, x = np.mgrid[:rows, :size, :size].astype(np.float32)
    volume = np.zeros((rows, size, size), np.float32)
    for cz, cy, cx, r in ((16, 24, 38, 6), (30, 40, 28, 5), (24, 30, 24, 4)):
        volume += np.exp(-((z - cz)**2 + (y - cy)**2 + (x - cx)**2) / (r * r))
    angles = np.arange(-90., 91., 3.)
    rng = np.random.default_rng(0)
    frames = [shift(rotate(volume, a, axes=(1, 2), reshape=False, order=1).sum(1),
                    rng.normal(0, jitter, 2), order=1) for a in angles]
    series = np.asfortranarray(np.stack(frames).transpose(2, 1, 0))
    # 'copy' must stay identical to the active channel through every alignment.
    data = Dataset({'intensity': series, 'copy': series.copy(order='F')}, 'intensity')
    data.tilt_angles = angles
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
                if name == 'tomobar_slab2':  # wants the rotation axis along array x
                    data = run('transpose', data, axes='[1,0,2]')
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
    print('\nFAILED: ' + ', '.join(failed) if failed else '\nALL PASSED')
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
