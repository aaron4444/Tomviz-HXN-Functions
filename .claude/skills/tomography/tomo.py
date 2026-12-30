"""Look at tomography files and run this repository's operators without the Tomviz window.

python tomo.py operators [NAME]
python tomo.py inspect FILE [--png OUT.png]
python tomo.py run STEPS.json OUT_FOLDER [--save FILE.tvsm]
python tomo.py stage FILE [ARRAY]
python tomo.py compare A.emd B.emd
python tomo.py resolution HALF_A.emd HALF_B.emd
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from setup_operators import tomviz_folder  # noqa: E402

OPERATORS = tomviz_folder()


def specs():
    if not OPERATORS.is_dir():
        sys.exit('Run setup_operators.py first: %s is missing' % OPERATORS)
    out = {}
    for path in OPERATORS.glob('*.json'):
        out[path.stem] = json.loads(path.read_text(encoding='utf-8'))
    return dict(sorted(out.items(), key=lambda q: q[1].get('label', q[0])))


def operators(name=None):
    found = specs()
    if name is None:
        for key, d in found.items():
            print('%-26s %s' % (key, d.get('label', '')))
        return
    if name not in found:
        sys.exit('No operator %s. They are: %s' % (name, ', '.join(found)))
    d = found[name]
    print('%s\n%s' % (d.get('label'), d.get('description', '')))
    print('inputs: %s' % ', '.join(p['name'] for p in d.get('inputs', [{'name': 'volume'}])))
    for p in d['parameters']:
        choices = ''
        if 'options' in p:
            choices = ' {%s}' % ', '.join('%s: %s' % (v, k) for o in p['options']
                                          for k, v in o.items())
        print('  %s = %r%s\n      %s. %s' % (p['name'], p.get('default'), choices,
                                             p.get('label', ''), p.get('description', '')))


def load(path):
    from operator_tester import load_dataset
    return load_dataset(Path(path))


def axis_direction(d, first, last):
    """Frames 180 degrees apart are mirror images across the rotation axis, apart from a shift."""
    def match(x, y):
        x, y = ((v - v.mean()) / (v.std() + 1e-30) for v in (x, y))
        c = np.fft.irfft2(np.fft.rfft2(x) * np.fft.rfft2(y).conj(), x.shape)
        return c.max() / x.size
    votes = []
    for name in d.scalars_names:
        x, y = (np.nan_to_num(np.asarray(d.scalars(name)[:, :, i], np.float32))
                for i in (first, last))
        votes.append((match(x, y[:, ::-1]), match(x, y[::-1]), name))
    along_x, along_y, name = max(votes, key=lambda v: abs(v[0] - v[1]))
    text = ('first against last tilt (%s): match %.2f if the axis is along array x, %.2f if along y. '
            % (name, along_x, along_y))
    if abs(along_x - along_y) < 0.1:
        return text + 'Unclear: compare the two frames by eye'
    return text + 'Probably along array %s; check by eye' % ('x' if along_x > along_y else 'y')


def inspect(path, png=None):
    d = load(path)
    print('%s: %s, voxels %s' % (Path(path).name, d.active_scalars.shape, d.spacing))
    angles = d.tilt_angles
    for name in d.scalars_names:
        v = np.asarray(d.scalars(name), np.float32)
        bad = (~np.isfinite(v)).sum()
        v = np.nan_to_num(v)
        print('  %-14s from %.4g to %.4g, mean %.4g%s%s' % (
            name, v.min(), v.max(), v.mean(), ', %d invalid values' % bad if bad else '',
            '  (active)' if name == d.active_name else ''))
    a = np.nan_to_num(np.asarray(d.active_scalars, np.float32))
    if angles is not None and len(angles) == a.shape[2]:
        angles = np.asarray(angles, float)
        total = a.sum((0, 1))
        print('  tilt series: %d tilts, %g to %g degrees, largest gap %g' % (
            len(angles), angles.min(), angles.max(), np.diff(np.sort(angles)).max()))
        odd = np.abs(total / np.median(total) - 1) > 0.4
        if odd.any():
            print('  unusual total signal at: %s' % ', '.join('%g' % q for q in angles[odd]))
        first, last = angles.argmin(), angles.argmax()
        if angles[last] - angles[first] > 170:
            print('  ' + axis_direction(d, first, last))
        views = [a[:, :, i] for i in (first, a.shape[2] // 2, last)]
    else:
        views = [a[a.shape[0] // 2], a[:, a.shape[1] // 2], a[:, :, a.shape[2] // 2]]
    if png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(18, 6), layout='constrained')
        for q, v in zip(ax, views):
            q.imshow(v, cmap='gray', vmax=np.percentile(v, 99.7))
        fig.suptitle('%s, %s' % (Path(path).name, d.active_name))
        fig.savefig(png, dpi=70)
        print('  picture:', png)


def build(steps):
    """Tomviz pipeline (.tvsm content) from a list of steps."""
    found, nodes, links, ids = specs(), [], [], {}
    for number, step in enumerate(steps, 1):
        name = step.get('id', str(number))
        if name in ids:
            raise ValueError('Two steps have the id %s' % name)
        ids[name] = number
        if 'file' in step:
            path = Path(step['file'])
            if not path.is_file():
                raise ValueError('No such file: %s' % path)
            nodes.append({'id': number, 'type': 'source.reader', 'label': path.name,
                          'fileNames': [str(path)]})
            continue
        key = step['operator']
        if key not in found:
            raise ValueError('No operator %s' % key)
        d = found[key]
        values = {p['name']: p['default'] for p in d['parameters'] if 'default' in p}
        given = step.get('parameters', {})
        unknown = set(given) - {p['name'] for p in d['parameters']}
        if unknown:
            raise ValueError('%s has no parameter %s' % (key, ', '.join(sorted(unknown))))
        values.update(given)
        nodes.append({'id': number, 'type': 'transform.python', 'label': d.get('label', key),
                      'description': (OPERATORS / (key + '.json')).read_text(encoding='utf-8'),
                      'script': (OPERATORS / (key + '.py')).read_text(encoding='utf-8'),
                      'arguments': values})
        ports = [p['name'] for p in d.get('inputs') or [{'name': 'volume'}]]
        source = step.get('from', steps[number - 2].get('id', str(number - 1)))
        if isinstance(source, str):
            source = {ports[0]: source}
        if set(source) != set(ports):
            raise ValueError('%s needs the inputs %s' % (key, ', '.join(ports)))
        for port, origin in source.items():
            if ids.get(origin, number) >= number:
                raise ValueError('%s: there is no earlier step %s' % (key, origin))
            links.append({'from': {'node': ids[origin], 'port': 'volume'},
                          'to': {'node': number, 'port': port}})
    return {'schemaVersion': 2, 'pipeline': {'nextNodeId': len(nodes) + 1, 'nodes': nodes,
                                            'links': links}}


def run(steps_file, folder, save=None):
    state = build(json.loads(Path(steps_file).read_text(encoding='utf-8')))
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(save).resolve() if save else folder / 'pipeline.tvsm'
    path.write_text(json.dumps(state, indent=1), encoding='utf-8')
    # Like the tomviz-pipeline program, but with the messages of the operators.
    code = ('from tomviz_pipeline import cli; cli._configure_logging(); '
            'cli.logger.setLevel("DEBUG"); cli.main()')
    failed = False
    with open(folder / 'log.txt', 'w', encoding='utf-8') as log:
        process = subprocess.Popen(
            [sys.executable, '-W', 'ignore', '-c', code, '-s', str(path), '-o', str(folder)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
            env=dict(os.environ, PYTHONIOENCODING='utf-8'))
        for line in process.stdout:
            log.write(line)
            print(line, end='', flush=True)
            failed |= '] ERROR: ' in line
    print('pipeline:', path)
    print('messages:', folder / 'log.txt')
    for f in sorted(folder.glob('*.emd')):
        print('result:', f)
    if process.wait() or failed:
        print('FAILED. The reason is above')
        return 1
    return 0


def stage(path, array=None):
    """The two values that 2.2 MLL Stage Scaling Fix needs, fitted to this tilt series."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('MLLStageFix',
                                                  REPO / 'alignment' / 'MLLStageFix.py')
    data = load(path)
    from tomviz_pipeline._compat import install_script_module_aliases
    install_script_module_aliases()
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if array:
        data.active_name = array
    found = module.scan_stage_parameters(data)
    print('array %s: angle_shift %.3f, scaling_Z %.4f (scaling_X 1)' % (
        data.active_name, found['best_angle_shift'], found['best_scaling_Z']))


def compare(a, b):
    a, b = load(a), load(b)
    for name in a.scalars_names:
        if name not in b.scalars_names:
            continue
        x, y = (np.nan_to_num(np.asarray(d.scalars(name), np.float32)) for d in (a, b))
        if x.shape != y.shape:
            print('  %s: different sizes %s, %s' % (name, x.shape, y.shape))
            continue
        print('  %-14s correlation %.4f, difference %.2f %%' % (
            name, np.corrcoef(x.ravel(), y.ravel())[0, 1],
            100 * np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-30)))


def resolution(a, b):
    a, b = load(a), load(b)
    x, y = (np.nan_to_num(np.asarray(d.active_scalars, np.float32)) for d in (a, b))
    if x.shape != y.shape:
        sys.exit('The two volumes have different sizes')
    window = 1
    for i, n in enumerate(x.shape):
        shape = [1, 1, 1]
        shape[i] = n
        window = window * np.hanning(n).reshape(shape)
    f, g = (np.fft.rfftn((v - v.mean()) * window) for v in (x, y))
    k = np.sqrt(sum(q**2 for q in np.meshgrid(
        np.fft.fftfreq(x.shape[0], a.spacing[0]), np.fft.fftfreq(x.shape[1], a.spacing[1]),
        np.fft.rfftfreq(x.shape[2], a.spacing[2]), indexing='ij')))
    step = 1 / (min(x.shape) * max(a.spacing))
    shell = (k / step).astype(int).ravel()
    add = lambda v: np.bincount(shell, v.ravel())
    curve = add((f * g.conj()).real) / np.sqrt(add(np.abs(f)**2) * add(np.abs(g)**2) + 1e-30)
    curve = curve[:int(0.5 / max(a.spacing) / step)]
    low = np.flatnonzero(curve[1:] < 0.143)
    if len(low):
        print('  resolution %.3g (same unit as the voxels). A best case if both halves share one '
              'alignment.' % (1 / ((low[0] + 1.5) * step)))
    else:
        print('  the halves agree down to two voxels')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('operators')
    p.add_argument('name', nargs='?')
    p = sub.add_parser('inspect')
    p.add_argument('file')
    p.add_argument('--png')
    p = sub.add_parser('run')
    p.add_argument('steps')
    p.add_argument('folder')
    p.add_argument('--save')
    p = sub.add_parser('stage')
    p.add_argument('file')
    p.add_argument('array', nargs='?')
    for name in ('compare', 'resolution'):
        p = sub.add_parser(name)
        p.add_argument('a')
        p.add_argument('b')
    args = parser.parse_args()
    if args.command == 'operators':
        operators(args.name)
    elif args.command == 'inspect':
        inspect(args.file, args.png)
    elif args.command == 'run':
        sys.exit(run(args.steps, args.folder, args.save))
    elif args.command == 'stage':
        stage(args.file, args.array)
    else:
        {'compare': compare, 'resolution': resolution}[args.command](args.a, args.b)


if __name__ == '__main__':
    main()
