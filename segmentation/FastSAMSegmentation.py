"""Outline separate objects with FastSAM along three directions, and number them in 3D.
See tomo_recon/fast_segmentation.py."""
import os
import sys

import numpy as np
import tomviz.nodes

MODELS = ('FastSAM-x.pt', 'FastSAM-s.pt')
_loaded = {}


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


def _model(G, folder, choice):
    path = os.path.join((folder or '').strip(), MODELS[int(choice)])
    if path not in _loaded:
        _loaded[path] = G.load_fastsam(path)
    return _loaded[path]


def _votes(G, picture, p, planes=3, **more):
    size = p['size']
    return G.fastsam_votes(
        G.gauss(picture, float(p['smoothing']) * size).clamp(0, 1),
        _model(G, p['fastsam_weights'], p['model']), size, p['largest'],
        float(p['confidence']), contrast=float(p['contrast']), planes=planes, **more)


class FastSAMSegmentation(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        T, G = _load(code_dir, 'operator_tools', 'fast_segmentation')

        def check():
            if self.canceled:
                raise T.Canceled
        self.progress.maximum = 100

        def progress(share):
            self.progress.value = int(90 * share)
        data = inputs['volume']
        try:
            volume, p['size'], p['largest'] = G.prepare(data, p['object_size'], p['largest_size'])
            t, _ = G.normalized(volume, bool(p['dark_objects']))
            votes, cuts = _votes(G, t, p, check=check, progress=progress)
            votes, cuts = votes.cpu().numpy(), cuts.cpu().numpy()
            labels, volumes = G.number_objects(votes >= int(p['views']), p['size'],
                                               bool(p['split']), t, cuts, float(p['smallest']),
                                               check)
        except T.Canceled:
            print('FastSAMSegmentation: canceled')
            return None
        G.report('FastSAMSegmentation', data, volumes)
        out = data.empty_copy()
        out.set_scalars('Object number', np.asfortranarray(labels.astype(np.float32)))
        out.set_scalars('FastSAM views', np.asfortranarray(votes.astype(np.float32)))
        out.set_scalars(data.active_name, np.asfortranarray(data.active_scalars))
        out.active_name = 'Object number'
        return {'volume': out}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    G, = _load(p.get('code_dir'), 'fast_segmentation')
    data = inputs['volume']
    volume, p['size'], p['largest'] = G.prepare(data, p['object_size'], p['largest_size'])
    t, _ = G.normalized(volume, bool(p['dark_objects']))
    k = G.pick(int(controls.get('slice', -1)), volume.shape[2])
    picture = t[:, :, k:k + 1].movedim(2, 0)
    flat = picture[0].clamp(0, 1).cpu().numpy()
    show(flat, 'Slice %d' % k, reference=True)

    def add(label, **change):
        check()
        found, _ = _votes(G, picture, {**p, **change}, planes=1, outlines=True)
        found = found[0].cpu().numpy()
        show(G.outlined(flat, found), label, facts='%d outlines' % len(np.unique(found[found > 0])),
             parameters={n: v for n, v in change.items() if n != 'size'})
    if action == 'confidences':
        for c in (0.05, 0.1, 0.2, 0.35, 0.5):
            add('Confidence %g' % c, confidence=c)
    elif action == 'sizes':
        for f in (0.5, 0.75, 1.0, 1.5, 2.0):
            size = round(float(p['object_size']) * f, 2)
            add('Object size %g' % size, object_size=size, size=p['size'] * f)
    elif action == 'models':
        for m, name in enumerate(('Large model', 'Small, faster model')):
            add(name, model=m)
    else:
        add('Current settings')
    return {'message': 'White lines are the outlines in this one direction. The run also outlines '
                       'the two other directions and keeps what enough of them agree on.'}
