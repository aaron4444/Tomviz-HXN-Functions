"""Segment a volume with a random forest on 3D features, started by a threshold, by labels in
another array, or by a forest trained before. See tomo_recon/fast_segmentation.py."""
import os
import sys

import numpy as np
import tomviz.nodes

STARTS = ('Local threshold', 'One threshold', 'My own level', 'Labels in another array',
          'Saved forest')


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


def _start(G, data, t, scale, size, p, cut=None):
    """Training labels: 0 undecided, 1 background, 2 and up the object classes."""
    start = int(p['start'])
    if start == 3:
        name = (p['labels_array'] or '').strip()
        if name not in data.scalars_names or name == data.active_name:
            raise ValueError('Enter the name of the array with the labels. This data has: %s'
                             % ', '.join(n for n in data.scalars_names if n != data.active_name))
        labels = np.nan_to_num(np.asarray(data.scalars(name)))
        labels = np.round(labels if cut is None else labels[cut]).astype(np.int32)
        if bool(p['labels_are_objects']):
            return G.labels_from_objects(labels, size)
        return np.maximum(labels, 0)
    level = None
    if start == 2:
        sign = -1 if bool(p['dark_objects']) else 1
        level = (sign * float(p['level']) - scale[0]) / (scale[1] - scale[0])
    return G.starting_labels(t, size, 'local' if start == 0 else 'global',
                             float(p['factor']), level)[0].cpu().numpy()


def _forest(G, data, t, scale, size, p, check):
    if int(p['start']) == 4:
        path = (p['forest_file'] or '').strip()
        if not os.path.isfile(path):
            raise ValueError('Select the saved forest (.npz) to use')
        return G.Forest.load(path), None
    labels = _start(G, data, t, scale, size, p)
    forest, counts = G.train_forest(t, labels, size, trees=int(p['trees']), check=check)
    print('RandomForestSegmentation: trained on classes ' +
          ', '.join('%d (%d voxels)' % c for c in counts.items()))
    return forest, labels


class RandomForestSegmentation(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        T, G = _load(code_dir, 'operator_tools', 'fast_segmentation')

        def check():
            if self.canceled:
                raise T.Canceled
        self.progress.maximum = 100

        def progress(share):
            self.progress.value = int(20 + 60 * share)
        data = inputs['volume']
        try:
            volume, size, _ = G.prepare(data, p['object_size'])
            t, scale = G.normalized(volume, bool(p['dark_objects']))
            forest, _ = _forest(G, data, t, scale, size, p, check)
            share = G.apply_forest(forest, t, size, check, progress)
            classes = forest.classes[share.argmax(0)]
            wanted = int(p['object_class']) or int(forest.classes[-1])
            if wanted not in forest.classes:
                raise ValueError('There is no class %d, only %s' % (wanted, forest.classes.tolist()))
            sure = share[list(forest.classes).index(wanted)]
            labels, volumes = G.number_objects(sure > float(p['certainty']), size,
                                               bool(p['split']), t, None, float(p['smallest']),
                                               check)
        except T.Canceled:
            print('RandomForestSegmentation: canceled')
            return None
        if (p['save_forest'] or '').strip() and int(p['start']) != 4:
            path = p['save_forest'].strip()
            path = path if path.lower().endswith('.npz') else path + '.npz'
            forest.save(path)
            print('  forest saved to', path)
        G.report('RandomForestSegmentation', data, volumes)
        out = data.empty_copy()
        for name, array in (('Object number', labels), ('Class', classes), ('Certainty', sure)):
            out.set_scalars(name, np.asfortranarray(array.astype(np.float32)))
        out.set_scalars(data.active_name, np.asfortranarray(data.active_scalars))
        out.active_name = 'Object number'
        return {'volume': out}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    G, = _load(p.get('code_dir'), 'fast_segmentation')
    data = inputs['volume']
    volume, size, _ = G.prepare(data, p['object_size'])
    t, scale = G.normalized(volume, bool(p['dark_objects']))
    k = G.pick(int(controls.get('slice', -1)), volume.shape[2])
    flat = t[:, :, k].clamp(0, 1).cpu().numpy()
    show(flat, 'Slice %d' % k, reference=True)
    # The slice and enough of its surroundings.
    reach = int(np.ceil(4 * size)) + 2
    low = max(0, k - reach)
    slab = t[:, :, low:k + reach + 1]

    def add(label, mask, change=None):
        check()
        show(G.outlined(flat, mask), label, facts='%.1f%% of the slice' % (100 * (mask > 0).mean()),
             parameters=change)

    def threshold(method='local', factor=1.0, level=None):
        return G.starting_labels(slab, size, method, factor, level)[1][:, :, k - low].cpu().numpy()
    if action == 'factors':
        method = 'global' if int(p['start']) == 1 else 'local'
        for f in (0.4, 0.6, 0.8, 1.0, 1.25, 1.6):
            add('Threshold x %g' % f, threshold(method, f),
                {'start': int(method == 'global'), 'factor': f})
        return {'message': 'White lines are the borders at each threshold. Click the one that '
                           'follows your objects best; the forest is trained from it.'}
    if action == 'levels':
        for f in (0.1, 0.2, 0.3, 0.4, 0.55, 0.7):
            sign = -1 if bool(p['dark_objects']) else 1
            level = float('%.3g' % (sign * (scale[0] + f * (scale[1] - scale[0]))))
            add('Level %g' % level,
                threshold(level=(sign * level - scale[0]) / (scale[1] - scale[0])),
                {'start': 2, 'level': level})
        return {'message': 'The same brightness everywhere, in the unit of the data. Click the one '
                           'that follows your objects best, or type a level in between.'}
    forest, labels = _forest(G, data, t, scale, size, p, check)
    if labels is not None:
        show(np.where(labels == 0, 0.5, labels != labels[labels > 0].min())[:, :, k].astype(np.float32),
             'Start: black background, white object, gray undecided')
    share = G.apply_forest(forest, slab, size, check)
    wanted = int(p['object_class']) or int(forest.classes[-1])
    if wanted not in forest.classes:
        raise ValueError('There is no class %d, only %s' % (wanted, forest.classes.tolist()))
    sure = share[list(forest.classes).index(wanted)]
    show(sure[:, :, k - low], 'Certainty of the forest', facts='white is certain')
    numbers, _ = G.number_objects(sure > float(p['certainty']), size, bool(p['split']), slab,
                                  None, float(p['smallest']), check)
    add('Objects', numbers[:, :, k - low])
    return {'message': 'White lines are the borders of the objects. If they are wrong, change the '
                       'start first (Compare thresholds), then the certainty.'}
