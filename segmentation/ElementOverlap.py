"""Find and remove the copy of a strong element in the maps of weaker ones.
See tomo_recon/element_overlap.py."""
import csv
import os
import re
import sys

import numpy as np
import tomviz.nodes


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


def _names(text):
    return [n.strip() for n in re.split(r'[,;]', text or '') if n.strip()]


def _given(text):
    """'Ti_K = 0.001; Ni_K = 0.02' -> dict"""
    out = {}
    for part in _names(text):
        name, _, value = part.partition('=')
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise ValueError('Cannot read "%s". Write for example  Ti_K = 0.001' % part)
    return out


def _start(E, data, p):
    """maps, strong elements, elements to clean, solid cores"""
    if data.active_scalars is None or data.active_scalars.ndim != 3:
        raise ValueError('Expected a reconstructed volume with one array per element')
    sources, targets = _names(p['strong']), _names(p['elements'])
    given = _given(p['shares'])
    for n in sources + targets + list(given):
        if n not in data.scalars_names:
            raise ValueError('There is no array "%s". The arrays are: %s'
                             % (n, ', '.join(data.scalars_names)))
    wanted = sources + targets if sources and targets else data.scalars_names
    maps = {n: np.nan_to_num(np.array(data.scalars(n), np.float32, order='C'),
                             nan=0, posinf=0, neginf=0) for n in wanted}
    if len(maps) < 2:
        raise ValueError('At least two element maps are needed in the same data')
    sources = sources or [E.strongest(maps)]
    targets = targets or [n for n in maps if n not in sources]
    if set(sources) & set(targets):
        raise ValueError('An element cannot be cleaned from itself')
    cores = {}
    for s in sources:
        cores[s], depth = E.inside(maps[s], float(p['solid']), int(p['depth']))
        print('ElementOverlap: the share is read %d voxels inside %s, in %d voxels'
              % (depth, s, cores[s].sum()))
    return maps, sources, targets, cores, given


def _one(E, maps, target, sources, cores, given, p):
    return E.separate(maps, target, sources, cores, float(p['percentile']),
                      float(p['certainty']), given.get(target))


def _line(E, r, sources):
    return '%s: correlation with %s %.2f; %.0f%% of the signal is a copy (%s); %s' % (
        r['target'], sources[0], r['correlation'], 100 * r['copied'],
        ', '.join('%.3g of %s' % (r['shares'][s], s) for s in sources),
        E.VERDICTS[r['verdict']])


class ElementOverlap(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        E, = _load(code_dir, 'element_overlap')
        data = inputs['volume']
        maps, sources, targets, cores, given = _start(E, data, p)
        out = data.empty_copy()
        for s in sources:
            out.set_scalars(s, np.asfortranarray(maps[s]))
        label = np.zeros(maps[sources[0]].shape, np.float32)
        best = np.zeros(label.shape, np.float32)
        key, rows = [], []
        for i, name in enumerate(targets):
            if self.canceled:
                print('ElementOverlap: canceled')
                return None
            self.progress.message = name
            r = _one(E, maps, name, sources, cores, given, p)
            print('  ' + _line(E, r, sources))
            own = np.clip(r['rest'], 0, None)
            if p['only_certain']:
                own = own * r['certain']
            rows.append([name, sources[0], r['correlation'], r['copied'], r['own'], r['strength'],
                         E.VERDICTS[r['verdict']]] + [r['shares'][s] for s in sources])
            if r['verdict'] < E.PARTLY and not p['keep_copies']:
                continue
            out.set_scalars(name + ' own signal', np.asfortranarray(own.astype(np.float32)))
            if r['verdict'] < E.PARTLY:
                continue
            key.append(name)
            share = own * r['certain'] / (E.top(own) or 1.)
            here = (share > float(p['own_level'])) & (share > best)
            label[here], best[here] = len(key), share[here]
        if key:
            title = 'Own signal (%s)' % ', '.join('%d %s' % q for q in enumerate(key, 1))
            out.set_scalars(title, np.asfortranarray(label))
            out.active_name = title
        else:
            print('  No element has a clear signal of its own.')
            out.active_name = sources[0]
        if p.get('table_file'):
            with open(p['table_file'], 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['element', 'strong element', 'correlation', 'copied part',
                            'own part', 'own signal / copy', 'result']
                           + ['share of ' + s for s in sources])
                w.writerows(rows)
        return {'volume': out}


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see tomviz/python/OperatorPreviewWorker.py."""
    p = dict(parameters)
    E, = _load(p.get('code_dir'), 'element_overlap')
    data = inputs['volume']
    maps, sources, targets, cores, given = _start(E, data, p)
    strong, n = maps[sources[0]], float(p['certainty'])
    if action == 'plots':
        lines = []
        for name in targets:
            check()
            r = _one(E, maps, name, sources, cores, given, p)
            lines.append(_line(E, r, sources))
            show(E.plot(strong, maps[name], r['shares'][sources[0]], r['errors'], n),
                 '%s (up) against %s (right)' % (name, sources[0]),
                 facts='correlation %.2f, %.0f%% copied: %s'
                 % (r['correlation'], 100 * r['copied'], E.VERDICTS[r['verdict']]))
        return {'message': 'Each picture shows how often a brightness of the weak element (up) '
                           'occurs with one of the strong element (right). A copy lies on the '
                           'white line. Own signal lies above the dashed line.\n'
                           + '\n'.join(lines)}
    axis = min(max(int(controls.get('axis', 1)), 1), 3) - 1
    size = strong.shape[axis]
    k = int(controls.get('slice', -1))
    k = size // 2 if k < 0 else min(k, size - 1)

    def cut(v):
        return np.take(v, k, axis)
    if action == 'shares':
        name = (controls.get('element') or '').strip() or targets[0]
        if name not in targets:
            raise ValueError('"%s" is not one of the elements: %s' % (name, ', '.join(targets)))
        r = _one(E, maps, name, sources, cores, {}, p)
        base = r['shares'][sources[0]]
        high = E.top(maps[name])
        show(np.clip(cut(maps[name]) / high, 0, 1), name + ', as measured', reference=True)
        for f in (0.5, 0.75, 1., 1.25, 1.5):
            check()
            value = float('%.3g' % (f * base))
            q = _one(E, maps, name, sources, cores, {name: value}, p)
            text = '; '.join('%s = %g' % kv for kv in dict(given, **{name: value}).items())
            show(np.clip(.5 + .5 * cut(q['rest']) / high, 0, 1), 'Share %g' % value,
                 facts='%.2f x the measured share' % f, parameters={'shares': text})
        return {'message': 'Gray is 0, black is below 0. With the right share the pieces of %s '
                           'vanish into the gray: still bright is too little removed, dark too '
                           'much. Click the best one.' % sources[0]}
    show(np.clip(cut(strong) / E.top(strong), 0, 1), sources[0], reference=True)
    for name in targets:
        check()
        r = _one(E, maps, name, sources, cores, given, p)
        high = E.top(maps[name])
        show(np.clip(cut(maps[name]) / high, 0, 1), name + ', as measured')
        own = np.clip(r['rest'], 0, None) * (r['certain'] if p['only_certain'] else 1)
        show(np.clip(cut(own) / high, 0, 1), name + ', own signal',
             facts=E.VERDICTS[r['verdict']])
    return {'message': 'Same brightness scale before and after for each element.'}
