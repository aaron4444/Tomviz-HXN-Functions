"""Open a window to paint classes on slices, train a random forest from them, and bring the
segmented volume back. See tomo_recon/paint_window.py."""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import tomviz.nodes

STARTS = (None, 'local', 'global')
PAINTED = 'Painted labels'


def _load(code_dir, *modules):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return [__import__(m) for m in modules]


class PaintSegmentation(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **p):
        T, G = _load(code_dir, 'operator_tools', 'fast_segmentation')

        family = T.Family()

        def check():
            if self.canceled or family.gone():
                raise T.Canceled
        data = inputs['volume']
        session = (p['session_file'] or '').strip()
        if session and not os.path.isfile(session):
            raise ValueError('Session not found: %s' % session)
        try:
            volume, size, _ = G.prepare(data, p['object_size'])
            if bool(p['open_window']):
                painted, classes, certainty, size = self._window(G, data, volume, size, session, p, check)
            else:
                if not session:
                    raise ValueError('Without the window, a saved session is needed: it has the '
                                     'forest to use')
                painted, classes, certainty, size = self._saved(G, volume, data, session, check)
            if classes is None:
                print('PaintSegmentation: the window was closed without a result')
                return None
            t, _ = G.normalized(volume, bool(p['dark_objects']))
            wanted = int(p['object_class']) or int(classes.max())
            labels, volumes = G.number_objects(classes == wanted, size, bool(p['split']), t, None,
                                               float(p['smallest']), check)
        except T.Canceled:
            print('PaintSegmentation: canceled')
            return None
        print('PaintSegmentation: counted the objects of class %d' % wanted)
        G.report('PaintSegmentation', data, volumes)
        out = data.empty_copy()
        for name, array in (('Class', classes), ('Object number', labels), ('Certainty', certainty),
                            (PAINTED, painted)):
            out.set_scalars(name, np.asfortranarray(array.astype(np.float32)))
        out.set_scalars(data.active_name, np.asfortranarray(data.active_scalars))
        out.active_name = 'Class'
        return {'volume': out}

    def _saved(self, G, volume, data, session, check):
        import paint_window
        work = paint_window.Session(volume, 2, abs(float((data.spacing or (1.,))[0])))
        # The forest saw the brightness the way it was when it was trained.
        with np.load(session, allow_pickle=False) as d:
            dark = bool(json.loads(str(d['settings']))['dark'])
        work.t, _ = G.normalized(volume, dark)
        work.load(session)
        if work.forest is None:
            raise ValueError('This session has no trained forest')
        self.progress.maximum = 100

        def progress(share):
            self.progress.value = int(90 * share)
        classes, certainty = work.everything(work.forest, check, progress)
        return work.painted, classes, certainty, work.size

    def _window(self, G, data, volume, size, session, p, check):
        import paint_window
        with tempfile.TemporaryDirectory(prefix='paint-', ignore_cleanup_errors=True) as folder:
            np.save(os.path.join(folder, 'volume.npy'), volume)
            if PAINTED in data.scalars_names and data.active_name != PAINTED:
                np.save(os.path.join(folder, 'painted.npy'),
                        np.nan_to_num(np.asarray(data.scalars(PAINTED))).astype(np.uint8))
            task = dict(name=data.active_name, size=size, session=session,
                        spacing=abs(float((data.spacing or (1.,))[0])),
                        dark=bool(p['dark_objects']), start=STARTS[int(p['start'])])
            with open(os.path.join(folder, 'task.json'), 'w', encoding='utf-8') as f:
                json.dump(task, f)
            log = open(os.path.join(folder, 'log.txt'), 'w+', encoding='utf-8', errors='replace')
            hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}
            window = subprocess.Popen([sys.executable, paint_window.__file__, folder],
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=log, **hidden)
            print('PaintSegmentation: waiting for the window. Press "Use in Tomviz" there to continue.')
            try:
                while window.poll() is None:
                    check()
                    time.sleep(0.2)
            finally:
                if window.poll() is None:       # let it save what was painted
                    open(os.path.join(folder, 'stop'), 'w').close()
                    try:
                        window.wait(8)
                    except subprocess.TimeoutExpired:
                        window.kill()
                        window.wait()
                log.seek(0)
                text = log.read()
                log.close()
                if 'Painted labels saved in' in text:
                    print('PaintSegmentation: ' + text[text.index('Painted labels saved in'):].strip())
            result = os.path.join(folder, 'result.npz')
            if not os.path.isfile(result):
                if window.returncode:
                    raise RuntimeError('The window ended with an error:\n' + text[-2000:])
                return None, None, None, size
            with np.load(result, allow_pickle=False) as d:
                s = json.loads(str(d['settings']))
                found = d['painted'], d['result'], d['certainty'], float(s['size']) / task['spacing']
            print('  classes: ' + ', '.join('%d %s' % (i + 1, n) for i, n in enumerate(s['names'])))
            save = (p['save_session'] or '').strip()
            if save:
                save = save if save.lower().endswith('.npz') else save + '.npz'
                import shutil
                shutil.copyfile(result, save)
                print('  session saved to', save)
            return found
