"""Window for painting classes on slices and training a random forest from them, in the way of
the Trainable Weka Segmentation of ImageJ, with 3D features.

The operator PaintSegmentation starts it with a folder that holds volume.npy and task.json,
and reads result.npz from there when the window closes. To use it without Tomviz:

    python paint_window.py volume.tif --size 5        (size of the objects in voxels)

Work can be saved as a session (.npz): the painted labels, the settings and the forest.
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

for _name in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH'):    # those of Tomviz do not fit
    os.environ.pop(_name, None)

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W

Qt = QtCore.Qt
# Blue, orange, green, pink, yellow, light blue, red, gray: also distinct for the color-blind.
COLORS = ((0, 114, 178), (230, 159, 0), (0, 158, 115), (204, 121, 167), (240, 228, 66),
          (86, 180, 233), (213, 94, 0), (170, 170, 170))
NAMES = ('Background', 'Object', 'Class 3', 'Class 4', 'Class 5', 'Class 6', 'Class 7', 'Class 8')
# Axis through the slices, axis to the right, axis up.
PLANES = ((2, 0, 1), (1, 0, 2), (0, 1, 2))
MOST_TILT = 45.0
STARTS = (('nothing: only what I paint', None), ('local threshold (Otsu in small cubes)', 'local'),
          ('one threshold (Otsu)', 'global'), ('my own level', 'level'))

# Where painted labels go when Tomviz ends before they were used.
RESCUED = Path(os.environ.get('PAINT_WINDOW_RESCUE') or Path.home() / 'Tomviz painted labels')


# ---- the lattice around a place ----------------------------------------------------------

def lattice_peaks(picture, place, size, width, most=10):
    """The strongest Fourier peaks of the data in a ball of the given width around a place, for
    planes that are 1 to 2.2 object widths apart. Returns the wave vectors (n, 3) in 1/voxel, how
    many times each stands above the others of its length, and the phase of each at the place."""
    from scipy.fft import fftn
    half = int(np.ceil(width / 2))
    n = 2 * max(half + 1, min(2 * half, 72))            # finer steps between the waves
    place = np.round(place).astype(int)
    grid = [np.arange(-half, half + 1) + p for p in place]
    box = np.ix_(*[np.clip(g, 0, s - 1) for g, s in zip(grid, picture.shape)])
    inside = [((g >= 0) & (g < s)).astype(np.float32) for g, s in zip(grid, picture.shape)]
    x = np.arange(-half, half + 1, dtype=np.float32) ** 2
    r = np.sqrt(x[:, None, None] + x[:, None] + x)
    # Falls smoothly to 0 at the edge of the ball, and nothing outside of it counts.
    weight = np.where(r < width / 2, np.cos(np.pi * r / width) ** 2, 0).astype(np.float32)
    weight = weight * inside[0][:, None, None] * inside[1][:, None] * inside[2]
    data = picture[box].astype(np.float32)
    data = (data - (data * weight).sum() / max(weight.sum(), 1e-9)) * weight
    f = np.zeros((n,) * 3, np.float32)
    f[:2 * half + 1, :2 * half + 1, :2 * half + 1] = data
    f = fftn(np.roll(f, (-half,) * 3, (0, 1, 2)), workers=-1)
    strength = np.abs(f)
    q = np.fft.fftfreq(n)
    length = np.sqrt(q[:, None, None] ** 2 + q[:, None] ** 2 + q ** 2)
    ring = np.nonzero((length > 1 / (2.2 * size)) & (length < min(0.45, 1 / size)))
    left, length = strength[ring], length[ring]
    if not len(left) or left.max() <= 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    # Smooth data has weaker short waves, so a peak is compared with waves of its own length.
    edges = np.quantile(length, np.linspace(0, 1, 7))
    group = np.clip(np.searchsorted(edges, length) - 1, 0, 5)
    level = np.array([np.median(left[group == g]) if (group == g).any() else 1 for g in range(6)])
    left = left / np.maximum(level[group], 1e-9)
    waves = np.stack([q[i] for i in ring], 1)
    vectors, heights, phases = [], [], []
    around = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
    while len(vectors) < most and left.max() > 0:
        k = int(left.argmax())
        top, height = np.array([int(axis[k]) for axis in ring]), left[k]
        for _ in range(4):                      # up to the top, if this is the side of a peak
            near = (top + around) % n
            best = near[strength[tuple(near.T)].argmax()]
            if (best == top).all():
                break
            top = best
        for peak in (waves[k], q[top]):
            for sign in (1, -1):
                left[((waves - sign * peak) ** 2).sum(1) < (2 / width) ** 2] = 0
        if not (best == top).all() or not 1 / (2.4 * size) < np.linalg.norm(q[top]) < 0.5:
            continue                            # it belongs to something outside of the ring
        # The top between the steps, from the three points along each axis.
        shift = np.zeros(3)
        for axis in range(3):
            step = np.eye(3, dtype=int)[axis]
            low, high, mid = (np.log(strength[tuple((top + d * step) % n)] + 1e-12) for d in (-1, 1, 0))
            shift[axis] = 0.5 * (low - high) / min(low - 2 * mid + high, -1e-9)
        vectors.append(q[top] + np.clip(shift, -0.5, 0.5) / n)
        heights.append(height)
        phases.append(np.angle(f[tuple(top)]))
    return np.array(vectors).reshape(-1, 3), np.array(heights), np.array(phases)


def lattice_view(picture, place, size, width, matrix, limit=MOST_TILT, least=5.0, partner=3.5):
    """Turns the views onto the lattice planes around a place, as little as possible from matrix.
    Returns (matrix, place on the planes, distances of the planes in voxels, how many times the
    clearest of them stands above the noise), or None."""
    from itertools import combinations, permutations, product
    from scipy.spatial.transform import Rotation
    vectors, heights, phases = lattice_peaks(picture, place, size, width)
    good = heights >= partner
    vectors, heights, phases = vectors[good], heights[good], phases[good]
    if not len(vectors) or heights.max() < least:
        return None
    normals = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    # Three sets of planes at about right angles, else two, else the strongest one.
    for count in (3, 2, 1):
        sets = [c for c in combinations(range(len(normals)), count)
                if np.abs(normals[list(c)] @ normals[list(c)].T - np.eye(count)).max() < 0.15
                and heights[list(c)].max() >= least]
        if sets:
            break
    chosen = list(max(sets, key=lambda c: heights[list(c)].sum()))
    best = None
    for axes in permutations(range(3), count):
        for signs in product((1, -1), repeat=count):
            wanted, now = np.array(signs)[:, None] * normals[chosen], matrix[:, list(axes)].T
            turn = Rotation.align_vectors(wanted, now, heights[chosen])[0].as_matrix()
            if ((now @ turn.T) * wanted).sum(1).min() < 0.95:
                continue                        # a mirror image, which no turn can reach
            turn = turn @ matrix
            angles = np.abs(Rotation.from_matrix(turn).as_euler('xyz', degrees=True)).max()
            if angles <= limit:
                amount = Rotation.from_matrix(turn @ matrix.T).magnitude()
                if best is None or amount < best[0]:
                    best = amount, turn
    if best is None:
        return None
    # A wave has its maximum where 2 pi q x + phase = 0: the planes through the particles.
    move = np.linalg.lstsq(vectors[chosen], -phases[chosen] / (2 * np.pi), rcond=None)[0]
    move *= min(1, 2 * size / max(np.linalg.norm(move), 1e-9))
    place = np.clip(np.round(place) + move, 0, np.array(picture.shape) - 1)
    return best[1], place, 1 / np.linalg.norm(vectors[chosen], axis=1), heights[chosen].max()


# ---- calculation, without the window --------------------------------------------------

class Session:
    """The data, the painted labels, the settings, and the forest trained from them."""

    def __init__(self, volume, size, spacing=1.0, dark=False):
        import fast_segmentation as G
        self.G, self.size, self.spacing, self.dark = G, float(size), float(spacing), bool(dark)
        self.volume = np.asarray(volume, np.float32)
        self.t, self.scale = G.normalized(self.volume, self.dark)
        self.picture = self.t.clamp(0, 1).mul(255).byte().cpu().numpy()
        self.painted = np.zeros(self.volume.shape, np.uint8)
        self.names = list(NAMES[:2])
        self.start, self.factor, self.level = None, 1.0, self.brightness(0.4)
        self.forest = None
        self.tilt = (0.0, 0.0, 0.0)          # of the three views together, degrees about X, Y and Z
        self._start = (None, None)

    def brightness(self, share):
        """In the unit of the data, for 0 = background to 1 = bright object."""
        value = self.scale[0] + share * (self.scale[1] - self.scale[0])
        return -value if self.dark else value

    def starting_labels(self):
        """Labels from a threshold (0, 1, 2), or None."""
        if self.start is None:
            return None
        key = (self.start, self.factor, self.level, self.size)
        if self._start[0] != key:
            level = None
            if self.start == 'level':
                value = -self.level if self.dark else self.level
                level = (value - self.scale[0]) / (self.scale[1] - self.scale[0])
            labels = self.G.starting_labels(
                self.t, self.size, 'global' if self.start == 'global' else 'local',
                self.factor, level)[0].cpu().numpy()
            self._start = (key, labels)
        return self._start[1]

    def train(self, painted, check):
        labels = self.starting_labels()
        used = set(np.unique(painted).tolist()) - {0}
        if labels is None:
            labels = np.zeros(painted.shape, np.uint8)
        else:
            used |= set(np.unique(labels).tolist()) - {0}
        if len(used) < 2:
            return None
        return self.G.train_forest(self.t, labels, self.size, check=check, painted=painted)[0]

    def plane(self, forest, axis, index, check):
        return self.decide(forest, self.G.apply_to_plane(forest, self.t, self.size, axis, index, check))

    def tilted_planes(self, forest, planes, check):
        """As plane, for voxels on tilted planes: a list of arrays of flat indices, -1 = outside."""
        inside = [p >= 0 for p in planes]
        flat = np.concatenate([p[i] for p, i in zip(planes, inside)])
        found = self.decide(forest, self.G.apply_to_voxels(forest, self.t, self.size, flat, check))
        out, first = [], 0
        for p, i in zip(planes, inside):
            classes, certainty = np.zeros(p.shape, np.uint8), np.ones(p.shape, np.float32)
            last = first + int(i.sum())
            classes[i], certainty[i] = (a[first:last] for a in found)
            out.append((classes, certainty))
            first = last
        return out

    def everything(self, forest, check, progress):
        return self.decide(forest, self.G.apply_forest(forest, self.t, self.size, check, progress))

    @staticmethod
    def decide(forest, share):
        """(class, certainty) of every voxel."""
        best = share.argmax(0)
        return (np.asarray(forest.classes)[best].astype(np.uint8),
                np.take_along_axis(share, best[None], 0)[0].astype(np.float32))

    def settings(self):
        return dict(size=self.size * self.spacing, names=self.names, start=self.start,
                    factor=self.factor, level=self.level, dark=self.dark,
                    tilt=self.tilt)

    def save(self, path, **more):
        arrays = dict(painted=self.painted, settings=json.dumps(self.settings()), **more)
        if self.forest is not None:
            f = self.forest
            arrays.update(classes=f.classes, scales=f.scales, depth=f.depth, **f.arrays)
        with open(path, 'wb') as file:
            np.savez_compressed(file, **arrays)

    def load(self, path):
        """Settings and forest, and the painted labels if they are of a volume of this shape.
        Returns whether the labels fit."""
        with np.load(path, allow_pickle=False) as d:
            s = json.loads(str(d['settings']))
            painted = d['painted']
        self.size = float(s['size']) / self.spacing
        self.names = [str(n) for n in s['names']][:len(COLORS)]
        self.start, self.factor, self.level = s['start'], float(s['factor']), float(s['level'])
        try:
            self.forest = self.G.Forest.load(path)
        except KeyError:
            self.forest = None
        fits = painted.shape == self.volume.shape
        self.tilt = tuple(float(a) for a in s.get('tilt', (0, 0, 0))) if fits else (0.0, 0.0, 0.0)
        self.painted = painted.astype(np.uint8) if fits else np.zeros(self.volume.shape, np.uint8)
        return fits


class Stale(Exception):
    """Newer work is waiting."""


class Worker(QtCore.QObject):
    """Does the newest job in a thread; an older one stops as soon as it can."""
    done = QtCore.Signal(str, object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(float)

    def __init__(self):
        super().__init__()
        self.jobs, self.running = {}, None
        self.ready = threading.Condition()
        self.closed = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def ask(self, kind, job, stops=()):
        """Replaces a waiting job of the same kind, and stops running ones of the given kinds."""
        with self.ready:
            self.jobs.pop(kind, None)
            for k in stops:
                self.jobs.pop(k, None)
            self.jobs[kind] = job
            if self.running and self.running[0] in stops:
                self.running[1].set()
            self.ready.notify()

    @property
    def busy(self):
        return bool(self.jobs) or self.running is not None

    def close(self):
        with self.ready:
            self.closed = True
            self.jobs.clear()
            if self.running:
                self.running[1].set()
            self.ready.notify()
        self.thread.join(20)

    def _loop(self):
        while True:
            with self.ready:
                self.running = None
                while not self.jobs and not self.closed:
                    self.ready.wait()
                if self.closed:
                    return
                kind = next(iter(self.jobs))
                job, stop = self.jobs.pop(kind), threading.Event()
                self.running = (kind, stop)

            def check():
                if stop.is_set():
                    raise Stale
            try:
                result = job(check)
                check()
                self.done.emit(kind, result)
            except Stale:
                pass
            except Exception as exc:
                traceback.print_exc()
                self.failed.emit('%s: %s' % (type(exc).__name__, exc))


# ---- the slices -----------------------------------------------------------------------

class SliceView(W.QWidget):
    """One plane of the volume. Left button paints, right button moves the picture, the wheel
    changes the slice, Ctrl + wheel zooms, Shift + click moves the other planes here.
    Ctrl + drag turns the picture, which tilts the other two planes. Shift + drag sets the
    window in which a lattice is searched."""
    stroke = QtCore.Signal()
    moved = QtCore.Signal()
    large = QtCore.Signal(object)

    def __init__(self, window, plane):
        super().__init__()
        self.window_, (self.axis, self.right, self.up) = window, plane
        self.zoom, self.center, self.drag, self.last, self.mouse = None, None, None, None, None
        self.turning, self.ringing, self._gray = None, False, (None, None)
        self.setMinimumSize(180, 160)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

    # Geometry: voxel (u, v) is drawn with u to the right and v up. A tilted plane also has
    # places below 0 and above the size of the volume.
    def sizes(self):
        shape = self.window_.session.volume.shape
        return shape[self.right], shape[self.up]

    def layout_(self):
        nu, nv = self.sizes()
        zoom = self.zoom or 0.96 * min(self.width() / nu, self.height() / nv)
        cu, cv = self.center or (nu / 2, nv / 2)
        return zoom, self.width() / 2 - cu * zoom, self.height() / 2 + cv * zoom

    def voxel(self, position):
        zoom, x0, y0 = self.layout_()
        return (position.x() - x0) / zoom, (y0 - position.y()) / zoom

    def cut(self, volume):
        """This slice of a volume as a picture: rows from the top. 0 outside of the volume."""
        return self.window_.take(volume, self.axis).T[::-1]

    def gray(self):
        """The data on this plane; between the voxels where it is tilted."""
        w = self.window_
        if not w.tilted:
            return np.ascontiguousarray(self.cut(w.session.picture)).astype(np.float32)
        key = w.key(self.axis)
        if self._gray[0] != key:
            from scipy.ndimage import map_coordinates
            self._gray = (key, map_coordinates(w.session.picture, w.points(self.axis)[0],
                                               np.float32, order=1).T[::-1])
        return self._gray[1]

    def angle(self, position, pivot):
        return np.degrees(np.arctan2(pivot[1] - position.y(), position.x() - pivot[0]))

    def begin_turn(self, position):
        """Turn around the crossing lines, or around the middle where the whole slice is shown."""
        w = self.window_
        zoom, x0, y0 = self.layout_()
        at = w.spot() if self.center else w.middle
        pivot = (x0 + (at[self.right] + 0.5) * zoom, y0 - (at[self.up] + 0.5) * zoom)
        self.turning = (w.matrix(), pivot, self.angle(position, pivot))

    def turn(self, position):
        matrix, pivot, first = self.turning
        a = np.radians(self.angle(position, pivot) - first)
        m = np.eye(3)
        m[self.right, self.right] = m[self.up, self.up] = np.cos(a)
        m[self.right, self.up], m[self.up, self.right] = -np.sin(a), np.sin(a)
        self.window_.set_matrix(matrix @ m.T)

    def paintEvent(self, _):
        w = self.window_
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 24, 24))
        gray = self.gray()
        low, high = w.contrast()
        gray = np.clip((gray - low) * (255 / max(1, high - low)), 0, 255)
        image = np.repeat(gray[..., None], 3, 2)
        strength = w.strength.value() / 100
        shown = w.shown_plane(self.axis)
        if shown is not None and w.show_result.isChecked():
            classes, certainty = (np.asarray(a).T[::-1] for a in shown)
            if w.show_certainty.isChecked():
                # Yellow where the forest hesitates.
                doubt = np.clip((1 - certainty) * 2, 0, 1)[..., None] * strength
                image = image * (1 - doubt) + np.array((255, 225, 60)) * doubt
            else:
                self.blend(image, classes, strength, skip=1)
        elif w.show_start.isChecked() and w.start_labels is not None:
            self.blend(image, self.cut(w.start_labels), strength, skip=1)
        if w.show_painted.isChecked():
            self.blend(image, self.cut(w.session.painted), 0.85)
        image = np.ascontiguousarray(image.astype(np.uint8))
        nv, nu = image.shape[:2]
        zoom, x0, y0 = self.layout_()
        mu, mv = w.margin[self.right], w.margin[self.up]
        target = QtCore.QRectF(x0 - mu * zoom, y0 - (nv - mv) * zoom, nu * zoom, nv * zoom)
        p.drawImage(target, QtGui.QImage(image.data, nu, nv, 3 * nu, QtGui.QImage.Format_RGB888))
        # Where the other two planes are.
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 70), 1))
        x = x0 + (w.place[self.right] + 0.5) * zoom
        y = y0 - (w.place[self.up] + 0.5) * zoom
        p.drawLine(QtCore.QPointF(x, target.top()), QtCore.QPointF(x, target.bottom()))
        p.drawLine(QtCore.QPointF(target.left(), y), QtCore.QPointF(target.right(), y))
        if w.show_window.isChecked():
            r = w.window_size.value() / w.session.spacing / 2 * zoom
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 190), 1.2, Qt.DashLine))
            p.drawEllipse(QtCore.QPointF(x, y), r, r)
        if self.mouse is not None and not self.ringing:
            color = QtGui.QColor(*COLORS[w.current - 1]) if w.current else QtGui.QColor(255, 255, 255)
            p.setPen(QtGui.QPen(color, 1.5))
            r = w.brush.value() / 2 * zoom
            p.drawEllipse(self.mouse, r, r)
        p.setPen(QtGui.QColor(255, 255, 255))
        p.drawText(8, 18, '%s%s%s   %s = %d of %d' % (
            'XYZ'[self.right], 'XYZ'[self.up], ' tilted' if w.tilted else '', 'XYZ'[self.axis], w.place[self.axis],
            w.session.volume.shape[self.axis] - 1))

    @staticmethod
    def blend(image, classes, strength, skip=0):
        for c in np.unique(classes):
            if c > skip and c <= len(COLORS):
                here = classes == c
                image[here] = image[here] * (1 - strength) + np.array(COLORS[c - 1]) * strength

    def mousePressEvent(self, event):
        position = event.position()
        if event.button() == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier:
            u, v = self.voxel(position)
            self.window_.go({self.right: int(np.floor(u)), self.up: int(np.floor(v))})
            self.ringing = True
        elif event.button() == Qt.LeftButton and event.modifiers() & Qt.ControlModifier:
            self.begin_turn(position)
        elif event.button() == Qt.LeftButton:
            self.window_.begin_stroke()
            self.last = self.voxel(position)
            self.window_.paint(self, self.last, self.last)
        else:
            self.drag = (position, self.layout_()[0], self.center or tuple(n / 2 for n in self.sizes()))

    def mouseMoveEvent(self, event):
        self.mouse = event.position()
        if self.last is not None:
            here = self.voxel(self.mouse)
            self.window_.paint(self, self.last, here)
            self.last = here
        elif self.turning:
            self.turn(self.mouse)
        elif self.ringing:
            u, v = self.voxel(self.mouse)
            place = self.window_.place
            r = np.hypot(u - place[self.right] - 0.5, v - place[self.up] - 0.5)
            if r > 1.5:                                 # a click only moves the lines
                self.window_.show_window.setChecked(True)
                self.window_.window_size.setValue(2 * r * self.window_.session.spacing)
        elif self.drag:
            start, zoom, (cu, cv) = self.drag
            d = self.mouse - start
            self.zoom, self.center = zoom, (cu - d.x() / zoom, cv + d.y() / zoom)
        self.update()

    def mouseReleaseEvent(self, _):
        self.drag, self.turning, self.ringing = None, None, False
        if self.last is not None:
            self.last = None
            self.window_.end_stroke()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.RightButton:
            self.zoom = self.center = None
            self.update()

    def leaveEvent(self, _):
        self.mouse = None
        self.update()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if event.modifiers() & Qt.ControlModifier:
            u, v = self.voxel(event.position())
            zoom, x0, y0 = self.layout_()
            new = min(60.0, max(0.1, zoom * 1.2 ** steps))
            # The voxel under the mouse stays there.
            self.zoom = new
            self.center = (u + (self.width() / 2 - event.position().x()) / new,
                           v - (self.height() / 2 - event.position().y()) / new)
            self.update()
        else:
            step = int(np.sign(steps)) * max(1, int(abs(steps)))
            self.window_.go({self.axis: self.window_.place[self.axis] + step})


# ---- the window -----------------------------------------------------------------------

class PaintWindow(W.QMainWindow):
    def __init__(self, session, folder=None, title='Paint and Train'):
        super().__init__()
        self.session, self.folder = session, folder
        self.place = [n // 2 for n in session.volume.shape]
        self.focus = np.array(self.place, float)        # the same place, as a voxel of the volume
        self.middle = (np.array(session.volume.shape) - 1) / 2
        self.margin, self._points = [0, 0, 0], {}
        self.current, self.history, self.before = 2, [], None
        self.planes, self.full, self.start_labels = {}, None, None
        self.generation, self.asked, self.used, self.unsaved = 0, set(), False, False
        self.wanted = self.finishing = False
        self.worker = Worker()
        self.worker.done.connect(self.finished)
        self.worker.failed.connect(self.show_error)
        self.worker.progress.connect(lambda x: self.bar.setValue(int(100 * x)))
        self.wait = QtCore.QTimer(singleShot=True, interval=250)
        self.wait.timeout.connect(self.train)
        self.setWindowTitle(title)
        self._build()
        self.resize(1360, 860)
        self.from_session()

    def _build(self):
        views = W.QWidget()
        grid = W.QGridLayout(views)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        self.views, self.sliders = [], []
        for i, plane in enumerate(PLANES):
            box = W.QWidget()
            column = W.QVBoxLayout(box)
            column.setContentsMargins(0, 0, 0, 0)
            view = SliceView(self, plane)
            slider = W.QSlider(Qt.Horizontal)
            slider.setRange(0, self.session.volume.shape[plane[0]] - 1)
            slider.valueChanged.connect(lambda v, a=plane[0]: self.go({a: v}))
            column.addWidget(view, 1)
            column.addWidget(slider)
            self.views.append(view)
            self.sliders.append(slider)
            grid.addWidget(box, *((0, 0, 2, 1) if i == 0 else (i - 1, 1, 1, 1)))
        # All three views tilt together, so they stay at right angles to each other.
        tilt = W.QWidget()
        row = W.QHBoxLayout(tilt)
        row.setContentsMargins(4, 0, 4, 0)
        row.addWidget(W.QLabel('Tilt'))
        self.tilts = []
        for axis in range(3):
            slider = W.QSlider(Qt.Horizontal, minimum=int(-10 * MOST_TILT), maximum=int(10 * MOST_TILT))
            box = W.QDoubleSpinBox(decimals=1, minimum=-MOST_TILT, maximum=MOST_TILT, singleStep=0.5)
            box.setSuffix('\N{DEGREE SIGN}')
            box.setKeyboardTracking(False)
            for control in (slider, box):
                control.setToolTip('Turns the %s view and tilts the other two. Lattice rows along the '
                                   'lines in one view are lattice planes in the others.'
                                   % ('YZ', 'XZ', 'XY')[axis])
            slider.valueChanged.connect(lambda v, a=axis: self.set_tilt({a: v / 10}))
            box.valueChanged.connect(lambda v, a=axis: self.set_tilt({a: v}))
            row.addWidget(W.QLabel('about ' + 'XYZ'[axis]))
            row.addWidget(slider, 1)
            row.addWidget(box)
            self.tilts.append((slider, box))
        self.level_button = W.QPushButton('No tilt (0)')
        self.level_button.clicked.connect(lambda: self.set_tilt({0: 0, 1: 0, 2: 0}))
        row.addWidget(self.level_button)
        grid.addWidget(tilt, 2, 0, 1, 2)
        lattice = W.QWidget()
        row = W.QHBoxLayout(lattice)
        row.setContentsMargins(4, 0, 4, 0)
        self.lattice_button = W.QPushButton('Line up with lattice (L)')
        self.lattice_button.setToolTip('Finds the lattice planes inside the window, and turns the '
                                       'views onto them. Needs the object size.')
        self.lattice_button.clicked.connect(self.line_up)
        s = self.session
        self.window_size = W.QDoubleSpinBox(decimals=0 if s.spacing * s.size >= 20 else 2)
        self.window_size.setRange(5 * s.spacing, max(s.volume.shape) * s.spacing)
        self.window_size.setSingleStep(s.size * s.spacing)
        self.window_size.setValue(10 * s.size * s.spacing)
        self.window_size.setKeyboardTracking(False)
        self.window_size.setToolTip('Width of the ball around the crossing lines in which the lattice '
                                    'is searched. Make it fit into one domain, and if possible at '
                                    'least six particles wide.')
        self.window_size.valueChanged.connect(self.redraw)
        self.show_window = W.QCheckBox('Show it', checked=True)
        self.show_window.toggled.connect(self.redraw)
        row.addWidget(self.lattice_button)
        row.addWidget(W.QLabel('in a window of'))
        row.addWidget(self.window_size)
        row.addWidget(self.show_window)
        row.addWidget(W.QLabel('Shift + drag from the middle of a domain sets it.'))
        row.addStretch(1)
        grid.addWidget(lattice, 3, 0, 1, 2)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)

        side = W.QWidget()
        column = W.QVBoxLayout(side)

        def group(title, *rows):
            box = W.QGroupBox(title)
            form = W.QFormLayout(box)
            for row in rows:
                form.addRow(*(row if isinstance(row, tuple) else (row,)))
            column.addWidget(box)
            return box

        self.classes = W.QListWidget()
        self.classes.setMaximumHeight(105)
        self.classes.setToolTip('Press 1, 2, ... to choose a class. Double-click to rename it.')
        self.classes.currentRowChanged.connect(self.choose)
        self.classes.itemChanged.connect(self.renamed)
        self.add_button = W.QPushButton('Add class')
        self.add_button.clicked.connect(self.add_class)
        self.eraser = W.QPushButton('Eraser (E)', checkable=True)
        self.eraser.toggled.connect(lambda on: self.choose(-1 if on else self.classes.currentRow()))
        self.undo_button = W.QPushButton('Undo')
        self.undo_button.clicked.connect(self.undo)
        buttons = W.QWidget()
        row = W.QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        for b in (self.add_button, self.eraser, self.undo_button):
            row.addWidget(b)
        self.brush = W.QSpinBox(minimum=1, maximum=200, value=max(1, round(self.session.size / 2)))
        self.brush.setSuffix(' voxels')
        self.brush.setToolTip('Press [ or ] to change it')
        self.ball = W.QCheckBox('Paint a ball through the neighboring slices')
        group('1. Paint', self.classes, buttons, ('Brush', self.brush), self.ball)

        self.size = W.QDoubleSpinBox(decimals=2, maximum=1e7, minimum=2 * self.session.spacing)
        self.size.setToolTip('About how wide one object is, in the unit of the voxels (nm)')
        self.start = W.QComboBox()
        for text, key in STARTS:
            self.start.addItem(text, key)
        self.factor = W.QDoubleSpinBox(decimals=2, minimum=0.05, maximum=10, singleStep=0.1)
        self.factor.setToolTip('Below 1 takes in more, above 1 less')
        self.level = W.QSlider(Qt.Horizontal)
        self.level.setRange(1, 1000)
        self.level_text = W.QLabel()
        self.live = W.QCheckBox('Train after every stroke', checked=True)
        self.train_button = W.QPushButton('Train now (T)')
        self.train_button.clicked.connect(self.train)
        box = group('2. Train', ('Object size', self.size), ('Start from', self.start),
                    ('Factor', self.factor), ('Level', self.level), ('', self.level_text),
                    self.live, self.train_button)
        self.start_form = box.layout()
        for signal in (self.size.valueChanged, self.start.currentIndexChanged,
                       self.factor.valueChanged, self.level.valueChanged):
            signal.connect(self.settings_changed)

        self.show_result = W.QCheckBox('Result (R)', checked=True)
        self.show_certainty = W.QCheckBox('Mark in yellow where it is uncertain')
        self.show_painted = W.QCheckBox('Painted labels (P)', checked=True)
        self.show_start = W.QCheckBox('Start labels, while there is no result', checked=True)
        self.strength = W.QSlider(Qt.Horizontal, minimum=5, maximum=100, value=45)
        self.black = W.QSlider(Qt.Horizontal, minimum=0, maximum=254, value=0)
        self.white = W.QSlider(Qt.Horizontal, minimum=1, maximum=255, value=255)
        for box in (self.show_result, self.show_certainty, self.show_painted, self.show_start):
            box.toggled.connect(self.redraw)
        for slider in (self.strength, self.black, self.white):
            slider.valueChanged.connect(self.redraw)
        group('View', self.show_result, self.show_certainty, self.show_painted, self.show_start,
              ('Color', self.strength), ('Black', self.black), ('White', self.white))

        self.full_button = W.QPushButton('Segment the whole volume')
        self.full_button.clicked.connect(self.segment)
        self.doubt_button = W.QPushButton('Go to the most uncertain place')
        self.doubt_button.setToolTip('The best place to paint next')
        self.doubt_button.clicked.connect(self.go_to_doubt)
        self.save_button = W.QPushButton('Save session...')
        self.save_button.clicked.connect(self.save_session)
        self.load_button = W.QPushButton('Load session...')
        self.load_button.clicked.connect(self.load_session)
        files = W.QWidget()
        row = W.QHBoxLayout(files)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.save_button)
        row.addWidget(self.load_button)
        self.use_button = W.QPushButton('Use in Tomviz' if self.folder else 'Save result...')
        self.use_button.setStyleSheet('font-weight: bold; padding: 7px')
        self.use_button.clicked.connect(self.use)
        group('3. Finish', self.full_button, self.doubt_button, files, self.use_button)
        self.message = W.QLabel(wordWrap=True)
        self.message.setStyleSheet('font-weight: bold; padding: 6px')
        self.message.setMinimumHeight(4 * self.fontMetrics().height())
        self.bar = W.QProgressBar(maximum=100)
        self.bar.hide()
        column.addStretch(1)

        scroll = W.QScrollArea(widgetResizable=True)
        scroll.setWidget(side)
        scroll.setMinimumWidth(side.sizeHint().width() + 24)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        splitter = W.QSplitter()
        splitter.addWidget(views)
        right = W.QWidget()
        column = W.QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        for part in (self.message, self.bar, scroll):
            column.addWidget(part)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        self.setCentralWidget(splitter)
        self.statusBar().showMessage(
            'Left button: paint.  Wheel: next slice.  Ctrl + wheel: zoom.  Right button: move.  '
            'Shift + click: show this place in all views.  Shift + drag: lattice window.  Ctrl + drag: turn, tilts the other views.  '
            'Double right click: whole slice.')

        def key(keys, action):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=action)
        for i in range(len(COLORS)):
            key(str(i + 1), lambda i=i: i < self.classes.count() and self.pick(i))
        key('E', self.eraser.toggle)
        key('Ctrl+Z', self.undo)
        key('T', self.train)
        key('0', self.level_button.click)
        key('L', self.line_up)
        key('R', self.show_result.toggle)
        key('P', self.show_painted.toggle)
        key('[', lambda: self.brush.setValue(self.brush.value() - 1))
        key(']', lambda: self.brush.setValue(self.brush.value() + 1))

    # ---- settings
    def from_session(self):
        """Shows the settings and labels of the session."""
        s = self.session
        boxes = (self.classes, self.size, self.start, self.factor, self.level)
        for b in boxes:
            b.blockSignals(True)
        self.classes.clear()
        for name in s.names:
            self.add_row(name)
        self.size.setValue(s.size * s.spacing)
        self.start.setCurrentIndex([k for _, k in STARTS].index(s.start))
        self.factor.setValue(s.factor)
        share = (s.level - s.brightness(0)) / (s.brightness(1) - s.brightness(0))
        self.level.setValue(int(np.clip(round(share * 1000), 1, 1000)))
        for b in boxes:
            b.blockSignals(False)
        self.pick(min(1, self.classes.count() - 1))
        self.tilt_changed()
        self.history.clear()
        self.show_start_rows()
        self.forget()
        if s.forest is not None:
            self.need_planes()
            self.tell('Loaded the saved forest. Painting or a new setting trains another one.')
        else:
            self.train()

    def show_start_rows(self):
        kind = self.start.currentData()
        self.start_form.setRowVisible(self.factor, kind in ('local', 'global'))
        self.start_form.setRowVisible(self.level, kind == 'level')
        self.start_form.setRowVisible(self.level_text, kind == 'level')
        self.level_text.setText('%.4g' % self.session.level)

    def settings_changed(self, *_):
        s = self.session
        s.size = self.size.value() / s.spacing
        s.start, s.factor = self.start.currentData(), self.factor.value()
        s.level = float(s.brightness(self.level.value() / 1000))
        self.unsaved = True
        self.show_start_rows()
        self.changed()

    def add_row(self, name):
        pixmap = QtGui.QPixmap(16, 16)
        pixmap.fill(QtGui.QColor(*COLORS[self.classes.count()]))
        item = W.QListWidgetItem(QtGui.QIcon(pixmap), name)
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        self.classes.addItem(item)
        self.add_button.setEnabled(self.classes.count() < len(COLORS))

    def add_class(self):
        name = NAMES[self.classes.count()]
        self.session.names.append(name)
        self.add_row(name)
        self.pick(self.classes.count() - 1)

    def renamed(self, item):
        self.session.names[self.classes.row(item)] = item.text()

    def pick(self, row):
        self.eraser.setChecked(False)
        self.classes.setCurrentRow(row)
        self.choose(row)

    def choose(self, row):
        if row >= 0 and self.eraser.isChecked():
            self.eraser.setChecked(False)
        self.current = row + 1
        self.redraw()

    def contrast(self):
        return self.black.value(), max(self.black.value() + 1, self.white.value())

    # ---- the tilt: a plane has the places p, which are the voxels x = middle + matrix (p - middle)
    @property
    def tilted(self):
        return any(self.session.tilt)

    def matrix(self):
        from scipy.spatial.transform import Rotation
        return Rotation.from_euler('xyz', self.session.tilt, degrees=True).as_matrix()

    def spot(self):
        """Where the lines cross, as places of the three views."""
        return self.middle + self.matrix().T @ (self.focus - self.middle)

    def set_tilt(self, angles):
        before, tilt = self.spot(), list(self.session.tilt)
        for axis, a in angles.items():
            tilt[axis] = float(np.clip(round(a, 1), -MOST_TILT, MOST_TILT))
        if tuple(tilt) == self.session.tilt:
            return
        self.session.tilt = tuple(tilt)
        moved = self.spot() - before
        for view in self.views:                         # the crossing lines stay where they are
            if view.center:
                view.center = (view.center[0] + moved[view.right], view.center[1] + moved[view.up])
        self.tilt_changed()
        self.need_planes()
        self.redraw()

    def set_matrix(self, matrix):
        from scipy.spatial.transform import Rotation
        angles = Rotation.from_matrix(matrix).as_euler('xyz', degrees=True)
        if np.abs(angles).max() <= MOST_TILT:
            self.set_tilt(dict(enumerate(angles)))
        else:
            self.tell('The views tilt by up to %d degrees.' % MOST_TILT)

    def line_up(self):
        s = self.session
        found = lattice_view(s.picture, self.focus, s.size, self.window_size.value() / s.spacing,
                             self.matrix())
        if found is None:
            self.tell('Found no lattice in the window. Move it to a well ordered place (Shift + '
                      'drag), try another width, and check the object size.')
            return
        matrix, self.focus, distances, clear = found
        self.set_matrix(matrix)
        self.go(dict(enumerate(int(k) for k in np.round(self.spot()))))
        self.tell('Lined up with %s, %s apart. %.0f times above the noise%s.' % (
            'one set of lattice planes' if len(distances) == 1 else
            '%d sets of lattice planes' % len(distances),
            ', '.join('%.3g' % (d * s.spacing) for d in distances), clear,
            '' if clear >= 8 else ': not sure, look at it'))

    def tilt_changed(self):
        """Shows the tilt, and keeps the same voxel where the lines cross."""
        shape = np.array(self.session.volume.shape)
        reach = np.abs(self.matrix()).T @ (shape - 1)
        self.margin = [max(0, int(np.ceil((r - n + 1) / 2 - 1e-6))) for r, n in zip(reach, shape)]
        for (slider, box), a in zip(self.tilts, self.session.tilt):
            for control, value in ((slider, round(10 * a)), (box, a)):
                control.blockSignals(True)
                control.setValue(value)
                control.blockSignals(False)
        self.place = [int(np.clip(round(k), -m, n - 1 + m))
                      for k, m, n in zip(self.spot(), self.margin, shape)]
        self.show_places()

    def show_places(self):
        for slider, (axis, _, _) in zip(self.sliders, PLANES):
            slider.blockSignals(True)
            slider.setRange(-self.margin[axis], self.session.volume.shape[axis] - 1 + self.margin[axis])
            slider.setValue(self.place[axis])
            slider.blockSignals(False)

    def key(self, axis):
        return axis, self.place[axis], self.session.tilt

    def points(self, axis):
        """Of every place on the plane: the position in the volume (3, right, up), and the flat
        index of the nearest voxel, -1 outside."""
        key = self.key(axis)
        if self._points.get(axis, (None,))[0] != key:
            _, right, up = next(p for p in PLANES if p[0] == axis)
            shape = self.session.volume.shape
            u, v = (np.arange(-self.margin[a], shape[a] + self.margin[a]) - self.middle[a]
                    for a in (right, up))
            m = self.matrix()
            x = (m[:, right, None, None] * u[:, None] + m[:, up, None, None] * v
                 + (self.middle + m[:, axis] * (self.place[axis] - self.middle[axis]))[:, None, None])
            near = np.round(x).astype(np.int64)
            inside = np.all([(n >= 0) & (n < s) for n, s in zip(near, shape)], 0)
            flat = np.where(inside, (near[0] * shape[1] + near[1]) * shape[2] + near[2], -1)
            self._points[axis] = (key, x, flat)
        return self._points[axis][1:]

    def take(self, volume, axis):
        """The plane of a volume that a view shows, (right, up)."""
        if not self.tilted:
            return np.take(volume, self.place[axis], axis)
        flat = self.points(axis)[1]
        return np.where(flat >= 0, volume.reshape(-1)[flat], volume.dtype.type(0))

    # ---- painting
    def begin_stroke(self):
        self.before = {}

    def paint(self, view, a, b):
        """A line of the brush from voxel position a to b in a view."""
        painted, axis = self.session.painted, view.axis
        radius = max(0.5, self.brush.value() / 2)
        (u0, v0), (u1, v1) = a, b
        (nu, nv), (mu, mv) = view.sizes(), (self.margin[view.right], self.margin[view.up])
        us = slice(max(-mu, int(min(u0, u1) - radius - 1)), min(nu + mu, int(max(u0, u1) + radius + 2)))
        vs = slice(max(-mv, int(min(v0, v1) - radius - 1)), min(nv + mv, int(max(v0, v1) + radius + 2)))
        if us.start >= us.stop or vs.start >= vs.stop:
            return
        u, v = np.meshgrid(np.arange(us.start, us.stop) + 0.5, np.arange(vs.start, vs.stop) + 0.5,
                           indexing='ij')
        du, dv = u1 - u0, v1 - v0
        along = np.clip(((u - u0) * du + (v - v0) * dv) / max(du * du + dv * dv, 1e-9), 0, 1)
        distance2 = (u - u0 - along * du) ** 2 + (v - v0 - along * dv) ** 2
        # One voxel is always painted, also between voxel centers.
        distance2[(np.floor(u) == np.floor(u1)) & (np.floor(v) == np.floor(v1))] = 0
        # The voxels that the view shows there.
        i, j = np.nonzero(distance2 <= radius ** 2)
        flat = self.points(axis)[1][i + us.start + mu, j + vs.start + mv]
        flat = flat[flat >= 0]
        if self.ball.isChecked():
            flat = np.concatenate([flat, self.tube(view, a, b, radius)])
        flat = np.unique(flat)
        old = painted.reshape(-1)[flat]
        change = old != self.current
        for f, o in zip(flat[change].tolist(), old[change].tolist()):
            self.before.setdefault(f, o)
        painted.reshape(-1)[flat[change]] = self.current
        self.redraw()

    def tube(self, view, a, b, radius):
        """Flat indices of the voxels within a distance of the line from a to b in a view."""
        shape, ends = self.session.volume.shape, []
        for u, v in (a, b):
            p = np.array(self.place, float)
            p[view.right], p[view.up] = u - 0.5, v - 0.5
            ends.append(self.middle + self.matrix() @ (p - self.middle))
        first, last = ends
        low = np.maximum(0, np.floor(np.minimum(first, last) - radius)).astype(int)
        high = np.minimum(shape, np.ceil(np.maximum(first, last) + radius) + 1).astype(int)
        if (low >= high).any():
            return np.zeros(0, np.int64)
        x = np.stack(np.meshgrid(*map(np.arange, low, high), indexing='ij'), -1).reshape(-1, 3)
        along = last - first
        share = np.clip((x - first) @ along / max(along @ along, 1e-9), 0, 1)
        near = ((x - first - share[:, None] * along) ** 2).sum(1) <= radius ** 2 + 1e-9
        return np.ravel_multi_index(x[near].T, shape)

    def end_stroke(self):
        if self.before:
            self.history.append(self.before)
            del self.history[:-100]
            self.unsaved = True
            self.changed()
        self.before = None

    def undo(self):
        if self.history:
            old = self.history.pop()
            self.session.painted.reshape(-1)[list(old)] = list(old.values())
            self.changed()

    # ---- calculation
    def forget(self):
        self.generation += 1
        self.planes, self.full, self.asked = {}, None, set()
        self.redraw()

    def changed(self):
        """Labels or settings are new: the forest is out of date."""
        self.session.forest = None
        self.wanted = self.finishing = False
        self.bar.hide()
        self.generation += 1
        self.full, self.asked = None, set()
        self.redraw()
        if self.live.isChecked():
            self.wait.start()
        else:
            self.tell('Press "Train now" to use the changes.')

    def train(self):
        self.wait.stop()
        s, painted, generation = self.session, self.session.painted.copy(), self.generation

        def job(check):
            start = s.starting_labels()
            check()
            return generation, start, s.train(painted, check)
        self.tell('Training...')
        self.worker.ask('train', job, stops=('train', 'planes', 'full'))

    def need_planes(self):
        """Asks for the visible slices that are not calculated yet."""
        s, forest, generation = self.session, self.session.forest, self.generation
        if forest is None or self.full is not None:
            return
        keys = [self.key(p[0]) for p in PLANES]
        missing = [k for k in keys if self.planes.get(k, (None,))[0] != generation]
        if not missing or self.wanted:
            return

        voxels = [self.points(k[0])[1] for k in missing] if self.tilted else None

        def job(check):
            if voxels:
                return generation, dict(zip(missing, s.tilted_planes(forest, voxels, check)))
            return generation, {k: s.plane(forest, *k[:2], check) for k in missing}
        self.worker.ask('planes', job, stops=('planes',))

    def segment(self):
        s, generation = self.session, self.generation
        self.wanted = True
        if s.forest is None:
            self.train()
            return
        forest = s.forest

        def job(check):
            return generation, s.everything(forest, check, self.worker.progress.emit)
        self.bar.setValue(0)
        self.bar.show()
        self.tell('Segmenting the whole volume...')
        self.worker.ask('full', job, stops=('planes', 'full'))

    def finished(self, kind, result):
        generation = result[0]
        if generation != self.generation:
            return
        if kind == 'train':
            self.start_labels, self.session.forest = result[1:]
            if self.session.forest is None:
                self.planes, self.wanted, self.finishing = {}, False, False
                self.tell('Paint at least two classes, for example 1 on the background and 2 on an '
                          'object, or choose a threshold to start from.')
            elif self.wanted:
                self.segment()
            else:
                self.tell('Trained. Paint where the result is wrong.')
                self.need_planes()
        elif kind == 'planes':
            # Old slices stay until the new ones are there, so nothing flickers.
            self.planes.update({k: (generation, v) for k, v in result[1].items()})
            if len(self.planes) > 60:
                self.planes = {k: v for k, v in self.planes.items() if v[0] == generation}
        elif kind == 'full':
            self.full, self.wanted = result[1], False
            self.bar.hide()
            counts = np.bincount(self.full[0].ravel(), minlength=len(self.session.names) + 1)
            self.tell('Whole volume: ' + ', '.join('%s %.1f%%' % (n, 100 * c / self.full[0].size)
                                                   for n, c in zip(self.session.names, counts[1:])))
            if self.finishing:
                self.finish()
        self.redraw()

    def shown_plane(self, axis):
        if self.full is not None:
            classes, certainty = (self.take(a, axis) for a in self.full)
            return classes, np.where(classes > 0, certainty, 1)          # 0 is outside
        found = self.planes.get(self.key(axis))
        return found[1] if found else None

    def go(self, places):
        for axis, k in places.items():
            m = self.margin[axis]
            self.place[axis] = int(np.clip(k, -m, self.session.volume.shape[axis] - 1 + m))
        self.focus = self.middle + self.matrix() @ (np.array(self.place) - self.middle)
        self.show_places()
        self.need_planes()
        self.redraw()

    def go_to_doubt(self):
        if self.full is None:
            self.tell('Segment the whole volume first.')
            return
        from scipy.ndimage import uniform_filter
        width = max(3, int(self.session.size))
        doubt = uniform_filter(1 - self.full[1], width)
        doubt[uniform_filter((self.session.painted > 0).astype(np.float32), 2 * width) > 0] = 0
        place = np.unravel_index(int(doubt.argmax()), doubt.shape)
        self.focus = np.array(place, float)
        self.go(dict(enumerate(int(k) for k in np.round(self.spot()))))
        self.tell('The forest is least certain here. Paint the right class where the lines cross.')

    def redraw(self, *_):
        for view in self.views:
            view.update()

    def tell(self, text):
        self.message.setText(text)

    def show_error(self, text):
        self.wanted = self.finishing = False
        self.bar.hide()
        self.tell(text)

    # ---- files
    def save_session(self):
        path, _ = W.QFileDialog.getSaveFileName(self, 'Save session', 'painted.npz', 'Session (*.npz)')
        if path:
            self.session.save(path)
            self.unsaved = False
            self.tell('Saved %s' % path)

    def load_session(self):
        path, _ = W.QFileDialog.getOpenFileName(self, 'Load session', '', 'Session (*.npz)')
        if path:
            try:
                self.open_session(path)
            except Exception as exc:
                self.show_error('This is not a session: %s' % exc)

    def open_session(self, path):
        fits = self.session.load(path)
        self.from_session()
        if not fits:
            self.tell('The labels in this file belong to a volume of another size. Only the forest '
                      'and the settings are used.')

    def use(self):
        """Segments what is missing, then writes the result and closes."""
        self.finishing = True
        if self.full is None:
            self.segment()
        else:
            self.finish()

    def finish(self):
        self.finishing = False
        if self.folder:
            path = os.path.join(self.folder, 'result.npz')
        else:
            path, _ = W.QFileDialog.getSaveFileName(self, 'Save result', 'segmented.npz', '(*.npz)')
            if not path:
                return
        self.session.save(path + '.part', result=self.full[0], certainty=self.full[1])
        os.replace(path + '.part', path)
        self.used = True
        if self.folder:
            self.close()

    def watch(self, family):
        """Close when the operator is canceled or Tomviz is gone; painted labels are saved."""
        stop = os.path.join(self.folder, 'stop')
        self.family = QtCore.QTimer(self, interval=500)
        self.family.timeout.connect(
            lambda: self.leave() if os.path.exists(stop) or family.gone() else None)
        self.family.start()

    def rescue_name(self):
        name = ''.join(c if c.isalnum() or c in ' -_' else '_' for c in self.windowTitle())
        return name.replace('Paint and Train_', '').strip() or 'labels'

    def leave(self):
        self.family.stop()
        try:
            if self.unsaved and not self.used and self.session.painted.any():
                RESCUED.mkdir(parents=True, exist_ok=True)
                path = RESCUED / ('%s %s.npz' % (self.rescue_name(), time.strftime('%Y-%m-%d %H.%M.%S')))
                self.session.save(path)
                print('Painted labels saved in', path, flush=True)
        except Exception:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            os._exit(0)                 # also when a question is open or the forest is training

    def mention_rescued(self):
        files = sorted(RESCUED.glob(self.rescue_name() + ' 20*.npz'), key=lambda p: p.stat().st_mtime)
        if files:
            self.tell('Tomviz ended while you were painting. The labels are kept: press "Load '
                      'session" and open %s' % files[-1])

    def closeEvent(self, event):
        if self.unsaved and not self.used and self.isVisible():
            answer = W.QMessageBox.question(self, 'Paint and Train',
                                            'Close without using the result? What you painted is lost.')
            if answer != W.QMessageBox.Yes:
                event.ignore()
                return
        self.worker.close()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('data', help='.tif or .npy volume, or the folder of the operator')
    parser.add_argument('--size', type=float, default=8, help='width of an object, in voxels')
    args = parser.parse_args()
    folder, task = None, {}
    if os.path.isdir(args.data):
        folder = args.data
        task = json.loads(Path(folder, 'task.json').read_text(encoding='utf-8'))
        volume = np.load(os.path.join(folder, 'volume.npy'))
    elif args.data.lower().endswith('.npy'):
        volume = np.load(args.data)
    else:
        import tifffile
        volume = tifffile.imread(args.data)
    app = W.QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    session = Session(volume, task.get('size', args.size), task.get('spacing', 1), task.get('dark', False))
    session.start = task.get('start')
    if folder and os.path.isfile(os.path.join(folder, 'painted.npy')):
        session.painted = np.load(os.path.join(folder, 'painted.npy')).astype(np.uint8)
        while len(session.names) < min(session.painted.max(), len(COLORS)):
            session.names.append(NAMES[len(session.names)])
    window = PaintWindow(session, folder, 'Paint and Train: %s' % task.get('name', Path(args.data).name))
    if task.get('session'):
        window.open_session(task['session'])
    if folder:
        from operator_tools import Family
        window.watch(Family())
        if not task.get('session'):
            window.mention_rescued()
    window.show()
    window.raise_()
    window.activateWindow()
    if os.environ.get('PAINT_WINDOW_TEST') == 'painted':  # the tests: as if a stroke was painted
        window.unsaved = True
    elif os.environ.get('PAINT_WINDOW_TEST'):       # take the first result and close
        QtCore.QTimer.singleShot(500, window.use)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
