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
STARTS = (('nothing: only what I paint', None), ('local threshold (Otsu in small cubes)', 'local'),
          ('one threshold (Otsu)', 'global'), ('my own level', 'level'))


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
                    factor=self.factor, level=self.level, dark=self.dark)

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
    changes the slice, Ctrl + wheel zooms, Shift + click moves the other planes here."""
    stroke = QtCore.Signal()
    moved = QtCore.Signal()
    large = QtCore.Signal(object)

    def __init__(self, window, plane):
        super().__init__()
        self.window_, (self.axis, self.right, self.up) = window, plane
        self.zoom, self.center, self.drag, self.last, self.mouse = None, None, None, None, None
        self.setMinimumSize(180, 160)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

    # Geometry: voxel (u, v) is drawn with u to the right and v up.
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
        """This slice of a volume as a picture: rows from the top."""
        return np.take(volume, self.window_.place[self.axis], self.axis).T[::-1]

    def paintEvent(self, _):
        w = self.window_
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 24, 24))
        gray = np.ascontiguousarray(self.cut(w.session.picture)).astype(np.float32)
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
        target = QtCore.QRectF(x0, y0 - nv * zoom, nu * zoom, nv * zoom)
        p.drawImage(target, QtGui.QImage(image.data, nu, nv, 3 * nu, QtGui.QImage.Format_RGB888))
        # Where the other two planes are.
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 70), 1))
        x = x0 + (w.place[self.right] + 0.5) * zoom
        y = y0 - (w.place[self.up] + 0.5) * zoom
        p.drawLine(QtCore.QPointF(x, target.top()), QtCore.QPointF(x, target.bottom()))
        p.drawLine(QtCore.QPointF(target.left(), y), QtCore.QPointF(target.right(), y))
        if self.mouse is not None:
            color = QtGui.QColor(*COLORS[w.current - 1]) if w.current else QtGui.QColor(255, 255, 255)
            p.setPen(QtGui.QPen(color, 1.5))
            r = w.brush.value() / 2 * zoom
            p.drawEllipse(self.mouse, r, r)
        p.setPen(QtGui.QColor(255, 255, 255))
        p.drawText(8, 18, '%s%s   %s = %d of %d' % (
            'XYZ'[self.right], 'XYZ'[self.up], 'XYZ'[self.axis], w.place[self.axis],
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
            self.window_.go({self.right: int(u), self.up: int(v)})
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
        elif self.drag:
            start, zoom, (cu, cv) = self.drag
            d = self.mouse - start
            self.zoom, self.center = zoom, (cu - d.x() / zoom, cv + d.y() / zoom)
        self.update()

    def mouseReleaseEvent(self, _):
        self.drag = None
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
            'Shift + click: show this place in all views.  Double right click: whole slice.')

        def key(keys, action):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=action)
        for i in range(len(COLORS)):
            key(str(i + 1), lambda i=i: i < self.classes.count() and self.pick(i))
        key('E', self.eraser.toggle)
        key('Ctrl+Z', self.undo)
        key('T', self.train)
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
        for slider, plane in zip(self.sliders, PLANES):
            slider.blockSignals(True)
            slider.setValue(self.place[plane[0]])
            slider.blockSignals(False)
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

    # ---- painting
    def begin_stroke(self):
        self.before = {}

    def paint(self, view, a, b):
        """A line of the brush from voxel position a to b in a view."""
        painted, axis = self.session.painted, view.axis
        radius = max(0.5, self.brush.value() / 2)
        (u0, v0), (u1, v1) = a, b
        nu, nv = view.sizes()
        us = slice(max(0, int(min(u0, u1) - radius - 1)), min(nu, int(max(u0, u1) + radius + 2)))
        vs = slice(max(0, int(min(v0, v1) - radius - 1)), min(nv, int(max(v0, v1) + radius + 2)))
        if us.start >= us.stop or vs.start >= vs.stop:
            return
        u, v = np.meshgrid(np.arange(us.start, us.stop) + 0.5, np.arange(vs.start, vs.stop) + 0.5,
                           indexing='ij')
        du, dv = u1 - u0, v1 - v0
        along = np.clip(((u - u0) * du + (v - v0) * dv) / max(du * du + dv * dv, 1e-9), 0, 1)
        distance2 = (u - u0 - along * du) ** 2 + (v - v0 - along * dv) ** 2
        # One voxel is always painted, also between voxel centers.
        distance2[(np.floor(u) == np.floor(u1)) & (np.floor(v) == np.floor(v1))] = 0
        here = self.place[axis]
        reach = int(radius) if self.ball.isChecked() else 0
        for k in range(max(0, here - reach), min(painted.shape[axis], here + reach + 1)):
            i, j = np.nonzero(distance2 + (k - here) ** 2 <= radius ** 2)
            where = [None] * 3
            where[axis] = np.full(len(i), k)
            where[view.right], where[view.up] = i + us.start, j + vs.start
            flat = np.ravel_multi_index(where, painted.shape)
            old = painted.ravel()[flat]
            change = old != self.current
            for f, o in zip(flat[change].tolist(), old[change].tolist()):
                self.before.setdefault(f, o)
            painted.reshape(-1)[flat[change]] = self.current
        self.redraw()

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
        keys = [(p[0], self.place[p[0]]) for p in PLANES]
        missing = [k for k in keys if self.planes.get(k, (None,))[0] != generation]
        if not missing or self.wanted:
            return

        def job(check):
            return generation, {k: s.plane(forest, *k, check) for k in missing}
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
            return tuple(np.take(a, self.place[axis], axis) for a in self.full)
        found = self.planes.get((axis, self.place[axis]))
        return found[1] if found else None

    def go(self, places):
        for axis, k in places.items():
            self.place[axis] = int(np.clip(k, 0, self.session.volume.shape[axis] - 1))
        for slider, plane in zip(self.sliders, PLANES):
            slider.blockSignals(True)
            slider.setValue(self.place[plane[0]])
            slider.blockSignals(False)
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
        self.go(dict(enumerate(place)))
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
    window.show()
    window.raise_()
    window.activateWindow()
    if os.environ.get('PAINT_WINDOW_TEST'):         # the tests: take the first result and close
        QtCore.QTimer.singleShot(500, window.use)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
