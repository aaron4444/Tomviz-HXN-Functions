"""Operator tester: try a Tomviz operator and its parameters outside Tomviz.

Load a dataset, pick an operator, change its parameters and run it, on all of the
data or on a part of it for speed. One parameter can be swept over several values.
Every run is kept, so results can be compared side by side or as a difference.

Operators come from Tomviz's operator folder (run setup_operators.py first) and run in their
own pixi environment through the same external process Tomviz uses. The files are read
again for every run, so edits to an operator take effect at once. Start it with the
ToMoBAR environment's Python:

    python operator_tester.py [data.emd]
"""
import argparse
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6 import QtCore, QtGui, QtWidgets as W
from tomviz_pipeline.core import Pipeline, PortData, SourceNode
from tomviz_pipeline.dataset import Dataset
from tomviz_pipeline.external import ExternalNodeExecutor
from tomviz_pipeline.io.emd import _write_emd, load_dataset
from tomviz_pipeline.nodes import register_builtins
from tomviz_pipeline.nodes.scriptable import ScriptableNode

from setup_operators import tomviz_folder

ROOT = Path(__file__).resolve().parent
SYSTEM_PATH = os.environ.get('PATH', '')
AXES = ('X', 'Y', 'Z / tilt')
# Values that describe the data, not the operator: carried over to the next operator.
SHARED = ('rotation_axis', 'axis_file')


# ---------------------------------------------------------------- data

def load(path):
    path = Path(path)
    if path.suffix.lower() not in ('.tif', '.tiff'):
        return load_dataset(path)
    stack = tifffile.imread(path)
    if stack.ndim != 3:
        raise ValueError('Expected a 3D TIFF stack, got shape %s' % (stack.shape,))
    return Dataset({path.stem: np.asfortranarray(stack.transpose(2, 1, 0))}, path.stem)


def save(path, data):
    """TIFF: active channel, one page per Z / tilt. EMD: every channel."""
    if Path(path).suffix.lower() in ('.tif', '.tiff'):
        tifffile.imwrite(path, np.ascontiguousarray(data.active_scalars.transpose(2, 1, 0)))
    else:
        _write_emd(path, data)


def part_of(data, active, x, y, every, all_channels):
    """New dataset with columns x, rows y (start, stop) and every n-th frame."""
    cut = (slice(*x), slice(*y), slice(None, None, every))
    out = Dataset({n: np.asfortranarray(data.scalars(n)[cut])
                   for n in (data.scalars_names if all_channels else [active])}, active)
    if data.tilt_angles is not None:
        out.tilt_angles = np.asarray(data.tilt_angles, float)[cut[2]]
    if data.spacing is not None:
        out.spacing = data.spacing
    out.tilt_axis = data.tilt_axis
    if out.tilt_angles is not None and out.tilt_axis is None:
        out.tilt_axis = 2
    if data.scan_ids is not None:
        out.scan_ids = np.asarray(data.scan_ids)[cut[2]]
    return out


def fit_axis_file(path, rotation_axis, x0, y0, shape, folder):
    """Copy of a rotation_axis.json whose pixel positions are those of the cut data."""
    axis = json.loads(Path(path).read_text())
    row0, column0 = (y0, x0) if int(rotation_axis) == 0 else (x0, y0)
    rows = shape[1] if int(rotation_axis) == 0 else shape[0]
    middle = (rows - 1) / 2                      # the old reference row may be cut away
    slope = np.tan(np.deg2rad(float(axis['axis_tilt_deg'])))
    axis['rotation_center'] = (float(axis['rotation_center']) - column0
                               + slope * (middle + row0 - float(axis['axis_reference_row'])))
    axis['axis_reference_row'] = middle
    target = Path(tempfile.mkdtemp(dir=folder)) / 'rotation_axis.json'
    target.write_text(json.dumps(axis))
    return str(target)


# ---------------------------------------------------------------- operators

@dataclass
class Operator:
    path: Path

    def __post_init__(self):
        self.spec = json.loads(self.path.read_text(encoding='utf-8'))
        self.label = self.spec.get('label', self.path.stem)
        self.parameters = self.spec.get('parameters', [])


@dataclass
class Run:
    number: int
    operator: str
    changed: dict
    data: object = None                          # Dataset, or None if there is no image
    status: str = 'waiting'
    seconds: float = 0.0
    values: dict = None                          # everything in the form
    path: Path = None                            # the operator's json
    input: object = None
    log: list = field(default_factory=list)

    @property
    def name(self):
        return 'Run %d: %s' % (self.number, self.operator)

    @property
    def settings(self):
        return ', '.join('%s = %s' % (k, os.path.basename(v) if isinstance(v, str) else v)
                         for k, v in self.changed.items()) or 'defaults'


class LogToRun(logging.Handler):
    """Problems starting the operator's process, and what the process wrote (details)."""
    def __init__(self, write):
        super().__init__()
        self.write, self.details = write, []

    def emit(self, record):
        if record.levelno >= logging.WARNING:
            self.write(record.getMessage() + '\n')
        else:
            self.details.append(record.getMessage())


class Runner:
    """Runs one operator in its environment and can stop it from another thread."""
    def __init__(self):
        self.stopped = False
        self.node = self.executor = None

    def cancel(self):
        self.stopped = True
        if self.node is not None:
            self.node.cancel_execution()
            self.executor.cancel(self.node)

    def run(self, operator, data, values, write):
        """Returns {output name: payload}; empty if canceled or failed."""
        spec = dict(operator.spec)
        env = spec.pop('tomviz_pipeline_env', None) or sys.prefix
        # Windows finds an environment's DLLs through PATH.
        folders = [env, *(os.path.join(env, *p) for p in (('Library', 'bin'), ('Scripts',),
                                                          ('bin',)))]
        os.environ['PATH'] = os.pathsep.join([*folders, SYSTEM_PATH])
        node = ScriptableNode(spec, operator.path.with_suffix('.py').read_text(encoding='utf-8'))
        node.set_parameters(**values)
        node.output_written.connect(lambda _node, text: write(text))
        pipeline, source = Pipeline(), SourceNode()
        port = node.input_ports()[0]
        kind = (spec.get('inputs') or [{'type': 'ImageData'}])[0]['type']
        out = source.add_output(port.name, kind)
        pipeline.add_node(source)
        pipeline.add_node(node)
        pipeline.create_link(out, port)
        out.set_data(PortData(data, kind))
        self.executor = ExternalNodeExecutor(env)
        node.node_executor = self.executor
        if self.executor.find_cli_executable() is None:
            raise RuntimeError('tomviz-pipeline not found in the environment %s' % env)
        self.node = node
        if self.stopped:
            return {}
        handler, logger = LogToRun(write), logging.getLogger('tomviz_pipeline')
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)
        try:
            ok = self.executor.execute(node)
        finally:
            logger.removeHandler(handler)
            self.node = None
        if not ok and not self.stopped:          # the traceback, if the operator raised
            write('\n'.join(handler.details) + '\n')
        # An operator stopped too late still delivers a result: keep it.
        return {p.name: p.data().payload for p in node.output_ports() if p.has_data()} if ok else {}


# ---------------------------------------------------------------- parameter form

class PathEdit(W.QWidget):
    def __init__(self, kind, value):
        super().__init__()
        self.kind = kind
        self.edit = W.QLineEdit(str(value))
        button = W.QToolButton(text='...')
        button.clicked.connect(self.browse)
        row = W.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.edit)
        row.addWidget(button)

    def browse(self):
        start = self.edit.text()
        if self.kind == 'directory':
            path = W.QFileDialog.getExistingDirectory(self, 'Choose folder', start)
        elif self.kind == 'save_file':
            path = W.QFileDialog.getSaveFileName(self, 'Save as', start)[0]
        else:
            path = W.QFileDialog.getOpenFileName(self, 'Choose file', start)[0]
        if path:
            self.edit.setText(os.path.normpath(path))


def shrink(box):
    """Let a drop-down list be narrower than its longest entry."""
    box.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(8)


class ParameterForm(W.QWidget):
    """Input fields built from the parameters in an operator's json."""
    def __init__(self, parameters):
        super().__init__()
        self.parameters = {p['name']: p for p in parameters}
        self.fields, self.labels = {}, {}
        form = W.QFormLayout(self)
        form.setFieldGrowthPolicy(W.QFormLayout.AllNonFixedFieldsGrow)
        for p in parameters:
            self.fields[p['name']] = editor = self._editor(p)
            label = W.QLabel(p.get('label', p['name']))
            label.setWordWrap(True)
            label.setFixedWidth(170)
            tip = '%s\n(%s)' % (p.get('description', ''), p['name'])
            label.setToolTip(tip.strip())
            editor.setToolTip(tip.strip())
            self.labels[p['name']] = label
            form.addRow(label, editor)
            self._watch(editor, p['name'])
        if not parameters:
            form.addRow(W.QLabel('This operator has no parameters.'))

    def _editor(self, p):
        kind, value = p['type'], p.get('default')
        if kind == 'bool':
            editor = W.QCheckBox()
        elif kind == 'enumeration':
            editor = W.QComboBox()
            for option in p['options']:
                for text, data in option.items():
                    editor.addItem(text, data)
            shrink(editor)
        elif kind == 'int':
            editor = W.QSpinBox()
            editor.setRange(int(p.get('minimum', -2**31)), int(p.get('maximum', 2**31 - 1)))
        elif kind == 'double':
            editor = W.QDoubleSpinBox()
            editor.setDecimals(int(p.get('precision', 6)))
            editor.setRange(float(p.get('minimum', -1e12)), float(p.get('maximum', 1e12)))
            if 'step' in p:
                editor.setSingleStep(float(p['step']))
        elif kind in ('file', 'save_file', 'directory'):
            return PathEdit(kind, value or '')
        else:
            editor = W.QLineEdit()
        # The wheel should scroll the form, not change a value by accident.
        editor.setFocusPolicy(QtCore.Qt.StrongFocus)
        editor.wheelEvent = lambda event: event.ignore()
        if value is not None:
            self._set(editor, value)
        return editor

    @staticmethod
    def _set(editor, value):
        if isinstance(editor, W.QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, W.QComboBox):
            index = editor.findData(value)
            editor.setCurrentIndex(index if index >= 0 else editor.findText(str(value)))
        elif isinstance(editor, W.QSpinBox):
            editor.setValue(int(value))
        elif isinstance(editor, W.QDoubleSpinBox):
            editor.setValue(float(value))
        else:
            getattr(editor, 'edit', editor).setText(str(value))

    @staticmethod
    def _get(editor):
        if isinstance(editor, W.QCheckBox):
            return editor.isChecked()
        if isinstance(editor, W.QComboBox):
            return editor.currentData()
        if isinstance(editor, (W.QSpinBox, W.QDoubleSpinBox)):
            return editor.value()
        return getattr(editor, 'edit', editor).text()

    def _watch(self, editor, name):
        signal = (editor.toggled if isinstance(editor, W.QCheckBox) else
                  editor.currentIndexChanged if isinstance(editor, W.QComboBox) else
                  editor.valueChanged if isinstance(editor, (W.QSpinBox, W.QDoubleSpinBox)) else
                  getattr(editor, 'edit', editor).textChanged)
        signal.connect(lambda *_: self._mark(name))

    def _mark(self, name):
        font = self.labels[name].font()
        font.setBold(name in self.changed())
        self.labels[name].setFont(font)

    def values(self):
        return {name: self._get(editor) for name, editor in self.fields.items()}

    def set_values(self, values):
        for name, value in values.items():
            if name in self.fields:
                self._set(self.fields[name], value)

    def changed(self, values=None):
        """The values that differ from the operator's defaults."""
        values = values or self.values()
        return {n: v for n, v in values.items()
                if 'default' in self.parameters[n] and v != self.parameters[n]['default']}

    def parse(self, name, text):
        """One sweep value typed by the user, checked against the parameter's limits."""
        p = self.parameters[name]
        text = text.strip()
        if p['type'] == 'bool':
            words = {'true': True, '1': True, 'yes': True, 'on': True,
                     'false': False, '0': False, 'no': False, 'off': False}
            if text.lower() not in words:
                raise ValueError('"%s" is not true or false' % text)
            return words[text.lower()]
        if p['type'] == 'enumeration':
            options = {str(k): v for o in p['options'] for k, v in o.items()}
            for label, value in options.items():
                if text.lower() in (label.lower(), str(value).lower()):
                    return value
            raise ValueError('"%s" is not one of: %s' % (text, ', '.join(options)))
        if p['type'] in ('int', 'double'):
            value = int(text) if p['type'] == 'int' else float(text)
            low, high = p.get('minimum', -np.inf), p.get('maximum', np.inf)
            if not low <= value <= high:
                raise ValueError('%s is outside %g to %g' % (text, low, high))
            return value
        return text


# ---------------------------------------------------------------- image comparison

class CompareView(W.QWidget):
    """Slices of two volumes, side by side or subtracted."""
    def __init__(self):
        super().__init__()
        self.items = {}                          # name -> Dataset
        self.pick = [W.QComboBox(), W.QComboBox()]
        self.mode = W.QComboBox()
        self.mode.addItems(['Side by side', 'Difference (right - left)'])
        self.axis = W.QComboBox()
        self.axis.addItems(['Slice along ' + a for a in AXES])
        self.axis.setCurrentIndex(2)
        self.same_scale = W.QCheckBox('Same gray scale')
        self.slider = W.QSlider(QtCore.Qt.Horizontal)
        self.where = W.QLabel()
        self.where.setMinimumWidth(90)
        self.canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
        toolbar = NavigationToolbar2QT(self.canvas, self)

        top = W.QHBoxLayout()
        for text, box in zip(('Left', 'Right'), self.pick):
            top.addWidget(W.QLabel(text))
            top.addWidget(box, 1)
        bottom = W.QHBoxLayout()
        for widget in (self.mode, self.axis, self.same_scale):
            bottom.addWidget(widget)
        bottom.addStretch(1)
        slide = W.QHBoxLayout()
        slide.addWidget(self.slider, 1)
        slide.addWidget(self.where)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addLayout(bottom)
        layout.addLayout(slide)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(toolbar)
        for box in self.pick:
            shrink(box)
            box.currentIndexChanged.connect(self.new_volume)
        self.axis.currentIndexChanged.connect(self.new_volume)
        self.mode.currentIndexChanged.connect(self.draw)
        self.same_scale.toggled.connect(self.draw)
        self.slider.valueChanged.connect(self.draw)

    def set_items(self, items, left=None, right=None):
        self.items = items
        for box, wanted in zip(self.pick, (left, right)):
            keep = wanted or box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(list(items))
            box.setCurrentIndex(max(box.findText(keep), 0) if items else -1)
            box.blockSignals(False)
        self.new_volume()

    def volumes(self):
        return [self.items[b.currentText()].active_scalars for b in self.pick
                if b.currentText() in self.items]

    def new_volume(self, *_):
        volumes = self.volumes()
        if volumes:
            count = max(v.shape[self.axis.currentIndex()] for v in volumes)
            fraction = self.slider.value() / max(self.slider.maximum(), 1)
            first = self.slider.maximum() == 99 and self.slider.value() == 0
            self.slider.blockSignals(True)
            self.slider.setRange(0, count - 1)
            self.slider.setValue(count // 2 if first else round(fraction * (count - 1)))
            self.slider.blockSignals(False)
        self.draw()

    def images(self):
        axis, index = self.axis.currentIndex(), self.slider.value()
        # A volume with fewer slices shows its slice at the same relative depth.
        result = []
        for v in self.volumes():
            i = round(index * (v.shape[axis] - 1) / max(self.slider.maximum(), 1))
            result.append((i, np.asarray(np.take(v, i, axis=axis), dtype=np.float32).T))
        return result

    def draw(self, *_):
        figure = self.canvas.figure
        figure.clear()
        images = self.images()
        self.where.setText('%d / %d' % (self.slider.value(), self.slider.maximum()))
        if len(images) == 2:
            names = [b.currentText() for b in self.pick]
            if self.mode.currentIndex() == 1:
                self._difference(figure, images)
            else:
                self._side_by_side(figure, images, names)
        self.canvas.draw_idle()

    @staticmethod
    def _range(image):
        good = image[np.isfinite(image)]
        low, high = np.percentile(good, (0.5, 99.5)) if good.size else (0, 1)
        return (low, high) if high > low else (low, low + 1)

    def _side_by_side(self, figure, images, names):
        ranges = [self._range(image) for _, image in images]
        if self.same_scale.isChecked():
            ranges = [(min(r[0] for r in ranges), max(r[1] for r in ranges))] * 2
        same = images[0][1].shape == images[1][1].shape
        axes = figure.subplots(1, 2, sharex=same, sharey=same)     # zoom both together
        horizontal, vertical = [a for i, a in enumerate(AXES) if i != self.axis.currentIndex()]
        for ax, (i, image), name, (low, high) in zip(axes, images, names, ranges):
            shown = ax.imshow(image, cmap='gray', vmin=low, vmax=high, origin='lower',
                              aspect='auto' if 'tilt' in vertical and image.shape[0] < 5 else 'equal')
            ax.set_title('%s\nslice %d' % (name, i), fontsize=9)
            ax.set_xlabel(horizontal)
            ax.set_ylabel(vertical)
            figure.colorbar(shown, ax=ax, shrink=0.7)

    def _difference(self, figure, images):
        ax = figure.subplots()
        (_, left), (_, right) = images
        volumes = self.volumes()
        if volumes[0].shape != volumes[1].shape:
            ax.axis('off')
            ax.text(.5, .5, 'No difference image: the two volumes have different sizes,\n'
                    '%s and %s.' % (volumes[0].shape, volumes[1].shape), ha='center')
            return
        delta = right - left
        good = np.abs(delta[np.isfinite(delta)])
        limit = float(np.percentile(good, 99.5)) if good.size else 0
        limit = limit or (float(good.max()) if good.size else 0) or 1
        shown = ax.imshow(delta, cmap='RdBu_r', vmin=-limit, vmax=limit, origin='lower')
        ax.set_title('right - left, slice %d, RMS %.4g'
                     % (images[0][0], np.sqrt(np.nanmean(delta**2))), fontsize=9)
        figure.colorbar(shown, ax=ax, shrink=0.7)


# ---------------------------------------------------------------- main window

class Tester(W.QMainWindow):
    text_ready = QtCore.Signal(object, str)      # run, text
    run_ready = QtCore.Signal(object)            # run
    all_ready = QtCore.Signal()
    COLUMNS = ('Run', 'Operator', 'Status', 'Time (s)', 'Size', 'Min', 'Max', 'Mean',
               'RMS change', 'Settings changed')

    def __init__(self, operators=None):
        super().__init__()
        self.setWindowTitle('HXN operator tester')
        self.resize(1450, 900)
        self.folder = Path(operators or tomviz_folder())
        self.data = self.runner = self.thread = self.form = None
        self.runs, self.remembered, self.shared = [], {}, {}
        self.input_name, self.count = 'Input', 0
        self._build()
        self.text_ready.connect(self.add_text)
        self.run_ready.connect(self.show_run)
        self.all_ready.connect(self.finished)
        self.load_operators()
        self.update_buttons()

    # ---- layout
    def _build(self):
        self.open_button = W.QPushButton('Open data...')
        self.open_button.clicked.connect(self.choose_file)
        self.file_label = W.QLabel('EMD, Data Exchange HDF5 or a 3D TIFF stack')
        self.file_label.setWordWrap(True)
        self.channel = W.QComboBox()
        self.channel.currentTextChanged.connect(self.show_input)
        self.only_active = W.QCheckBox('Send only the active channel (faster)', checked=True)
        self.partial = W.QCheckBox('Use only part of the data (faster)')
        self.ranges = [W.QSpinBox() for _ in range(4)]
        self.every = W.QSpinBox(minimum=1, maximum=1000)
        self.partial.toggled.connect(self.update_buttons)
        grid = W.QGridLayout()
        for row, (text, first) in enumerate((('X from', 0), ('Y from', 2))):
            grid.addWidget(W.QLabel(text), row, 0)
            grid.addWidget(self.ranges[first], row, 1)
            grid.addWidget(W.QLabel('up to'), row, 2)
            grid.addWidget(self.ranges[first + 1], row, 3)
        grid.addWidget(W.QLabel('Use every n-th projection'), 2, 0, 1, 3)
        grid.addWidget(self.every, 2, 3)
        data_box = W.QGroupBox('1. Data')
        layout = W.QVBoxLayout(data_box)
        layout.addWidget(self.open_button)
        layout.addWidget(self.file_label)
        line = W.QHBoxLayout()
        line.addWidget(W.QLabel('Active channel'))
        line.addWidget(self.channel, 1)
        layout.addLayout(line)
        layout.addWidget(self.only_active)
        layout.addWidget(self.partial)
        layout.addLayout(grid)

        self.operator_box = W.QComboBox()
        self.operator_box.currentIndexChanged.connect(self.show_operator)
        self.description = W.QLabel(wordWrap=True)
        self.scroll = W.QScrollArea(widgetResizable=True)
        self.scroll.setMinimumHeight(180)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        reset = W.QPushButton('Reset to defaults')
        reset.clicked.connect(self.reset)
        operator_box = W.QGroupBox('2. Operator and parameters (changed ones are bold)')
        layout = W.QVBoxLayout(operator_box)
        layout.addWidget(self.operator_box)
        layout.addWidget(self.description)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(reset)

        self.sweep = W.QCheckBox('Try several values of')
        self.sweep_name = W.QComboBox()
        self.sweep_values = W.QLineEdit(placeholderText='for example 0.5, 1, 2')
        self.sweep.toggled.connect(self.update_buttons)
        self.run_button = W.QPushButton('Run')
        self.run_button.clicked.connect(self.start)
        self.cancel_button = W.QPushButton('Cancel')
        self.cancel_button.clicked.connect(self.cancel)
        run_box = W.QGroupBox('3. Run')
        layout = W.QGridLayout(run_box)
        layout.addWidget(self.sweep, 0, 0)
        layout.addWidget(self.sweep_name, 0, 1)
        layout.addWidget(self.sweep_values, 1, 0, 1, 2)
        layout.addWidget(self.run_button, 2, 0)
        layout.addWidget(self.cancel_button, 2, 1)
        layout.setColumnStretch(1, 1)

        left = W.QWidget()
        layout = W.QVBoxLayout(left)
        layout.addWidget(data_box)
        layout.addWidget(operator_box, 1)
        layout.addWidget(run_box)
        left.setMinimumWidth(390)

        self.view = CompareView()
        self.table = W.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.select_run)
        self.log = W.QPlainTextEdit(readOnly=True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.buttons = {}
        actions = W.QHBoxLayout()
        for text, slot, tip in (
                ('Save result...', self.save_result, 'EMD keeps every channel; TIFF the active one'),
                ('Use result as input', self.use_result, 'Try the next operator on this result'),
                ('Load these settings', self.load_settings, 'Put this run\'s values in the form'),
                ('Copy settings', self.copy_settings, 'Copy the changed values as text'),
                ('Remove run', self.remove_run, 'Frees the memory of this result')):
            self.buttons[text] = button = W.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            actions.addWidget(button)
        actions.addStretch(1)
        results = W.QWidget()
        layout = W.QVBoxLayout(results)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(actions)
        right = W.QSplitter(QtCore.Qt.Vertical)
        for widget, stretch in ((self.view, 6), (results, 2), (self.log, 2)):
            right.addWidget(widget)
            right.setStretchFactor(right.count() - 1, stretch)
        right.setSizes([520, 190, 150])
        both = W.QSplitter()
        both.addWidget(left)
        both.addWidget(right)
        both.setStretchFactor(1, 1)
        self.setCentralWidget(both)
        self.setAcceptDrops(True)

    # ---- data
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.thread is None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.open(event.mimeData().urls()[0].toLocalFile())

    def choose_file(self):
        path = W.QFileDialog.getOpenFileName(
            self, 'Open data', '', 'Data (*.emd *.h5 *.hdf5 *.tif *.tiff);;All files (*)')[0]
        if path:
            self.open(path)

    def open(self, path, title=None):
        W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            data = load(path)
        except Exception as exc:
            W.QApplication.restoreOverrideCursor()
            W.QMessageBox.warning(self, 'Could not open the data', '%s\n\n%s' % (path, exc))
            return
        W.QApplication.restoreOverrideCursor()
        self.set_data(data, title or Path(path).name)

    def set_data(self, data, title):
        """A new input. Earlier runs stay in the list for comparison."""
        self.data = data
        shape = data.active_scalars.shape
        angles = data.tilt_angles
        self.file_label.setText('%s\n%d x %d x %d, %s' % (
            title, *shape, 'no tilt angles' if angles is None else
            'tilt %.1f to %.1f deg' % (np.min(angles), np.max(angles))))
        for i, spin in enumerate(self.ranges):
            size = shape[i // 2]
            spin.setRange(i % 2, size - 1 + i % 2)
            spin.setValue(size if i % 2 else 0)
        self.every.setMaximum(max(shape[2] // 2, 1))
        self.every.setValue(1)
        self.channel.blockSignals(True)
        self.channel.clear()
        self.channel.addItems(data.scalars_names)
        self.channel.setCurrentText(data.active_name)
        self.channel.blockSignals(False)
        self.show_input()
        self.update_buttons()

    def show_input(self, *_):
        if self.data is not None:
            if self.channel.currentText():
                self.data.active_name = self.channel.currentText()
            self.view.set_items(self.images())

    def images(self):
        items = {} if self.data is None else {self.input_name: self.data}
        for run in self.runs:
            if run.data is not None:
                if self.data is None or run.input.active_scalars.shape != \
                        self.data.active_scalars.shape:
                    items['Input of run %d' % run.number] = run.input
                items[run.name] = run.data
        return items

    def chosen_part(self):
        """The input dataset for a run, and (first x, first y) or None if x and y are whole."""
        shape = self.data.active_scalars.shape
        x, y, every = (0, shape[0]), (0, shape[1]), 1
        if self.partial.isChecked():
            a = [spin.value() for spin in self.ranges]
            x, y, every = (a[0], a[1]), (a[2], a[3]), self.every.value()
            if x[0] >= x[1] or y[0] >= y[1]:
                raise ValueError('The part of the data is empty: "from" must be below "up to".')
        data = part_of(self.data, self.channel.currentText(), x, y, every,
                       not self.only_active.isChecked())
        whole = x == (0, shape[0]) and y == (0, shape[1])
        return data, None if whole else (x[0], y[0])

    def fit_files(self, values, data, corner, folder):
        """Parameter values with the geometry files matched to the chosen part."""
        if values.get('transforms_file') and data.active_scalars.shape != \
                self.data.active_scalars.shape:
            raise ValueError('The transforms file describes the full data. Clear it, or '
                             'untick "Use only part of the data".')
        if corner and os.path.isfile(values.get('axis_file', '')):
            values = dict(values, axis_file=fit_axis_file(
                values['axis_file'], values.get('rotation_axis', 0), *corner,
                data.active_scalars.shape, folder))
        return values

    # ---- operators
    def load_operators(self):
        self.operator_box.blockSignals(True)
        for path in sorted(self.folder.glob('*.json'), key=lambda p: Operator(p).label.lower()):
            if path.stem != 'OpenOperatorTester':
                self.operator_box.addItem(Operator(path).label, str(path))
        self.operator_box.blockSignals(False)
        if self.operator_box.count():
            self.show_operator()
        else:
            self.description.setText('No operators in %s.\nRun setup_operators.py first.'
                                     % self.folder)

    def remember(self):
        if self.form is not None:
            values = self.form.values()
            self.remembered[self.operator.path] = values
            changed = self.form.changed()
            self.shared.update({k: values[k] for k in SHARED
                                if k in changed or (k in values and k in self.shared)})

    def show_operator(self, *_):
        self.remember()
        self.operator = Operator(Path(self.operator_box.currentData()))
        self.description.setText(self.operator.spec.get('description', ''))
        self.form = ParameterForm(self.operator.parameters)
        self.form.set_values(self.remembered.get(self.operator.path, {}))
        self.form.set_values(self.shared)
        self.scroll.setWidget(self.form)
        self.sweep_name.clear()
        for p in self.operator.parameters:
            if p['type'] in ('int', 'double', 'bool', 'enumeration'):
                self.sweep_name.addItem(p.get('label', p['name']), p['name'])

    def reset(self):
        self.form.set_values({p['name']: p['default'] for p in self.operator.parameters
                              if 'default' in p})

    # ---- running
    def start(self):
        if self.thread is not None or self.data is None:
            return
        try:
            self.operator = Operator(self.operator.path)       # pick up edits
            base = self.form.values()
            jobs = [base]
            if self.sweep.isChecked():
                name = self.sweep_name.currentData()
                texts = [t for t in re.split(r'[,;]', self.sweep_values.text()) if t.strip()]
                if not name or not texts:
                    raise ValueError('Type the values to try, separated by commas.')
                jobs = [dict(base, **{name: self.form.parse(name, t)}) for t in texts]
            folder = tempfile.TemporaryDirectory(prefix='operator-tester-')
            data, corner = self.chosen_part()
            actual = [self.fit_files(values, data, corner, folder.name) for values in jobs]
        except Exception as exc:
            W.QMessageBox.warning(self, 'Cannot run', str(exc))
            return
        batch = []
        for values, used in zip(jobs, actual):
            changed = self.form.changed(values)
            if self.sweep.isChecked():           # always show the value being tried, first
                name = self.sweep_name.currentData()
                changed = {name: values[name], **changed}
            self.count += 1
            run = Run(self.count,
                      self.operator.path.stem, changed)
            run.values, run.path, run.input = values, self.operator.path, data
            self.runs.append(run)
            batch.append((run, used))
            self.add_row(run)
        self.runner = Runner()
        self.thread = threading.Thread(target=self._work, daemon=True,
                                       args=(self.runner, self.operator, data, batch, folder))
        self.update_buttons()
        self.thread.start()

    def _work(self, runner, operator, data, batch, folder):
        with folder:
            for run, values in batch:
                write = lambda text, run=run: self.text_ready.emit(run, text)
                if runner.stopped:
                    run.status = 'canceled'
                    self.run_ready.emit(run)
                    continue
                run.status = 'running'
                self.run_ready.emit(run)
                began = time.time()
                try:
                    # Older operators change their input, so each run gets its own copy.
                    own = Dataset({n: data.scalars(n).copy(order='F') for n in data.scalars_names},
                                  data.active_name)
                    for name in ('tilt_angles', 'spacing', 'tilt_axis', 'scan_ids'):
                        if getattr(data, name) is not None:
                            setattr(own, name, getattr(data, name))
                    outputs = runner.run(operator, own, values, write)
                    for name, value in outputs.items():
                        if hasattr(value, 'active_scalars'):
                            run.data = run.data if run.data is not None else value
                        else:
                            write(describe(name, value))
                    run.status = 'done' if outputs else 'canceled' if runner.stopped else 'FAILED'
                except Exception:
                    run.status = 'FAILED'
                    write(traceback.format_exc())
                run.seconds = time.time() - began
                self.run_ready.emit(run)
        self.all_ready.emit()

    def cancel(self):
        if self.runner is not None:
            self.cancel_button.setEnabled(False)
            self.cancel_button.setText('Stopping...')
            self.runner.cancel()

    def finished(self):
        self.thread = self.runner = None
        self.update_buttons()

    def closeEvent(self, event):
        if self.runner is not None:              # do not leave a calculation behind
            self.runner.cancel()
            self.thread.join(20)
        event.accept()

    # ---- results
    def add_row(self, run):
        self.table.insertRow(self.table.rowCount())
        self.fill_row(run)

    def fill_row(self, run):
        cells = [str(run.number), run.operator, run.status,
                 '%.1f' % run.seconds if run.seconds else '', '', '', '', '', '', run.settings]
        if run.data is not None:
            out = run.data.active_scalars
            before = run.input.active_scalars
            finite = out[np.isfinite(out)] if out.dtype.kind == 'f' else out
            cells[4] = ' x '.join(map(str, out.shape))
            if finite.size:
                cells[5:8] = ['%.4g' % f(finite) for f in (np.min, np.max, np.mean)]
            if out.shape == before.shape:
                cells[8] = '%.4g' % np.sqrt(np.nanmean((out.astype(np.float64) - before)**2))
        row = self.runs.index(run)
        for column, text in enumerate(cells):
            item = W.QTableWidgetItem(text)
            item.setToolTip(text)
            if run.status == 'FAILED':
                item.setForeground(QtGui.QColor('#b00020'))
            self.table.setItem(row, column, item)
        for column in range(len(cells) - 1):
            self.table.resizeColumnToContents(column)

    def show_run(self, run):
        self.fill_row(run)
        self.table.selectRow(self.runs.index(run))
        if run.data is not None:
            items, own = self.images(), 'Input of run %d' % run.number
            comparable = own in items and run.input.active_scalars.shape == \
                run.data.active_scalars.shape
            self.view.set_items(items, left=own if comparable else None, right=run.name)
        self.update_buttons()

    def current(self):
        rows = self.table.selectionModel().selectedRows()
        return self.runs[rows[0].row()] if rows else None

    def select_run(self):
        run = self.current()
        self.log.setPlainText(''.join(run.log) if run else '')
        self.log.moveCursor(QtGui.QTextCursor.End)
        if run is not None and run.data is not None and run.name in self.view.items:
            self.view.pick[1].setCurrentText(run.name)
        self.update_buttons()

    def add_text(self, run, text):
        run.log.append(text)
        if run is self.current():
            self.log.moveCursor(QtGui.QTextCursor.End)
            self.log.insertPlainText(text)
            self.log.moveCursor(QtGui.QTextCursor.End)

    def save_result(self):
        run = self.current()
        path = W.QFileDialog.getSaveFileName(self, 'Save result', run.operator + '.emd',
                                             'EMD, all channels (*.emd);;TIFF, active channel (*.tif)')[0]
        if path:
            try:
                save(path, run.data)
            except Exception as exc:
                W.QMessageBox.warning(self, 'Could not save', str(exc))

    def use_result(self):
        run = self.current()
        self.input_name = 'Input (%s)' % run.name
        self.partial.setChecked(False)
        self.set_data(run.data, 'Result of ' + run.name)

    def load_settings(self):
        run = self.current()
        self.operator_box.setCurrentIndex(self.operator_box.findData(str(run.path)))
        self.form.set_values(run.values)

    def copy_settings(self):
        run = self.current()
        W.QApplication.clipboard().setText('%s: %s' % (run.operator, run.settings))

    def remove_run(self):
        run = self.current()
        self.table.removeRow(self.runs.index(run))
        self.runs.remove(run)
        self.view.set_items(self.images())
        self.update_buttons()

    def update_buttons(self, *_):
        busy, run = self.thread is not None, self.current()
        self.run_button.setEnabled(not busy and self.data is not None and self.form is not None)
        self.run_button.setText('Running...' if busy else 'Run')
        self.cancel_button.setEnabled(busy and not self.runner.stopped)
        self.cancel_button.setText('Stopping...' if busy and self.runner.stopped else 'Cancel')
        self.open_button.setEnabled(not busy)
        for widget in (*self.ranges, self.every):
            widget.setEnabled(self.partial.isChecked())
        for widget in (self.sweep_name, self.sweep_values):
            widget.setEnabled(self.sweep.isChecked())
        has_image = run is not None and run.data is not None
        for text, enabled in (('Save result...', has_image),
                              ('Use result as input', has_image and not busy),
                              ('Load these settings', run is not None),
                              ('Copy settings', run is not None),
                              ('Remove run', run is not None and not busy)):
            self.buttons[text].setEnabled(enabled)


def describe(name, value):
    """Text for outputs that are not images, such as the BRISQUE score table."""
    columns = getattr(value, 'columns', None)
    if not columns:
        return '%s: %s\n' % (name, value)
    rows = zip(*columns.values())
    lines = ['\t'.join(columns)] + ['\t'.join('%.5g' % v if isinstance(v, (float, np.floating))
                                              else str(v) for v in row) for row in rows]
    return '\n%s\n%s\n' % (name, '\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', nargs='?', help='dataset to open')
    parser.add_argument('--operators', type=Path, default=tomviz_folder())
    parser.add_argument('--from-tomviz', action='store_true',
                        help='data is a temporary copy: delete it after loading')
    args = parser.parse_args()
    register_builtins()
    if sys.platform == 'win32':                  # white like Tomviz, also in dark mode
        os.environ.setdefault('QT_QPA_PLATFORM', 'windows:darkmode=0')
    app = W.QApplication(sys.argv[:1])
    window = Tester(args.operators)
    window.show()
    window.showNormal()                          # even if started from a minimized console
    if args.data:
        window.open(args.data, 'Data sent from Tomviz' if args.from_tomviz else None)
        if args.from_tomviz:
            Path(args.data).unlink(missing_ok=True)
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
