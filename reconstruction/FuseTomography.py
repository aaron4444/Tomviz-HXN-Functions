"""3D fusion: reconstruct all elements together with the ptychographic phase.

Input: an aligned tilt series with the element maps and "Phase_on_maps", which Fuse XRF,
Phase & Probe adds. The method is described in tomo_recon/fuse_tomography.py, the operator
is in fusion_3d.py.
"""
import os
import sys

import tomviz.nodes


def _load(code_dir, module):
    code_dir = (code_dir or '').strip()
    if code_dir:
        if not os.path.isdir(code_dir):
            raise ValueError('Code folder not found: %s' % code_dir)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
    return __import__(module)


class FuseTomography(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        return _load(code_dir, 'fusion_3d').run(self, 'phase', inputs, **parameters)


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see OperatorPreviewWorker.py."""
    return _load(parameters.get('code_dir'), 'fusion_3d').preview('phase', action, inputs, parameters, controls,
                                                                  show, check)
