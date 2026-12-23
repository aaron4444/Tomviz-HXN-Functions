"""Fuse EDS or EELS element maps with the HAADF image of the same area.

Inputs: the maps and the HAADF image, single images or tilt series. Images are matched by
tilt angle. The method is described in tomo_recon/fuse_modalities.py, the operator is in
fusion_2d.py.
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


class FuseHAADF(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        return _load(code_dir, 'fusion_2d').run(self, 'haadf', inputs, **parameters)


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see OperatorPreviewWorker.py."""
    return _load(parameters.get('code_dir'), 'fusion_2d').preview('haadf', action, inputs, parameters, controls,
                                                                  show, check)
