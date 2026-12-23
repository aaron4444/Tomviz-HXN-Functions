"""Restore sparse or noisy maps with a diffusion model guided by phase or HAADF.

The method is described in tomo_recon/fusion_diffusion.py, the operator is in inpainting.py.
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


class DiffusionFusion(tomviz.nodes.TransformNode):
    def transform(self, inputs, code_dir='', **parameters):
        return _load(code_dir, 'inpainting').run(self, 'diffusion', inputs, **parameters)


def preview(action, inputs, parameters, controls, show, check):
    """Called by the panel. show() adds one image; see OperatorPreviewWorker.py."""
    return _load(parameters.get('code_dir'), 'inpainting').preview('diffusion', action, inputs, parameters, controls,
                                                                   show, check)
