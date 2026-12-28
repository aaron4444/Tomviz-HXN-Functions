"""Save intermediate volumes of an iterative reconstruction."""
import os
import re
import time

import numpy as np


class IntermediateSaver:
    """Call it after every iteration; it writes every Nth volume as a float32 TIFF.

    Each run gets its own time-stamped folder, so earlier results are never
    overwritten. TIFF pages are detector rows, i.e. slices across the rotation axis.
    """
    def __init__(self, folder, every, name):
        self.every = int(every)
        self.path = os.path.join(folder, '%s_%s' % (name, time.strftime('%Y%m%d-%H%M%S')))
        os.makedirs(self.path)
        print('  saving every %d iteration(s) to %s' % (self.every, self.path), flush=True)

    def __call__(self, iteration, volume):
        if iteration % self.every:
            return
        import tifffile
        volume = volume.get() if hasattr(volume, 'get') else volume     # CuPy -> NumPy
        tifffile.imwrite(os.path.join(self.path, 'iteration_%04d.tif' % iteration),
                         np.asarray(volume, dtype=np.float32))


def make_saver(folder, every, name, channel=''):
    """None if saving is off (every = 0). channel becomes part of the folder name."""
    if int(every) <= 0:
        return None
    folder = (folder or '').strip()
    if not folder:
        raise ValueError('Choose a save folder for the intermediate results, or set '
                         '"Save every N iterations" to 0')
    if channel:
        name += '_' + re.sub(r'[^\w.-]+', '_', channel)
    return IntermediateSaver(folder, every, name)
