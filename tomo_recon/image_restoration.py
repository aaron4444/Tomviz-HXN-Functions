"""Run a 2D image-restoration network over one image or every image of a stack.

Shared by the NAFNet and SCUNet operators. Images are taken along one array axis,
scaled to about 0-1 (the range the networks were trained on), restored on the GPU
and scaled back, so intensities keep their original units.
"""
import numpy as np


def _starts(size, tile, overlap):
    if tile <= 0 or size <= tile:
        return [0]
    return list(range(0, size - tile, tile - overlap)) + [size - tile]


def _run_tiled(net, batch, tile, overlap=32):
    """Apply net to (n, c, h, w), averaging overlapping tiles for large images."""
    import torch
    h, w = batch.shape[-2:]
    ys, xs = _starts(h, tile, overlap), _starts(w, tile, overlap)
    if len(ys) == len(xs) == 1:
        return net(batch)
    total, count = torch.zeros_like(batch), torch.zeros_like(batch)
    for y in ys:
        for x in xs:
            part = (..., slice(y, y + tile), slice(x, x + tile))
            total[part] += net(batch[part])
            count[part] += 1
    return total / count


def restore(volume, net, device, channels=1, axis=2, image_index=-1, strength=1.0,
            batch_size=4, tile=512, percentiles=(0.1, 99.9), margin=0.0, progress=None, canceled=None):
    """Return a float32 copy of volume with one image (image_index >= 0) or all restored.

    strength blends the result with the original (1 = network output only).
    margin maps the data to margin..1-margin instead of 0..1, for networks that are
    unstable near black and white. An image whose result leaves the input range by
    more than half its span is kept unchanged and reported.
    Returns None if canceled() becomes true.
    """
    import torch
    if tile and tile < 128:
        raise ValueError('Tile size must be 0 (off) or at least 128')
    data = np.array(volume, dtype=np.float32)
    data[~np.isfinite(data)] = 0
    images = np.moveaxis(data, axis, 0)          # view: writing here fills data
    if image_index >= len(images):
        raise ValueError('Image %d does not exist: there are %d along this axis'
                         % (image_index, len(images)))
    todo = np.arange(len(images)) if image_index < 0 else np.array([image_index])
    # One scale for the whole stack, so brightness stays consistent between images.
    lo, hi = (float(v) for v in np.percentile(images[todo], percentiles))
    if not hi > lo:
        raise ValueError('The image is constant')
    lo, hi = lo - margin * (hi - lo) / (1 - 2 * margin), hi + margin * (hi - lo) / (1 - 2 * margin)
    counts = images[todo].min() >= 0
    unstable = []
    for start in range(0, len(todo), batch_size):
        if canceled is not None and canceled():
            return None
        index = todo[start:start + batch_size]
        x = torch.from_numpy((images[index] - lo) / (hi - lo)).to(device)[:, None]
        with torch.inference_mode():
            y = _run_tiled(net, x.repeat(1, channels, 1, 1), int(tile)).mean(1)
        y = y.float().cpu().numpy() * (hi - lo) + lo
        for i, image in zip(index, y):
            low, high = images[i].min(), images[i].max()
            slack = 0.5 * (hi - lo)
            if not (image.min() >= low - slack and image.max() <= high + slack):
                unstable.append(int(i))
                continue
            images[i] = strength * image + (1 - strength) * images[i]
            if counts:                           # the network may dip slightly below 0
                np.maximum(images[i], 0, out=images[i])
        if progress is not None:
            progress(min(start + batch_size, len(todo)), len(todo))
    if unstable:
        print('WARNING: the network was unstable on %d image(s), left unchanged: %s'
              % (len(unstable), unstable))
    return data
