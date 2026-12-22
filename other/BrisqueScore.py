"""BRISQUE no-reference image quality for one image or every image of a stack.

Lower scores are better. Images are scaled to 8 bits with the 0.1 and 99.9
percentiles. Uses the brisque package and its default model.
"""
import numpy as np
import tomviz.nodes
import tomviz.utils


def _scorer():
    from brisque import BRISQUE
    scorer = BRISQUE(url=False)
    # brisque 0.2.0 leaves some features as one-element arrays, which NumPy 2.4
    # no longer converts to numbers.
    scale = scorer.scale_features
    scorer.scale_features = lambda features: scale([np.ravel(f)[0] for f in features])
    return scorer


def brisque_scores(images, scaling=0, progress=None, canceled=None):
    """Scores of images (n, rows, columns); None if canceled."""
    scorer = _scorer()
    limits = np.percentile(images, (0.1, 99.9))
    scores = []
    for i, image in enumerate(images):
        if canceled is not None and canceled():
            return None
        lo, hi = limits if int(scaling) == 0 else np.percentile(image, (0.1, 99.9))
        if image.std() == 0 or not hi > lo:
            scores.append(np.nan)            # blank image: no meaningful score
        else:
            gray = np.clip(255 * (image - lo) / (hi - lo), 0, 255).round().astype(np.uint8)
            scores.append(float(scorer.score(np.repeat(gray[..., None], 3, axis=2))))
        if progress is not None:
            progress(i + 1)
    return np.array(scores)


class BrisqueScore(tomviz.nodes.TransformNode):
    def transform(self, inputs, axis=2, image_index=-1, scaling=0, save_csv=''):
        dataset = inputs['volume']
        data = np.nan_to_num(np.asarray(dataset.active_scalars, dtype=np.float32),
                             posinf=0, neginf=0)
        images = np.moveaxis(data, int(axis), 0)
        images = images.transpose(0, 2, 1)       # rows, columns as displayed
        index = np.arange(len(images))
        if int(image_index) >= 0:
            if int(image_index) >= len(images):
                raise ValueError('Image %d does not exist: there are %d along this axis'
                                 % (int(image_index), len(images)))
            index = index[[int(image_index)]]
        self.progress.maximum = len(index)

        def progress(done):
            self.progress.value = done

        scores = brisque_scores(images[index], scaling, progress, lambda: self.canceled)
        if scores is None:
            return None
        good = scores[np.isfinite(scores)]
        if good.size:
            print('BrisqueScore: %s, %d image(s): mean %.2f, median %.2f, best %.2f (image %d), '
                  'worst %.2f (image %d). Lower is better.'
                  % (dataset.active_name, len(index), good.mean(), np.median(good),
                     good.min(), index[np.nanargmin(scores)],
                     good.max(), index[np.nanargmax(scores)]))
        rows = np.column_stack([index, scores]).astype(float)
        if save_csv:
            np.savetxt(save_csv, rows, delimiter=',', header='image,brisque',
                       comments='', fmt=['%d', '%.4f'])
        table = tomviz.utils.make_spreadsheet(['Image', 'BRISQUE'], rows,
                                              ('Image', 'BRISQUE (lower is better)'))
        return {'scores': table}
