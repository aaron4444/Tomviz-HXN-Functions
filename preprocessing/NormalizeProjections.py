def transform(dataset, edge_rows=15, clip_negative=True, scale_percentile=99.9):
    """Make a tilt series non-negative and normalized for iterative
    reconstruction (ToMoBAR, SIRT, ...).

    1. Per projection: subtract the background level, the median of the
       top and bottom `edge_rows` rows (assumed empty).
    2. Optionally clip what is left below 0 (background noise) to 0.
    3. Divide every projection by ONE global value, the `scale_percentile`
       percentile of the whole stack, so relative intensities between
       projections are kept and the data lies in about 0..1.
    """
    import numpy as np

    data = dataset.active_scalars
    if data is None or data.ndim != 3:
        raise RuntimeError("Expected a 3D tilt series")
    data = np.asarray(data, dtype=np.float32)

    # Tomviz tilt series are (x, y, tilt): background strips are y-edges.
    n = int(max(1, min(edge_rows, data.shape[1] // 4)))
    strips = np.concatenate([data[:, :n, :], data[:, -n:, :]], axis=1)
    background = np.median(strips, axis=(0, 1))  # one value per projection
    out = data - background[np.newaxis, np.newaxis, :]

    if clip_negative:
        out = np.maximum(out, 0.0)

    scale = float(np.percentile(out, scale_percentile))
    if scale <= 0:
        raise RuntimeError("Nothing above background; check edge_rows")
    out /= scale

    print("NormalizeProjections: background per projection %.4g..%.4g, "
          "scale %.4g, output %.3g..%.3g"
          % (background.min(), background.max(), scale, out.min(), out.max()))
    dataset.active_scalars = out
