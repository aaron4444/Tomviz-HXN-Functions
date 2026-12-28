def transform(dataset, edge_rows=15, clip_negative=True, scale_percentile=99.9,
              rotation_axis=1):
    """Make a tilt series non-negative and normalized for iterative
    reconstruction (ToMoBAR, SIRT, ...).

    1. Per projection: subtract the background level, the median of the
       `edge_rows` pixels at both sides of the sample, across the rotation
       axis (assumed empty).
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

    # Tomviz tilt series are (x, y, tilt). The sample may reach the ends of the rotation
    # axis, so the background strips are the other two edges: y, or x if the axis is y.
    across = 1 if int(rotation_axis) == 1 else 0
    sides = np.moveaxis(data, across, 0)
    n = int(max(1, min(edge_rows, len(sides) // 4)))
    strips = np.concatenate([sides[:n], sides[-n:]])
    strips = np.where(np.isfinite(strips), strips, np.nan)
    if np.isnan(strips).all(axis=(0, 1)).any():
        raise RuntimeError("A projection has no finite background pixels")
    background = np.nanmedian(strips, axis=(0, 1))  # one value per projection
    out = data - background[np.newaxis, np.newaxis, :]
    out[~np.isfinite(data)] = 0.0                   # one NaN would spoil the global scale

    if clip_negative:
        above = float(np.maximum(out, 0).sum())
        below = float(np.abs(out).sum()) - above
        if below > 0.25 * (above + below):
            print("NormalizeProjections: WARNING %.0f%% of the signal lies below the "
                  "background and is set to 0, so a reconstruction from this will be "
                  "poor. The sample must be brighter than its surroundings: use -log of "
                  "an amplitude, check edge_rows, or use another channel."
                  % (100 * below / (above + below)))
        out = np.maximum(out, 0.0)

    scale = float(np.percentile(out, scale_percentile))
    if scale <= 0:
        raise RuntimeError("Nothing above background; check edge_rows")
    out /= scale

    print("NormalizeProjections: background per projection %.4g..%.4g, "
          "scale %.4g, output %.3g..%.3g"
          % (background.min(), background.max(), scale, out.min(), out.max()))
    dataset.active_scalars = out
