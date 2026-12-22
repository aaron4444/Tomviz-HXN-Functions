from tomviz.utils import apply_to_each_array

def _guess_angles_axis(data_shape, n_angles):
    matches = [ax for ax, n in enumerate(data_shape) if n == n_angles]
    return matches[0] if len(matches) == 1 else None

def _to_angles_first(data, angles_deg):
    import numpy as np
    n_angles = len(angles_deg)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D tilt series array, got shape {data.shape}")
    ax = _guess_angles_axis(data.shape, n_angles)
    if ax is None:
        ax = 0  # common Tomviz layout
    return np.moveaxis(data, ax, 0)  # (angles, detY, detX)

#@apply_to_each_array
def transform(
    dataset,
    use_slab=True,
    slice_index=0,
    slab_half_width=1,  # 1 => 3 slices total
    fista_iterations=15,
    tv_regul_param=1e-6,
    tv_iterations=80,
    recon_mask_radius=0.95,
    remove_nans=True,
    detectors_dim_h_pad=0,
    center_rot_offset=0.0,
):
    print('trying to load stuff')
    import numpy as np
    import cupy as cp
    from tomobar.methodsIR_CuPy import RecToolsIRCuPy

    data = dataset.active_scalars
    angles_deg = np.asarray(dataset.tilt_angles, dtype=np.float32)
    if angles_deg.size == 0:
        raise ValueError("dataset.tilt_angles is empty. This operator requires tilt angles.")

    # Standardize to (angles, detY, detX)
    # The GPU projector and regularizer read float32; float64 input gives all NaN.
    data = _to_angles_first(data, angles_deg).astype(np.float32)

    if remove_nans:
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    angles_rad = angles_deg * (np.pi / 180.0)

    # Optionally restrict to a thin 3D slab in detY
    if use_slab:
        angles_count, detY, detX = data.shape
        si = int(np.clip(slice_index, 0, detY - 1))
        hw = max(0, int(slab_half_width))

        y0 = max(0, si - hw)
        y1 = min(detY, si + hw + 1)  # exclusive
        data = data[:, y0:y1, :]      # (angles, slabY, detX)

    # ToMoBAR CuPy examples often use (detY, angles, detX)
    data_tomobar = np.transpose(data, (1, 0, 2))  # (detY, angles, detX)
    detY_used, nA, detX = data_tomobar.shape

    Rectools = RecToolsIRCuPy(
        DetectorsDimH=detX,
        DetectorsDimV=detY_used,
        DetectorsDimH_pad=int(detectors_dim_h_pad),
        CenterRotOffset=float(center_rot_offset),
        AnglesVec=angles_rad,
        ObjSize=detX,
        datafidelity="LS",
    )

    _data_ = {
        "projection_norm_data": cp.asarray(data_tomobar),
        "data_axes_labels_order": ["detY", "angles", "detX"],
    }

    lc = Rectools.powermethod(_data_)
    lc_val = lc.get() if hasattr(lc, "get") else float(lc)

    _algorithm_ = {
        "iterations": int(fista_iterations),
        "lipschitz_const": lc_val,
        "recon_mask_radius": float(recon_mask_radius),
    }

    _regularisation_ = {
        "method": "PD_TV",
        "regul_param": float(tv_regul_param),
        "iterations": int(tv_iterations),
        "device_regulariser": "gpu",
    }

    rec = Rectools.FISTA(_data_, _algorithm_, _regularisation_)

    # Output: if slab mode, result is a smaller volume (only those detY slices).
    dataset.active_scalars = np.ascontiguousarray(cp.asnumpy(rec))
