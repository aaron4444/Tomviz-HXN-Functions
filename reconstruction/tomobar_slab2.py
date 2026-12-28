import tomviz.operators
from tomviz.utils import apply_to_each_array

def _guess_angles_axis(data_shape, n_angles):
    # Tomviz keeps the tilt axis last; a detector side may happen to have the same length.
    for ax in (2, 0, 1):
        if data_shape[ax] == n_angles:
            return ax
    return None

def _to_angles_first(data, angles_deg):
    import numpy as np
    n_angles = len(angles_deg)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D tilt series array, got shape {data.shape}")
    ax = _guess_angles_axis(data.shape, n_angles)
    if ax is None:
        raise ValueError("No axis of the data %s matches the %d tilt angles" % (data.shape, n_angles))
    return np.moveaxis(data, ax, 0)  # (angles, detY, detX)

def _make_saver(folder, every, channel):
    """Writes every Nth volume as TIFF into a new time-stamped folder; None if off."""
    import os
    import re
    import time
    every = int(every)
    if every <= 0:
        return None
    if not (folder or "").strip():
        raise ValueError('Choose a save folder for the intermediate results, or set '
                         '"Save every N iterations" to 0')
    import tifffile
    path = os.path.join(folder.strip(), "tomobar_slab2_" + re.sub(r"[^\w.-]+", "_", channel)
                        + time.strftime("_%Y%m%d-%H%M%S"))
    os.makedirs(path)
    print("saving every %d iteration(s) to %s" % (every, path), flush=True)

    def save(iteration, volume):
        if iteration % every == 0:
            tifffile.imwrite(os.path.join(path, "iteration_%04d.tif" % iteration), volume)
    return save


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class TomobarFista(tomviz.operators.CancelableOperator):
    def transform(self, dataset, **parameters):
        try:
            self._run(dataset, **parameters)
        except Canceled:
            print("ToMoBAR: canceled")

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(
        self,
        dataset,
        use_slab=True,
        slice_index=-1,
        slab_half_width=1,  # 1 => 3 slices total
        fista_iterations=15,
        tv_regul_param=1e-6,
        tv_iterations=80,
        recon_mask_radius=0.95,
        remove_nans=True,
        detectors_dim_h_pad=0,
        center_rot_offset=0.0,
        save_every=0,
        save_dir="",
        rotation_axis=1,        # 1: along array x; 0: along array y (TIFF-loaded stack)
    ):
        print('trying to load stuff')
        import numpy as np
        import cupy as cp
        from tomobar import methodsIR_CuPy
        from tomobar.methodsIR_CuPy import RecToolsIRCuPy

        save = _make_saver(save_dir, save_every, dataset.active_name)

        data = dataset.active_scalars
        if dataset.tilt_angles is None:
            raise ValueError("This operator needs tilt angles. Set them first.")
        angles_deg = np.asarray(dataset.tilt_angles, dtype=np.float32)

        # Standardize to (angles, detY, detX)
        # The GPU projector and regularizer read float32; float64 input gives all NaN.
        data = _to_angles_first(data, angles_deg).astype(np.float32)
        if int(rotation_axis) == 0:
            data = data.transpose(0, 2, 1)       # rows run along the rotation axis

        if remove_nans:
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        angles_rad = angles_deg * (np.pi / 180.0)

        # Optionally restrict to a thin 3D slab in detY
        if use_slab:
            angles_count, detY, detX = data.shape
            si = detY // 2 if int(slice_index) < 0 else min(int(slice_index), detY - 1)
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

        self._check()
        lc = Rectools.powermethod(_data_)
        self._check()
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

        # FISTA has no callback, but it calls prox_regul (the TV step) once per iteration
        # and that result is the iterate, so cancel and save there.
        regularise = getattr(methodsIR_CuPy, "prox_regul", None)
        if regularise is None and save is not None:
            raise RuntimeError("This ToMoBAR version does not allow saving intermediate results")
        iteration = 0

        def prox_regul(tools, X, settings):
            nonlocal iteration
            self._check()
            X = regularise(tools, X, settings)
            iteration += 1
            if save is not None:
                full = X
                if Rectools.objsize_user_given is not None:      # undo the detector padding
                    full = methodsIR_CuPy.perform_recon_crop(X, Rectools.objsize_user_given)
                save(iteration, cp.asnumpy(full))
            return X

        if regularise is not None:
            methodsIR_CuPy.prox_regul = prox_regul
        try:
            rec = Rectools.FISTA(_data_, _algorithm_, _regularisation_)
        finally:
            if regularise is not None:
                methodsIR_CuPy.prox_regul = regularise

        # Output: if slab mode, result is a smaller volume (only those detY slices).
        rec = cp.asnumpy(rec)                            # (slices, depth, width)
        if int(rotation_axis) == 0:                      # slices -> y, width -> x, depth -> z
            rec = rec.transpose(2, 0, 1)
        dataset.active_scalars = np.ascontiguousarray(rec)
        dataset.tilt_angles = None                       # no longer a tilt series
        if dataset.spacing is not None:                  # depth is as fine as the width
            sx, sy = dataset.spacing[:2]
            dataset.spacing = (sx, sy, sx if int(rotation_axis) == 0 else sy)
