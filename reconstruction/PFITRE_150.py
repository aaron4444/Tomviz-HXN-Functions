

#from tomviz.utils import apply_to_each_array


import sys
import os

import tomviz.operators


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class PFITREStack(tomviz.operators.CancelableOperator):
    def transform(self, dataset, **parameters):
        try:
            self._run(dataset, **parameters)
        except Canceled:
            print('PFITRE: canceled')

    def _run(
        self,
        dataset,
        start=0,
        stop=-1,
        num=5,
        shift=0,
        rho=300.0,
        slice_index=None,       # never had an effect; saved pipelines may still pass it
        rotation_axis=1,        # 1: along array x; 0: along array y (TIFF-loaded stack)
    ):
        along_y = int(rotation_axis) == 0
        slices = dataset.active_scalars.shape[1 if along_y else 0]
        first = int(start)
        last = slices - 1 if int(stop) < 0 else min(int(stop), slices - 1)
        if not 0 <= first <= last:
            raise ValueError('No slices to reconstruct: first %d, last %d; the dataset has '
                             'slices 0 to %d.' % (first, last, slices - 1))
        print('PFITRE: slices %d to %d of 0 to %d, %d iterations, rho %g'
              % (first, last, slices - 1, num, rho))

        ## load model and model weights


        project_root = os.path.abspath("/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main")
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from utils import recon_ADMM_NN_TV_3D, NN_load
        from PFITRE_Net import PFITRE_net

        import numpy as np
        import pandas as pd
        import tifffile as tf
        from tqdm import tqdm


        def pfitre_stack(data, theta, Model, iter_num=num, shift=shift):
            recon = recon_ADMM_NN_TV_3D(data, 
                                    theta, 
                                    Model, 
                                    iter_num=iter_num, 
                                    ADMM_rho_const=rho, 
                                    cor_shift=shift, 
                                    initial=None, 
                                    start_slice=0, 
                                    mask_boundary=False,
                                    mask_ratio=0.95, 
                                    norm_quant=False, 
                                    TV=False)

            return recon


        Model = PFITRE_net()
        model_weights_path = r'/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main/ckpt_PFITRE.pth'
        Model = NN_load(Model, model_weights_path)

        def stop_if_canceled(network, inputs):
            if self.canceled:
                raise Canceled
            self.progress.value += 1

        # PFITRE calls the network once per iteration, so a cancel takes effect there.
        Model.register_forward_pre_hook(stop_if_canceled)
    
        print('model loaded')
        data = dataset.active_scalars
        datacopy = np.zeros(data.shape)
        if dataset.tilt_angles is None or len(dataset.tilt_angles) != data.shape[2]:
            raise ValueError("This operator needs one tilt angle per projection. Set the tilt angles first.")
        angles_deg = np.asarray(dataset.tilt_angles, dtype=np.float32)
        # Standardize to (angles, detY, detX)
        #data = _to_angles_first(data, angles_deg)
        #if remove_nans:
        #    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        angles_rad = angles_deg * (np.pi / 180.0)


        #transpose data to [angle, detx, dety]
        print(data.shape)
        data_pfitre = np.transpose(data, (2, 1, 0) if along_y else (2, 0, 1))  # (angles, slices, width)
        print('rotated data')
        self.progress.maximum = (last - first + 1) * int(num)
        self.progress.value = 0
        recp = pfitre_stack(data_pfitre[:, first:last + 1, :], angles_rad, Model)
        recp = recp[:, ::-1, :].copy()   # PFITRE's depth runs opposite to the other reconstructions
        print(recp.shape)
        if along_y:                                      # slices -> y, width -> x, depth -> z
            recp = np.ascontiguousarray(recp.transpose(2, 0, 1))
        if dataset.spacing is not None:                  # depth is as fine as the width
            sx, sy = dataset.spacing[:2]
            dataset.spacing = (sx, sy, sx if along_y else sy)
        dataset.tilt_angles = None                       # no longer a tilt series
        dataset.active_scalars = recp
