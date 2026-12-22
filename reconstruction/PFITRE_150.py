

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
        slice_index=0,
        start = 100,
        stop = 105,
        num = 5,
        shift=0,
    ):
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
                                    ADMM_rho_const=25, 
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

        # PFITRE calls the network once per iteration, so a cancel takes effect there.
        Model.register_forward_pre_hook(stop_if_canceled)
    
        print('model loaded')
        data = dataset.active_scalars
        datacopy = np.zeros(data.shape)
        angles_deg = np.asarray(dataset.tilt_angles, dtype=np.float32)
        if angles_deg.size == 0:
            raise ValueError("dataset.tilt_angles is empty. This operator requires tilt angles.")
        # Standardize to (angles, detY, detX)
        #data = _to_angles_first(data, angles_deg)
        #if remove_nans:
        #    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        angles_rad = angles_deg * (np.pi / 180.0)


        #transpose data to [angle, detx, dety]
        print(data.shape)
        data_pfitre = np.transpose(data, (2, 0, 1))  # (detY, angles, detX)
        print('rotated data')
        recp = pfitre_stack(data_pfitre[:,108:109,:], angles_rad,Model)
        print(recp.shape)
        dataset.spacing=(14,14,14)
        dataset.active_scalars = recp
