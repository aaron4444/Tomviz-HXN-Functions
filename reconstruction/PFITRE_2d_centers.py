

#from tomviz.utils import apply_to_each_array


import sys
import os

import tomviz.operators


class Canceled(Exception):
    """Raised inside the calculation when the user cancels."""


class PFITREStackCenters(tomviz.operators.CancelableOperator):
    def transform(self, dataset, **parameters):
        try:
            self._run(dataset, **parameters)
        except Canceled:
            print('PFITRE: canceled')

    def _run(
        self,
        dataset,
        slice_index=-1,
        start = -20,
        stop = 20,
        num = 10,
        iter = 5,
        rho = 300.0,
        rotation_axis = 1,      # 1: along array x; 0: along array y (TIFF-loaded stack)
    ):
        along_y = int(rotation_axis) == 0
        slices = dataset.active_scalars.shape[1 if along_y else 0]
        slice_index = slices // 2 if int(slice_index) < 0 else int(slice_index)
        if slice_index >= slices:
            raise ValueError('Slice %d is outside the dataset, which has slices 0 to %d.'
                             % (slice_index, slices - 1))
        print('PFITRE: slice %d, %d center shifts from %g to %g, rho %g'
              % (slice_index, num, start, stop, rho))

        ## load model and model weights


        project_root = os.path.abspath("/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main")
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from utils import recon_ADMM_NN_TV_3D, NN_load, recon_ADMM_NN_TV
        from PFITRE_Net import PFITRE_net

        import numpy as np
        import pandas as pd
        import tifffile as tf
        from tqdm import tqdm
        def pfitre_1slice(data, theta,Model, iter, index=slice_index, shift=None):
            t = []
            centers = []
            data = data
            theta = theta
            slice_idx = index
            if shift is None:
                shift = 0
            else:
                shift = shift
            iter = iter
            recon, x_list = recon_ADMM_NN_TV(data[:,slice_idx ,:] ,
                                        theta, 
                                        Model, 
                                        iter_num=iter, 
                                        ADMM_rho_const=rho, 
                                        cor_shift=shift, 
                                        initial=None, 
                                        mask_boundary=True, 
                                        mask_ratio=0.95, 
                                        norm_quant=False, 
                                        TV=True)
            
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


        shiftrange = np.linspace(start, stop, num)


        #transpose data to [angle, detx, dety]
        print(data.shape)
        data_pfitre = np.transpose(data, (2, 1, 0) if along_y else (2, 0, 1))  # (angles, slices, width)
        print('rotated data')
    
        #recp = pfitre_stack(data_pfitre[:,:,:], angles_rad,Model)
        self.progress.maximum = len(shiftrange) * int(iter)
        self.progress.value = 0
        recp = []
        for i in shiftrange:
            t = pfitre_1slice(data_pfitre[:,:,:], angles_rad,Model,iter, shift=i)
            #print(recp.shape)
            recp.append(t)
        recp = np.array(recp)[:, ::-1, :].copy()   # same depth direction as the other reconstructions
        print(recp.shape)
        if dataset.spacing is not None:                  # (centers, depth, width)
            dataset.spacing = (dataset.spacing[0 if along_y else 1],) * 3
        dataset.tilt_angles = None                       # no longer a tilt series
        dataset.active_scalars = recp
