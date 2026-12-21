"""GPU smoke test for the ToMoBAR pixi env: CuPy, ASTRA, CCPi regularisers, and a
small ToMoBAR FISTA + PD_TV reconstruction using the same calls as the
tomobar_slab2 Tomviz operator. Run:  pixi run python test_gpu.py"""
import time

import numpy as np
import cupy as cp
import astra

print("CuPy", cp.__version__, "| device:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
print("ASTRA", astra.__version__, "| CUDA:", astra.use_cuda())

# CCPi regularisation toolkit (CuPy) on its own
from ccpi.filters.regularisersCuPy import PD_TV
noisy = cp.asarray(np.random.default_rng(0).random((8, 64, 64), dtype=np.float32))
smoothed = PD_TV(noisy, regularisation_parameter=0.05, iterations=50, methodTV=0, nonneg=0, lipschitz_const=8)
print("CCPi PD_TV ok | std before/after: %.4f / %.4f" % (float(noisy.std()), float(smoothed.std())))

# Phantom: a few cubes, projected with ASTRA on the GPU via ToMoBAR's forward model
from tomobar.methodsIR_CuPy import RecToolsIRCuPy
from tomobar.methodsDIR import RecToolsDIR

n, n_slices, n_angles = 128, 8, 180
phantom = np.zeros((n_slices, n, n), dtype=np.float32)
phantom[:, 30:60, 30:60] = 1.0
phantom[:, 70:100, 60:110] = 0.5
angles = np.linspace(0, np.pi, n_angles, endpoint=False).astype(np.float32)

direct = RecToolsDIR(DetectorsDimH=n, DetectorsDimH_pad=0, DetectorsDimV=n_slices,
                     CenterRotOffset=0.0, AnglesVec=angles, ObjSize=n, device_projector="gpu")
sino = direct.FORWPROJ(phantom)  # (detY, angles, detX)
sino = np.asarray(sino, dtype=np.float32)
print("Forward projection:", sino.shape)

# Same reconstruction path as tomobar_slab2.py
t = time.time()
rt = RecToolsIRCuPy(DetectorsDimH=n, DetectorsDimV=n_slices, DetectorsDimH_pad=0,
                    CenterRotOffset=0.0, AnglesVec=angles, ObjSize=n, datafidelity="LS")
data = {"projection_norm_data": cp.asarray(sino), "data_axes_labels_order": ["detY", "angles", "detX"]}
lc = rt.powermethod(data)
lc = lc.get() if hasattr(lc, "get") else float(lc)
rec = rt.FISTA(data, {"iterations": 30, "lipschitz_const": lc, "recon_mask_radius": 0.95},
               {"method": "PD_TV", "regul_param": 1e-4, "iterations": 40, "device_regulariser": "gpu"})
rec = cp.asnumpy(rec)
err = np.linalg.norm(rec - phantom) / np.linalg.norm(phantom)
print("FISTA + PD_TV: %s in %.1fs | relative error vs phantom: %.3f" % (rec.shape, time.time() - t, err))
print("ALL OK" if err < 0.5 else "WARNING: reconstruction error is high")
