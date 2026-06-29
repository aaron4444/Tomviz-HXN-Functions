

from __future__ import annotations

import os
import time

import numpy as np
from numpy.typing import NDArray

import tomviz.operators
from tomviz.dataset import Dataset

from tiled.client import from_uri
from tiled.client.container import Container

TILED_URI: str = 'https://tiled.nsls2.bnl.gov'
RESULT_PATH: str = 'hxn/processed/holoptycho'
ACCESS_TAG: str = 'hxn_processed'

j.search(Key('scan_num')=='i').values().last()


result_catalog: Container = client[RESULT_PATH]
reconstruction: NDArray = self._poll_for_result(result_catalog, key)


class Tiled_Read_Operator(tomviz.operators.CancelableOperator):
    """Write a dataset from Tiled"""

    def transform(
        self,
        dataset: Dataset,
        slice_index: int = 0,
        start: int = 100,
        end: int = 105,
        num: int = 5,
    ) -> None:
        client: Container = from_uri(
            TILED_URI,
            api_key=os.getenv('TILED_API_KEY'),
        )



""""
f
Out[38]: <Container {'diffraction', 'vit', 'positions_um'}>

In [39]: f['positions_um']
Out[39]: <ArrayClient shape=(44000, 2) chunks=((44000,), (2,)) dtype=float64>

In [40]: f['diffraction']
Out[40]: <Container {'dp', 'inference', 'probe_position_x_m', ...} ~4 entries>

In [41]: f['diffraction'].keys()
Out[41]: <KeysView>

In [42]: list(f['diffraction'])
Out[42]: ['dp', 'inference', 'probe_position_x_m', 'probe_position_y_m']

In [43]: g
Out[43]: <Container {'404488', '17d87b24035f4c649f192e88bdfae540', ...} ~101 entries>

In [44]: f
Out[44]: <Container {'diffraction', 'vit', 'positions_um'}>

In [45]: list(f['vit'])
Out[45]: ['segmentation_mask', 'mosaic', 'mosaic_amp']

In [46]: arr = f['vit/mosaic']

In [47]: import matplotlib.pyplot as plt

In [48]: arr
Out[48]: <ArrayClient shape=(2130, 1901) chunks=((2130,), (1901,)) dtype=float32>

In [49]: plt.figure()
Qt: Session management error: None of the authentication protocols specified are supported
Out[49]: <Figure size 640x480 with 0 Axes>

In [50]: plt.imshow(arr)
Out[50]: <matplotlib.image.AxesImage at 0x7f169accb0e0>

In [51]: plt.show()

In [52]: arr_local = arr.read()

In [53]: type(arr_local)


"""