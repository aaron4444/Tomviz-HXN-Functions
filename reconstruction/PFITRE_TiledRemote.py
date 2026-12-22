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
RECON_PATH: str = 'hxn/processed/pfitre_input'
RESULT_PATH: str = 'hxn/processed/pfitre_output'
ACCESS_TAG: str = 'hxn_processed'
RECON_PREFIX: str = 'pfitre'
POLL_INTERVAL: int = 5
POLL_TIMEOUT: int = 3600


class TiledPFITREOperator(tomviz.operators.CancelableOperator):
    """Write a tomography dataset to Tiled and wait for PFITRE to finish remotely."""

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

        volume_data: NDArray = np.asarray(dataset.active_scalars)
        angles_deg: NDArray = np.asarray(getattr(dataset, 'tilt_angles', []), dtype=np.float32)
        if angles_deg.size == 0:
            raise ValueError(
                'dataset.tilt_angles is empty. PFITRE requires tilt angles to reconstruct.'
            )

        recon_catalog: Container = client[RECON_PATH]
        key: str = self._unique_key(recon_catalog)

        self.progress.message = f'Writing tomography volume as "{key}"...'
        metadata: dict[str, int] = {
            'slice_index': int(slice_index),
            'start': int(start),
            'end': int(end),
            'num': int(num),
        }

        container: Container = recon_catalog.create_container(
            key,
            metadata=metadata,
            access_tags=[ACCESS_TAG],
        )
        container.write_array(volume_data, key='volume', access_tags=[ACCESS_TAG])
        container.write_array(angles_deg.astype(np.float32), key='tilt_angles_deg', access_tags=[ACCESS_TAG])
        container.write_array(np.array([1], dtype=np.uint8), key='_upload_complete', access_tags=[ACCESS_TAG])

        result_catalog: Container = client[RESULT_PATH]
        reconstruction: NDArray = self._poll_for_result(result_catalog, key)
        dataset.active_scalars = reconstruction

    def _unique_key(self, catalog: Container) -> str:
        existing: set[str] = set(list(catalog))
        i: int = 1
        while f'{RECON_PREFIX}{i}' in existing:
            i += 1
        return f'{RECON_PREFIX}{i}'

    def _poll_for_result(self, catalog: Container, key: str) -> NDArray:
        elapsed: int = 0
        while elapsed < POLL_TIMEOUT:
            if self.canceled:
                raise RuntimeError('Operation canceled while waiting for PFITRE reconstruction')

            self.progress.message = f'Waiting for PFITRE reconstruction "{key}"... ({elapsed}s)'

            try:
                container = catalog[key]
                if '_reconstruction_complete' in list(container):
                    result = np.asarray(container['reconstruction'].read())
                    self.progress.message = 'PFITRE reconstruction complete!'
                    return result
            except KeyError:
                pass

            time.sleep(POLL_INTERVAL)
            elapsed += POLL_INTERVAL

        raise RuntimeError(
            f'Timed out waiting for PFITRE reconstruction "{key}" after {POLL_TIMEOUT}s'
        )
