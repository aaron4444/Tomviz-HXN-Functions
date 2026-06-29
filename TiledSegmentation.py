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
RECON_PATH: str = 'hxn/processed/reconstructions'
SEG_PATH: str = 'hxn/processed/segmentations'
ACCESS_TAG: str = 'hxn_processed'
RECON_PREFIX: str = 'recon'
POLL_INTERVAL: int = 5
POLL_TIMEOUT: int = 3600


#orion-staging

#Compute GPU
#salloc --gres=gpu:1 --mem=64G --cpus-per-gpu=2 --account=staff

#az login
#export TILED_API_KEY="$(az keyvault secret show --vault-name "genesisdemoskv" --name holoptycho-tiled-api-key --query value -o tsv)"


class TiledSegmentationOperator(tomviz.operators.CancelableOperator):

    def transform(self, dataset: Dataset, vote_threshold: int = 2,
                  min_component_voxels: int = 50,
                  text_prompt: str = 'IC feature') -> None:
        c: Container = from_uri(
            TILED_URI, api_key=os.getenv('TILED_API_KEY'),
        )

        volume_data: NDArray = dataset.active_scalars

        recon_catalog: Container = c[RECON_PATH]
        key: str = self._unique_key(recon_catalog)

        self.progress.message = f'Writing reconstruction as "{key}"...'
        metadata: dict[str, int | str] = {
            'vote_threshold': vote_threshold,
            'min_component_voxels': min_component_voxels,
            'text_prompt': text_prompt,
        }
        container: Container = recon_catalog.create_container(
            key, metadata=metadata, access_tags=[ACCESS_TAG],
        )
        container.write_array(
            volume_data, key='volume', access_tags=[ACCESS_TAG],
        )
        container.write_array(
            np.array([1], dtype=np.uint8), key='_upload_complete',
            access_tags=[ACCESS_TAG],
        )

        seg_catalog: Container = c[SEG_PATH]
        segmentation: NDArray = self._poll_for_segmentation(
            seg_catalog, key,
        )

        dataset.active_scalars = segmentation

    def _unique_key(self, catalog: Container) -> str:
        existing: set[str] = set(list(catalog))
        i: int = 1
        while f'{RECON_PREFIX}{i}' in existing:
            i += 1
        return f'{RECON_PREFIX}{i}'

    def _poll_for_segmentation(self, catalog: Container,
                               key: str) -> NDArray:
        elapsed: int = 0
        while elapsed < POLL_TIMEOUT:
            if self.canceled:
                raise RuntimeError('Operation canceled while waiting for segmentation')

            self.progress.message = (
                f'Waiting for segmentation "{key}"... ({elapsed}s)'
            )

            try:
                container = catalog[key]
                if '_segmentation_complete' in list(container):
                    result = np.asarray(container['pred_labels3d'].read())
                    self.progress.message = 'Segmentation complete!'
                    return result
            except KeyError:
                pass

            time.sleep(POLL_INTERVAL)
            elapsed += POLL_INTERVAL

        raise RuntimeError(
            f'Timed out waiting for segmentation "{key}" after {POLL_TIMEOUT}s'
        )
