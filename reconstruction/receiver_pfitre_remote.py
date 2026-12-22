import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tiled.client import from_uri
from tiled.client.stream import LiveChildCreated

ACCESS_TAG: str = 'hxn_processed'
URI_IN: str = 'https://tiled.nsls2.bnl.gov/api/v1/metadata/hxn/processed/pfitre_input'
URI_OUT: str = 'https://tiled.nsls2.bnl.gov/api/v1/metadata/hxn/processed/pfitre_output'
DEFAULT_MODEL_ROOT: str = '/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main'
DEFAULT_WEIGHTS: str = '/nsls2/data/hxn/legacy/home/home/amichelson/PFITRE-main/ckpt_PFITRE.pth'
DEFAULT_ITER_NUM: int = 8

METADATA_UPDATES: dict[tuple[str, ...], dict] = {}
SUBSCRIPTIONS = []
PROCESSING: set[str] = set()

api_key = os.getenv('API_KEY') or os.getenv('TILED_API_KEY')
reader_client = from_uri(URI_IN, api_key=api_key)
writer_client = from_uri(URI_OUT, api_key=api_key)
executor = ThreadPoolExecutor(max_workers=2)


def _load_pfitre_symbols():
    project_root = os.path.abspath(os.getenv('PFITRE_PROJECT_ROOT', DEFAULT_MODEL_ROOT))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from utils import recon_ADMM_NN_TV_3D, NN_load
    from PFITRE_Net import PFITRE_net

    return recon_ADMM_NN_TV_3D, NN_load, PFITRE_net


recon_ADMM_NN_TV_3D, NN_load, PFITRE_net = _load_pfitre_symbols()


def _on_future_done(dataset_name, future):
    PROCESSING.discard(dataset_name)
    exc = future.exception()
    if exc is not None:
        import traceback
        print(f'\n❌ Exception in PFITRE reconstruction for {dataset_name}:')
        traceback.print_exception(type(exc), exc, exc.__traceback__)


def _load_model():
    model = PFITRE_net()
    weights_path = Path(os.getenv('PFITRE_WEIGHTS', DEFAULT_WEIGHTS))
    if not weights_path.exists():
        raise FileNotFoundError(f'PFITRE weights not found: {weights_path}')
    model = NN_load(model, str(weights_path))
    return model


MODEL = None


def _get_model():
    global MODEL
    if MODEL is None:
        print('Loading PFITRE model...')
        MODEL = _load_model()
        print('PFITRE model loaded.')
    return MODEL


def _to_float32_array(value):
    arr = np.asarray(value)
    return arr.astype(np.float32, copy=False)


def _run_pfitre_stack(data: np.ndarray, theta: np.ndarray, model, iter_num: int, shift:float) -> np.ndarray:
    recon = recon_ADMM_NN_TV_3D(
        data,
        theta,
        model,
        iter_num=iter_num,
        ADMM_rho_const=25,
        cor_shift=shift,
        initial=None,
        start_slice=0,
        mask_boundary=False,
        mask_ratio=0.95,
        norm_quant=False,
        TV=False,
    )
    return recon


def reconstruction_function(data, metadata, path_parts):
    print('⏳ Running remote PFITRE reconstruction...')

    dataset_name, _ = path_parts[-2:]
    try:
        container = writer_client[dataset_name]
    except Exception:
        container = writer_client.create_container(dataset_name, access_tags=[ACCESS_TAG])

    try:
        vol = np.asarray(data)
    except Exception as e:
        print(f"❌ Couldn't convert incoming data to ndarray: {e}")
        return

    if vol.ndim != 3 or vol.size == 0:
        print(f'⚠️ Expected a 3D volume, got shape {vol.shape}. Skipping.')
        return

    try:
        source_container = reader_client[dataset_name]
        angles_deg = np.asarray(source_container['tilt_angles_deg'].read(), dtype=np.float32)
    except Exception as e:
        print(f'❌ Could not read tilt angles for {dataset_name}: {e}')
        return

    if angles_deg.size == 0:
        print(f'⚠️ tilt_angles_deg is empty for {dataset_name}. Skipping.')
        return

    try:
        model = _get_model()
        iter_num = int(metadata.get('num', DEFAULT_ITER_NUM))
        shift = int(metadata.get('shift'))
        # Mirror the local PFITRE operator shape handling.
        data_pfitre = np.transpose(vol, (2, 0, 1))
        angles_rad = angles_deg * (np.pi / 180.0)

        print(f'  input volume shape: {vol.shape}')
        print(f'  PFITRE input shape: {data_pfitre.shape}')
        print(f'  number of angles: {angles_rad.size}')
        print(f'  iter_num: {iter_num}')

        recon = _run_pfitre_stack(data_pfitre, angles_rad, model, iter_num=iter_num, shift=shift)
        recon = np.asarray(recon)

        container.write_array(recon, key='reconstruction', access_tags=[ACCESS_TAG])
        container.write_array(np.array([1], dtype=np.uint8), key='_reconstruction_complete', access_tags=[ACCESS_TAG])
        print(f'✅ Uploaded PFITRE reconstruction for {dataset_name}.')

    except Exception as e:
        print(f'❌ PFITRE pipeline failed for {dataset_name}: {e}')
        import traceback
        traceback.print_exc()


def on_new_dataset(update: LiveChildCreated):
    path_parts = tuple(update.subscription.segments) + (update.key,)
    print(f'\n✨ New dataset created: {"/".join(path_parts[-3:])}')
    print('   Subscribing to updates...')
    METADATA_UPDATES[path_parts] = update.metadata
    sub = update.child().subscribe()
    sub.child_created.add_callback(on_new_array)
    sub.start_in_thread(start=0)
    SUBSCRIPTIONS.append(sub)


def on_new_array(update: LiveChildCreated):
    if update.key != '_upload_complete':
        print(f'   New array created: {update.key}')
        return

    path_parts = tuple(update.subscription.segments)
    dataset_name = path_parts[-1]
    print(f'   ✅ Upload complete for {dataset_name}. Starting PFITRE...')

    if dataset_name in PROCESSING:
        print(f'⏭️ Already processing {dataset_name}')
        return
    PROCESSING.add(dataset_name)

    metadata = METADATA_UPDATES.get(path_parts, {})
    data = np.asarray(reader_client[dataset_name]['volume'].read())
    future = executor.submit(
        reconstruction_function,
        data=data,
        metadata=metadata,
        path_parts=(dataset_name, 'volume'),
    )
    future.add_done_callback(lambda f: _on_future_done(dataset_name, f))


if __name__ == '__main__':
    client = from_uri(URI_IN, api_key=api_key)
    sub = client.subscribe()
    sub.child_created.add_callback(on_new_dataset)
    print('📡 Listening for PFITRE uploads. Use Ctrl+C to stop...', flush=True)
    sub.start()
