from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import tifffile as tf
from tqdm import tqdm

import tomviz.nodes

if TYPE_CHECKING:
    from tomviz.dataset import Dataset


def _pad_stack_to_max_shape(image_list):
    shapes = np.asarray([im.shape for im in image_list])
    lmax = int(shapes[:, 0].max())
    wmax = int(shapes[:, 1].max())

    data = np.zeros((len(image_list), lmax, wmax), dtype=np.float32)
    for n, im in tqdm(enumerate(image_list), total=len(image_list), desc="correcting shape"):
        lerr = lmax - im.shape[0]
        werr = wmax - im.shape[1]
        data[n] = np.pad(im, ((lerr, 0), (werr, 0)))

    return data


def _load_sidlist_file(sidlist_file):
    """
    Read sidlist from csv/txt.

    Expected primary columns:
        col 0 = theta or scan id
        col 1 = scan id or theta

    If the first column looks like scan ids (> 1e3), swap columns.
    Optional third column is read as versionlist.
    """
    sidlist_file = Path(sidlist_file)

    if not sidlist_file.exists():
        raise FileNotFoundError(f"SID list file not found: {sidlist_file}")

    # Read as a generic table. This handles comma, space, and tab-separated files.
    # If headers exist, genfromtxt will usually convert them to nan in numeric columns,
    # so we strip those rows afterward.
    try:
        arr = np.genfromtxt(sidlist_file, delimiter=None, skip_header=0)
    except Exception:
        try:
            arr = np.genfromtxt(sidlist_file, delimiter=",", skip_header=0)
        except Exception:
            arr = np.genfromtxt(sidlist_file, delimiter=" ", skip_header=0)

    arr = np.asarray(arr)

    if arr.ndim == 0:
        raise RuntimeError(f"Could not parse sid list file: {sidlist_file}")

    if arr.ndim == 1:
        arr = np.atleast_2d(arr)

    # Drop rows that are entirely NaN
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr[~np.all(np.isnan(arr), axis=1)]

    if arr.shape[1] < 2:
        raise RuntimeError(
            f"SID list must have at least two columns, got {arr.shape[1]} "
            f"in file {sidlist_file}"
        )

    sidlist = arr[:, :2].astype(float)

    # Your order check
    if sidlist[0][0] > 1e3:
        sidlist[:, [0, 1]] = sidlist[:, [1, 0]]

    sidlist = sidlist[sidlist[:, 0].argsort()]

    versionlist = None
    if arr.shape[1] >= 3:
        try:
            versionlist = arr[:, 2].astype(str)
        except Exception:
            versionlist = None
    else:
        versionlist = None

    return sidlist, versionlist


def _find_tomo_file(fluor_dir: str | Path, tomo_file: str | Path | None = None) -> Path | None:
    fluor_dir = Path(fluor_dir)

    candidates = []
    if tomo_file:
        candidates.append(Path(tomo_file))
    else:
        candidates.extend([
            fluor_dir / "tomo.h5",
            fluor_dir.parent / "tomo.h5",
            Path("tomo.h5"),
        ])

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_from_tomo(tomo_file: Path, element: str, flip: bool = False, flags: bool = False):
    with h5py.File(tomo_file, "r") as f:
        element_names = [
            x.decode() if isinstance(x, bytes) else x
            for x in f["reconstruction/fitting/elements"][()]
        ]

        if element not in element_names:
            raise ValueError(
                f"Element '{element}' not found in tomo.h5. "
                f"Available elements: {element_names}"
            )

        idx = element_names.index(element)
        data = f["reconstruction/fitting/data"][:, idx, :, :]

        theta = None
        if "exchange/theta" in f:
            theta = np.asarray(f["exchange/theta"])

    if flip and theta is not None:
        for i, ang in enumerate(theta):
            if ang < -45 or ang > 45:
                data[i] = np.fliplr(data[i])

    if flags:
        print(f"Loaded '{element}' from tomo file: {tomo_file}")
        print(f"Shape: {data.shape}")

    return np.asarray(data), [str(tomo_file)], theta


def _load_from_tiff_glob(element, sidlist, fluor_dir, flip=False, flags=False):
    filelist = []
    tempFluorArray = []

    for i in tqdm(sidlist[:, 1], desc="gathering files"):
        files = glob.glob(
            os.path.join(
                fluor_dir,
                f"output_tiff_scan2D_{int(i)}",
                f"*{element}.tiff",
            )
        )

        if len(files) == 0:
            if flags:
                print("missing:" + str(int(i)))
            continue

        filelist.append(sorted(files)[0])

    if len(filelist) == 0:
        raise RuntimeError(f"No TIFF files found for element '{element}'.")

    for n, fname in tqdm(enumerate(filelist), total=len(filelist), desc=f"stacking element: {element}"):
        img = tf.imread(fname)

        if flip:
            if sidlist[n][0] < -45 or sidlist[n][0] > 45:
                img = np.fliplr(img)

        tempFluorArray.append(img)

    data = _pad_stack_to_max_shape(tempFluorArray)

    if flags:
        print(f"Loaded '{element}' from TIFF globbing.")
        print(f"Stack shape: {data.shape}")

    return data, filelist, np.asarray(sidlist)[:, 0]


class StackFluorSource(tomviz.nodes.SourceNode):

    def produce(
        self,
        element: str = "",
        sidlist_file: str = "",
        fluor_dir: str = "",
        tomo_file: str = "",
        flags: bool = False,
        flip: bool = False,
    ) -> dict[str, Dataset]:
        """
        Try tomo.h5 first. If that fails, fall back to TIFF globbing.
        sidlist_file should be a csv/txt file with at least two columns.
        """

        sidlist = np.empty((0, 2))
        versionlist = None

        if sidlist_file:
            sidlist, versionlist = _load_sidlist_file(sidlist_file)

        tomo_path = _find_tomo_file(fluor_dir, tomo_file if tomo_file else None)

        if tomo_path is not None:
            try:
                data, filelist, theta = _load_from_tomo(
                    tomo_path, element, flip=flip, flags=flags
                )
                ds = self.create_dataset()
                ds.set_scalars(element, data)
                if theta is not None:
                    ds.tilt_angles = np.asarray(theta)
                ds.tilt_axis = 2
                ds.scan_ids = np.array([], dtype=np.int32)
                self._last_filelist = filelist
                self._versionlist = versionlist
                return {"volume": ds}
            except Exception as exc:
                if flags:
                    print(f"tomo.h5 load failed at {tomo_path}: {exc}")

        if sidlist.size == 0:
            raise RuntimeError(
                "tomo.h5 was not available or could not be read, and sidlist_file was empty "
                "so TIFF fallback could not run."
            )

        data, filelist, theta = _load_from_tiff_glob(
            element, sidlist, fluor_dir, flip=flip, flags=flags
        )
        data = np.transpose(data, (1, 2, 0)).astype(np.float32)  # Ensure float32 for consistency
        ds = self.create_dataset()
        ds.set_scalars(element, data)
        ds.tilt_angles = np.asarray(theta)
        ds.tilt_axis = 2
        ds.scan_ids = np.asarray(sidlist[:, 1], dtype=np.int32)
        self._last_filelist = filelist
        self._versionlist = versionlist

        return {"volume": ds}