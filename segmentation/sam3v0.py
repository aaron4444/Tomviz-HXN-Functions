import tomviz.nodes


import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from PIL import Image
from scipy import ndimage as ndi

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

HERE = Path(__file__).parent
REPO = HERE.parent

DEFAULT_CKPT = REPO / "runs/ibm_pcm_ft_short/checkpoints/checkpoint.pt"
DEFAULT_TIFF = HERE / "Recon_obj_arg_fista.tiff"
DEFAULT_OUT_DIR = HERE / "vis_3d_tiff"

AXES = {"xy": 0, "xz": 1, "yz": 2}
DEFAULT_VOTE_THRESHOLD = 2

CONF_THRESH = 0.3
DEFAULT_TEXT_PROMPT = "IC feature"
DEFAULT_MIN_COMPONENT_VOXELS = 50
N_SLICE_GRID = 12

# Match the percentile normalization used in export_sam3.py so the model
# sees the same intensity distribution it was trained on.
NORM_LO_PCT, NORM_HI_PCT = 1.0, 99.9


# --------------------------------------------------------------------------- #
def norm_to_uint8(vol: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(vol, (NORM_LO_PCT, NORM_HI_PCT))
    return np.clip(255 * (vol - lo) / max(hi - lo, 1e-12), 0, 255).astype(np.uint8)


def make_rgb_frame(vol_u8: np.ndarray, axis: int, i: int) -> Image.Image:
    """3-slice RGB stack (prev/curr/next) along `axis`, edges clamped."""
    n = vol_u8.shape[axis]
    prev_i = max(0, i - 1)
    next_i = min(n - 1, i + 1)
    r = np.take(vol_u8, prev_i, axis=axis)
    g = np.take(vol_u8, i, axis=axis)
    b = np.take(vol_u8, next_i, axis=axis)
    return Image.fromarray(np.stack([r, g, b], axis=-1), "RGB")


def _predict_frame(processor: Sam3Processor, img: Image.Image, text_prompt: str) -> np.ndarray:
    """Text-prompted inference on one PIL frame -> binary (H, W) mask."""
    state = processor.set_image(img)
    processor.reset_all_prompts(state)
    state = processor.set_text_prompt(prompt=text_prompt, state=state)
    H, W = img.height, img.width
    out = np.zeros((H, W), dtype=bool)
    if "masks" not in state or state["masks"] is None:
        return out
    pm = state["masks"]
    if torch.is_tensor(pm):
        pm = pm.cpu().numpy()
    for j in range(pm.shape[0]):
        m = pm[j]
        while m.ndim > 2:
            m = m[0] if m.shape[0] == 1 else m.any(axis=0)
        out |= m.astype(bool)
    return out


def run_axis_inference(
    processor: Sam3Processor,
    vol_u8: np.ndarray,
    axis_name: str,
    axis: int,
    text_prompt: str,
) -> np.ndarray:
    """Run the model on every slice of the given axis; stitch each frame's
    binary mask back into a full (Z, Y, X) volume by indexing along `axis`."""
    n_frames = vol_u8.shape[axis]
    vol = np.zeros(vol_u8.shape, dtype=np.uint8)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.float16 if _old_gpu() else torch.bfloat16):
        for i in range(n_frames):
            mask = _predict_frame(processor, make_rgb_frame(vol_u8, axis, i), text_prompt)
            sl = [slice(None)] * 3
            sl[axis] = i
            vol[tuple(sl)] = mask.astype(np.uint8)
            if (i + 1) % 50 == 0 or i == n_frames - 1:
                print(f"    [{axis_name}] {i+1}/{n_frames}  ({time.time()-t0:.1f}s)")
    return vol


def _old_gpu() -> bool:
    """GPUs before 2020 only imitate bfloat16, which takes minutes per slice."""
    return not torch.cuda.is_bf16_supported(including_emulation=False)


def load_model(ckpt: Path) -> torch.nn.Module:
    """SAM 3 with the weights of a released or a fine-tuned checkpoint.

    build_sam3_image_model() reads only names starting with "detector.", as in the released
    file. Checkpoints saved by the training have no such prefix; it then only prints a note,
    and the network runs with random weights."""
    if not Path(ckpt).is_file():
        raise FileNotFoundError(f"SAM 3 checkpoint not found: {ckpt}")
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)
    state = state.get("model", state)
    if any(k.startswith("detector.") for k in state):
        state = {k[len("detector."):]: v for k, v in state.items() if k.startswith("detector.")}
    model = build_sam3_image_model(
        checkpoint_path=None, load_from_HF=False,
        enable_segmentation=True, device="cuda", eval_mode=True,
    )
    missing = [k for k in model.load_state_dict(state, strict=False).missing_keys
               if not k.endswith("freqs_cis")]           # calculated, not learned
    if missing:
        raise ValueError(f"{ckpt} does not fit this SAM 3 model: {len(missing)} weights are "
                         f"missing, such as {missing[0]}")
    if _old_gpu():
        # These also have little memory. The decoder needs its full precision.
        for weight in model.backbone.parameters():
            weight.data = weight.data.half()
        torch.cuda.empty_cache()
    return model


def run_inference_all_axes(
    ckpt: Path, vol_u8: np.ndarray, text_prompt: str, confidence: float = CONF_THRESH,
) -> dict[str, np.ndarray]:
    print(f"Loading model from {ckpt} ...")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(ckpt)
    processor = Sam3Processor(model, confidence_threshold=confidence)
    print(f"  volume: {vol_u8.shape}")
    print(f"  text prompt: {text_prompt!r}")

    out = {}
    for name, axis in AXES.items():
        print(f"\n  [{name}] axis={axis}")
        out[name] = run_axis_inference(processor, vol_u8, name, axis, text_prompt)
    return out


def vote(per_axis: dict[str, np.ndarray], threshold: int) -> np.ndarray:
    stack = np.stack(list(per_axis.values()), axis=0).astype(np.uint8)
    votes = stack.sum(axis=0)
    for k in range(1, 4):
        print(f"  voxels with >={k} axis agreement: "
              f"{int((votes >= k).sum()):>10}  "
              f"({100*(votes >= k).mean():.2f}%)")
    return (votes >= threshold).astype(np.uint8)


def stitch_instances(binary_vol: np.ndarray, min_voxels: int) -> np.ndarray:
    print("3D connected-component labeling ...")
    lbl, n = ndi.label(binary_vol, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lbl.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    remap = np.zeros_like(sizes)
    remap[keep] = np.arange(1, keep.sum() + 1)
    labels = remap[lbl].astype(np.int32)
    print(f"  {n} raw components -> {int(labels.max())} after size filter "
          f"(min={min_voxels} vox)  fg%={100*(labels>0).mean():.2f}")
    return labels


# --------------------------------------------------------------------------- #
def colorize(labels2d: np.ndarray) -> np.ndarray:
    cmap = plt.cm.get_cmap("tab20")
    rgb = np.zeros((*labels2d.shape, 3), dtype=np.float32)
    n = int(labels2d.max())
    for i in range(1, n + 1):
        c = np.array(cmap((i - 1) % 20))[:3]
        rgb[labels2d == i] = c
    return rgb


def render_mips(labels: np.ndarray, out_path: Path) -> None:
    print("Rendering MIPs ...")
    mips = []
    for axis, title in [(0, "XY (||Z)"), (1, "XZ (||Y)"), (2, "YZ (||X)")]:
        mip_ids = np.argmax(labels > 0, axis=axis)
        mip_vals = np.take_along_axis(
            labels, mip_ids[(slice(None),) * axis + (None,)], axis=axis
        ).squeeze(axis)
        any_fg = (labels > 0).any(axis=axis)
        mip_vals = mip_vals * any_fg
        mips.append((title, mip_vals))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, m) in zip(axes, mips):
        ax.imshow(colorize(m))
        ax.set_title(f"{title}  —  {int(m.max())} instances visible")
        ax.axis("off")
    fig.suptitle(
        f"3D segmentation MIP  (volume {labels.shape}, "
        f"{int(labels.max())} instances)"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


def render_slice_grid(labels: np.ndarray, vol_u8: np.ndarray, out_path: Path) -> None:
    """12 evenly-spaced xy slices with the ptycho slice behind instance overlay."""
    print("Rendering slice grid ...")
    Z = labels.shape[0]
    zs = np.linspace(0, Z - 1, N_SLICE_GRID).astype(int)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, z in zip(axes.ravel(), zs):
        ax.imshow(vol_u8[z], cmap="gray")
        slc = labels[z]
        present = np.unique(slc); present = present[present > 0]
        if len(present):
            rgb = colorize(slc)
            alpha = np.where(slc > 0, 0.5, 0.0)
            rgba = np.dstack([rgb, alpha])
            ax.imshow(rgba)
        ax.set_title(f"z={z}  ({len(present)} instances)", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"XY slices through the predicted 3D segmentation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


# --------------------------------------------------------------------------- #
def load_volume(tiff_path: Path) -> np.ndarray:
    print(f"Loading volume from {tiff_path} ...")
    vol = tifffile.imread(str(tiff_path))
    if vol.ndim != 3:
        raise ValueError(f"expected 3D tiff, got shape {vol.shape}")
    vol_u8 = norm_to_uint8(vol.astype(np.float32))
    print(f"  shape={vol_u8.shape}  dtype={vol.dtype}->uint8")
    return vol_u8





class SAM3V0(tomviz.nodes.TransformNode):
    
    def transform(self, inputs, ckpt, threshold, min_size, text_prompt,
                  confidence=CONF_THRESH):
        # Only the active array: the model runs on every slice along three axes, which takes
        # minutes per array.
        dataset = inputs["volume"]
        name = dataset.active_name
        volume = np.nan_to_num(np.asarray(dataset.active_scalars, np.float32),
                               nan=0, posinf=0, neginf=0)
        if volume.ndim != 3:
            raise ValueError("SAM 3 needs a 3D volume")
        if not Path(ckpt).is_file():
            raise ValueError("The SAM 3 weights were not found: %s" % ckpt)
        print("Segmenting the active array: %s" % name)
        masks = run_inference_all_axes(ckpt=ckpt, vol_u8=norm_to_uint8(volume),
                                       text_prompt=text_prompt, confidence=float(confidence))
        threshold = int(threshold)      # Tomviz can pass a list choice as text
        print(f"  per-axis agreement (threshold={threshold}):")
        labels = stitch_instances(vote(masks, threshold=threshold), min_voxels=int(min_size))
        if not labels.any():
            print("Nothing was found: the output is empty. Try a plain word for the shape (dots, "
                  "circle), a lower confidence, or weights trained on such images.")
        output = dataset.empty_copy()
        output.set_scalars(name, np.asfortranarray(labels))
        output.active_name = name
        return {"labels": output}
