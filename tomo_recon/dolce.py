"""Reconstruction from a limited tilt range with DOLCE, a diffusion model for CT slices.

J. Liu et al., "DOLCE: A Model-Based Probabilistic Diffusion Framework for Limited-Angle CT
Reconstruction", ICCV 2023; github.com/wustl-cig/DOLCE (MIT licence). The network and its
weights are the authors'. Their sampler is repeated here without LEAP and MPI, with a
projector for a tilted rotation axis, and for a whole volume at once.

Starting from noise, every step (a) lets the network remove some noise from each slice,
given a first reconstruction of that slice, and (b) solves

    minimize  |A x - b|^2 + lam |x - x_network|^2

so that the volume keeps fitting the measured projections b. Other noise gives another
volume. The mean of several is the result, and their spread shows where the network guesses.

The network was trained on CT of patients and luggage: values from 0 to about 0.2, and
projections from 0 to 60, 90 or 120 degrees. What differs from the original, for our data:
  - The volume is turned so that the first projection is at 0 degrees. Without that the
    network does not recognize the missing range, and nothing is gained.
  - The first reconstruction has 3D TV. With a noisy one the network invents structure.
  - lam is about 30 times smaller: our samples do not look like the training images, so the
    projections must count for more.
"""
import math
import os
import sys

import numpy as np

SIZE = 512                       # slice size of the training images
TRAIN_STEPS = 2000
ORIGINAL_WEIGHT = 3.0            # lam of the original code / largest eigenvalue of A'A, 60 degrees


def _nothing():
    pass


def load(folder, weights, device='cuda'):
    """The authors' network. folder is a clone of their repository."""
    import torch
    if not os.path.isfile(os.path.join(folder or '', 'guided_diffusion', 'unet.py')):
        raise ValueError('Set "DOLCE folder" to a clone of github.com/wustl-cig/DOLCE '
                         '(it holds the folder guided_diffusion). Now it is: %s' % folder)
    if not os.path.isfile(weights or ''):
        raise ValueError('Select the DOLCE weights, model512_all.pt (link in the DOLCE README). '
                         'Now it is: %s' % weights)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from guided_diffusion.script_util import condtion_create_model
    half = device != 'cpu'
    net = condtion_create_model(
        SIZE, 128, 2, use_checkpoint=False, attention_resolutions='32,16,8', num_heads=4,
        num_head_channels=64, num_heads_upsample=-1, dropout=0.0, resblock_updown=True,
        use_fp16=half, num_add_res=2, weighted_condition=False, use_condtion='rls')
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    if half:
        net.convert_to_fp16()
    return net.to(device).eval()


def schedule(steps):
    """Time steps from noise to image, and the share of image (alpha bar) at each."""
    scale = 1000 / TRAIN_STEPS
    share = np.cumprod(1 - np.linspace(scale * 1e-4, scale * 0.02, TRAIN_STEPS))
    stride = max(TRAIN_STEPS // int(steps), 1)
    times = np.arange(0, TRAIN_STEPS, stride)[:int(steps)][::-1]
    return times, share[times], np.append(share[times[1:]], 1.0)


def disc(n):
    y, x = np.ogrid[:n, :n]
    c = (n - 1) / 2
    return np.hypot(x - c, y - c) <= c


def solve(A, valid, right, lam, start, iterations, tol=1e-4, check=_nothing):
    """(A'WA + lam) x = right by conjugate gradients."""
    xp = A.xp
    dot = lambda a, b: float(xp.sum(a * b, dtype=xp.float64))
    op = lambda v: A.adjoint(valid * A.forward(v)) + lam * v
    x = start.copy()
    r = right - op(x)
    p, rr, goal = r.copy(), dot(r, r), tol**2 * dot(right, right)
    for _ in range(int(iterations)):
        if rr <= goal:
            break
        check()
        q = op(p)
        a = rr / dot(p, q)
        x += a * p
        r -= a * q
        rr, old = dot(r, r), rr
        p = r + (rr / old) * p
    return x


class Denoiser:
    """The network on all slices: noisy volume -> noise in it."""

    def __init__(self, net, condition, device='cuda', batch=2, seed=0, check=_nothing):
        import torch
        self.torch, self.net, self.device = torch, net, device
        self.batch, self.check = int(batch), check
        low = condition.min((1, 2), keepdims=True)
        span = condition.max((1, 2), keepdims=True) - low
        self.condition = (condition - low) / np.where(span > 0, span, 1)
        self.random = np.random.default_rng(seed)

    def __call__(self, x, time):
        torch, out = self.torch, np.empty_like(x)
        with torch.no_grad():
            for i in range(0, len(x), self.batch):
                self.check()
                part = torch.from_numpy(x[i:i + self.batch]).to(self.device)[:, None]
                c = torch.from_numpy(self.condition[i:i + self.batch]).to(self.device)[:, None]
                t = torch.full((len(part),), int(time), device=self.device)
                run = lambda c: self.net._forward([part, c, c], t, True)[:, :1].float()
                eps = run(c)
                # As the original code, where a comma after the option weighted_condition
                # always turns guidance on, and chance then skips half of it.
                if self.random.random() < 0.5:
                    eps = 1.5 * eps - 0.5 * run(0 * c)
                out[i:i + self.batch] = eps[:, 0].cpu().numpy()
        return out


def sample(A, data, valid, denoise, lam, steps=40, cg=10, seed=0, check=_nothing,
           progress=None):
    """One volume, in the units of the network."""
    xp = A.xp
    host = (lambda a: a) if xp is np else xp.asnumpy
    random = np.random.default_rng(seed)
    shape = A.volume_shape
    inside = disc(shape[1])
    back = A.adjoint(valid * data)
    x = random.standard_normal(shape, np.float32)
    # DDIM steps, with as much new noise as DDPM (eta = 1).
    for k, (t, a, b) in enumerate(zip(*schedule(steps))):
        eps = denoise(x, t)
        clean = np.clip((x - math.sqrt(1 - a) * eps) / math.sqrt(a) * inside, 0, 1)
        eps = (x - math.sqrt(a) * clean) / math.sqrt(1 - a)
        s = math.sqrt((1 - b) / (1 - a)) * math.sqrt(1 - a / b)
        x = math.sqrt(b) * clean + math.sqrt(max(1 - b - s * s, 0)) * eps
        if b < 1:
            x += s * random.standard_normal(shape, np.float32)
        z = xp.asarray(x, xp.float32)
        x = host(solve(A, valid, back + lam * z, lam, z, cg, check=check))
        if progress is not None:
            progress(k + 1)
    return x


def tilt_range(angles):
    """First angle and size of the measured range, across the largest gap (180 degrees apart
    is the same projection, mirrored)."""
    a = np.unique(np.round(np.mod(np.asarray(angles, float), 180), 6))
    gaps = np.append(a[1:], a[0] + 180) - a
    k = int(gaps.argmax())
    return float(a[(k + 1) % len(a)]), float(180 - gaps[k])


def _turn(volume, degrees):
    from scipy.ndimage import rotate
    if abs(degrees) < 1e-6:
        return volume
    return np.stack([rotate(v, degrees, reshape=False, order=3) for v in volume])


def reconstruct(stack, angles, net, mask=None, tv=0.003, first_iterations=60, weight=0.1,
                brightness=0.1, samples=1, steps=40, seed=0, batch=2, turn=True, output_size=None,
                device='cuda', check=_nothing, progress=None, **geometry):
    """(volume, spread between the samples or None, first reconstruction, misfit of the volume).

    stack: (projection, row, column). weight: how much the network counts against the
    projections, 3 in the original code. brightness: value the network sees for the bright
    parts of the sample. geometry: see GpuTiltedAxisProjector."""
    import cupy as cp
    from gpu_projector import GpuTiltedAxisProjector
    from projection_matching import reconstruct as first
    from resire import largest_eigenvalue
    mask = np.ones(stack.shape, bool) if mask is None else mask
    n = output_size or stack.shape[2]
    side = -(-n // 64) * 64                      # the network halves the slices six times
    low = (side - n) // 2
    start, _ = first(stack, angles, mask, first_iterations, check=check, tv=tv,
                     output_size=side, **geometry)
    crop = lambda v: v[:, low:low + n, low:low + n]
    peak = float(np.percentile(start, 99.5))
    if not peak > 0:
        raise ValueError('The first reconstruction is empty')
    scale = brightness / peak
    angle = tilt_range(angles)[0] if turn else 0.0
    A = GpuTiltedAxisProjector(stack.shape[1:], np.asarray(angles) - angle, side, check=check,
                               **geometry)
    valid = cp.asarray(mask, cp.float32)
    data = cp.asarray(stack, cp.float32) * scale
    lam = weight * largest_eigenvalue(A, valid)
    condition = np.maximum(_turn(start, angle), 0).astype(np.float32) * scale
    mean = square = 0
    for k in range(samples):
        denoise = Denoiser(net, condition, device, batch, seed + k, check)
        x = sample(A, data, valid, denoise, lam, steps, seed=seed + k, check=check,
                   progress=None if progress is None else lambda i: progress(k * steps + i))
        x = np.maximum(_turn(x, -angle), 0) / scale
        mean, square = mean + x / samples, square + x.astype(float)**2 / samples
    spread = np.sqrt(np.maximum(square - mean.astype(float)**2, 0) * samples / (samples - 1)) \
        if samples > 1 else None
    B = GpuTiltedAxisProjector(stack.shape[1:], angles, side, check=check, **geometry)

    def misfit(v):
        left = (B.forward(cp.asarray(v, cp.float32)) - cp.asarray(stack)) * valid
        return float(cp.linalg.norm(left) / cp.linalg.norm(cp.asarray(stack) * valid))
    return (crop(mean).astype(np.float32),
            None if spread is None else crop(spread).astype(np.float32), crop(start),
            (misfit(start), misfit(mean)))
