"""Diffusion model that restores sparse, noisy element maps with the help of a guide image.

The guide is the ptychographic phase (XRF) or the HAADF image (EDS, EELS). One element is
restored at a time. The network sees the measured counts and where they were measured, the
sum of the other elements, and the guide, and turns noise into a map that fits them.
Different noise gives different maps: their mean is the result, and their spread shows
where the model is guessing. It is trained on simulated samples only (simulate() below), so
it knows no particular specimen, but what it adds between measured pixels is still an
educated guess.

Train:  python fusion_diffusion.py --out weights_folder [--hours 2]

The noise schedule and network scaling are those of Karras et al., NeurIPS 2022 (EDM).
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SIGMA_DATA = 0.5
SIGMA_MIN, SIGMA_MAX = 0.01, 40.0
FILE = 'fusion_diffusion.pth'
CONDITIONS = 7            # see conditions()


# --- Network --------------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, cin, cout, cemb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(cemb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, move = self.emb(e)[:, :, None, None].chunk(2, 1)
        return self.skip(x) + self.c2(F.silu(self.n2(h) * (1 + scale) + move))


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm, self.qkv, self.out = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        self.heads = heads
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w
                                                 ).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        return x + self.out(y)


class Net(nn.Module):
    """U-Net with four scales; image sides must be multiples of 8."""

    def __init__(self, widths=(32, 64, 128, 192), blocks=2):
        super().__init__()
        cemb = 4 * widths[0]
        self.freq = widths[0]
        self.embed = nn.Sequential(nn.Linear(widths[0], cemb), nn.SiLU(), nn.Linear(cemb, cemb),
                                   nn.SiLU())
        self.first = nn.Conv2d(1 + CONDITIONS, widths[0], 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c, skips = widths[0], [widths[0]]
        for i, w in enumerate(widths):
            for _ in range(blocks):
                self.down.append(Block(c, w, cemb))
                c = w
                skips.append(c)
            if i < len(widths) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                skips.append(c)
        self.mid = nn.ModuleList([Block(c, c, cemb), Attention(c), Block(c, c, cemb)])
        for i, w in reversed(list(enumerate(widths))):
            for _ in range(blocks + 1):
                self.up.append(Block(c + skips.pop(), w, cemb))
                c = w
            if i > 0:
                self.up.append(nn.Conv2d(c, c, 3, padding=1))
        self.last = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)

    def raw(self, x, noise):
        f = torch.exp(-math.log(1000) * torch.arange(self.freq // 2, device=x.device)
                      / (self.freq // 2))
        a = noise[:, None] * f[None] * 10
        e = self.embed(torch.cat([a.sin(), a.cos()], 1).to(x.dtype))
        x = self.first(x)
        skips = [x]
        for m in self.down:
            x = m(x, e) if isinstance(m, Block) else m(x)
            skips.append(x)
        for m in self.mid:
            x = m(x, e) if isinstance(m, Block) else m(x)
        for m in self.up:
            x = m(torch.cat([x, skips.pop()], 1), e) if isinstance(m, Block) else \
                m(F.interpolate(x, scale_factor=2.0, mode='nearest'))
        return self.last(x)

    def forward(self, x, sigma, condition):
        """Estimate of the clean map from x = map + sigma * noise."""
        s = sigma[:, None, None, None]
        total = s ** 2 + SIGMA_DATA ** 2
        out = self.raw(torch.cat([x / total.sqrt(), condition], 1), sigma.log() / 4)
        return x * SIGMA_DATA ** 2 / total + out.float() * s * SIGMA_DATA / total.sqrt()


# --- What the network sees ------------------------------------------------------------------

def _blur(x, sigma):
    """Gaussian blur; sigma is a number or one per image."""
    sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).expand(len(x)).clamp_min(1e-3)
    r = max(1, int(math.ceil(3 * float(sigma.max()))))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma[:, None] ** 2))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(x.shape[1], 0)
    y = x.reshape(1, -1, *x.shape[2:])
    mode = 'reflect' if min(x.shape[2:]) > r else 'replicate'
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode=mode), k[:, None, None], groups=len(k))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode=mode), k[:, None, :, None], groups=len(k))
    return y.reshape(x.shape)


def _local(counts, mask, sigma):
    """Local mean of the measured pixels only."""
    return _blur(counts * mask, sigma) / _blur(mask, sigma).clamp_min(1e-4)


def _standard(x):
    m = x.mean((2, 3), keepdim=True)
    return (x - m) / x.std((2, 3), keepdim=True).clamp_min(1e-6)


def fitted_guide(counts, mask, guide, fine, window=20.0):
    """Local mean of the counts plus the detail of the guide, as strong as the measured
    pixels nearby show it to be in this element: a guided filter for maps with gaps.

    Detail that does not go with the counts gets the factor 0, so a guide that shows other
    materials does no harm. Without a guide this is the local mean."""
    mean = _local(counts, mask, fine)
    detail = guide - _local(guide, mask, fine)
    rest = (counts - mean) * mask
    weight = _blur(mask, window) + 1e-6
    both = _blur(rest * detail * mask, window) / weight
    variance = _blur(detail ** 2 * mask, window) / weight
    noise = _blur(rest ** 2, window) / weight
    # Squared significance of the relation, from the number of pixels in the window.
    number = weight * 4 * math.pi * window ** 2
    sure = both ** 2 / (variance * noise + 1e-12) * number
    factor = both / (variance + 1e-6) * (1 - 1 / sure.clamp_min(1e-6)).clamp_min(0)
    return (mean + factor * detail).clamp_min(0)


def conditions(counts, others, mask, guide):
    """Network input and the scale of the map (counts per unit), all (batch, 1, y, x).

    counts and others (sum of the other elements) are X-ray counts, 0 where mask is 0.
    A guide that is constant means there is none."""
    pixels = mask.sum((2, 3), keepdim=True).clamp_min(1)
    level = (counts * mask).sum((2, 3), keepdim=True) / pixels
    # Mean square of the map itself: that of the counts less their Poisson noise.
    square = (counts ** 2 * mask).sum((2, 3), keepdim=True) / pixels - level
    scale = 1.5 * torch.maximum(square, level ** 2).sqrt().clamp_min(1e-2)
    guide = _standard(guide)
    fit = lambda fine: (fitted_guide(counts, mask, guide, fine) / scale).clamp_max(20) - 0.5
    c = torch.cat([
        (counts * mask / scale).clamp_max(20) - 0.5 * mask,
        mask,
        fit(3.5),
        torch.log10(scale).expand_as(mask) / 2,
        _standard(_local(others, mask, 1.5)),
        fit(2.0),
        fit(6.0)], 1)
    return c, scale


# --- Simulated samples ----------------------------------------------------------------------

def _shapes(n, size, count, device):
    """(n, count, size, size) masks of random ellipses, boxes, wires and gratings, 0 to 1."""
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, count, 1, 1, device=device)
    t = torch.arange(size, device=device, dtype=torch.float32)
    y, x = t[None, None, :, None] - r(-8, size + 8), t[None, None, None, :] - r(-8, size + 8)
    angle = r(0, math.pi)
    # Many specimens have layers along one or two directions.
    common = (math.pi * torch.rand(n, 1, 1, 1, device=device)
              + math.pi / 2 * torch.randint(0, 2, (n, count, 1, 1), device=device))
    angle = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.6, common, angle)
    u, v = x * angle.cos() + y * angle.sin(), y * angle.cos() - x * angle.sin()
    a = torch.exp(r(math.log(1.5), math.log(size / 3)))
    b = torch.exp(r(math.log(1.2), math.log(size / 4)))
    ellipse = (1 - ((u / a) ** 2 + (v / b) ** 2).clamp_min(1e-6).sqrt()) * torch.minimum(a, b)
    box = torch.minimum(a - u.abs(), b - v.abs())
    wire = r(0.7, 5) - (v + r(0, 6) * torch.sin(u / r(5, 40))).abs()
    period = torch.exp(r(math.log(4), math.log(24)))
    grating = torch.minimum(box, (torch.cos(2 * math.pi * u / period) - r(-.5, .5)) * period / 6)
    kind = torch.randint(0, 4, (n, count, 1, 1), device=device)
    distance = torch.where(kind == 0, ellipse, torch.where(kind == 1, box,
                           torch.where(kind == 2, wire, grating)))
    flat = (distance / r(0.7, 1.5) + 0.5).clamp(0, 1)
    # Spheres and rods are thicker in the middle.
    round_ = (1 - ((u / a) ** 2 + (v / b) ** 2)).clamp_min(0).sqrt()
    return torch.where((kind == 0) & (r(0, 1) < 0.6), round_, flat)


def _texture(n, size, device, smooth):
    """Smooth random field, mean 0 and standard deviation 1."""
    return _standard(_blur(torch.randn(n, 1, size, size, device=device), smooth))


def _shapes_fringes(n, size, device):
    """Phase (in periods) of straight fringes with a random period and direction."""
    t = torch.arange(size, device=device, dtype=torch.float32)
    angle = math.pi * torch.rand(n, 1, 1, 1, device=device)
    period = torch.exp(math.log(4) + math.log(5) * torch.rand(n, 1, 1, 1, device=device))
    return (t[None, None, :, None] * angle.sin() + t[None, None, None, :] * angle.cos()) / period


def sampling_mask(n, shape, fraction, pattern, device, generator=None):
    """(n, 1, y, x) with 1 where a pixel is measured. pattern (one per image):
    0 random pixels, 1 rows with jumps to neighboring rows, 2 every few rows."""
    h, w = shape
    kw = dict(device=device, generator=generator)
    fraction = torch.as_tensor(fraction, device=device, dtype=torch.float32).expand(n)[:, None, None]
    pattern = torch.as_tensor(pattern, device=device).expand(n)[:, None, None]
    random = torch.rand(n, h, w, **kw) < fraction
    step = (1 / fraction).round().clamp_min(1)
    y = torch.arange(h, device=device)[None, :, None]
    offset = (torch.rand(n, 1, 1, **kw) * step).floor()
    lines = (y + offset) % step == 0
    # One pixel per group of rows and column; it moves by at most one row between columns.
    walk = torch.randint(-1, 2, (n, h, w), **kw).cumsum(2)
    group = (y // step).long().expand(n, h, w)
    row = torch.gather(walk, 1, group.clamp_max(h - 1)) % step
    hop = (y % step) == row
    out = torch.where(pattern == 0, random, torch.where(pattern == 1, hop, lines))
    return out[:, None].float()


def simulate(n, size, device):
    """Random specimens: clean map, counts, other elements, mask and guide."""
    elements = 5
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, 1, 1, 1, device=device)
    log = lambda lo, hi: torch.exp(r(math.log(lo), math.log(hi)))
    count = 30
    shapes = _shapes(n, size, count, device)
    used = torch.rand(n, count, 1, 1, device=device) < r(0.3, 1)
    shapes = shapes * used * torch.exp(0.7 * torch.randn(n, count, 1, 1, device=device))
    # Every shape is a material: mostly one element, sometimes an alloy or without a line.
    mix = torch.rand(n, count, elements + 1, device=device) ** 6
    mix = mix * (torch.rand(n, 1, elements + 1, device=device) < 0.7)
    mix[:, :4, 0] = 1
    amounts = torch.einsum('nchw,nce->nehw', shapes, mix)
    # Half of the samples are bulk: smooth thickness with grains, pores and fringes, partly
    # shared between the elements as in an alloy.
    bulk = (torch.rand(n, 1, 1, 1, device=device) < .5).float()
    fields = [_texture(n * (elements + 2), size, device, float(s)).reshape(n, elements + 2, size, size)
              for s in torch.exp(torch.empty(3).uniform_(math.log(.8), math.log(12)))]
    field = sum(f * r(0, .6) for f in fields)
    phase = field[:, -1:] * r(0, 6) + 2 * math.pi * _shapes_fringes(n, size, device)
    shared = r(0, 1)
    grains = torch.exp(shared * field[:, -2:-1] + (1 - shared) * field[:, :elements + 1])
    grains = grains * (1 + r(0, .6) * (torch.rand(n, 1, 1, 1, device=device) < .4) * torch.cos(phase))
    thickness = (_texture(n, size, device, 16.0) + r(-.5, 2.5)).clamp_min(0)
    part = (torch.rand(n, elements + 1, 1, 1, device=device)
            * (torch.rand(n, elements + 1, 1, 1, device=device) < .7))
    part[:, 0] += .2
    amounts = amounts * (1 - bulk * r(.3, 1)) + bulk * 2 * part * thickness * grains
    # Grains, porosity and roughness.
    grain = 1 + r(0, .35) * (torch.rand(n, 1, 1, 1, device=device) < .6) * _texture(
        n, size, device, log(1.0, 8)[:, 0, 0, 0])
    amounts = amounts * grain.clamp_min(0)
    support = _blur((_texture(n, size, device, 14.0) > r(-1.5, .3)).float(), 0.7)
    # A continuous matrix, in front of and behind the shapes, of some of the elements.
    matrix = (r(0, 1.5) * support * torch.rand(n, elements + 1, 1, 1, device=device)
              * (torch.rand(n, elements + 1, 1, 1, device=device) < .4))
    amounts = amounts + matrix
    cut = torch.where(torch.rand(n, 1, 1, 1, device=device) < .5, support, torch.ones_like(support))
    amounts = amounts * cut
    clean = amounts[:, :1]
    mean = clean.mean((2, 3), keepdim=True)
    # Some elements are nearly absent; the network must then leave the map empty.
    clean = clean / mean.clamp_min(1e-3) + r(0, .15)
    # Guide: every element with its own strength, unknown material, drift and noise.
    strength = torch.exp(1.0 * torch.randn(n, elements + 1, 1, 1, device=device))
    strength[:, -1:] *= (torch.rand(n, 1, 1, 1, device=device) < .5)
    # Sometimes the element cannot be seen in the guide at all.
    strength[:, :1] *= (torch.rand(n, 1, 1, 1, device=device) > .1)
    power = torch.where(torch.rand(n, 1, 1, 1, device=device) < .3, r(1, 1.8), torch.ones(1, device=device))
    guide = (amounts.clamp_min(0) + 1e-6).pow(power).mul(strength).sum(1, keepdim=True)
    guide = _standard(guide)
    # Structure that no map explains, often as strong as the rest: other materials, phase
    # artifacts, diffraction contrast. The network must learn when not to trust the guide.
    alien = _shapes(n, size, 8, device).sum(1, keepdim=True)
    alien = _standard(alien) + r(0, 1.5) * _texture(n, size, device, log(.8, 6)[:, 0, 0, 0])
    alien = alien + r(0, 1) * torch.cos(2 * math.pi * _shapes_fringes(n, size, device))
    guide = guide + (torch.rand(n, 1, 1, 1, device=device) < .6) * log(.05, 2) * _standard(alien)
    guide = _standard(guide)
    guide = guide + r(0, .8) * (torch.rand(n, 1, 1, 1, device=device) < .5) * _texture(n, size, device, 20.0)
    guide = _blur(guide, r(0, .8)[:, 0, 0, 0]) + log(.01, .3) * torch.randn_like(guide)
    dx = torch.randint(-1, 2, (2,)).tolist()                    # imperfect registration
    if torch.rand(1).item() < .3:
        guide = torch.roll(guide, dx, (2, 3))
    guide = guide * (torch.rand(n, 1, 1, 1, device=device) > .1)
    # Counts, blurred by the probe.
    blur = r(0, 3)[:, 0, 0, 0] * (torch.rand(n, device=device) < .7)
    level = log(.15, 150)
    counts = torch.poisson(_blur(clean, blur).clamp_min(0) * level)
    rest = amounts[:, 1:elements].sum(1, keepdim=True)
    rest = rest / rest.mean((2, 3), keepdim=True).clamp_min(1e-3) * log(.5, 200)
    others = torch.poisson(_blur(rest, blur).clamp_min(0))
    fraction = torch.where(torch.rand(n, device=device) < .25, torch.ones(n, device=device),
                           log(.04, .7)[:, 0, 0, 0])
    mask = sampling_mask(n, (size, size), fraction, torch.randint(0, 3, (n,), device=device), device)
    condition, scale = conditions(counts, others, mask, guide)
    return clean * level / scale - 0.5, condition


# --- Training -------------------------------------------------------------------------------

def train(folder, hours=2.0, batch=24, size=96, rate=4e-4, device='cuda', log_every=500,
          start_from=None):
    os.makedirs(folder, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    net = load(start_from, device).train() if start_from else Net().to(device)
    average = Net().to(device)
    average.load_state_dict(net.state_dict())
    print('%.1f million parameters' % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-3)
    torch.manual_seed(1234)
    test = simulate(128, size, device)
    test_sigma = torch.exp(torch.linspace(-2.5, 2.5, 128, device=device))
    test_noise = torch.randn_like(test[0])
    torch.manual_seed(int(time.time()))
    start, step, total = time.time(), 0, 0.0
    while True:
        part = (time.time() - start) / (3600 * hours)
        if part >= 1:
            break
        for g in optimizer.param_groups:
            g['lr'] = rate * min(1, (step + 1) / 1000) * (0.02 + 0.98 * math.cos(math.pi / 2 * part))
        with torch.no_grad():
            clean, condition = simulate(batch, size, device)
        # Large noise decides the structure, so it gets a good share.
        sigma = torch.exp(-0.4 + 1.4 * torch.randn(batch, device=device)).clamp(SIGMA_MIN, SIGMA_MAX)
        s = sigma[:, None, None, None]
        with torch.autocast('cuda', torch.bfloat16):
            estimate = net(clean + s * torch.randn_like(clean), sigma, condition)
        weight = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
        # Rare bright spots must not dominate. The weight may not depend on the pixel: that
        # would make the estimate too dark.
        size2 = (clean ** 2).mean((2, 3), keepdim=True)
        loss = (weight * (estimate - clean) ** 2 / (1 + size2)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        step += 1
        keep = min(0.9995, (step + 1) / (step + 10))
        with torch.no_grad():
            for a, b in zip(average.parameters(), net.parameters()):
                a.lerp_(b, 1 - keep)
        total += loss.detach()
        if step % log_every == 0:
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                e = average(test[0] + test_sigma[:, None, None, None] * test_noise, test_sigma, test[1])
            print('%6d  %.0f min  loss %.4f  test error %.4f' % (
                step, (time.time() - start) / 60, float(total) / log_every,
                float(((e - test[0]) ** 2 / (1 + (test[0] ** 2).mean((2, 3), keepdim=True))).mean())), flush=True)
            total = 0.0
        if step % 5000 == 0:
            save(average, folder)
    save(average, folder)


def save(net, folder):
    path = os.path.join(folder, FILE)
    torch.save({k: v.half() for k, v in net.state_dict().items()}, path + '.part')
    os.replace(path + '.part', path)


def load(path, device):
    if not os.path.isfile(path):
        raise ValueError('Model weights not found: %s\nCopy them there, or train them with '
                         '"python tomo_recon/fusion_diffusion.py --out FOLDER"' % path)
    net = Net()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.float().to(device).eval()


# --- Use ------------------------------------------------------------------------------------

def _schedule(steps, device):
    t = torch.linspace(0, 1, steps, device=device)
    s = (SIGMA_MAX ** (1 / 7) + t * (SIGMA_MIN ** (1 / 7) - SIGMA_MAX ** (1 / 7))) ** 7
    return torch.cat([s, torch.zeros(1, device=device)])


@torch.no_grad()
def restore(net, counts, others, mask, guide, samples=8, steps=18, batch=8, seed=0, check=None,
            progress=None, blur=0.0, fidelity=1.0):
    """Mean and standard deviation (images, y, x) of `samples` maps, in counts.

    All inputs are NumPy arrays (images, y, x); guide may be None.
    blur      Gaussian blur of the measurement in pixels; the result is without it
    fidelity  how strongly every step is pulled to the measured counts, in units of their
              statistical weight; 0 leaves that to the network"""
    check = check or (lambda: None)
    device = next(net.parameters()).device
    n, h, w = counts.shape
    to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)[:, None]
    guide = np.zeros_like(counts) if guide is None else guide
    ph, pw = -h % 8 + 16, -w % 8 + 16              # a margin, so that edges look like the inside
    pad = lambda a: F.pad(a, (8, pw - 8, 8, ph - 8), mode='reflect')
    mean, spread = np.empty((2, n, h, w), np.float32)
    sigmas = _schedule(steps, device)
    generator = torch.Generator(device).manual_seed(seed)
    batch = max(1, int(batch * min(1.0, 256 * 256 / (h * w))))
    jobs = [(i, k) for i in range(n) for k in range(samples)]
    total = torch.zeros(n, 2, h, w, device=device, dtype=torch.float64)
    done = 0
    for j in range(0, len(jobs), batch):
        part = [i for i, _ in jobs[j:j + batch]]
        condition, scale = conditions(*(pad(to(a[part])) for a in (counts, others, mask, guide)))
        seen, measured = pad(to(mask[part])), pad(to(counts[part])) / scale - 0.5
        # Variance of the counts, from their local mean rather than the counts themselves.
        variance = (_local(measured + 0.5, seen, 2.5).clamp_min(0.02) / scale + 0.25 / scale ** 2)
        weight = fidelity * seen / variance

        def consistent(x, s):
            """Most likely map given the counts and the network's estimate x, whose error
            is about that of a map known up to noise s."""
            trust = 1 / float(s) ** 2 + 1 / SIGMA_DATA ** 2
            r = _blur(weight * (measured - _blur(x, blur)), blur)
            d, p, rr = torch.zeros_like(x), r, (r * r).sum((1, 2, 3), keepdim=True)
            for _ in range(8):                                # conjugate gradients
                q = _blur(weight * _blur(p, blur), blur) + trust * p
                a = rr / (p * q).sum((1, 2, 3), keepdim=True).clamp_min(1e-20)
                d, r = d + a * p, r - a * q
                new = (r * r).sum((1, 2, 3), keepdim=True)
                p, rr = r + new / rr.clamp_min(1e-20) * p, new
            return x + d

        x = torch.randn(len(part), 1, *condition.shape[2:], device=device, generator=generator) * sigmas[0]

        def denoise(x, s):
            check()
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == 'cuda'):
                y = net(x, s.expand(len(x)), condition)
            y = y.float().clamp_min(-0.5)
            return consistent(y, s).clamp_min(-0.5) if fidelity > 0 else y
        for a, b in zip(sigmas[:-1], sigmas[1:]):             # Heun's second order steps
            d = (x - denoise(x, a)) / a
            y = x + (b - a) * d
            if b > 0:
                y = x + (b - a) * (d + (y - denoise(y, b)) / b) / 2
            x = y
        result = ((x + 0.5).clamp_min(0) * scale)[:, 0, 8:8 + h, 8:8 + w].double()
        for r, i in zip(result, part):
            total[i, 0] += r
            total[i, 1] += r * r
        done += len(part)
        if progress is not None:
            progress(done / len(jobs))
    m = total[:, 0] / samples
    mean[:] = m.cpu().numpy()
    spread[:] = (total[:, 1] / samples - m * m).clamp_min(0).sqrt().cpu().numpy()
    return mean, spread


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True, help='folder for ' + FILE)
    parser.add_argument('--hours', type=float, default=2.0)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--start-from', help='weights to continue with')
    arguments = parser.parse_args()
    train(arguments.out, arguments.hours, arguments.batch, start_from=arguments.start_from)
