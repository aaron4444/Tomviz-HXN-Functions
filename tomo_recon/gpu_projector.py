"""CUDA version of recon_tomo_tv_tilted.TiltedAxisProjector (same geometry and weights).

The sparse-matrix projector handles one angle per call, which leaves the GPU mostly
waiting. Here each kernel handles many angles at once and computes the weights on the
fly, so no matrices are stored. Forward and adjoint both gather (no atomics): results
are reproducible, and agree with the sparse projector to float32 rounding.
"""
import numpy as np

SOURCE = r'''
// Sum the volume onto the ideal detector (angle, z, u) for angles with |c| >= |s|.
// Voxel (y, x) lands at q = uc + c (x-h) + s (y-h), weight 1 - |q - u|.
extern "C" __global__ void project(const float* volume, float* out, const float* cs,
                                   const int* index, int na, int nz, int nu, int n)
{
    long long id = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (id >= (long long)na * nz * nu) return;
    int u = id % nu, z = (id / nu) % nz, a = id / ((long long)nu * nz);
    float c = cs[2*a], s = cs[2*a+1], h = 0.5f * (n - 1);
    float inv = 1.0f / c, reach = fabsf(inv), v = u - 0.5f * (nu - 1), sum = 0;
    const float* slice = volume + (long long)z * n * n;
    for (int y = 0; y < n; y++) {
        float x0 = h + (v - s * (y - h)) * inv;
        int first = max((int)ceilf(x0 - reach), 0), last = min((int)floorf(x0 + reach), n - 1);
        for (int x = first; x <= last; x++)
            sum += slice[(long long)y * n + x] * fmaxf(1.0f - fabsf(c * (x - x0)), 0.0f);
    }
    out[((long long)index[a] * nz + z) * nu + u] = sum;
}

// Add the ideal detector (angle, z, u) back into the volume.
extern "C" __global__ void backproject(const float* ideal, float* volume, const float* cs,
                                       int na, int nz, int nu, int n)
{
    long long id = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (id >= (long long)nz * n * n) return;
    int x = id % n, y = (id / n) % n, z = id / ((long long)n * n);
    float h = 0.5f * (n - 1), uc = 0.5f * (nu - 1), sum = 0;
    for (int a = 0; a < na; a++) {
        float q = uc + cs[2*a] * (x - h) + cs[2*a+1] * (y - h);
        int i = (int)q;
        float f = q - i;
        const float* row = ideal + ((long long)a * nz + z) * nu;
        sum += (1.0f - f) * row[i] + f * row[i+1];
    }
    volume[id] += sum;
}

// Ideal detector -> measured detector, rotated by the axis tilt (cp, sp) about
// (mid, center). Each ideal pixel is spread over 2 x 2 measured pixels.
extern "C" __global__ void tilt_forward(const float* ideal, float* out, int na, int nz,
                                        int nu, int nd, float cp, float sp, float center)
{
    long long id = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (id >= (long long)na * nz * nd) return;
    int x = id % nd, r = (id / nd) % nz, a = id / ((long long)nd * nz);
    float mid = 0.5f * (nz - 1), uc = 0.5f * (nu - 1), dr = r - mid, dx = x - center;
    float z0 = mid + cp * dr + sp * dx, u0 = uc - sp * dr + cp * dx, sum = 0;
    const float* frame = ideal + (long long)a * nz * nu;
    for (int z = max((int)ceilf(z0 - 1.4143f), 0); z <= min((int)floorf(z0 + 1.4143f), nz - 1); z++)
        for (int u = max((int)ceilf(u0 - 1.4143f), 0); u <= min((int)floorf(u0 + 1.4143f), nu - 1); u++) {
            float wr = 1.0f - fabsf(cp * (z - z0) - sp * (u - u0));
            float wx = 1.0f - fabsf(sp * (z - z0) + cp * (u - u0));
            if (wr > 0 && wx > 0) sum += wr * wx * frame[(long long)z * nu + u];
        }
    out[id] = sum;
}

// Transpose of tilt_forward: bilinear sampling of the measured detector.
extern "C" __global__ void tilt_adjoint(const float* data, float* out, int na, int nz,
                                        int nu, int nd, float cp, float sp, float center)
{
    long long id = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (id >= (long long)na * nz * nu) return;
    int u = id % nu, z = (id / nu) % nz, a = id / ((long long)nu * nz);
    float mid = 0.5f * (nz - 1), dz = z - mid, du = u - 0.5f * (nu - 1);
    float r = mid + cp * dz - sp * du, x = center + sp * dz + cp * du;
    int r0 = (int)floorf(r), x0 = (int)floorf(x);
    float fr = r - r0, fx = x - x0, sum = 0;
    const float* frame = data + (long long)a * nz * nd;
    for (int j = 0; j < 2; j++)
        for (int k = 0; k < 2; k++)
            if (r0 + j >= 0 && r0 + j < nz && x0 + k >= 0 && x0 + k < nd)
                sum += (j ? fr : 1 - fr) * (k ? fx : 1 - fx) * frame[(long long)(r0 + j) * nd + x0 + k];
    out[id] = sum;
}
'''
BLOCK = 256
# Voxels x angles per kernel launch: short enough that cancel responds and Windows
# does not reset the display driver (2 s limit) on a slow card.
WORK_PER_LAUNCH = 1.5e9


class GpuTiltedAxisProjector:
    """Arguments and conventions as in TiltedAxisProjector; always on the GPU."""

    def __init__(self, detector_shape, angles, output_size=None, rotation_center=None,
                 axis_tilt_deg=0.0, axis_reference_row=None, check=None):
        import cupy as cp
        self.xp = cp
        self.check = check if check is not None else lambda: None
        self.nz, self.nd = map(int, detector_shape)
        self.n = self.nd if output_size is None else int(output_size)
        self.angles = np.asarray(angles, dtype=np.float64)
        if min(self.nz, self.nd, self.n) < 1:
            raise ValueError('Invalid detector or volume size')
        if self.angles.ndim != 1 or not len(self.angles) or not np.isfinite(self.angles).all():
            raise ValueError('angles must be a finite nonempty 1D array')
        middle = (self.nz - 1) / 2
        center = (self.nd - 1) / 2 if rotation_center is None else float(rotation_center)
        row = middle if axis_reference_row is None else float(axis_reference_row)
        phi = np.deg2rad(float(axis_tilt_deg))
        if not np.isfinite([center, row, phi]).all() or abs(phi) >= np.pi / 2:
            raise ValueError('Invalid rotation center or tilt (must be less than 90 degrees)')
        self.volume_shape = (self.nz, self.n, self.n)
        self.detector_shape = (self.nz, self.nd)
        self.nu = int(np.ceil(np.sqrt(2) * (self.n - 1))) + 3
        self.nu += (self.nu - self.n) % 2
        self.tilt = (np.float32(np.cos(phi)), np.float32(np.sin(phi)),
                     np.float32(center + np.tan(phi) * (middle - row)))
        module = cp.RawModule(code=SOURCE)
        self.kernels = {name: module.get_function(name) for name in
                        ('project', 'backproject', 'tilt_forward', 'tilt_adjoint')}
        theta = np.deg2rad(self.angles)
        self.cs = np.stack([np.cos(theta), np.sin(theta)], 1).astype(np.float32)
        size = max(1, int(WORK_PER_LAUNCH / (self.nz * self.n**2)))
        self.chunks = [slice(i, min(i + size, len(theta))) for i in range(0, len(theta), size)]

    def _launch(self, name, items, *args):
        self.kernels[name]((int(-(-items // BLOCK)),), (BLOCK,),
                           tuple(np.int32(a) if isinstance(a, int) else a for a in args))

    def forward(self, volume):
        cp, nz, nu, nd, n = self.xp, self.nz, self.nu, self.nd, self.n
        volume = cp.ascontiguousarray(volume, dtype=cp.float32)
        # Steep angles use the volume with x and y swapped, so that rays always
        # cross memory rows and neighbouring threads read neighbouring voxels.
        swapped = cp.ascontiguousarray(volume.transpose(0, 2, 1))
        out = cp.empty((len(self.angles), nz, nd), cp.float32)
        for part in self.chunks:
            self.check()
            cs = self.cs[part]
            ideal = cp.empty((len(cs), nz, nu), cp.float32)
            steep = np.abs(cs[:, 1]) > np.abs(cs[:, 0])
            for source, group, order in ((volume, ~steep, [0, 1]), (swapped, steep, [1, 0])):
                index = np.flatnonzero(group).astype(np.int32)
                if len(index):
                    self._launch('project', len(index) * nz * nu, source, ideal,
                                 cp.asarray(np.ascontiguousarray(cs[index][:, order])),
                                 cp.asarray(index), len(index), nz, nu, n)
            self._launch('tilt_forward', len(cs) * nz * nd, ideal, out[part],
                         len(cs), nz, nu, nd, *self.tilt)
            cp.cuda.get_current_stream().synchronize()
        return out

    def adjoint(self, projections):
        cp, nz, nu, nd, n = self.xp, self.nz, self.nu, self.nd, self.n
        projections = cp.ascontiguousarray(projections, dtype=cp.float32)
        volume = cp.zeros(self.volume_shape, cp.float32)
        for part in self.chunks:
            self.check()
            cs = self.cs[part]
            ideal = cp.empty((len(cs), nz, nu), cp.float32)
            self._launch('tilt_adjoint', ideal.size, projections[part], ideal,
                         len(cs), nz, nu, nd, *self.tilt)
            self._launch('backproject', volume.size, ideal, volume, cp.asarray(cs),
                         len(cs), nz, nu, n)
            cp.cuda.get_current_stream().synchronize()
        return volume
