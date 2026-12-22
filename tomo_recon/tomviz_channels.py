"""Channel handling shared by the alignment operators.

The transforms are measured on the active channel. These helpers apply the same
transforms to every other channel, so all channels stay registered.
"""
import numpy as np


def clip_is_safe(stack, clip_nonnegative):
    """Clip interpolation overshoot only where the input itself has no negatives.

    Phase and other signed data would otherwise lose everything below 0.
    """
    return bool(clip_nonnegative) and float(np.min(stack)) >= 0


def require_positive_frames(stack, operator):
    """Centers of mass and unit-sum profiles are meaningless if frames sum to ~0."""
    total = stack.sum(axis=(1, 2), dtype=np.float64)
    size = np.abs(stack).sum(axis=(1, 2), dtype=np.float64)
    bad = np.flatnonzero(total <= 0.05 * size)
    if bad.size:
        raise ValueError(
            '%s needs projections with a positive total signal, but %d of %d frames '
            '(first: %s) sum to about zero or less. This is usual for mean-subtracted '
            'phase. Run Normalize Projections first.'
            % (operator, bad.size, len(stack), bad[:8].tolist()))


def align_other_channels(out, source, transforms, resample, view, from_stack,
                         rotation_axis, interpolation, clip_nonnegative, check=None):
    """Resample every inactive channel of source into out with the same transforms."""
    done = []
    for name in source.scalars_names:
        if name == source.active_name:
            continue
        stack = np.array(view(source.scalars(name), rotation_axis),
                         dtype=np.float32, order='C')
        stack[~np.isfinite(stack)] = 0
        moved = resample(stack, transforms, interpolation=interpolation,
                         clip_nonnegative=clip_is_safe(stack, clip_nonnegative), check=check)
        out.set_scalars(name, from_stack(moved, rotation_axis))
        done.append(name)
    out.active_name = source.active_name
    if done:
        print('  same alignment applied to %d other channel(s): %s'
              % (len(done), ', '.join(done)))
    return out
