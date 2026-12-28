"""Channel handling shared by the alignment and reconstruction operators.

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


def for_each_channel(run, inputs, selected_scalars=None, **parameters):
    """Call run({port: one channel}, **parameters) for every selected channel and put the
    results into one dataset. Nothing selected means all of them.

    Tomviz does this by itself for operators in the older style, but not for nodes."""
    port = 'volume' if 'volume' in inputs else next(iter(inputs))
    data = inputs[port]
    names = [n for n in data.scalars_names if not selected_scalars or n in selected_scalars]
    if not names:
        raise ValueError('None of the selected arrays (%s) is in the data, which has: %s'
                         % (', '.join(selected_scalars), ', '.join(data.scalars_names)))
    out = None
    for i, name in enumerate(names):
        if len(names) > 1:
            print('Channel %d of %d: %s' % (i + 1, len(names), name), flush=True)
        one = data.empty_copy()
        one.set_scalars(name, data.scalars(name))
        one.active_name = name
        result = run({port: one}, **parameters)['volume']
        if out is None:
            out = result
        else:
            for part in result.scalars_names:          # also its uncertainty, if there is one
                out.set_scalars(part, result.scalars(part))
    out.active_name = data.active_name if data.active_name in names else names[0]
    return {'volume': out}
