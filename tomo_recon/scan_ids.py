"""Which frames of several tilt series were recorded together, found by their scan IDs.

Tomviz writes the scan IDs into the file it hands to an operator in another environment, but
tomviz-pipeline 3.2.2 does not read them from there. restore() does.
"""
import json
import sys

import numpy as np


def _count(data):
    return data.active_scalars.shape[2]


def _has_ids(data):
    return data.scan_ids is not None and len(data.scan_ids) == _count(data)


def restore(inputs, state_file=None):
    """Give the inputs ({port: Dataset}) the scan IDs that Tomviz sent along."""
    missing = [k for k, d in inputs.items() if d is not None and not _has_ids(d)]
    if state_file is None:
        state_file = next((b for a, b in zip(sys.argv, sys.argv[1:]) if a == '-s'), '')
    if not missing or not str(state_file).lower().endswith('.tvh5'):
        return
    import h5py
    try:
        with h5py.File(state_file, 'r') as f:
            pipeline = json.loads(f['tomviz_state'][()].tobytes().decode('utf-8'))['pipeline']
            nodes = {n['id']: n for n in pipeline['nodes']}
            for port in missing:
                sources = [k['from'] for k in pipeline['links'] if k['to']['port'] == port]
                if len(sources) != 1:           # not the file of a single operator
                    continue
                source = nodes[sources[0]['node']]['outputPorts'][sources[0]['port']]
                path = source.get('dataRef', {}).get('path', '') + '/scan_ids'
                if path in f and len(f[path]) == _count(inputs[port]):
                    inputs[port].scan_ids = np.asarray(f[path][()], np.int32)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print('Could not read the scan IDs from %s: %r' % (state_file, exc))


def _common(keys):
    """Frame numbers in every input of the keys that all of them have."""
    where = [{k: i for i, k in enumerate(b)} for b in keys[1:]]
    return [(i, *(w[k] for w in where)) for i, k in enumerate(keys[0])
            if all(k in w for w in where)]


def by_id(data):
    """Pairs by scan ID, or None if an input has no scan IDs."""
    if not all(_has_ids(d) for d in data):
        return None
    pairs = _common([[int(s) for s in d.scan_ids] for d in data])
    if not pairs:
        raise ValueError('The inputs have no scan IDs in common')
    return pairs
