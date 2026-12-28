import ast

import tomviz.nodes


class TransposeData(tomviz.nodes.TransformNode):

    def transform(self, inputs, axes="[0,1,2]"):
        dataset = inputs["volume"]

        self.progress.maximum = max(1, dataset.num_scalars)

        permutation = tuple(int(a) for a in ast.literal_eval(axes))
        if sorted(permutation) != [0, 1, 2]:
            raise ValueError('Axes must be an order of 0, 1 and 2, such as [1,0,2]; got %s' % axes)

        output = dataset.apply_to_each_scalar_array(
            lambda scalars: self._transpose(scalars, permutation)
        )

        if self.canceled:
            return

        if dataset.spacing is not None:          # the pixel sizes move with their axes
            output.spacing = tuple(dataset.spacing[a] for a in permutation)
        if permutation[2] != 2 and dataset.tilt_angles is not None:
            print('TransposeData: the projections are no longer along the last axis, so the '
                  'tilt angles are removed')
            output.tilt_angles = output.scan_ids = output.tilt_axis = None

        return {"volume": output}

    def _transpose(self, scalars, permutation):
        import numpy as np

        if self.canceled:
            return

        self.progress.value += 1
        return np.transpose(scalars, axes=permutation)