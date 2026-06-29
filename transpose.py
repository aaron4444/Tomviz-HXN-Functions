import ast

import tomviz.nodes


class TransposeData(tomviz.nodes.TransformNode):

    def transform(self, inputs, axes="[0,1,2]"):
        dataset = inputs["volume"]

        self.progress.maximum = max(1, dataset.num_scalars)

        permutation = tuple(ast.literal_eval(axes))

        output = dataset.apply_to_each_scalar_array(
            lambda scalars: self._transpose(scalars, permutation)
        )

        if self.canceled:
            return

        return {"volume": output}

    def _transpose(self, scalars, permutation):
        import numpy as np

        if self.canceled:
            return

        self.progress.value += 1
        return np.transpose(scalars, axes=permutation)