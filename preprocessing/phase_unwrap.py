def transform(dataset):
    import numpy as np
    from skimage.restoration import unwrap_phase
    array = dataset.active_scalars

    # This is where you operate on your data, here we square root it.
    result = unwrap_phase(array)

    # This is where the transformed data is set, it will display in tomviz.
    dataset.active_scalars = result