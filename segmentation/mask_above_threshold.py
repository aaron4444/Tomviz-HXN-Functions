def transform(dataset, threshold):
    import numpy as np
    #from skimage.restoration import unwrap_phase
    array = dataset.active_scalars
    # This is where you operate on your data, here we square root it.
    array[array > threshold] = 0
    # This is where the transformed data is set, it will display in tomviz.
    result = array
    dataset.active_scalars = result